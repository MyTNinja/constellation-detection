"""Unit tests for CPU benchmarking, perturbation robustness, and experiment logging."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from constellation_detection.evaluation.benchmarking import (
    append_experiment_csv,
    apply_perturbation,
    benchmark_callable,
    benchmark_detector,
    build_experiment_record,
    evaluate_perturbation_robustness,
    get_git_sha,
    measure_model_size_bytes,
    save_experiment_json,
    transform_points_for_rotation,
)


class _DummyTensor:
    def __init__(self, count: int, elem_size: int = 4, requires_grad: bool = True):
        self._count = count
        self._elem_size = elem_size
        self.requires_grad = requires_grad

    def numel(self) -> int:
        return self._count

    def element_size(self) -> int:
        return self._elem_size


class _DummyModule:
    def parameters(self):
        return [
            _DummyTensor(100, elem_size=4, requires_grad=True),
            _DummyTensor(50, elem_size=4, requires_grad=False),
        ]

    def buffers(self):
        return [_DummyTensor(25, elem_size=4, requires_grad=False)]


def _simple_peak_detector(image: np.ndarray) -> np.ndarray:
    """Minimal deterministic test detector returning bright pixel peaks."""
    gray = image if image.ndim == 2 else image[:, :, 0]
    ys, xs = np.where(gray >= 200)
    if len(xs) == 0:
        return np.empty((0, 3), dtype=np.float32)
    flux = gray[ys, xs].astype(np.float32)
    return np.column_stack([xs.astype(np.float32), ys.astype(np.float32), flux])


def test_measure_model_size_bytes_variants(tmp_path: Path) -> None:
    none_info = measure_model_size_bytes(None)
    assert none_info["available"] is False
    assert none_info["status"] == "unavailable"

    missing_info = measure_model_size_bytes(tmp_path / "missing.pt")
    assert missing_info["available"] is False
    assert missing_info["status"] == "unavailable"

    ckpt = tmp_path / "weights.bin"
    ckpt.write_bytes(b"\x00" * 2048)
    file_info = measure_model_size_bytes(ckpt)
    assert file_info["available"] is True
    assert file_info["file_size_bytes"] == 2048

    mod_info = measure_model_size_bytes(_DummyModule())
    assert mod_info["available"] is True
    assert mod_info["num_parameters"] == 150
    assert mod_info["trainable_parameters"] == 100
    assert mod_info["param_bytes"] == 600
    assert mod_info["buffer_bytes"] == 100
    assert mod_info["total_bytes"] == 700


def test_benchmark_callable_metrics_and_validation() -> None:
    res = benchmark_callable(lambda n: sum(range(n)), 1000, warmup=1, repeats=3)
    assert res["repeats"] == 3
    assert res["warmup"] == 1
    assert res["latency_ms_mean"] >= 0.0
    assert res["latency_ms_min"] <= res["latency_ms_max"]
    assert res["peak_tracemalloc_mb"] >= 0.0
    assert res["rss_before_mb"] > 0.0
    assert res["last_result"] == sum(range(1000))

    with pytest.raises(ValueError):
        benchmark_callable(lambda: None, warmup=-1, repeats=1)
    with pytest.raises(ValueError):
        benchmark_callable(lambda: None, warmup=0, repeats=0)


def test_benchmark_detector_without_and_with_gt() -> None:
    img = np.zeros((32, 40), dtype=np.uint8)
    img[10, 15] = 250
    img[22, 30] = 240

    no_gt = benchmark_detector(
        _simple_peak_detector, img, detector_name="simple_peak", gt_stars=None, repeats=2
    )
    assert no_gt["num_detected"] == 2
    assert no_gt["gt_evaluation_status"] == "unavailable"
    assert no_gt["precision"] is None
    assert no_gt["recall"] is None
    assert no_gt["f1"] is None

    gt_stars = [
        {"x_native_px": 15.0, "y_native_px": 10.0, "ignore": False},
        {"x_native_px": 30.0, "y_native_px": 22.0, "ignore": False},
    ]
    with_gt = benchmark_detector(
        _simple_peak_detector,
        img,
        detector_name="simple_peak",
        gt_stars=gt_stars,
        tolerance_px=2.0,
        repeats=2,
    )
    assert with_gt["gt_evaluation_status"] == "evaluated"
    assert with_gt["tp"] == 2
    assert with_gt["fp"] == 0
    assert with_gt["fn"] == 0
    assert with_gt["f1"] == pytest.approx(1.0)


@pytest.mark.parametrize("rot_deg", [0, 90, 180, 270])
def test_transform_points_for_rotation_matches_rot90(rot_deg: int) -> None:
    h, w = 24, 36
    img = np.zeros((h, w), dtype=np.uint8)
    x0, y0 = 9, 5
    img[y0, x0] = 255

    if rot_deg == 0:
        rotated = img.copy()
    else:
        rotated, meta = apply_perturbation(img, f"rotate_{rot_deg}")
        assert meta["rotation_deg"] == rot_deg

    ys, xs = np.where(rotated == 255)
    assert len(xs) == 1
    expected_xy = np.array([[float(xs[0]), float(ys[0])]], dtype=np.float64)
    got_xy = transform_points_for_rotation(
        np.array([[float(x0), float(y0)]], dtype=np.float64),
        (h, w),
        rot_deg,
    )
    np.testing.assert_allclose(got_xy, expected_xy, atol=1e-6)


def test_apply_perturbation_suite() -> None:
    img = np.full((32, 32), 100, dtype=np.uint8)
    noisy, m1 = apply_perturbation(img, "gaussian_noise", severity=5.0, seed=7)
    assert noisy.shape == img.shape
    assert noisy.dtype == np.uint8
    assert m1["perturbation"] == "gaussian_noise"

    blurred, m2 = apply_perturbation(img, "gaussian_blur", severity=1.5)
    assert blurred.shape == img.shape
    assert m2["kernel_size"] >= 3

    shifted, m3 = apply_perturbation(
        img, "brightness_contrast", alpha=1.1, beta=15.0
    )
    assert int(shifted[0, 0]) == 125
    assert m3["alpha"] == pytest.approx(1.1)

    with pytest.raises(ValueError):
        apply_perturbation(img, "unknown_perturbation")


def test_evaluate_perturbation_robustness() -> None:
    img = np.zeros((32, 40), dtype=np.uint8)
    img[8, 12] = 250
    img[20, 28] = 245
    gt_stars = [
        {"x_native_px": 12.0, "y_native_px": 8.0, "ignore": False},
        {"x_native_px": 28.0, "y_native_px": 20.0, "ignore": False},
    ]
    specs = [
        {"name": "identity"},
        {"name": "rotate_90"},
        {"name": "rotate_180"},
        {"name": "gaussian_noise", "severity": 2.0, "seed": 11},
    ]
    rows = evaluate_perturbation_robustness(
        _simple_peak_detector,
        img,
        specs,
        detector_name="simple_peak",
        gt_stars=gt_stars,
        tolerance_px=1.5,
    )
    assert len(rows) == 4
    for row in rows:
        assert row["gt_evaluation_status"] == "evaluated"
        assert row["f1"] == pytest.approx(1.0)


def test_experiment_logging_json_and_csv(tmp_path: Path) -> None:
    sha = get_git_sha()
    assert isinstance(sha, str) and len(sha) > 0

    record = build_experiment_record(
        experiment_name="cpu_baseline_check",
        seed=42,
        config={"max_dim": 800},
        mode_statuses={"classical_cv": "evaluated", "pytorch_cpu": "unavailable"},
        metrics={"latency_ms_mean": 12.5, "f1": None},
        notes="Local CPU smoke benchmark",
    )
    json_path = save_experiment_json(record, tmp_path / "run1.json")
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["experiment_name"] == "cpu_baseline_check"
    assert loaded["seed"] == 42
    assert loaded["mode_statuses"]["pytorch_cpu"] == "unavailable"
    assert loaded["metrics"]["f1"] is None

    csv_path = tmp_path / "experiments.csv"
    append_experiment_csv(record, csv_path)
    append_experiment_csv(record, csv_path)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["mode_pytorch_cpu"] == "unavailable"
    assert rows[0]["metric_latency_ms_mean"] == "12.5"
