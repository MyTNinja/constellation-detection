"""Unit tests for safe DL checkpoint inference and hybrid multi-detector fusion."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from constellation_detection.artifacts import RunArtifactManager, compute_sha256
from constellation_detection.detection.dl import (
    build_model,
    detect_stars_dl_safe,
    get_dl_checkpoint_status,
)
from constellation_detection.detection.hybrid import fuse_detections
from constellation_detection.pipeline import run_analysis


def _make_synthetic_starfield(height: int = 128, width: int = 128) -> np.ndarray:
    rng = np.random.default_rng(12)
    img = rng.integers(8, 16, size=(height, width, 3), dtype=np.uint8)
    for x, y, peak in [(28, 32, 250), (64, 60, 240), (96, 40, 230), (50, 98, 245)]:
        cv2.circle(img, (x, y), 2, (peak, peak, peak), -1)
    return cv2.GaussianBlur(img, (3, 3), sigmaX=0.8)


def _save_valid_checkpoint(tmp_path: Path) -> Path:
    torch = pytest.importorskip("torch")
    torch.manual_seed(42)
    model = build_model("star_center_unet_mini", {"in_channels": 1, "base_channels": 16})
    mgr = RunArtifactManager(runs_dir=tmp_path / "runs", run_id="p2_safe_dl_test_s42")
    return mgr.save_weights_artifact(
        model,
        model_name="star_center_unet_mini",
        model_kwargs={"in_channels": 1, "base_channels": 16},
        tag="best",
    )


def test_get_dl_checkpoint_status_missing_and_corrupt(tmp_path: Path) -> None:
    expected_keys = {
        "available",
        "checkpoint_path",
        "model_name",
        "reason",
        "verified_sha256",
        "num_parameters",
        "size_bytes",
        "device",
    }

    status_none = get_dl_checkpoint_status(None)
    assert set(status_none.keys()) == expected_keys
    assert status_none["available"] is False
    assert status_none["checkpoint_path"] is None
    assert status_none["device"] == "cpu"
    assert status_none["reason"]

    missing_path = tmp_path / "does_not_exist.pt"
    status_missing = get_dl_checkpoint_status(missing_path)
    assert set(status_missing.keys()) == expected_keys
    assert status_missing["available"] is False
    assert status_missing["device"] == "cpu"
    assert "not found" in str(status_missing["reason"]).lower()

    corrupt_path = tmp_path / "corrupt.pt"
    corrupt_path.write_bytes(b"not a valid pytorch checkpoint")
    status_corrupt = get_dl_checkpoint_status(corrupt_path)
    assert set(status_corrupt.keys()) == expected_keys
    assert status_corrupt["available"] is False
    assert status_corrupt["size_bytes"] == len(b"not a valid pytorch checkpoint")
    assert status_corrupt["verified_sha256"] == compute_sha256(corrupt_path)
    assert status_corrupt["num_parameters"] is None
    assert status_corrupt["reason"]


def test_get_dl_checkpoint_status_valid_and_incompatible(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    ckpt_path = _save_valid_checkpoint(tmp_path)

    status = get_dl_checkpoint_status(ckpt_path)
    assert status["available"] is True
    assert status["reason"] is None
    assert status["model_name"] == "star_center_unet_mini"
    assert status["device"] == "cpu"
    assert status["verified_sha256"] == compute_sha256(ckpt_path)
    assert status["size_bytes"] is not None and status["size_bytes"] > 0
    assert status["num_parameters"] is not None and status["num_parameters"] > 100_000

    # Unknown model name in payload -> unavailable
    bad_model_path = tmp_path / "bad_model.pt"
    torch.save(
        {
            "schema_version": "1.0.0",
            "model_name": "nonexistent_arch",
            "model_kwargs": {},
            "state_dict": {},
        },
        bad_model_path,
    )
    bad_status = get_dl_checkpoint_status(bad_model_path)
    assert bad_status["available"] is False
    assert "unregistered" in str(bad_status["reason"]).lower()

    # Mismatched state_dict -> unavailable
    mismatch_path = tmp_path / "mismatch.pt"
    torch.save(
        {
            "schema_version": "1.0.0",
            "model_name": "star_center_unet_mini",
            "model_kwargs": {"in_channels": 1, "base_channels": 16},
            "state_dict": {"wrong.key": torch.zeros(1)},
        },
        mismatch_path,
    )
    mismatch_status = get_dl_checkpoint_status(mismatch_path)
    assert mismatch_status["available"] is False
    assert "incompatible" in str(mismatch_status["reason"]).lower()


def test_detect_stars_dl_safe_unavailable_never_falls_back(tmp_path: Path) -> None:
    img = _make_synthetic_starfield()
    res = detect_stars_dl_safe(img, checkpoint_path=tmp_path / "missing.pt")
    assert res["detector"] == "dl"
    assert res["available"] is False
    assert res["reason"]
    assert res["checkpoint_status"]["available"] is False
    assert res["stars_xyf"].shape == (0, 3)
    assert res["stars_xyf"].dtype == np.float32
    assert res["latency_ms"] == 0.0


def test_detect_stars_dl_safe_valid_checkpoint(tmp_path: Path) -> None:
    ckpt_path = _save_valid_checkpoint(tmp_path)
    img = _make_synthetic_starfield()
    res = detect_stars_dl_safe(
        img,
        checkpoint_path=ckpt_path,
        tile_size=64,
        tile_overlap=16,
        threshold=0.5,
    )
    assert res["detector"] == "dl"
    assert res["available"] is True
    assert res["reason"] is None
    assert res["checkpoint_status"]["available"] is True
    assert res["stars_xyf"].ndim == 2 and res["stars_xyf"].shape[1] == 3
    assert res["stars_xyf"].dtype == np.float32
    assert res["latency_ms"] >= 0.0


def test_fuse_detections_matches_deduplicates_and_boosts_consensus() -> None:
    comp_a = {
        "detector": "CV4_AdaptiveHybridStarDetector",
        "available": True,
        "stars_xyf": np.array(
            [
                [10.0, 20.0, 100.0],
                [50.0, 50.0, 80.0],
                [90.0, 90.0, 60.0],
            ],
            dtype=np.float32,
        ),
        "latency_ms": 4.2,
    }
    comp_b = {
        "detector": "CV2_AdaptiveTopHat",
        "available": True,
        "stars_xyf": np.array(
            [
                [11.0, 21.0, 200.0],  # Matches (10, 20) within 5 px
                [50.5, 49.5, 150.0],  # Matches (50, 50) within 5 px
                [120.0, 30.0, 180.0],  # Unique to comp_b
            ],
            dtype=np.float32,
        ),
        "latency_ms": 1.8,
    }

    fused = fuse_detections([comp_a, comp_b], match_radius_px=5.0, min_dist_px=6.0)
    assert fused["detector"] == "hybrid"
    assert fused["available"] is True
    assert fused["reason"] is None
    assert fused["matched_count"] == 2
    assert fused["component_counts"] == {
        "CV4_AdaptiveHybridStarDetector": 3,
        "CV2_AdaptiveTopHat": 3,
    }
    assert fused["stars_xyf"].dtype == np.float32
    assert fused["stars_xyf"].shape == (4, 3)
    assert fused["latency_ms"] >= 6.0
    # Consensus stars should rank ahead of single-detector stars
    assert fused["stars_xyf"][0, 2] > fused["stars_xyf"][2, 2]


def test_fuse_detections_reports_unavailable_component_honestly() -> None:
    comp_cv = {
        "detector": "CV2_AdaptiveTopHat",
        "available": True,
        "stars_xyf": np.array([[10.0, 20.0, 100.0]], dtype=np.float32),
        "latency_ms": 1.0,
    }
    comp_dl = {
        "detector": "dl",
        "available": False,
        "unavailable_reason": "No trained PyTorch checkpoint path provided.",
        "stars_xyf": np.empty((0, 3), dtype=np.float32),
        "latency_ms": 0.0,
    }

    fused = fuse_detections([comp_cv, comp_dl])
    assert fused["detector"] == "hybrid"
    assert fused["available"] is False
    assert "dl" in str(fused["reason"])
    assert fused["stars_xyf"].shape == (0, 3)
    assert fused["stars_xyf"].dtype == np.float32
    assert fused["matched_count"] == 0
    assert fused["component_counts"] == {"CV2_AdaptiveTopHat": 1, "dl": 0}


def test_fuse_detections_edge_cases() -> None:
    with pytest.raises(ValueError):
        fuse_detections([])
    with pytest.raises(ValueError):
        fuse_detections([{"detector": "a", "available": True}], match_radius_px=-1.0)

    empty = fuse_detections(
        [
            {"detector": "a", "available": True, "stars_xyf": np.empty((0, 3), dtype=np.float32)},
            {"detector": "b", "available": True, "stars_xyf": np.empty((0, 3), dtype=np.float32)},
        ]
    )
    assert empty["available"] is True
    assert empty["stars_xyf"].shape == (0, 3)
    assert empty["matched_count"] == 0


def test_pipeline_integration_dl_and_hybrid() -> None:
    img = _make_synthetic_starfield()

    res_dl = run_analysis(img, detection_method="dl")
    assert res_dl["detector_metadata"]["available"] is False
    assert res_dl["detector_metadata"]["unavailable_reason"]
    assert res_dl["detections"]["count"] == 0

    res_hybrid = run_analysis(img, detection_method="hybrid")
    assert res_hybrid["detector_metadata"]["available"] is True
    assert res_hybrid["detections"]["count"] >= 4

    res_hybrid_dl = run_analysis(
        img,
        detection_method="hybrid",
        hybrid_methods=("CV2_AdaptiveTopHat", "dl"),
    )
    assert res_hybrid_dl["detector_metadata"]["available"] is False
    assert "dl" in str(res_hybrid_dl["detector_metadata"]["unavailable_reason"])
    assert res_hybrid_dl["detections"]["count"] == 0
