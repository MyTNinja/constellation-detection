"""Unit tests for the Streamlit-independent core analysis pipeline."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from constellation_detection.detection.traditional import (
    CV4Config,
    detect_stars_adaptive_hybrid,
    detect_stars_adaptive_tophat,
    detect_stars_global_threshold,
    detect_stars_multiscale_dog,
)
from constellation_detection.evaluation.compare import resize_to_max_dim
from constellation_detection.image import (
    ImageValidationError,
    PreprocessingConfig,
    to_grayscale,
)
from constellation_detection.pipeline import RecognitionConfig, run_analysis


def _make_starfield_bgr(height: int = 240, width: int = 320) -> np.ndarray:
    rng = np.random.default_rng(7)
    img = rng.integers(8, 18, size=(height, width, 3), dtype=np.uint8)
    rel_stars = [
        (0.16, 0.25, 255, 3),
        (0.38, 0.33, 235, 2),
        (0.66, 0.58, 245, 2),
        (0.81, 0.23, 220, 2),
        (0.52, 0.81, 250, 3),
        (0.28, 0.71, 200, 2),
    ]
    for fx, fy, peak, rad in rel_stars:
        x = max(8, min(width - 9, round(fx * width)))
        y = max(8, min(height - 9, round(fy * height)))
        cv2.circle(img, (x, y), rad, (peak, peak, peak), -1)
    return cv2.GaussianBlur(img, (3, 3), sigmaX=0.8)


@pytest.mark.parametrize(
    "method,expected_canonical",
    [
        ("CV4_AdaptiveHybridStarDetector", "CV4_AdaptiveHybridStarDetector"),
        ("global_threshold", "global_threshold"),
        ("CV1_GlobalThreshold", "global_threshold"),
        ("CV2_AdaptiveTopHat", "CV2_AdaptiveTopHat"),
        ("CV3_MultiScaleDoG", "CV3_MultiScaleDoG"),
    ],
)
def test_run_analysis_schema_across_traditional_detectors(
    method: str,
    expected_canonical: str,
) -> None:
    """run_analysis returns full schema and non-empty detections on synthetic starfield."""
    bgr = _make_starfield_bgr()
    snapshot = bgr.copy()

    res = run_analysis(bgr, detection_method=method)
    np.testing.assert_array_equal(bgr, snapshot)

    assert res["status"] == "ok"
    assert set(res.keys()) >= {
        "status",
        "image_metadata",
        "preprocessing",
        "detections",
        "detector_metadata",
        "geometric_features",
        "recognition",
        "timings_ms",
        "visualizations",
    }

    meta = res["image_metadata"]
    assert meta["coordinate_frame"] == "opencv_top_left_px"
    assert meta["native_shape"] == [240, 320, 3]
    assert meta["working_shape"] == [240, 320]
    assert meta["scale_x"] == pytest.approx(1.0)
    assert meta["scale_y"] == pytest.approx(1.0)

    det = res["detections"]
    assert det["stars_xyf"].dtype == np.float32
    assert det["stars_xyf_native"].dtype == np.float32
    assert det["count"] == len(det["stars_xyf"])
    assert det["count"] >= 4
    assert len(det["per_star"]) == det["count"]
    assert det["top30_snr"] > 0.0

    dmeta = res["detector_metadata"]
    assert dmeta["method"] == expected_canonical
    assert dmeta["available"] is True
    assert dmeta["unavailable_reason"] is None
    assert dmeta["extra"]["detector_input_source"] == "working_raw"

    timings = res["timings_ms"]
    assert set(timings.keys()) == {
        "validation",
        "preprocessing",
        "detection",
        "features_and_recognition",
        "visualization",
        "total",
    }
    assert all(v >= 0.0 for v in timings.values())

    vis = res["visualizations"]
    assert vis["detection_overlay_rgb"].shape == (240, 320, 3)
    assert vis["detection_overlay_rgb"].dtype == np.uint8
    assert vis["constellation_overlay_rgb"].shape == (240, 320, 3)
    assert vis["constellation_overlay_rgb"].dtype == np.uint8


@pytest.mark.parametrize(
    "method,direct_fn",
    [
        ("global_threshold", detect_stars_global_threshold),
        ("CV2_AdaptiveTopHat", detect_stars_adaptive_tophat),
        ("CV3_MultiScaleDoG", detect_stars_multiscale_dog),
        ("CV4_AdaptiveHybridStarDetector", detect_stars_adaptive_hybrid),
    ],
)
def test_run_analysis_preserves_exact_detector_parity(
    method: str,
    direct_fn: Any,
) -> None:
    """Default PreprocessingConfig produces bit-for-bit identical stars_xyf to direct detectors."""
    large_bgr = _make_starfield_bgr(960, 1200)
    working = resize_to_max_dim(large_bgr, max_dim=800)

    direct_out = direct_fn(working)
    pipeline_out = run_analysis(large_bgr, detection_method=method)

    np.testing.assert_array_equal(
        pipeline_out["detections"]["stars_xyf"],
        direct_out["stars_xyf"],
    )
    assert pipeline_out["image_metadata"]["working_shape"] == [640, 800]
    assert pipeline_out["image_metadata"]["scale_x"] == pytest.approx(800.0 / 1200.0)
    assert pipeline_out["image_metadata"]["scale_y"] == pytest.approx(640.0 / 960.0)


def test_run_analysis_non_square_working_to_native_scaling() -> None:
    """Non-square downscaling maps working coordinates accurately back to native pixels."""
    img = np.zeros((1001, 1600), dtype=np.uint8)
    # Place a bright star at exact native coordinates (800, 500)
    cv2.circle(img, (800, 500), 4, 255, -1)

    res = run_analysis(img, detection_method="CV4_AdaptiveHybridStarDetector")
    meta = res["image_metadata"]
    assert meta["native_shape"] == [1001, 1600, 1]
    assert meta["working_shape"] == [500, 800]

    stars_work = res["detections"]["stars_xyf"]
    stars_nat = res["detections"]["stars_xyf_native"]
    assert len(stars_work) >= 1
    assert abs(float(stars_work[0, 0]) - 400.0) < 2.0
    assert abs(float(stars_work[0, 1]) - 250.0) < 2.0
    assert abs(float(stars_nat[0, 0]) - 800.0) < 4.0
    assert abs(float(stars_nat[0, 1]) - 500.0) < 4.0


@pytest.mark.parametrize("ext", [".jpg", ".png", ".tif"])
def test_run_analysis_supports_disk_paths_bytes_and_channels(
    tmp_path: Path,
    ext: str,
) -> None:
    """run_analysis supports JPG/PNG/TIFF paths, encoded bytes, 2D gray, 4D BGRA, and uint16."""
    bgr = _make_starfield_bgr(120, 160)
    img_path = tmp_path / f"sky{ext}"
    assert cv2.imwrite(str(img_path), bgr)

    res_path = run_analysis(img_path, detection_method="CV2_AdaptiveTopHat")
    assert res_path["status"] == "ok"
    assert res_path["image_metadata"]["source_path"] == str(img_path)

    res_bytes = run_analysis(img_path.read_bytes(), detection_method="CV2_AdaptiveTopHat")
    assert res_bytes["status"] == "ok"
    assert res_bytes["image_metadata"]["source_path"] is None

    bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
    res_bgra = run_analysis(bgra, detection_method="CV2_AdaptiveTopHat")
    assert res_bgra["image_metadata"]["native_shape"] == [120, 160, 4]

    u16_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.uint16) * 257
    res_u16 = run_analysis(u16_gray, detection_method="CV4_AdaptiveHybridStarDetector")
    assert res_u16["status"] == "ok"
    assert res_u16["detections"]["count"] >= 4


def test_run_analysis_empty_black_and_saturated_images() -> None:
    """All-black and saturated noisy images run without NaN/errors."""
    black = np.zeros((100, 120), dtype=np.uint8)
    res_black = run_analysis(black, detection_method="CV4_AdaptiveHybridStarDetector")
    assert res_black["status"] == "ok"
    assert res_black["detections"]["count"] == 0
    assert res_black["detections"]["top30_snr"] == 0.0

    saturated = np.full((100, 120), 255, dtype=np.uint8)
    res_sat = run_analysis(saturated, detection_method="CV4_AdaptiveHybridStarDetector")
    assert res_sat["status"] == "ok"
    assert np.isfinite(res_sat["detections"]["stars_xyf"]).all()


def test_run_analysis_validation_errors_and_invalid_params(tmp_path: Path) -> None:
    """Validation errors propagate by default or return structured error when requested."""
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text("not an image", encoding="utf-8")

    with pytest.raises(ImageValidationError):
        run_analysis(bad_file)

    err_res = run_analysis(bad_file, raise_on_validation_error=False)
    assert err_res["status"] == "error"
    assert err_res["error"]["type"] == "ImageValidationError"
    assert err_res["detections"]["count"] == 0

    bgr = _make_starfield_bgr(64, 64)
    with pytest.raises(ValueError, match="Unsupported detection_method"):
        run_analysis(bgr, detection_method="nonexistent_detector")
    with pytest.raises(ValueError, match="Unsupported detector_params"):
        run_analysis(bgr, detection_method="CV2_AdaptiveTopHat", detector_params={"bad": 1})


def test_run_analysis_active_preprocessing_drives_detector_input() -> None:
    """Enabling Preprocessing Lab filters feeds final_gray_uint8 and keeps intermediates."""
    bgr = _make_starfield_bgr(120, 160)
    pre_cfg = PreprocessingConfig(
        gaussian_blur_ksize=5,
        clahe_enabled=True,
        background_subtraction="tophat",
        normalize_mode="minmax_uint8",
    )
    res = run_analysis(
        bgr,
        detection_method="CV2_AdaptiveTopHat",
        preprocessing_config=pre_cfg,
    )
    assert res["detector_metadata"]["extra"]["detector_input_source"] == "preprocessed_final_gray_uint8"
    assert "clahe" in res["preprocessing"]["intermediates"]
    assert "background_subtracted" in res["preprocessing"]["intermediates"]


def test_run_analysis_honest_unavailable_dl_hybrid_and_catalog(tmp_path: Path) -> None:
    """Missing DL checkpoints, hybrid fusion with unavailable DL, or missing catalog return honest statuses."""
    bgr = _make_starfield_bgr(96, 128)
    missing_ckpt = tmp_path / "missing_weights.pt"
    missing_catalog = tmp_path / "nonexistent_catalog"

    dl_res = run_analysis(
        bgr,
        detection_method="dl",
        dl_checkpoint_path=missing_ckpt,
        recognition_config=RecognitionConfig(catalog_dir=missing_catalog),
    )
    assert dl_res["status"] == "detector_unavailable"
    assert dl_res["detector_metadata"]["available"] is False
    assert dl_res["detector_metadata"]["unavailable_reason"]
    assert dl_res["detections"]["count"] == 0
    assert dl_res["recognition"]["status"] == "catalog_unavailable"
    assert dl_res["recognition"]["message"] == "No reliable constellation match found."
    assert dl_res["recognition"]["matched_edges"] == []

    # Default hybrid (CV4 + CV2) succeeds now that hybrid.py is implemented
    hyb_ok = run_analysis(bgr, detection_method="hybrid")
    assert hyb_ok["status"] == "ok"
    assert hyb_ok["detector_metadata"]["available"] is True
    assert hyb_ok["detections"]["count"] >= 4

    # Hybrid including unavailable DL reports detector_unavailable honestly
    hyb_res = run_analysis(
        bgr,
        detection_method="hybrid",
        hybrid_methods=("CV4_AdaptiveHybridStarDetector", "dl"),
        dl_checkpoint_path=missing_ckpt,
    )
    assert hyb_res["status"] == "detector_unavailable"
    assert hyb_res["detector_metadata"]["available"] is False
    assert hyb_res["detections"]["count"] == 0

    disabled_rec = run_analysis(
        bgr,
        detection_method="CV4_AdaptiveHybridStarDetector",
        recognition_config=RecognitionConfig(enabled=False),
    )
    assert disabled_rec["status"] == "ok"
    assert disabled_rec["recognition"]["status"] == "disabled"


def test_run_analysis_lazy_plugin_hooks_via_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lazy M2/M3 plugin hooks integrate seamlessly when modules are present."""
    bgr = _make_starfield_bgr(120, 160)

    # Fake M2 DL module
    fake_dl_mod = types.ModuleType("constellation_detection.detection.dl")
    fake_dl_mod.get_dl_checkpoint_status = lambda path=None: {  # type: ignore[attr-defined]
        "available": True,
        "checkpoint_path": str(path) if path else "mock.pt",
        "model_name": "star_center_unet_mini",
        "reason": "ok",
        "verified_sha256": "abc123",
    }
    fake_dl_mod.detect_stars_dl_safe = lambda image, checkpoint_path=None, **kw: {  # type: ignore[attr-defined]
        "detector": "StarCenterUNetMini",
        "available": True,
        "stars_xyf": np.array([[40.0, 50.0, 0.9], [100.0, 60.0, 0.8]], dtype=np.float32),
        "latency_ms": 2.5,
    }

    # Fake M2 hybrid module
    fake_hybrid_mod = types.ModuleType("constellation_detection.detection.hybrid")

    def _fake_fuse(results: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
        if any(not r.get("available", True) for r in results):
            return {"available": False, "reason": "component unavailable", "stars_xyf": np.empty((0, 3), dtype=np.float32)}
        return {
            "detector": "HybridFusion",
            "available": True,
            "stars_xyf": results[0]["stars_xyf"],
            "latency_ms": 1.0,
        }

    fake_hybrid_mod.fuse_detections = _fake_fuse  # type: ignore[attr-defined]

    # Fake M3 catalog & recognition modules
    class _FakeCatErr(RuntimeError):
        pass

    fake_catalog_mod = types.ModuleType("constellation_detection.catalog")
    fake_catalog_mod.CatalogUnavailableError = _FakeCatErr  # type: ignore[attr-defined]
    fake_catalog_mod.load_offline_catalog = lambda catalog_dir=None: {"Ori": {}}  # type: ignore[attr-defined]

    fake_rec_mod = types.ModuleType("constellation_detection.recognition")

    def _fake_rec_match(stars_xyf: np.ndarray, image_shape: tuple[int, int], config: Any, catalog: Any) -> dict[str, Any]:
        return {
            "status": "full_match",
            "message": "Matched Orion",
            "catalog_available": True,
            "best_match": {"iau_code": "Ori", "name": "Orion", "confidence": 0.91},
            "candidates": [{"iau_code": "Ori", "name": "Orion", "confidence": 0.91}],
            "matched_star_pairs": [{"detected_idx": 0, "catalog_id": "HIP_1"}],
            "matched_edges": [(0, 1)],
            "explanation": "Matched quad",
        }

    fake_rec_mod.recognize_constellation = _fake_rec_match  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "constellation_detection.detection.dl", fake_dl_mod)
    monkeypatch.setitem(sys.modules, "constellation_detection.detection.hybrid", fake_hybrid_mod)
    monkeypatch.setitem(sys.modules, "constellation_detection.catalog", fake_catalog_mod)
    monkeypatch.setitem(sys.modules, "constellation_detection.recognition", fake_rec_mod)

    match_res = run_analysis(bgr, detection_method="hybrid", hybrid_methods=["dl", "CV4_AdaptiveHybridStarDetector"])
    assert match_res["status"] == "ok"
    assert match_res["detector_metadata"]["available"] is True
    assert match_res["recognition"]["status"] == "full_match"
    assert match_res["recognition"]["matched_edges"] == [(0, 1)]

    # Now switch recognizer to no_match and confirm constellation overlay differs (no edges drawn)
    def _fake_rec_nomatch(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "status": "no_match",
            "message": "No reliable constellation match found.",
            "catalog_available": True,
            "best_match": None,
            "candidates": [],
            "matched_star_pairs": [],
            "matched_edges": [],
            "explanation": "Insufficient matched stars.",
        }

    fake_rec_mod.recognize_constellation = _fake_rec_nomatch  # type: ignore[attr-defined]
    nomatch_res = run_analysis(bgr, detection_method="dl", dl_checkpoint_path="mock.pt")
    assert nomatch_res["recognition"]["status"] == "no_match"
    assert nomatch_res["recognition"]["message"] == "No reliable constellation match found."
    assert not np.array_equal(
        match_res["visualizations"]["constellation_overlay_rgb"],
        nomatch_res["visualizations"]["constellation_overlay_rgb"],
    )


def test_pipeline_traditional_cv_does_not_import_torch() -> None:
    """Importing pipeline and running traditional CV detectors never loads PyTorch."""
    code = (
        "import sys; "
        "import numpy as np; "
        "from constellation_detection.pipeline import run_analysis; "
        "img = np.zeros((64, 64), dtype=np.uint8); "
        "img[20:23, 20:23] = 255; "
        "res = run_analysis(img, detection_method='CV4_AdaptiveHybridStarDetector'); "
        "print('status=' + res['status'] + ';torch_loaded=' + str('torch' in sys.modules))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "status=ok;torch_loaded=False" in proc.stdout


@pytest.mark.parametrize(
    "dtype,low,high",
    [
        (np.float32, 10.0, 240.0),
        (np.float32, -1.0, 1.0),
        (np.float64, -200.0, 800.0),
    ],
)
def test_run_analysis_cv4_handles_finite_floats_outside_unit_range(
    dtype: type,
    low: float,
    high: float,
) -> None:
    """Default CV4 run_analysis handles finite float32/float64 arrays outside [0.0, 1.0]."""
    img = np.full((64, 64), low, dtype=dtype)
    cv2.circle(img, (32, 32), 2, high, -1)

    res = run_analysis(img, detection_method="CV4_AdaptiveHybridStarDetector")
    assert res["status"] == "ok"
    assert res["detections"]["count"] >= 1
    assert np.isfinite(res["detections"]["stars_xyf"]).all()
    assert np.isfinite(res["detections"]["top30_snr"])

    # [0.0, 1.0] float input and explicit input_max_value still preserve exact CV4 parity
    unit_img = np.full((64, 64), 0.05, dtype=np.float32)
    cv2.circle(unit_img, (32, 32), 2, 0.95, -1)
    unit_pipeline = run_analysis(unit_img, detection_method="CV4_AdaptiveHybridStarDetector")
    unit_direct = detect_stars_adaptive_hybrid(unit_img)
    np.testing.assert_array_equal(
        unit_pipeline["detections"]["stars_xyf"],
        unit_direct["stars_xyf"],
    )

    if low >= 0.0:
        explicit_pipeline = run_analysis(
            img,
            detection_method="CV4_AdaptiveHybridStarDetector",
            detector_params={"input_max_value": 255.0},
        )
        explicit_direct = detect_stars_adaptive_hybrid(
            img,
            config=CV4Config(input_max_value=255.0),
        )
        np.testing.assert_array_equal(
            explicit_pipeline["detections"]["stars_xyf"],
            explicit_direct["stars_xyf"],
        )


@pytest.mark.parametrize(
    "method",
    [
        "CV4_AdaptiveHybridStarDetector",
        "global_threshold",
        "CV2_AdaptiveTopHat",
        "CV3_MultiScaleDoG",
    ],
)
@pytest.mark.parametrize("bad_max_candidates", [True, False, 1.9])
def test_run_analysis_rejects_bool_and_float_max_candidates(
    method: str,
    bad_max_candidates: Any,
) -> None:
    """Boolean and float max_candidates in detector_params raise TypeError instead of coercing."""
    bgr = _make_starfield_bgr(64, 64)
    with pytest.raises(TypeError, match="max_candidates"):
        run_analysis(
            bgr,
            detection_method=method,
            detector_params={"max_candidates": bad_max_candidates},
        )


def test_to_grayscale_supports_float64_bgr_and_bgra() -> None:
    """to_grayscale converts 3-ch BGR and 4-ch BGRA float64 arrays without cv2.error."""
    bgr_f64 = np.array(
        [
            [[0.1, 0.4, 0.9], [0.2, 0.5, 0.8]],
            [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]],
        ],
        dtype=np.float64,
    )
    bgr_snapshot = bgr_f64.copy()
    bgr_f64.setflags(write=False)

    gray_bgr = to_grayscale(bgr_f64)
    np.testing.assert_array_equal(bgr_f64, bgr_snapshot)
    assert gray_bgr.shape == (2, 2)
    assert gray_bgr.dtype == np.float64
    assert gray_bgr.flags.writeable
    assert np.isfinite(gray_bgr).all()
    expected_bgr = 0.114 * bgr_f64[:, :, 0] + 0.587 * bgr_f64[:, :, 1] + 0.299 * bgr_f64[:, :, 2]
    np.testing.assert_allclose(gray_bgr, expected_bgr, rtol=1e-12, atol=1e-12)

    bgra_f64 = np.dstack([bgr_f64, np.full((2, 2), 0.25, dtype=np.float64)])
    bgra_snapshot = bgra_f64.copy()
    gray_bgra = to_grayscale(bgra_f64)
    np.testing.assert_array_equal(bgra_f64, bgra_snapshot)
    assert gray_bgra.shape == (2, 2)
    assert gray_bgra.dtype == np.float64
    assert np.isfinite(gray_bgra).all()
    np.testing.assert_array_equal(gray_bgra, gray_bgr)


def test_run_analysis_cv4_handles_multichannel_float64_bgr_and_bgra() -> None:
    """CV4 run_analysis and direct detector support multi-channel float64 inputs."""
    bgr_u8 = _make_starfield_bgr(96, 128)
    f64_01_bgr = bgr_u8.astype(np.float64) / 255.0
    f64_01_bgra = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2BGRA).astype(np.float64) / 255.0
    f64_255_bgr = bgr_u8.astype(np.float64)

    snap_bgr = f64_01_bgr.copy()
    res_bgr = run_analysis(f64_01_bgr, detection_method="CV4_AdaptiveHybridStarDetector")
    np.testing.assert_array_equal(f64_01_bgr, snap_bgr)
    direct_bgr = detect_stars_adaptive_hybrid(f64_01_bgr)
    assert res_bgr["status"] == "ok"
    assert res_bgr["detections"]["count"] >= 4
    assert np.isfinite(res_bgr["detections"]["stars_xyf"]).all()
    assert np.isfinite(res_bgr["detections"]["top30_snr"])
    np.testing.assert_array_equal(
        res_bgr["detections"]["stars_xyf"],
        direct_bgr["stars_xyf"],
    )

    res_bgra = run_analysis(f64_01_bgra, detection_method="CV4_AdaptiveHybridStarDetector")
    direct_bgra = detect_stars_adaptive_hybrid(f64_01_bgra)
    assert res_bgra["status"] == "ok"
    assert res_bgra["detections"]["count"] >= 4
    assert np.isfinite(res_bgra["detections"]["stars_xyf"]).all()
    np.testing.assert_array_equal(
        res_bgra["detections"]["stars_xyf"],
        direct_bgra["stars_xyf"],
    )

    res_255 = run_analysis(
        f64_255_bgr,
        detection_method="CV4_AdaptiveHybridStarDetector",
        detector_params={"input_max_value": 255.0},
    )
    direct_255 = detect_stars_adaptive_hybrid(
        f64_255_bgr,
        config=CV4Config(input_max_value=255.0),
    )
    assert res_255["status"] == "ok"
    assert res_255["detections"]["count"] >= 4
    np.testing.assert_array_equal(
        res_255["detections"]["stars_xyf"],
        direct_255["stars_xyf"],
    )

    # Large >800px float64 [0, 1] BGR with saturated 1.0 peaks survives INTER_AREA resize
    large_f64 = np.full((900, 900, 3), 0.08, dtype=np.float64)
    cv2.circle(large_f64, (450, 450), 4, (1.0, 1.0, 1.0), -1)
    res_large = run_analysis(large_f64, detection_method="CV4_AdaptiveHybridStarDetector")
    assert res_large["status"] == "ok"
    assert res_large["detections"]["count"] >= 1
    assert res_large["detections"]["top30_snr"] > 5.0
    assert np.isfinite(res_large["detections"]["stars_xyf"]).all()


@pytest.mark.parametrize(
    "method,expected_default",
    [
        ("CV4_AdaptiveHybridStarDetector", None),
        ("global_threshold", 10.0),
        ("CV2_AdaptiveTopHat", 10.0),
        ("CV3_MultiScaleDoG", 10.0),
    ],
)
def test_run_analysis_min_dist_px_validation_across_detectors(
    method: str,
    expected_default: float | None,
) -> None:
    """min_dist_px handles None consistently and rejects bool, non-real, negative, and non-finite inputs."""
    bgr = _make_starfield_bgr(64, 64)

    ok_res = run_analysis(
        bgr,
        detection_method=method,
        detector_params={"min_dist_px": None},
    )
    assert ok_res["status"] == "ok"
    assert ok_res["detector_metadata"]["params"]["min_dist_px"] == expected_default

    for bad_type in (True, False, np.bool_(True), "5.0"):
        with pytest.raises(TypeError, match="min_dist_px"):
            run_analysis(
                bgr,
                detection_method=method,
                detector_params={"min_dist_px": bad_type},
            )

    for bad_val in (-1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="min_dist_px"):
            run_analysis(
                bgr,
                detection_method=method,
                detector_params={"min_dist_px": bad_val},
            )
