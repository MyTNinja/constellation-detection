"""Smoke and unit tests for the Constellation Vision Streamlit frontend."""

from __future__ import annotations

import csv
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_PARENT = REPO_ROOT / "constellation-vision"
if str(FRONTEND_PARENT) not in sys.path:
    sys.path.insert(0, str(FRONTEND_PARENT))

from constellation_detection.detection.dl.inference import get_dl_checkpoint_status
from constellation_detection.pipeline import run_analysis
from frontend.config_loader import (
    find_default_dl_checkpoint,
    get_repo_root,
    load_default_config,
    load_samples_manifest,
    resolve_dl_checkpoint_path,
    resolve_sample_path,
)
from frontend.exports import (
    CSV_COLUMNS,
    build_summary_report_markdown,
    detections_to_csv_bytes,
    image_rgb_to_png_bytes,
    recognition_to_json_bytes,
    render_detection_overlay,
)


def _make_synthetic_starfield(width: int = 160, height: int = 120) -> np.ndarray:
    """Create a deterministic synthetic starfield for export/overlay smoke testing."""
    img = np.full((height, width, 3), 8, dtype=np.uint8)
    for cx, cy in ((30, 30), (80, 45), (125, 35), (60, 90), (115, 85)):
        img[cy - 1 : cy + 2, cx - 1 : cx + 2] = 240
    return img


def test_config_and_manifest_loading() -> None:
    root = get_repo_root()
    assert root == REPO_ROOT

    cfg = load_default_config(root)
    assert cfg["execution_policy"]["local_only"] is True
    assert cfg["execution_policy"]["sensor_free"] is True
    assert "CV4_AdaptiveHybridStarDetector" in cfg["detection"]["supported_methods"]

    manifest = load_samples_manifest(root)
    samples = manifest.get("samples") or []
    assert len(samples) >= 5
    first_path = resolve_sample_path(samples[0], repo_root=root)
    assert first_path.parts[-2] == "raw"


def test_export_helpers_from_real_pipeline_result() -> None:
    img = _make_synthetic_starfield()
    result = run_analysis(
        img,
        detection_method="CV4_AdaptiveHybridStarDetector",
        recognition_config={"enabled": False},
    )
    assert result["status"] == "ok"
    assert "working_input" in result["preprocessing"]["intermediates"]

    csv_bytes = detections_to_csv_bytes(result)
    rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
    assert len(rows) == result["detections"]["count"]
    if rows:
        assert tuple(rows[0].keys()) == CSV_COLUMNS

    json_bytes = recognition_to_json_bytes(result)
    parsed = json.loads(json_bytes.decode("utf-8"))
    assert parsed["status"] == "ok"
    assert parsed["detector_metadata"]["method"] == "CV4_AdaptiveHybridStarDetector"
    assert "timings_ms" in parsed

    png_bytes = image_rgb_to_png_bytes(result["visualizations"]["detection_overlay_rgb"])
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    overlay_no_labels = render_detection_overlay(
        img,
        result["detections"]["stars_xyf"],
        result["detections"]["per_star"],
        show_labels=False,
    )
    assert overlay_no_labels.shape == img.shape
    assert overlay_no_labels.dtype == np.uint8

    report_md = build_summary_report_markdown(result, source_label="synthetic_smoke")
    assert "# Constellation Vision Analysis Report" in report_md
    assert "synthetic_smoke" in report_md
    assert "CV4_AdaptiveHybridStarDetector" in report_md


def test_streamlit_app_import_and_helpers_smoke() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import app as cv_app

    from frontend import panels, sidebar, styles

    assert callable(cv_app.main)
    assert "DARK_ASTRONOMY_CSS" in dir(styles)
    assert callable(sidebar.render_sidebar)
    assert callable(panels.render_overview_section)

    img = _make_synthetic_starfield()
    result = run_analysis(
        img,
        detection_method="CV4_AdaptiveHybridStarDetector",
        recognition_config={"enabled": False},
    )
    rows = cv_app._record_comparison_row([], source_name="synthetic_smoke", result=result)
    assert len(rows) == 1
    assert rows[0]["method"] == "CV4_AdaptiveHybridStarDetector"
    assert rows[0]["available"] is True
    assert rows[0]["detected_stars"] == result["detections"]["count"]


def test_default_frontend_config_loads_bundled_catalog_on_orion() -> None:
    cfg = load_default_config(REPO_ROOT)
    assert cfg["recognition"]["catalog_dir"] is None

    orion_path = REPO_ROOT / "data" / "raw" / "orion_opo0205b.jpg"
    assert orion_path.is_file()

    result = run_analysis(
        orion_path,
        detection_method=cfg["detection"]["default_method"],
        preprocessing_config=cfg["preprocessing"],
        recognition_config=cfg["recognition"],
    )
    assert result["status"] == "ok"
    assert "working_input" in result["preprocessing"]["intermediates"]
    assert result["recognition"]["catalog_available"] is True
    assert result["recognition"]["status"] != "catalog_unavailable"


def test_find_and_resolve_default_dl_checkpoint(tmp_path: Path) -> None:
    assert find_default_dl_checkpoint(tmp_path) is None

    run1_ckpt = tmp_path / "outputs" / "runs" / "run_a" / "checkpoints" / "run_a__weights_best.pt"
    run2_ckpt = tmp_path / "outputs" / "runs" / "run_b" / "checkpoints" / "run_b__weights_best.pt"
    run1_ckpt.parent.mkdir(parents=True, exist_ok=True)
    run2_ckpt.parent.mkdir(parents=True, exist_ok=True)
    run1_ckpt.write_bytes(b"old")
    run2_ckpt.write_bytes(b"new")
    os.utime(run1_ckpt, (1000.0, 1000.0))
    os.utime(run2_ckpt, (2000.0, 2000.0))

    assert (
        find_default_dl_checkpoint(tmp_path)
        == "outputs/runs/run_b/checkpoints/run_b__weights_best.pt"
    )

    preferred_ckpt = tmp_path / "models" / "star_center_unet_mini.pt"
    preferred_ckpt.parent.mkdir(parents=True, exist_ok=True)
    preferred_ckpt.write_bytes(b"preferred")
    assert find_default_dl_checkpoint(tmp_path) == "models/star_center_unet_mini.pt"

    assert resolve_dl_checkpoint_path(None, repo_root=tmp_path) is None
    assert resolve_dl_checkpoint_path("", repo_root=tmp_path) is None
    assert resolve_dl_checkpoint_path("   ", repo_root=tmp_path) is None
    assert resolve_dl_checkpoint_path("models/star_center_unet_mini.pt", repo_root=tmp_path) == str(
        tmp_path / "models" / "star_center_unet_mini.pt"
    )
    abs_path = str((tmp_path / "custom.pt").resolve())
    assert resolve_dl_checkpoint_path(abs_path, repo_root=tmp_path) == abs_path


def test_default_dl_checkpoint_loads_cleanly_when_present() -> None:
    default_ckpt = find_default_dl_checkpoint(REPO_ROOT)
    if default_ckpt is None:
        pytest.skip("No local trained DL checkpoint installed under models/ or outputs/runs/.")

    resolved = resolve_dl_checkpoint_path(default_ckpt, repo_root=REPO_ROOT)
    assert resolved is not None
    status = get_dl_checkpoint_status(resolved)
    assert status["available"] is True

    result = run_analysis(
        _make_synthetic_starfield(96, 96),
        detection_method="dl",
        dl_checkpoint_path=resolved,
        recognition_config={"enabled": False},
    )
    assert result["status"] == "ok"
    assert result["detector_metadata"]["available"] is True
    assert result["detector_metadata"]["checkpoint_status"]["available"] is True
