"""Constellation Vision — 100% Local, Sensor-Free Astronomy Streamlit Dashboard.

Launch locally from the repository root:
    venv\\Scripts\\streamlit.exe run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
FRONTEND_PARENT = REPO_ROOT / "constellation-vision"
if str(FRONTEND_PARENT) not in sys.path:
    sys.path.insert(0, str(FRONTEND_PARENT))

from constellation_detection.pipeline import run_analysis
from frontend.config_loader import load_default_config, load_samples_manifest
from frontend.panels import (
    render_constellation_connection_section,
    render_experimental_comparison_section,
    render_exports_section,
    render_model_information_section,
    render_overview_section,
    render_pipeline_status_section,
    render_preprocessing_lab_section,
    render_recognition_results_section,
    render_star_detection_section,
    render_upload_workspace_section,
)
from frontend.sidebar import render_sidebar
from frontend.styles import DARK_ASTRONOMY_CSS


def _resolve_input_payload(
    controls: dict[str, Any],
) -> tuple[Path | bytes | None, str, dict[str, Any] | None]:
    """Return ``(image_input, display_name, sample_meta)`` from sidebar controls."""
    if controls["input_mode"] == "Upload Image":
        data = controls.get("uploaded_bytes")
        name = controls.get("uploaded_name") or "uploaded_image"
        return data, name, None

    sample_path: Path | None = controls.get("selected_sample_path")
    sample_meta: dict[str, Any] | None = controls.get("selected_sample")
    if sample_path is not None and sample_path.is_file():
        label = (
            str(sample_meta.get("label") or sample_path.name)
            if isinstance(sample_meta, dict)
            else sample_path.name
        )
        return sample_path, label, sample_meta
    return None, "No image selected", sample_meta


def _record_comparison_row(
    rows: list[dict[str, Any]],
    *,
    source_name: str,
    result: dict[str, Any],
) -> list[dict[str, Any]]:
    """Append or update a measured comparison row for the current source + detector."""
    det_meta = result.get("detector_metadata", {})
    detections = result.get("detections", {})
    rec = result.get("recognition", {})
    timings = result.get("timings_ms", {})
    method = str(det_meta.get("method", "unknown"))

    new_row = {
        "source": source_name,
        "method": method,
        "available": bool(det_meta.get("available", False)),
        "detected_stars": int(detections.get("count", 0)),
        "top30_snr": round(float(detections.get("top30_snr", 0.0)), 2),
        "detection_ms": float(timings.get("detection", 0.0)),
        "total_ms": float(timings.get("total", 0.0)),
        "recognition_status": str(rec.get("status", "no_match")),
        "note": det_meta.get("unavailable_reason") or "",
    }
    filtered = [
        r for r in rows if not (r.get("source") == source_name and r.get("method") == method)
    ]
    filtered.append(new_row)
    return filtered


def main() -> None:
    """Render the Constellation Vision Streamlit application."""
    default_config = load_default_config(REPO_ROOT)
    samples_manifest = load_samples_manifest(REPO_ROOT)

    st.set_page_config(
        page_title=str(default_config.get("app_title", "Constellation Vision")),
        page_icon="✦",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(DARK_ASTRONOMY_CSS, unsafe_allow_html=True)

    st.markdown(
        '<div class="cv-hero">'
        "<h1>✦ Constellation Vision</h1>"
        "<p>Fully Local, Offline, Sensor-Free Star Detection &amp; Geometric Constellation Recognition</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    controls = render_sidebar(default_config, samples_manifest, repo_root=REPO_ROOT)

    if controls["reset_clicked"]:
        for key in (
            "cv_last_result",
            "cv_last_source_name",
            "cv_last_sample_meta",
            "cv_comparison_rows",
        ):
            st.session_state.pop(key, None)
        st.rerun()

    image_input, source_name, sample_meta = _resolve_input_payload(controls)

    if controls["run_clicked"]:
        if image_input is None:
            st.warning("Please upload a valid night-sky image or select an available local sample.")
        else:
            with st.spinner(f"Running {controls['detection_method']} locally on CPU..."):
                result = run_analysis(
                    image_input,
                    detection_method=controls["detection_method"],
                    preprocessing_config=controls["preprocessing_config"],
                    recognition_config=controls["recognition_config"],
                    dl_checkpoint_path=controls["dl_checkpoint_path"],
                    raise_on_validation_error=False,
                )
            st.session_state["cv_last_result"] = result
            st.session_state["cv_last_source_name"] = source_name
            st.session_state["cv_last_sample_meta"] = sample_meta
            st.session_state["cv_comparison_rows"] = _record_comparison_row(
                st.session_state.get("cv_comparison_rows", []),
                source_name=source_name,
                result=result,
            )

    result: dict[str, Any] | None = st.session_state.get("cv_last_result")
    active_source: str = st.session_state.get("cv_last_source_name", source_name)
    active_sample_meta: dict[str, Any] | None = st.session_state.get(
        "cv_last_sample_meta", sample_meta
    )

    if result is None:
        st.info(
            "Select a local sample or upload a night-sky image in the sidebar, then click **▶ Run Analysis**."
        )
        return

    # Section A: Dashboard Overview
    render_overview_section(result)

    def _run_all_detectors() -> None:
        if image_input is None:
            return
        methods = default_config.get("detection", {}).get(
            "supported_methods",
            [
                "CV4_AdaptiveHybridStarDetector",
                "CV2_AdaptiveTopHat",
                "CV3_MultiScaleDoG",
                "global_threshold",
                "dl",
                "hybrid",
            ],
        )
        rows = list(st.session_state.get("cv_comparison_rows", []))
        for method in methods:
            comp_res = run_analysis(
                image_input,
                detection_method=method,
                preprocessing_config=controls["preprocessing_config"],
                recognition_config=controls["recognition_config"],
                dl_checkpoint_path=controls["dl_checkpoint_path"],
                raise_on_validation_error=False,
            )
            rows = _record_comparison_row(rows, source_name=source_name, result=comp_res)
        st.session_state["cv_comparison_rows"] = rows

    tabs = st.tabs(
        [
            "Image Workspace",
            "Preprocessing Lab",
            "Star Detection",
            "Constellation Overlay",
            "Recognition",
            "Model Info",
            "Comparison",
            "Pipeline Status",
            "Exports",
        ]
    )

    with tabs[0]:
        render_upload_workspace_section(
            result, source_name=active_source, sample_meta=active_sample_meta
        )
    with tabs[1]:
        render_preprocessing_lab_section(result)
    with tabs[2]:
        render_star_detection_section(result)
    with tabs[3]:
        render_constellation_connection_section(result)
    with tabs[4]:
        render_recognition_results_section(result)
    with tabs[5]:
        render_model_information_section(result)
    with tabs[6]:
        render_experimental_comparison_section(
            st.session_state.get("cv_comparison_rows", []),
            on_run_comparison=_run_all_detectors,
        )
    with tabs[7]:
        render_pipeline_status_section(result)
    with tabs[8]:
        render_exports_section(result, source_label=active_source)


if __name__ == "__main__":
    main()
