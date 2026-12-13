"""Main workspace panels (Sections A–J) for Constellation Vision."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from frontend.exports import (
    build_summary_report_markdown,
    detections_to_csv_bytes,
    image_rgb_to_png_bytes,
    recognition_to_json_bytes,
    render_detection_overlay,
)


def _metric_card(label: str, value: str) -> None:
    st.markdown(
        f'<div class="cv-card">'
        f'<div class="cv-card-label">{label}</div>'
        f'<div class="cv-card-value">{value}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _to_display_uint8(arr: np.ndarray) -> np.ndarray:
    img = np.asarray(arr)
    if img.dtype == np.uint8:
        return img
    f = img.astype(np.float32)
    f_min, f_max = float(np.min(f)), float(np.max(f))
    if f_max <= f_min:
        return np.zeros(img.shape, dtype=np.uint8)
    scaled = ((f - f_min) / (f_max - f_min)) * 255.0
    return np.clip(np.round(scaled), 0.0, 255.0).astype(np.uint8)


def render_overview_section(result: dict[str, Any]) -> None:
    """Section A: Dashboard Overview with real measured metric cards."""
    img_meta = result.get("image_metadata", {})
    det_meta = result.get("detector_metadata", {})
    detections = result.get("detections", {})
    rec = result.get("recognition", {})
    timings = result.get("timings_ms", {})

    native_shape = img_meta.get("native_shape") or [0, 0, 0]
    working_shape = img_meta.get("working_shape") or [0, 0]
    candidates = rec.get("candidates") or []

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        _metric_card("Pipeline Status", str(result.get("status", "unknown")))
    with c2:
        _metric_card("Method", str(det_meta.get("method", "unknown")))
    with c3:
        _metric_card("Detected Stars", str(int(detections.get("count", 0))))
    with c4:
        _metric_card("Recog. Candidates", str(len(candidates)))
    with c5:
        _metric_card("Total Latency", f"{float(timings.get('total', 0.0)):.1f} ms")
    with c6:
        _metric_card(
            "Dimensions (W×H)",
            f"{native_shape[1]}×{native_shape[0]} → {working_shape[1]}×{working_shape[0]}",
        )

    if not det_meta.get("available", True) and det_meta.get("unavailable_reason"):
        st.warning(f"Detector unavailable: {det_meta['unavailable_reason']}")
    if result.get("status") == "error" and result.get("error"):
        st.error(f"Validation error: {result['error'].get('message')}")


def render_upload_workspace_section(
    result: dict[str, Any],
    *,
    source_name: str,
    sample_meta: dict[str, Any] | None = None,
) -> None:
    """Section B: Image Upload Workspace (preview, filename, dimensions, format, size)."""
    st.subheader("Image Workspace & Metadata")
    img_meta = result.get("image_metadata", {})
    pre = result.get("preprocessing", {})
    intermediates = pre.get("intermediates", {})
    orig = (
        intermediates.get("working_input")
        if intermediates.get("working_input") is not None
        else intermediates.get("color_working")
    )
    if orig is None:
        orig = intermediates.get("original")
    if orig is None:
        orig = intermediates.get("grayscale")

    col_img, col_info = st.columns([3, 2])
    with col_img:
        if orig is not None:
            disp = _to_display_uint8(orig)
            if disp.ndim == 3 and disp.shape[2] == 3:
                disp = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            st.image(disp, caption=f"Input Preview: {source_name}", use_container_width=True)
        else:
            st.info("No preview image available.")

    with col_info:
        native_shape = img_meta.get("native_shape") or [0, 0, 0]
        working_shape = img_meta.get("working_shape") or [0, 0]
        size_bytes = img_meta.get("file_size_bytes")
        size_str = f"{size_bytes / 1024.0:.1f} KB" if isinstance(size_bytes, (int, float)) else "In-memory"
        st.markdown(
            f"- **Filename / Source**: `{source_name}`\n"
            f"- **Format**: `{img_meta.get('format') or 'unknown'}`\n"
            f"- **File Size**: `{size_str}`\n"
            f"- **Native Shape (H×W×C)**: `{native_shape}`\n"
            f"- **Working Shape (H×W)**: `{working_shape}`\n"
            f"- **Scale Factors**: `x={float(img_meta.get('scale_x', 0.0)):.4f}, y={float(img_meta.get('scale_y', 0.0)):.4f}`\n"
            f"- **Coordinate Frame**: `{img_meta.get('coordinate_frame', 'opencv_top_left_px')}`"
        )
        if sample_meta:
            st.markdown("#### Sample Provenance")
            st.markdown(
                f"- **Domain**: `{sample_meta.get('domain')}`\n"
                f"- **Calibrated GT**: `{sample_meta.get('ground_truth_available', False)}`\n"
                f"- **Expected Constellations**: `{sample_meta.get('expected_constellations', [])}`\n"
                f"- **License**: `{sample_meta.get('license_status')}`"
            )
            hazards = sample_meta.get("hazards") or []
            if hazards:
                st.caption("Known imaging hazards: " + ", ".join(str(h) for h in hazards))


def render_preprocessing_lab_section(result: dict[str, Any]) -> None:
    """Section C: Image Preprocessing Laboratory."""
    st.subheader("Image Preprocessing Laboratory")
    pre = result.get("preprocessing", {})
    intermediates = pre.get("intermediates") or {}
    final_u8 = pre.get("final_gray_uint8")

    orig_key = (
        "working_input"
        if "working_input" in intermediates
        else ("color_working" if "color_working" in intermediates else "original")
    )
    stage_specs = [
        (orig_key, "Original (Working Scale)"),
        ("grayscale", "Grayscale"),
        ("gaussian_blur", "Gaussian Blur"),
        ("median_filter", "Median Filter"),
        ("clahe", "CLAHE"),
        ("background_estimate", "Background Estimate"),
        ("background_subtracted", "Background Subtracted"),
        ("threshold", "Thresholded"),
        ("morphology", "Morphology"),
        ("normalized", "Normalized"),
    ]

    available_stages: list[tuple[str, np.ndarray]] = []
    for key, title in stage_specs:
        if key in intermediates and intermediates[key] is not None:
            arr = _to_display_uint8(intermediates[key])
            if (
                key in {"working_input", "color_working", "original"}
                and arr.ndim == 3
                and arr.shape[2] == 3
            ):
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            available_stages.append((title, arr))

    if final_u8 is not None:
        available_stages.append(("Final Detector Grayscale (uint8)", _to_display_uint8(final_u8)))

    if not available_stages:
        st.info("No preprocessing intermediates recorded.")
        return

    cols_per_row = 3
    for i in range(0, len(available_stages), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, (title, img) in zip(cols, available_stages[i : i + cols_per_row], strict=False):
            with col:
                st.image(img, caption=title, use_container_width=True)

    with st.expander("Active Preprocessing Configuration", expanded=False):
        st.json(pre.get("config", {}))


def render_star_detection_section(result: dict[str, Any]) -> None:
    """Section D: Star Detection Visualization (overlay, label toggle, table, CSV export)."""
    st.subheader("Star Detection Visualization")
    detections = result.get("detections", {})
    stars_xyf = detections.get("stars_xyf", np.empty((0, 3), dtype=np.float32))
    per_star = detections.get("per_star") or []
    vis = result.get("visualizations", {})

    col_ctrl1, col_ctrl2 = st.columns([1, 2])
    with col_ctrl1:
        show_labels = st.checkbox("Show Star Rank Labels (Top 25)", value=True, key="cv_show_labels")
    with col_ctrl2:
        st.caption(
            f"Detected **{detections.get('count', 0)}** stars · "
            f"Top-30 Annulus SNR: **{float(detections.get('top30_snr', 0.0)):.2f}**"
        )

    if show_labels and "detection_overlay_rgb" in vis:
        overlay_img = vis["detection_overlay_rgb"]
    else:
        orig = result.get("preprocessing", {}).get("intermediates", {}).get("original")
        if orig is not None:
            base = _to_display_uint8(orig)
            if base.ndim == 3 and base.shape[2] == 3:
                base = cv2.cvtColor(base, cv2.COLOR_BGR2RGB)
            elif base.ndim == 2:
                base = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)
            overlay_img = render_detection_overlay(
                base,
                stars_xyf,
                per_star,
                show_labels=show_labels,
            )
        else:
            overlay_img = vis.get("detection_overlay_rgb")

    if overlay_img is not None:
        st.image(overlay_img, caption="Detected Star Overlay (Working Resolution)", use_container_width=True)

    if per_star:
        df = pd.DataFrame(per_star)
        st.dataframe(df, use_container_width=True, height=280)
        st.download_button(
            "Download Detections CSV",
            data=detections_to_csv_bytes(result),
            file_name="star_detections.csv",
            mime="text/csv",
            key="cv_det_tab_csv",
        )
    else:
        st.info("No stars detected for the current configuration.")


def render_constellation_connection_section(result: dict[str, Any]) -> None:
    """Section E: Constellation Connection Visualization (strictly matcher-driven)."""
    st.subheader("Constellation Connection Visualization")
    rec = result.get("recognition", {})
    vis = result.get("visualizations", {})
    status = str(rec.get("status", "no_match"))
    matched_edges = rec.get("matched_edges") or []

    if status in {"full_match", "partial_match"} and len(matched_edges) > 0:
        st.success(f"Matched constellation edges drawn from geometric recognizer ({len(matched_edges)} edges).")
    else:
        st.info(
            f"No constellation lines drawn (`status={status}`). "
            f"{rec.get('message', 'No reliable constellation match found.')}"
        )

    const_img = vis.get("constellation_overlay_rgb")
    if const_img is not None:
        st.image(
            const_img,
            caption="Constellation Connection Overlay (Strictly Matcher-Driven)",
            use_container_width=True,
        )


def render_recognition_results_section(result: dict[str, Any]) -> None:
    """Section F: Recognition Results."""
    st.subheader("Constellation Recognition Results")
    rec = result.get("recognition", {})
    status = str(rec.get("status", "no_match"))
    best = rec.get("best_match")
    candidates = rec.get("candidates") or []

    c1, c2, c3 = st.columns(3)
    with c1:
        _metric_card("Recognition Status", status)
    with c2:
        best_name = (
            str(best.get("name") or best.get("iau_code"))
            if isinstance(best, dict)
            else "None"
        )
        _metric_card("Best Candidate", best_name)
    with c3:
        conf_str = (
            f"{float(best['confidence']):.3f}"
            if isinstance(best, dict) and best.get("confidence") is not None
            else "N/A"
        )
        _metric_card("Confidence", conf_str)

    st.markdown(f"**Message:** {rec.get('message', 'No reliable constellation match found.')}")
    if rec.get("explanation"):
        st.markdown(f"**Explanation:** {rec['explanation']}")

    if candidates:
        st.markdown("#### Candidate Rankings")
        st.dataframe(pd.DataFrame(candidates), use_container_width=True)
    else:
        st.caption("No candidate constellations passed geometric verification.")

    with st.expander("Geometric Features Summary", expanded=False):
        st.json(result.get("geometric_features", {}))


def render_model_information_section(result: dict[str, Any]) -> None:
    """Section G: Model Information (honest checkpoint status)."""
    st.subheader("Model & Detector Information")
    det_meta = result.get("detector_metadata", {})
    ckpt = det_meta.get("checkpoint_status")

    st.markdown(
        f"- **Selected Detector**: `{det_meta.get('method', 'unknown')}`\n"
        f"- **Available**: `{det_meta.get('available', False)}`\n"
        f"- **Execution Device**: `cpu` (100% local, ADR-017)"
    )

    if ckpt is not None:
        if ckpt.get("available"):
            st.success("Verified PyTorch checkpoint loaded on CPU.")
        else:
            st.warning(
                f"PyTorch DL checkpoint unavailable: {ckpt.get('reason', 'No trained checkpoint found.')}"
            )
        st.json(ckpt)
    else:
        st.info(
            "Current detector is a classical computer vision method (no neural checkpoint required). "
            "If you select `dl` or `hybrid`, honest local checkpoint availability is checked without "
            "fabricating weights or silently falling back."
        )

    with st.expander("Detector Parameters & Extra Metadata", expanded=False):
        st.json({"params": det_meta.get("params", {}), "extra": det_meta.get("extra", {})})


def render_experimental_comparison_section(
    comparison_rows: list[dict[str, Any]],
    *,
    on_run_comparison: Any | None = None,
) -> None:
    """Section H: Experimental Comparison (real measured metrics only)."""
    st.subheader("Experimental Comparison (Measured Locally)")
    st.caption(
        "All metrics below are measured directly on the current input image in this session. "
        "Unavailable detectors (such as DL without a trained checkpoint) are explicitly marked."
    )

    if on_run_comparison is not None and st.button(
        "Run All Detectors on Current Image", key="cv_run_comp_btn"
    ):
        on_run_comparison()

    if comparison_rows:
        df = pd.DataFrame(comparison_rows)
        st.dataframe(df, use_container_width=True)
    else:
        st.info(
            "No comparison runs recorded yet. Run an analysis or click "
            "**Run All Detectors on Current Image** to measure real local timings and star counts."
        )


def render_pipeline_status_section(result: dict[str, Any]) -> None:
    """Section I: Processing Pipeline Status (stage-by-stage completion & timings)."""
    st.subheader("Processing Pipeline Status")
    timings = result.get("timings_ms", {})
    status = result.get("status", "unknown")
    det_available = bool(result.get("detector_metadata", {}).get("available", False))
    rec_status = str(result.get("recognition", {}).get("status", "no_match"))

    stages = [
        ("1. Input Validation", "done" if status != "error" else "failed", timings.get("validation", 0.0)),
        ("2. Preprocessing", "done" if status != "error" else "skipped", timings.get("preprocessing", 0.0)),
        ("3. Star Detection", "done" if det_available else "unavailable", timings.get("detection", 0.0)),
        (
            "4. Geometric Features & Recognition",
            rec_status if status != "error" else "skipped",
            timings.get("features_and_recognition", 0.0),
        ),
        ("5. Visualization Rendering", "done" if status != "error" else "skipped", timings.get("visualization", 0.0)),
    ]

    df = pd.DataFrame(stages, columns=["Stage", "Status", "Latency (ms)"])
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.metric("Total Pipeline Latency", f"{float(timings.get('total', 0.0)):.2f} ms")


def render_exports_section(result: dict[str, Any], *, source_label: str) -> None:
    """Section J: Exports (CSV, JSON, PNG overlays, Markdown summary report)."""
    st.subheader("Exports & Reports")
    vis = result.get("visualizations", {})

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.download_button(
            "CSV Detections",
            data=detections_to_csv_bytes(result),
            file_name="star_detections.csv",
            mime="text/csv",
            use_container_width=True,
            key="cv_exp_csv",
        )
    with c2:
        st.download_button(
            "JSON Recognition",
            data=recognition_to_json_bytes(result),
            file_name="constellation_analysis.json",
            mime="application/json",
            use_container_width=True,
            key="cv_exp_json",
        )
    with c3:
        det_rgb = vis.get("detection_overlay_rgb")
        if det_rgb is not None:
            st.download_button(
                "PNG Star Overlay",
                data=image_rgb_to_png_bytes(det_rgb),
                file_name="star_detection_overlay.png",
                mime="image/png",
                use_container_width=True,
                key="cv_exp_det_png",
            )
    with c4:
        const_rgb = vis.get("constellation_overlay_rgb")
        if const_rgb is not None:
            st.download_button(
                "PNG Constellation Overlay",
                data=image_rgb_to_png_bytes(const_rgb),
                file_name="constellation_overlay.png",
                mime="image/png",
                use_container_width=True,
                key="cv_exp_const_png",
            )

    report_md = build_summary_report_markdown(result, source_label=source_label)
    st.download_button(
        "Download Summary Report (.md)",
        data=report_md.encode("utf-8"),
        file_name="constellation_vision_report.md",
        mime="text/markdown",
        key="cv_exp_report",
    )
    with st.expander("Preview Summary Report", expanded=False):
        st.markdown(report_md)
