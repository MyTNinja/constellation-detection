"""Sidebar controls for the Constellation Vision Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from frontend.config_loader import (
    find_default_dl_checkpoint,
    resolve_dl_checkpoint_path,
    resolve_sample_path,
)

METHOD_DISPLAY_LABELS: dict[str, str] = {
    "CV4_AdaptiveHybridStarDetector": "CV4 — Adaptive Hybrid (Default)",
    "CV2_AdaptiveTopHat": "CV2 — Adaptive Top-Hat (Phase 1)",
    "CV3_MultiScaleDoG": "CV3 — Multi-Scale DoG (Phase 1)",
    "global_threshold": "CV1 — Global Threshold (Phase 1)",
    "dl": "DL — PyTorch StarCenterUNetMini (CPU)",
    "hybrid": "Hybrid — Multi-Detector Fusion",
}


def render_sidebar(
    default_config: dict[str, Any],
    samples_manifest: dict[str, Any],
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Render sidebar controls and return the selected analysis configuration."""
    with st.sidebar:
        st.markdown("## ✦ Constellation Vision")
        st.caption("Local · Offline · Sensor-Free (ADR-001 / ADR-017)")
        st.divider()

        st.markdown("### 1. Input Image")
        input_mode = st.radio(
            "Image Source",
            options=["Sample Image", "Upload Image"],
            horizontal=True,
            key="cv_input_mode",
        )

        uploaded_bytes: bytes | None = None
        uploaded_name: str | None = None
        selected_sample: dict[str, Any] | None = None
        selected_sample_path: Path | None = None

        if input_mode == "Upload Image":
            uploaded = st.file_uploader(
                "Drop a night-sky image",
                type=["jpg", "jpeg", "png", "tif", "tiff"],
                help="Accepted formats: JPG, JPEG, PNG, TIF, TIFF (local processing only).",
                key="cv_uploader",
            )
            if uploaded is not None:
                uploaded_bytes = uploaded.getvalue()
                uploaded_name = uploaded.name
        else:
            samples = samples_manifest.get("samples") or []
            data_dir = default_config.get("paths", {}).get("data_dir", "data")
            options: list[tuple[str, dict[str, Any], Path, bool]] = []
            for entry in samples:
                path = resolve_sample_path(entry, repo_root=repo_root, data_dir=data_dir)
                exists = path.is_file()
                tag = "" if exists else " [missing locally]"
                options.append((f"{entry.get('label', entry.get('sample_id'))}{tag}", entry, path, exists))

            if options:
                labels = [item[0] for item in options]
                chosen_label = st.selectbox(
                    "Local Sample",
                    options=labels,
                    index=0,
                    key="cv_sample_select",
                )
                chosen_idx = labels.index(chosen_label)
                _, selected_sample, selected_sample_path, sample_exists = options[chosen_idx]
                if not sample_exists:
                    st.warning(f"Sample file not found locally: `{selected_sample_path}`")
            else:
                st.info("No samples listed in samples_manifest.json.")

        st.divider()
        st.markdown("### 2. Detection Method")
        supported_methods = default_config.get("detection", {}).get(
            "supported_methods",
            list(METHOD_DISPLAY_LABELS.keys()),
        )
        default_method = default_config.get("detection", {}).get(
            "default_method",
            "CV4_AdaptiveHybridStarDetector",
        )
        default_idx = (
            supported_methods.index(default_method)
            if default_method in supported_methods
            else 0
        )
        detection_method = st.selectbox(
            "Detector",
            options=supported_methods,
            index=default_idx,
            format_func=lambda m: METHOD_DISPLAY_LABELS.get(m, m),
            key="cv_detection_method",
        )

        default_ckpt = find_default_dl_checkpoint(repo_root)
        dl_checkpoint_path: str | None = resolve_dl_checkpoint_path(
            default_ckpt,
            repo_root=repo_root,
        )
        if detection_method in {"dl", "hybrid"}:
            ckpt_input = st.text_input(
                "PyTorch Checkpoint Path (optional)",
                value=default_ckpt or "",
                placeholder="models/star_center_unet_mini.pt",
                help="Auto-populated when a local trained checkpoint is present; clear to test unavailable mode.",
                key="cv_dl_ckpt",
            ).strip()
            dl_checkpoint_path = resolve_dl_checkpoint_path(
                ckpt_input,
                repo_root=repo_root,
            )
            if default_ckpt and ckpt_input == default_ckpt:
                st.caption(f"Auto-detected local checkpoint: `{default_ckpt}`")

        pre_defaults = default_config.get("preprocessing", {})
        with st.expander("3. Preprocessing Settings", expanded=False):
            target_max_dim = st.slider(
                "Working Max Dimension (px)",
                min_value=256,
                max_value=1600,
                value=int(pre_defaults.get("target_max_dim", 800)),
                step=64,
                key="cv_pre_max_dim",
            )
            gaussian_blur_ksize = st.select_slider(
                "Gaussian Blur Kernel (0 = off)",
                options=[0, 3, 5, 7, 9],
                value=int(pre_defaults.get("gaussian_blur_ksize", 0)),
                key="cv_pre_gauss",
            )
            median_ksize = st.select_slider(
                "Median Filter Kernel (0 = off)",
                options=[0, 3, 5, 7],
                value=int(pre_defaults.get("median_ksize", 0)),
                key="cv_pre_median",
            )
            clahe_enabled = st.checkbox(
                "Enable CLAHE",
                value=bool(pre_defaults.get("clahe_enabled", False)),
                key="cv_pre_clahe",
            )
            clahe_clip_limit = st.slider(
                "CLAHE Clip Limit",
                min_value=0.5,
                max_value=6.0,
                value=float(pre_defaults.get("clahe_clip_limit", 2.0)),
                step=0.5,
                disabled=not clahe_enabled,
                key="cv_pre_clahe_clip",
            )
            bg_options = ["none", "tophat", "median_mesh"]
            bg_default = str(pre_defaults.get("background_subtraction", "none"))
            background_subtraction = st.selectbox(
                "Background Subtraction",
                options=bg_options,
                index=bg_options.index(bg_default) if bg_default in bg_options else 0,
                key="cv_pre_bg",
            )
            background_kernel_size = st.select_slider(
                "Background Kernel Size",
                options=[9, 13, 19, 25, 31],
                value=int(pre_defaults.get("background_kernel_size", 19)),
                key="cv_pre_bg_k",
            )
            thresh_options = ["none", "global", "adaptive"]
            thresh_default = str(pre_defaults.get("threshold_mode", "none"))
            threshold_mode = st.selectbox(
                "Threshold Mode",
                options=thresh_options,
                index=thresh_options.index(thresh_default) if thresh_default in thresh_options else 0,
                key="cv_pre_thresh",
            )
            threshold_value = st.slider(
                "Global Threshold Value",
                min_value=0,
                max_value=255,
                value=int(pre_defaults.get("threshold_value", 127)),
                disabled=(threshold_mode != "global"),
                key="cv_pre_thresh_val",
            )
            morph_options = ["none", "open", "close", "dilate", "erode"]
            morph_default = str(pre_defaults.get("morph_op", "none"))
            morph_op = st.selectbox(
                "Morphological Op",
                options=morph_options,
                index=morph_options.index(morph_default) if morph_default in morph_options else 0,
                key="cv_pre_morph",
            )
            norm_options = ["minmax_uint8", "percentile_float", "none"]
            norm_default = str(pre_defaults.get("normalize_mode", "minmax_uint8"))
            normalize_mode = st.selectbox(
                "Normalization Mode",
                options=norm_options,
                index=norm_options.index(norm_default) if norm_default in norm_options else 0,
                key="cv_pre_norm",
            )

        rec_defaults = default_config.get("recognition", {})
        with st.expander("4. Recognition Settings", expanded=False):
            rec_enabled = st.checkbox(
                "Enable Constellation Recognition",
                value=bool(rec_defaults.get("enabled", True)),
                key="cv_rec_enabled",
            )
            allow_partial_match = st.checkbox(
                "Allow Partial Match",
                value=bool(rec_defaults.get("allow_partial_match", True)),
                disabled=not rec_enabled,
                key="cv_rec_partial",
            )
            min_matched_stars = st.slider(
                "Min Matched Stars",
                min_value=3,
                max_value=10,
                value=int(rec_defaults.get("min_matched_stars", 4)),
                disabled=not rec_enabled,
                key="cv_rec_min_stars",
            )
            min_confidence = st.slider(
                "Min Confidence",
                min_value=0.10,
                max_value=0.95,
                value=float(rec_defaults.get("min_confidence", 0.45)),
                step=0.05,
                disabled=not rec_enabled,
                key="cv_rec_min_conf",
            )
            max_candidates = st.slider(
                "Max Candidates",
                min_value=1,
                max_value=10,
                value=int(rec_defaults.get("max_candidates", 5)),
                disabled=not rec_enabled,
                key="cv_rec_max_cand",
            )
            max_quad_stars = st.slider(
                "Max Bright Stars for Quads",
                min_value=6,
                max_value=40,
                value=int(rec_defaults.get("max_quad_stars", 25)),
                disabled=not rec_enabled,
                key="cv_rec_max_quad",
            )
            match_tolerance_norm = st.slider(
                "Geometric Match Tolerance",
                min_value=0.01,
                max_value=0.15,
                value=float(rec_defaults.get("match_tolerance_norm", 0.06)),
                step=0.01,
                disabled=not rec_enabled,
                key="cv_rec_tol",
            )

        st.divider()
        col_run, col_reset = st.columns(2)
        with col_run:
            run_clicked = st.button("▶ Run Analysis", type="primary", use_container_width=True)
        with col_reset:
            reset_clicked = st.button("↺ Reset", use_container_width=True)

        with st.expander("About Constellation Vision", expanded=False):
            st.markdown(
                "**Constellation Vision** is a 100% local, offline, sensor-free "
                "star detection and geometric constellation recognition workbench.\n\n"
                "- **Sensor-Free (`ADR-001`)**: No GPS, compass, gyroscope, or clock ephemeris.\n"
                "- **Fully Local (`ADR-017`)**: Runs exclusively on local CPU with offline catalogues.\n"
                "- **Honest Diagnostics (`ADR-008`)**: Separates predictions from verified ground truth "
                "and never fabricates detections, matches, or model weights."
            )

    catalog_dir = rec_defaults.get("catalog_dir")
    resolved_catalog_dir: str | None = None
    if catalog_dir:
        cat_path = Path(str(catalog_dir))
        if not cat_path.is_absolute():
            cat_path = repo_root / cat_path
        resolved_catalog_dir = str(cat_path)

    return {
        "input_mode": input_mode,
        "uploaded_bytes": uploaded_bytes,
        "uploaded_name": uploaded_name,
        "selected_sample": selected_sample,
        "selected_sample_path": selected_sample_path,
        "detection_method": detection_method,
        "dl_checkpoint_path": dl_checkpoint_path,
        "preprocessing_config": {
            "target_max_dim": int(target_max_dim),
            "grayscale": True,
            "gaussian_blur_ksize": int(gaussian_blur_ksize),
            "gaussian_sigma": 0.0,
            "median_ksize": int(median_ksize),
            "clahe_enabled": bool(clahe_enabled),
            "clahe_clip_limit": float(clahe_clip_limit),
            "clahe_tile_grid_size": [8, 8],
            "background_subtraction": background_subtraction,
            "background_kernel_size": int(background_kernel_size),
            "threshold_mode": threshold_mode,
            "threshold_value": int(threshold_value),
            "morph_op": morph_op,
            "morph_kernel_size": 3,
            "normalize_mode": normalize_mode,
        },
        "recognition_config": {
            "enabled": bool(rec_enabled),
            "catalog_dir": resolved_catalog_dir,
            "allow_partial_match": bool(allow_partial_match),
            "min_matched_stars": int(min_matched_stars),
            "min_confidence": float(min_confidence),
            "max_candidates": int(max_candidates),
            "max_quad_stars": int(max_quad_stars),
            "match_tolerance_norm": float(match_tolerance_norm),
            "constellations": None,
        },
        "run_clicked": run_clicked,
        "reset_clicked": reset_clicked,
    }
