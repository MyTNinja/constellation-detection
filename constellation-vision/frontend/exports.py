"""Pure-Python export and overlay helpers for Constellation Vision."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

import cv2
import numpy as np

CSV_COLUMNS: tuple[str, ...] = (
    "rank",
    "star_id",
    "x_px",
    "y_px",
    "x_native_px",
    "y_native_px",
    "flux_score",
    "aperture_snr",
    "quality_score",
    "is_saturated",
    "is_border_clipped",
    "radius_px",
    "branch",
)


def _json_safe(obj: Any) -> Any:
    """Recursively convert NumPy arrays/scalars into JSON-serializable Python types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def detections_to_csv_bytes(result: dict[str, Any]) -> bytes:
    """Serialize detected stars from a ``run_analysis`` result to UTF-8 CSV bytes."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(CSV_COLUMNS))
    writer.writeheader()

    per_star = result.get("detections", {}).get("per_star") or []
    for row in per_star:
        writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})
    return buf.getvalue().encode("utf-8")


def recognition_to_json_bytes(result: dict[str, Any]) -> bytes:
    """Serialize structured analysis metadata and recognition output to UTF-8 JSON bytes."""
    payload = {
        "status": result.get("status"),
        "image_metadata": result.get("image_metadata", {}),
        "detector_metadata": result.get("detector_metadata", {}),
        "detections_summary": {
            "count": int(result.get("detections", {}).get("count", 0)),
            "top30_snr": float(result.get("detections", {}).get("top30_snr", 0.0)),
        },
        "geometric_features": result.get("geometric_features", {}),
        "recognition": result.get("recognition", {}),
        "timings_ms": result.get("timings_ms", {}),
    }
    return json.dumps(_json_safe(payload), indent=2).encode("utf-8")


def image_rgb_to_png_bytes(rgb_image: np.ndarray) -> bytes:
    """Encode an RGB (or grayscale) uint8 NumPy image array to PNG bytes."""
    arr = np.asarray(rgb_image)
    if arr.ndim == 2:
        bgr = arr
    elif arr.ndim == 3 and arr.shape[2] == 3:
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    else:
        raise ValueError(f"Unsupported image shape for PNG export: {arr.shape}.")

    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode image as PNG.")
    return encoded.tobytes()


def render_detection_overlay(
    base_rgb: np.ndarray,
    stars_xyf: np.ndarray,
    per_star: list[dict[str, Any]] | None = None,
    *,
    show_labels: bool = True,
    max_labels: int = 25,
) -> np.ndarray:
    """Render star detection markers on an RGB image with optional rank labels."""
    overlay = np.asarray(base_rgb, dtype=np.uint8).copy()
    if overlay.ndim == 2:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2RGB)
    height, width = overlay.shape[:2]
    records = per_star or []

    stars = np.asarray(stars_xyf, dtype=np.float32)
    if stars.size == 0:
        return overlay
    stars = stars.reshape((-1, 3))

    for idx, star in enumerate(stars):
        cx = int(np.clip(round(float(star[0])), 0, width - 1))
        cy = int(np.clip(round(float(star[1])), 0, height - 1))
        is_sat = idx < len(records) and bool(records[idx].get("is_saturated"))
        color = (255, 190, 60) if is_sat else (0, 230, 255)
        cv2.circle(overlay, (cx, cy), 6, color, 1, lineType=cv2.LINE_AA)
        if show_labels and idx < max_labels:
            cv2.putText(
                overlay,
                str(idx + 1),
                (min(width - 18, cx + 6), max(12, cy - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 240, 140),
                1,
                lineType=cv2.LINE_AA,
            )
    return overlay


def build_summary_report_markdown(
    result: dict[str, Any],
    *,
    source_label: str | None = None,
) -> str:
    """Build a concise, factual Markdown summary report from a ``run_analysis`` result."""
    img_meta = result.get("image_metadata", {})
    det_meta = result.get("detector_metadata", {})
    detections = result.get("detections", {})
    rec = result.get("recognition", {})
    timings = result.get("timings_ms", {})

    native_shape = img_meta.get("native_shape") or [0, 0, 0]
    working_shape = img_meta.get("working_shape") or [0, 0]
    best = rec.get("best_match")

    lines = [
        "# Constellation Vision Analysis Report",
        "",
        "## Input & Execution Summary",
        f"- **Source**: {source_label or img_meta.get('source_path') or 'Uploaded image'}",
        f"- **Pipeline Status**: `{result.get('status', 'unknown')}`",
        f"- **Detection Method**: `{det_meta.get('method', 'unknown')}`",
        f"- **Detector Available**: `{det_meta.get('available', False)}`",
        f"- **Native Dimensions (H x W x C)**: `{native_shape}`",
        f"- **Working Dimensions (H x W)**: `{working_shape}`",
        f"- **Coordinate Frame**: `{img_meta.get('coordinate_frame', 'opencv_top_left_px')}`",
        f"- **Total Latency (ms)**: `{timings.get('total', 0.0)}`",
        "",
        "## Star Detection",
        f"- **Detected Stars**: `{detections.get('count', 0)}`",
        f"- **Top-30 Annulus SNR**: `{float(detections.get('top30_snr', 0.0)):.2f}`",
    ]
    if det_meta.get("unavailable_reason"):
        lines.append(f"- **Detector Note**: {det_meta['unavailable_reason']}")

    lines.extend(
        [
            "",
            "## Constellation Recognition",
            f"- **Recognition Status**: `{rec.get('status', 'no_match')}`",
            f"- **Message**: {rec.get('message', 'No reliable constellation match found.')}",
            f"- **Offline Catalog Available**: `{rec.get('catalog_available', False)}`",
        ]
    )
    if isinstance(best, dict):
        name = best.get("name") or best.get("iau_code") or "Unknown"
        conf = best.get("confidence")
        matched = best.get("matched_stars")
        lines.append(f"- **Best Candidate**: `{name}`")
        if conf is not None:
            lines.append(f"- **Confidence**: `{float(conf):.4f}`")
        if matched is not None:
            lines.append(f"- **Matched Stars**: `{matched}`")
    if rec.get("explanation"):
        lines.append(f"- **Explanation**: {rec['explanation']}")

    lines.extend(
        [
            "",
            "## Stage Timings (ms)",
            f"- Validation: `{timings.get('validation', 0.0)}`",
            f"- Preprocessing: `{timings.get('preprocessing', 0.0)}`",
            f"- Detection: `{timings.get('detection', 0.0)}`",
            f"- Features & Recognition: `{timings.get('features_and_recognition', 0.0)}`",
            f"- Visualization: `{timings.get('visualization', 0.0)}`",
            f"- Total: `{timings.get('total', 0.0)}`",
            "",
            "_Generated locally by Constellation Vision (sensor-free, offline execution)._",
        ]
    )
    return "\n".join(lines) + "\n"
