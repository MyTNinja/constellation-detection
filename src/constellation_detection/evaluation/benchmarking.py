"""CPU latency, memory, perturbation robustness, and reproducible experiment logging.

All measurements run 100% locally on CPU without external network calls
(``ADR-017``). Ground-truth metrics are computed only when independently
verified ground-truth annotations are explicitly supplied (``ADR-008``);
otherwise supervised metrics are recorded as ``None`` and marked
``"unavailable"``.
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

from constellation_detection.evaluation.matching import match_detections_to_ground_truth

__all__ = [
    "append_experiment_csv",
    "apply_perturbation",
    "benchmark_callable",
    "benchmark_detector",
    "build_experiment_record",
    "evaluate_perturbation_robustness",
    "get_git_sha",
    "measure_model_size_bytes",
    "save_experiment_json",
    "transform_points_for_rotation",
]

_BYTES_PER_MB = 1024.0 * 1024.0


def get_git_sha(repo_root: Path | str | None = None) -> str:
    """Return the current Git commit SHA, or ``"unknown"`` if unavailable."""
    cwd = Path(repo_root) if repo_root is not None else Path.cwd()
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            if sha:
                return sha
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def measure_model_size_bytes(target: Path | str | Any | None) -> dict[str, Any]:
    """Measure on-disk checkpoint size or in-memory PyTorch module size.

    Supports:
    - ``None``: returns an ``unavailable`` status record.
    - ``Path`` or ``str``: measures file size on disk if the file exists.
    - Duck-typed PyTorch ``nn.Module`` (objects exposing ``parameters()`` and
      ``buffers()``): sums parameter and buffer byte counts without requiring
      ``torch`` to be imported at module load time.
    """
    if target is None:
        return {
            "available": False,
            "status": "unavailable",
            "reason": "No model or checkpoint supplied.",
        }

    if isinstance(target, (Path, str)):
        path = Path(target)
        if not path.is_file():
            return {
                "available": False,
                "status": "unavailable",
                "path": str(path),
                "reason": "Checkpoint file does not exist.",
            }
        size_bytes = int(path.stat().st_size)
        return {
            "available": True,
            "status": "measured",
            "path": str(path),
            "file_size_bytes": size_bytes,
            "file_size_mb": round(size_bytes / _BYTES_PER_MB, 6),
        }

    if hasattr(target, "parameters") and callable(target.parameters):
        params = list(target.parameters())
        buffers = (
            list(target.buffers())
            if hasattr(target, "buffers") and callable(target.buffers)
            else []
        )
        num_params = int(sum(int(p.numel()) for p in params))
        trainable_params = int(
            sum(int(p.numel()) for p in params if bool(getattr(p, "requires_grad", False)))
        )
        param_bytes = int(sum(int(p.numel()) * int(p.element_size()) for p in params))
        buffer_bytes = int(
            sum(int(b.numel()) * int(b.element_size()) for b in buffers)
        )
        total_bytes = param_bytes + buffer_bytes
        return {
            "available": True,
            "status": "measured",
            "num_parameters": num_params,
            "trainable_parameters": trainable_params,
            "param_bytes": param_bytes,
            "buffer_bytes": buffer_bytes,
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / _BYTES_PER_MB, 6),
        }

    raise TypeError(
        "target must be None, a file Path/str, or a module with parameters()."
    )


def benchmark_callable(
    fn: Callable[..., Any],
    *args: Any,
    warmup: int = 1,
    repeats: int = 3,
    **kwargs: Any,
) -> dict[str, Any]:
    """Benchmark wall-clock latency, tracemalloc peak, and process RSS.

    Parameters
    ----------
    fn:
        Callable to benchmark.
    warmup:
        Number of unmeasured warmup invocations (>= 0).
    repeats:
        Number of timed invocations (>= 1).
    """
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}.")
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}.")

    for _ in range(warmup):
        fn(*args, **kwargs)

    process = psutil.Process()
    rss_before_mb = float(process.memory_info().rss) / _BYTES_PER_MB

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    latencies_ms: list[float] = []
    last_result: Any = None
    try:
        for _ in range(repeats):
            t0 = time.perf_counter()
            last_result = fn(*args, **kwargs)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    rss_after_mb = float(process.memory_info().rss) / _BYTES_PER_MB
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)

    return {
        "warmup": int(warmup),
        "repeats": int(repeats),
        "latency_ms_mean": float(np.mean(lat_arr)),
        "latency_ms_median": float(np.median(lat_arr)),
        "latency_ms_min": float(np.min(lat_arr)),
        "latency_ms_max": float(np.max(lat_arr)),
        "latency_ms_std": float(np.std(lat_arr)),
        "peak_tracemalloc_mb": float(peak_bytes) / _BYTES_PER_MB,
        "rss_before_mb": rss_before_mb,
        "rss_after_mb": rss_after_mb,
        "rss_delta_mb": rss_after_mb - rss_before_mb,
        "last_result": last_result,
    }


def benchmark_detector(
    detector_fn: Callable[[np.ndarray], np.ndarray],
    image: np.ndarray,
    *,
    detector_name: str,
    gt_stars: Sequence[dict[str, Any]] | None = None,
    tolerance_px: float = 3.0,
    warmup: int = 0,
    repeats: int = 3,
) -> dict[str, Any]:
    """Benchmark a star detector on a single image.

    If ``gt_stars`` is provided, computes bipartite Hungarian matching metrics
    against verified ground truth. If ``gt_stars`` is ``None``, supervised
    accuracy metrics remain ``None`` with ``gt_evaluation_status="unavailable"``.
    """
    bench = benchmark_callable(detector_fn, image, warmup=warmup, repeats=repeats)
    stars = np.asarray(bench["last_result"], dtype=np.float32)
    if stars.size == 0:
        stars = np.empty((0, 3), dtype=np.float32)

    result: dict[str, Any] = {
        "detector_name": detector_name,
        "image_shape": [int(dim) for dim in image.shape],
        "num_detected": int(stars.shape[0]),
        "latency_ms_mean": bench["latency_ms_mean"],
        "latency_ms_median": bench["latency_ms_median"],
        "latency_ms_min": bench["latency_ms_min"],
        "latency_ms_max": bench["latency_ms_max"],
        "latency_ms_std": bench["latency_ms_std"],
        "peak_tracemalloc_mb": bench["peak_tracemalloc_mb"],
        "rss_before_mb": bench["rss_before_mb"],
        "rss_after_mb": bench["rss_after_mb"],
        "rss_delta_mb": bench["rss_delta_mb"],
    }

    if gt_stars is not None:
        match = match_detections_to_ground_truth(
            stars, gt_stars, tolerance_px=tolerance_px
        )
        result.update(
            {
                "gt_evaluation_status": "evaluated",
                "tolerance_px": float(tolerance_px),
                "tp": int(match["tp"]),
                "fp": int(match["fp"]),
                "fn": int(match["fn"]),
                "precision": float(match["precision"]),
                "recall": float(match["recall"]),
                "f1": float(match["f1"]),
                "rmse_px": match["rmse_px"],
                "median_ae_px": match["median_ae_px"],
            }
        )
    else:
        result.update(
            {
                "gt_evaluation_status": "unavailable",
                "tolerance_px": float(tolerance_px),
                "tp": None,
                "fp": None,
                "fn": None,
                "precision": None,
                "recall": None,
                "f1": None,
                "rmse_px": None,
                "median_ae_px": None,
            }
        )

    return result


def transform_points_for_rotation(
    points_xy: np.ndarray,
    image_shape: tuple[int, int],
    rotation_deg: int,
) -> np.ndarray:
    """Transform OpenCV ``(x, y)`` pixel coordinates under a clockwise 90° multiple.

    Uses OpenCV image convention: origin ``(0, 0)`` at top-left, ``+x`` right
    in ``[0, W - 1]``, ``+y`` down in ``[0, H - 1]``.

    Parameters
    ----------
    points_xy:
        Array of shape ``(N, 2)`` (or ``(N, >=2)``, where only the first two
        columns are rotated and remaining columns are preserved).
    image_shape:
        ``(height, width)`` of the original image before rotation.
    rotation_deg:
        Clockwise rotation in degrees: one of ``0``, ``90``, ``180``, ``270``.
    """
    deg = int(rotation_deg) % 360
    if deg not in (0, 90, 180, 270):
        raise ValueError(
            f"rotation_deg must be a multiple of 90 (0, 90, 180, 270), got {rotation_deg}."
        )
    height, width = int(image_shape[0]), int(image_shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("image_shape dimensions must be strictly positive.")

    arr = np.asarray(points_xy, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"points_xy must have shape (N, >=2), got {arr.shape}.")

    out = arr.copy()
    x = arr[:, 0]
    y = arr[:, 1]
    if deg == 90:
        out[:, 0] = float(height - 1) - y
        out[:, 1] = x
    elif deg == 180:
        out[:, 0] = float(width - 1) - x
        out[:, 1] = float(height - 1) - y
    elif deg == 270:
        out[:, 0] = y
        out[:, 1] = float(width - 1) - x
    return out


def apply_perturbation(
    image: np.ndarray,
    perturbation: str,
    *,
    severity: float = 1.0,
    seed: int = 42,
    alpha: float | None = None,
    beta: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply a deterministic image perturbation for robustness evaluation.

    Supported perturbations:
    - ``"identity"`` / ``"none"``: returns a copy of ``image``.
    - ``"gaussian_noise"``: additive zero-mean Gaussian noise with ``sigma=severity``.
    - ``"gaussian_blur"``: OpenCV Gaussian blur with ``sigma=severity``.
    - ``"brightness_contrast"``: affine intensity shift ``alpha * img + beta``.
    - ``"rotate_90"``, ``"rotate_180"``, ``"rotate_270"``: exact clockwise
      90-degree rotations via ``np.rot90``.
    """
    arr = np.asarray(image)
    is_float = np.issubdtype(arr.dtype, np.floating)
    kind = perturbation.strip().lower()
    meta: dict[str, Any] = {
        "perturbation": kind,
        "severity": float(severity),
        "seed": int(seed),
        "rotation_deg": 0,
    }

    if kind in ("identity", "none"):
        return arr.copy(), meta

    if kind == "gaussian_noise":
        rng = np.random.default_rng(int(seed))
        noise = rng.normal(loc=0.0, scale=float(severity), size=arr.shape)
        noisy = arr.astype(np.float64) + noise
        if is_float:
            clipped = np.clip(noisy, 0.0, 1.0).astype(arr.dtype)
        else:
            clipped = np.clip(np.rint(noisy), 0, 255).astype(arr.dtype)
        return clipped, meta

    if kind == "gaussian_blur":
        sigma = max(float(severity), 0.1)
        ksize = int(max(3, 2 * int(np.ceil(3.0 * sigma)) + 1))
        blurred = cv2.GaussianBlur(arr, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
        meta["kernel_size"] = ksize
        meta["sigma"] = sigma
        return blurred, meta

    if kind == "brightness_contrast":
        eff_alpha = float(alpha) if alpha is not None else 1.0 + 0.1 * float(severity)
        if beta is not None:
            eff_beta = float(beta)
        else:
            eff_beta = (0.04 if is_float else 10.0) * float(severity)
        shifted = arr.astype(np.float64) * eff_alpha + eff_beta
        if is_float:
            clipped = np.clip(shifted, 0.0, 1.0).astype(arr.dtype)
        else:
            clipped = np.clip(np.rint(shifted), 0, 255).astype(arr.dtype)
        meta["alpha"] = eff_alpha
        meta["beta"] = eff_beta
        return clipped, meta

    if kind in ("rotate_90", "rotate_180", "rotate_270"):
        deg = int(kind.split("_")[1])
        k_ccw = -(deg // 90)
        rotated = np.ascontiguousarray(np.rot90(arr, k=k_ccw, axes=(0, 1)))
        meta["rotation_deg"] = deg
        return rotated, meta

    raise ValueError(f"Unsupported perturbation: {perturbation!r}.")


def evaluate_perturbation_robustness(
    detector_fn: Callable[[np.ndarray], np.ndarray],
    image: np.ndarray,
    perturbations: Sequence[Mapping[str, Any]],
    *,
    detector_name: str,
    gt_stars: Sequence[dict[str, Any]] | None = None,
    tolerance_px: float = 3.0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Evaluate a star detector across a list of deterministic perturbations.

    When ``gt_stars`` is provided, coordinates are transformed under 90°
    rotations before matching. When ``gt_stars`` is ``None``, ground-truth
    metrics remain ``None`` (``gt_evaluation_status="unavailable"``) and
    detection-count ratio relative to the clean image is reported instead.
    """
    clean_stars = np.asarray(detector_fn(image), dtype=np.float32)
    if clean_stars.size == 0:
        clean_stars = np.empty((0, 3), dtype=np.float32)
    clean_count = int(clean_stars.shape[0])
    orig_hw = (int(image.shape[0]), int(image.shape[1]))

    rows: list[dict[str, Any]] = []
    for idx, spec in enumerate(perturbations):
        name = str(spec["name"])
        severity = float(spec.get("severity", 1.0))
        spec_seed = int(spec.get("seed", seed + idx))
        alpha = spec.get("alpha")
        beta = spec.get("beta")

        perturbed_img, meta = apply_perturbation(
            image,
            name,
            severity=severity,
            seed=spec_seed,
            alpha=float(alpha) if alpha is not None else None,
            beta=float(beta) if beta is not None else None,
        )

        transformed_gt: list[dict[str, Any]] | None = None
        if gt_stars is not None:
            rot_deg = int(meta["rotation_deg"])
            if rot_deg != 0 and len(gt_stars) > 0:
                gt_xy = np.array(
                    [
                        [float(s["x_native_px"]), float(s["y_native_px"])]
                        for s in gt_stars
                    ],
                    dtype=np.float64,
                )
                rot_xy = transform_points_for_rotation(gt_xy, orig_hw, rot_deg)
                transformed_gt = []
                for star, (rx, ry) in zip(gt_stars, rot_xy):
                    updated = dict(star)
                    updated["x_native_px"] = float(rx)
                    updated["y_native_px"] = float(ry)
                    transformed_gt.append(updated)
            else:
                transformed_gt = [dict(s) for s in gt_stars]

        bench = benchmark_detector(
            detector_fn,
            perturbed_img,
            detector_name=detector_name,
            gt_stars=transformed_gt,
            tolerance_px=tolerance_px,
            warmup=0,
            repeats=1,
        )
        bench["perturbation"] = name
        bench["perturbation_meta"] = meta
        bench["clean_num_detected"] = clean_count
        bench["detection_count_ratio"] = (
            float(bench["num_detected"]) / float(clean_count)
            if clean_count > 0
            else None
        )
        rows.append(bench)

    return rows


def build_experiment_record(
    *,
    experiment_name: str,
    seed: int,
    metrics: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
    mode_statuses: Mapping[str, str] | None = None,
    notes: str = "",
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Construct a reproducible experiment log record with real measured values."""
    return {
        "experiment_name": str(experiment_name),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed),
        "git_sha": get_git_sha(repo_root),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "config": dict(config) if config is not None else {},
        "mode_statuses": dict(mode_statuses) if mode_statuses is not None else {},
        "metrics": dict(metrics),
        "notes": str(notes),
    }


def save_experiment_json(record: Mapping[str, Any], output_path: Path | str) -> Path:
    """Write an experiment record to a formatted JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, sort_keys=True, default=str)
    return path


def append_experiment_csv(record: Mapping[str, Any], output_path: Path | str) -> Path:
    """Append a flattened experiment summary row to a CSV log file.

    Creates the file with a header row if it does not yet exist.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    flat: dict[str, Any] = {
        "experiment_name": record.get("experiment_name", ""),
        "timestamp_utc": record.get("timestamp_utc", ""),
        "seed": record.get("seed", ""),
        "git_sha": record.get("git_sha", ""),
        "python_version": record.get("python_version", ""),
        "platform": record.get("platform", ""),
        "notes": record.get("notes", ""),
    }

    mode_statuses = record.get("mode_statuses", {})
    if isinstance(mode_statuses, Mapping):
        for key, value in sorted(mode_statuses.items()):
            flat[f"mode_{key}"] = value

    metrics = record.get("metrics", {})
    if isinstance(metrics, Mapping):
        for key, value in sorted(metrics.items()):
            if isinstance(value, (dict, list)):
                flat[f"metric_{key}"] = json.dumps(value, sort_keys=True)
            else:
                flat[f"metric_{key}"] = value

    file_exists = path.is_file() and path.stat().st_size > 0
    if file_exists:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            existing_header = next(reader, None)
        fieldnames = existing_header if existing_header else list(flat.keys())
        for col in flat:
            if col not in fieldnames:
                fieldnames.append(col)
    else:
        fieldnames = list(flat.keys())

    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(flat)

    return path
