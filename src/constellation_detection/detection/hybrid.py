"""Hybrid multi-detector star candidate fusion with spatial matching and NMS."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from constellation_detection.detection.nms import fast_nms_stars

__all__ = ["fuse_detections"]


def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Map finite component scores to ``[0.1, 1.0]`` for cross-detector fusion."""
    if scores.size == 0:
        return np.empty((0,), dtype=np.float32)
    s = scores.astype(np.float64, copy=False)
    s_min = float(np.min(s))
    s_max = float(np.max(s))
    if s_max > s_min:
        norm = 0.1 + 0.9 * (s - s_min) / (s_max - s_min)
    else:
        norm = np.ones_like(s, dtype=np.float64)
    return norm.astype(np.float32)


def fuse_detections(
    component_results: Sequence[Mapping[str, Any]],
    match_radius_px: float = 5.0,
    min_dist_px: float = 6.0,
    max_candidates: int = 500,
) -> dict[str, Any]:
    """Fuse star detections from multiple component detectors in pixel coordinates.

    Performs cross-detector spatial matching within ``match_radius_px``,
    confidence-weighted centroid merging with consensus boosting, and final
    Non-Maximum Suppression via :func:`fast_nms_stars`.

    If any requested component detector reports ``available=False`` (for
    example, ``dl`` without a trained checkpoint), fusion honestly reports
    ``available=False`` with a descriptive ``reason`` rather than silently
    dropping the unavailable component.

    Args:
        component_results: Non-empty sequence of detector result dicts, each
            containing ``detector``, ``stars_xyf`` (``(N, 3)`` ``[x, y, score]``
            in OpenCV top-left pixel coordinates), and optionally ``available``,
            ``reason`` / ``unavailable_reason``, and ``latency_ms``.
        match_radius_px: Maximum Euclidean distance in pixels to match stars
            across different component detectors. Defaults to ``5.0``.
        min_dist_px: Minimum Euclidean distance in pixels between final fused
            stars during NMS. Defaults to ``6.0``.
        max_candidates: Maximum number of fused stars to return. Defaults to
            ``500``.

    Returns:
        Dictionary with keys ``detector`` (``"hybrid"``), ``available``
        (``bool``), ``reason`` (``str | None``), ``stars_xyf`` (``(N, 3)``
        ``float32``), ``latency_ms`` (``float``), ``component_counts``
        (``dict[str, int]``), and ``matched_count`` (``int``).
    """
    t0 = time.perf_counter()
    if not component_results:
        raise ValueError("component_results must contain at least one detector result.")
    if match_radius_px < 0.0:
        raise ValueError(f"match_radius_px must be >= 0.0, got {match_radius_px}.")
    if min_dist_px < 0.0:
        raise ValueError(f"min_dist_px must be >= 0.0, got {min_dist_px}.")
    if max_candidates < 1:
        raise ValueError(f"max_candidates must be >= 1, got {max_candidates}.")

    component_counts: dict[str, int] = {}
    unavailable_details: list[str] = []
    component_latency_ms = 0.0
    parsed_components: list[tuple[int, np.ndarray, np.ndarray]] = []
    checkpoint_status: dict[str, Any] | None = None

    for idx, comp in enumerate(component_results):
        raw_name = str(comp.get("detector", f"component_{idx}"))
        name = raw_name if raw_name not in component_counts else f"{raw_name}#{idx}"
        component_latency_ms += float(comp.get("latency_ms", 0.0))
        if checkpoint_status is None and comp.get("checkpoint_status") is not None:
            checkpoint_status = comp.get("checkpoint_status")

        raw_stars = comp.get("stars_xyf", np.empty((0, 3), dtype=np.float32))
        arr = np.asarray(raw_stars, dtype=np.float32)
        if arr.size == 0:
            stars = np.empty((0, 3), dtype=np.float32)
        else:
            stars = arr.reshape((-1, 3))
            finite_mask = np.all(np.isfinite(stars), axis=1)
            stars = stars[finite_mask]

        component_counts[name] = int(stars.shape[0])

        if not bool(comp.get("available", True)):
            comp_reason = str(
                comp.get("unavailable_reason")
                or comp.get("reason")
                or "component detector unavailable"
            )
            unavailable_details.append(f"{name}: {comp_reason}")
        else:
            norm_scores = _normalize_scores(stars[:, 2]) if stars.shape[0] > 0 else np.empty((0,), dtype=np.float32)
            parsed_components.append((idx, stars, norm_scores))

    if unavailable_details:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "detector": "hybrid",
            "available": False,
            "reason": (
                "Hybrid fusion unavailable because required component(s) are unavailable: "
                + "; ".join(unavailable_details)
            ),
            "checkpoint_status": checkpoint_status,
            "stars_xyf": np.empty((0, 3), dtype=np.float32),
            "latency_ms": float(component_latency_ms + elapsed_ms),
            "component_counts": component_counts,
            "matched_count": 0,
        }

    # Gather all detections across available components
    all_x: list[float] = []
    all_y: list[float] = []
    all_norm: list[float] = []
    all_comp: list[int] = []

    for comp_idx, stars, norm_scores in parsed_components:
        for row_i in range(stars.shape[0]):
            all_x.append(float(stars[row_i, 0]))
            all_y.append(float(stars[row_i, 1]))
            all_norm.append(float(norm_scores[row_i]))
            all_comp.append(comp_idx)

    if not all_x:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "detector": "hybrid",
            "available": True,
            "reason": None,
            "checkpoint_status": checkpoint_status,
            "stars_xyf": np.empty((0, 3), dtype=np.float32),
            "latency_ms": float(component_latency_ms + elapsed_ms),
            "component_counts": component_counts,
            "matched_count": 0,
        }

    coords = np.column_stack((all_x, all_y)).astype(np.float32)
    norms = np.asarray(all_norm, dtype=np.float32)
    comp_ids = np.asarray(all_comp, dtype=np.int32)

    order = np.argsort(-norms, kind="mergesort")
    tree = cKDTree(coords)
    used = np.zeros(len(all_x), dtype=bool)

    fused_candidates: list[list[float]] = []
    matched_count = 0

    for seed_idx in order:
        if used[seed_idx]:
            continue
        used[seed_idx] = True
        cluster_indices = [int(seed_idx)]
        seen_comps = {int(comp_ids[seed_idx])}

        if match_radius_px > 0.0 and len(parsed_components) > 1:
            neighbors = tree.query_ball_point(coords[seed_idx], r=float(match_radius_px))
            # Pick nearest unassigned neighbor per distinct other component
            best_by_comp: dict[int, tuple[float, int]] = {}
            sx, sy = float(coords[seed_idx, 0]), float(coords[seed_idx, 1])
            for nb in neighbors:
                if used[nb]:
                    continue
                nb_comp = int(comp_ids[nb])
                if nb_comp in seen_comps:
                    continue
                dx = float(coords[nb, 0]) - sx
                dy = float(coords[nb, 1]) - sy
                dist2 = dx * dx + dy * dy
                prev = best_by_comp.get(nb_comp)
                if prev is None or dist2 < prev[0]:
                    best_by_comp[nb_comp] = (dist2, int(nb))

            for nb_comp, (_, nb_idx) in best_by_comp.items():
                used[nb_idx] = True
                seen_comps.add(nb_comp)
                cluster_indices.append(nb_idx)

        n_comp = len(cluster_indices)
        if n_comp >= 2:
            matched_count += 1

        weights = norms[cluster_indices].astype(np.float64)
        w_sum = float(np.sum(weights))
        if w_sum > 0.0:
            fx = float(np.sum(coords[cluster_indices, 0] * weights) / w_sum)
            fy = float(np.sum(coords[cluster_indices, 1] * weights) / w_sum)
        else:
            fx = float(np.mean(coords[cluster_indices, 0]))
            fy = float(np.mean(coords[cluster_indices, 1]))

        mean_norm = float(np.mean(weights))
        # Boost multi-detector consensus stars while preserving brightness ranking
        fused_score = mean_norm * (1.0 + 0.5 * (n_comp - 1))
        fused_candidates.append([fx, fy, fused_score])

    if min_dist_px > 0.0:
        stars_xyf = fast_nms_stars(
            fused_candidates,
            min_dist_px=float(min_dist_px),
            max_candidates=int(max_candidates),
        )
    else:
        fused_candidates.sort(key=lambda item: item[2], reverse=True)
        stars_xyf = np.asarray(
            fused_candidates[: int(max_candidates)],
            dtype=np.float32,
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "detector": "hybrid",
        "available": True,
        "reason": None,
        "checkpoint_status": checkpoint_status,
        "stars_xyf": stars_xyf,
        "latency_ms": float(component_latency_ms + elapsed_ms),
        "component_counts": component_counts,
        "matched_count": int(matched_count),
    }
