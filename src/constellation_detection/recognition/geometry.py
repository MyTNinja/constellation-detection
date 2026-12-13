"""Rotation-, scale-, and translation-invariant geometric star-pattern descriptors.

Implements triangle-ratio invariants, 2D proper similarity transform estimation
(Umeyama/Procrustes with det(R) = +1 to preserve celestial chirality), and
detected-star spatial graph feature summaries.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np


def compute_triangle_descriptors(
    points_xy: np.ndarray,
    min_longest_edge: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute invariant triangle side-ratio descriptors and canonical vertex order.

    For each non-degenerate triangle ``(i, j, k)``, vertices are canonically ordered
    as ``(v0, v1, v2)`` opposite the ``(shortest, middle, longest)`` edges
    ``s0 <= s1 <= s2``. The descriptor is ``(s0 / s2, s1 / s2)``, which is invariant
    to 2D translation, rotation, and uniform scaling. Chirality (signed area sign)
    is returned separately so mirror-reflected patterns can be rejected.

    Parameters
    ----------
    points_xy:
        ``(M, 2)`` float array of 2D coordinates.
    min_longest_edge:
        Minimum longest-edge length to avoid degenerate zero-scale triangles.

    Returns
    -------
    descriptors:
        ``(T, 2)`` float64 array of ``(s0 / s2, s1 / s2)`` ratios.
    vertex_triplets:
        ``(T, 3)`` int32 array of canonical vertex indices ``(v0, v1, v2)``.
    chiralities:
        ``(T,)`` int8 array with ``+1`` or ``-1`` (signed area orientation).
    """
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 3), dtype=np.int32),
            np.empty((0,), dtype=np.int8),
        )

    m = len(pts)
    diff = pts[:, None, :] - pts[None, :, :]
    dist_mat = np.sqrt(np.sum(diff * diff, axis=-1))

    desc_list: list[tuple[float, float]] = []
    vert_list: list[tuple[int, int, int]] = []
    chir_list: list[int] = []

    for i, j, k in combinations(range(m), 3):
        # Edge lengths opposite to i, j, k respectively
        d_i = float(dist_mat[j, k])
        d_j = float(dist_mat[i, k])
        d_k = float(dist_mat[i, j])

        # Sort (edge_length, opposite_vertex) ascending
        pairs = sorted(((d_i, i), (d_j, j), (d_k, k)))
        s0, v0 = pairs[0]
        s1, v1 = pairs[1]
        s2, v2 = pairs[2]

        if s2 < min_longest_edge:
            continue

        # Signed 2D cross product (p[v1] - p[v0]) x (p[v2] - p[v0])
        ax = pts[v1, 0] - pts[v0, 0]
        ay = pts[v1, 1] - pts[v0, 1]
        bx = pts[v2, 0] - pts[v0, 0]
        by = pts[v2, 1] - pts[v0, 1]
        cross = ax * by - ay * bx
        # Reject nearly collinear triangles (area < 1% of s2^2)
        if abs(cross) < 0.01 * s2 * s2:
            continue

        desc_list.append((s0 / s2, s1 / s2))
        vert_list.append((v0, v1, v2))
        chir_list.append(1 if cross > 0.0 else -1)

    if not desc_list:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 3), dtype=np.int32),
            np.empty((0,), dtype=np.int8),
        )

    return (
        np.asarray(desc_list, dtype=np.float64),
        np.asarray(vert_list, dtype=np.int32),
        np.asarray(chir_list, dtype=np.int8),
    )


def estimate_similarity_transform(
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Estimate proper 2D similarity transform (Umeyama/Procrustes, det(R) = +1).

    Finds ``scale > 0``, 2x2 rotation ``R`` with ``det(R) = +1``, and 2D translation
    ``t`` minimizing ``sum || scale * (R @ src[i]) + t - dst[i] ||^2``.

    Parameters
    ----------
    src_xy, dst_xy:
        ``(K, 2)`` float arrays with ``K >= 2`` corresponding 2D points.

    Returns
    -------
    scale, rotation, translation, rms_error
    """
    src = np.asarray(src_xy, dtype=np.float64)
    dst = np.asarray(dst_xy, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 2:
        return 0.0, np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64), float("inf")

    src_mean = np.mean(src, axis=0)
    dst_mean = np.mean(dst, axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean

    src_var = float(np.sum(src_c * src_c))
    if src_var < 1e-12:
        return 0.0, np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64), float("inf")

    # 2x2 covariance matrix H = dst_c^T @ src_c
    cov = (dst_c.T @ src_c) / float(len(src))
    u, s, vt = np.linalg.svd(cov)

    # Enforce proper rotation (det(R) = +1, no mirror reflection)
    det_sign = 1.0 if np.linalg.det(u @ vt) >= 0.0 else -1.0
    d_mat = np.diag([1.0, det_sign])
    rotation = u @ d_mat @ vt

    scale = float(np.sum(s * np.array([1.0, det_sign]))) * float(len(src)) / src_var
    if not math.isfinite(scale) or scale <= 0.0:
        return 0.0, np.eye(2, dtype=np.float64), np.zeros(2, dtype=np.float64), float("inf")

    translation = dst_mean - scale * (rotation @ src_mean)
    pred = apply_similarity_transform(src, scale, rotation, translation)
    rms = float(np.sqrt(np.mean(np.sum((pred - dst) ** 2, axis=1))))
    return scale, rotation, translation, rms


def apply_similarity_transform(
    points_xy: np.ndarray,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    """Apply ``scale * (points_xy @ rotation.T) + translation`` to ``(N, 2)`` points."""
    pts = np.asarray(points_xy, dtype=np.float64)
    return scale * (pts @ rotation.T) + translation


def extract_geometric_features(
    stars_xyf: np.ndarray,
    image_shape: tuple[int, int],
    max_stars: int = 25,
) -> dict[str, Any]:
    """Compute invariant geometric feature summary for detected stars.

    Parameters
    ----------
    stars_xyf:
        ``(N, 3)`` array of ``(x_px, y_px, flux_score)`` in working-resolution
        OpenCV coordinates.
    image_shape:
        ``(height, width)`` of the working-resolution image.
    max_stars:
        Maximum number of brightest detected stars to include in geometric
        descriptors.

    Returns
    -------
    dict[str, Any]
        JSON-serializable summary containing ``star_count_used``, ``num_quads``,
        ``num_triangles``, ``graph_edges``, and ``descriptors_summary``.
    """
    arr = np.asarray(stars_xyf, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        m = 0
        pts = np.empty((0, 2), dtype=np.float64)
    else:
        m = min(len(arr), max(0, int(max_stars)))
        pts = arr[:m, :2]

    diag = max(1.0, math.hypot(float(image_shape[0]), float(image_shape[1])))
    edges: list[tuple[int, int, float]] = []

    if m >= 2:
        diff = pts[:, None, :] - pts[None, :, :]
        dists = np.sqrt(np.sum(diff * diff, axis=-1))
        k = min(3, m - 1)
        seen: set[tuple[int, int]] = set()
        for i in range(m):
            order = np.argsort(dists[i])
            added = 0
            for j_raw in order:
                j = int(j_raw)
                if j == i:
                    continue
                pair = (min(i, j), max(i, j))
                if pair not in seen:
                    seen.add(pair)
                    edges.append((pair[0], pair[1], round(float(dists[i, j]) / diag, 6)))
                added += 1
                if added >= k:
                    break
        edges.sort()

    tri_desc, _, _ = compute_triangle_descriptors(pts)

    return {
        "star_count_used": m,
        "num_quads": math.comb(m, 4) if m >= 4 else 0,
        "num_triangles": math.comb(m, 3) if m >= 3 else 0,
        "graph_edges": edges,
        "descriptors_summary": {
            "source": "invariant_triangle_descriptors",
            "norm_scale_diag_px": round(diag, 2),
            "edge_count": len(edges),
            "valid_triangle_descriptors": len(tri_desc),
        },
    }
