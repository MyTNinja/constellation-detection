"""Offline geometric constellation recognition via invariant triangles and Umeyama verification.

Performs 100% vision-based, sensor-free (ADR-001), offline (ADR-017) pattern
matching between detected 2D star centroids and tangent-plane projections of
reference constellations using:
- Bright-first guide-star triangle descriptor indexing
- Two-stage coarse-to-fine proper 2D similarity registration (Umeyama, det(R)=+1)
- Visible-in-frame accounting, a-contrario Poisson NFA chance-alignment rejection,
  and soft photometric rank consistency
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from constellation_detection.catalog.loader import ConstellationRecord, OfflineCatalog
from constellation_detection.recognition.geometry import (
    apply_similarity_transform,
    compute_triangle_descriptors,
    estimate_similarity_transform,
    extract_geometric_features,
)

NO_MATCH_MESSAGE = "No reliable constellation match found."


def _cfg_get(config: Any, key: str, default: Any) -> Any:
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _one_to_one_match(
    proj_xy: np.ndarray,
    det_tree: cKDTree,
    px_tol: float,
) -> list[tuple[int, int, float]]:
    """Greedy one-to-one nearest-neighbor matching within ``px_tol`` pixels."""
    dists, idxs = det_tree.query(proj_xy, distance_upper_bound=px_tol)
    candidates: list[tuple[float, int, int]] = []
    n_det = det_tree.n
    for cat_i, (d, det_i) in enumerate(zip(dists, idxs, strict=True)):
        if math.isfinite(float(d)) and int(det_i) < n_det:
            candidates.append((float(d), cat_i, int(det_i)))
    candidates.sort(key=lambda item: item[0])

    used_cat: set[int] = set()
    used_det: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for d, cat_i, det_i in candidates:
        if cat_i in used_cat or det_i in used_det:
            continue
        used_cat.add(cat_i)
        used_det.add(det_i)
        pairs.append((cat_i, det_i, d))
    return pairs


def _compute_flux_rank_score(
    pairs: list[tuple[int, int, float]],
    rec: ConstellationRecord,
) -> float:
    """Compute soft photometric rank agreement in [0.5, 1.0].

    Detections are sorted descending by flux/SNR (smaller ``det_i`` = brighter).
    Catalog stars with lower ``vmag`` are brighter (``-vmag`` is higher).
    Never hard-rejects saturated stars whose brightness ordering may shift slightly.
    """
    valid = [
        (-float(rec.stars[cat_i].vmag), -float(det_i))
        for cat_i, det_i, _ in pairs
        if rec.stars[cat_i].vmag is not None and math.isfinite(float(rec.stars[cat_i].vmag))
    ]
    if len(valid) < 3:
        return 0.75

    cat_vals = np.array([v[0] for v in valid], dtype=np.float64)
    det_vals = np.array([v[1] for v in valid], dtype=np.float64)
    cat_ranks = np.argsort(np.argsort(cat_vals)).astype(np.float64)
    det_ranks = np.argsort(np.argsort(det_vals)).astype(np.float64)
    cat_c = cat_ranks - np.mean(cat_ranks)
    det_c = det_ranks - np.mean(det_ranks)
    denom = float(np.sqrt(np.sum(cat_c * cat_c) * np.sum(det_c * det_c)))
    if denom < 1e-12:
        return 0.75
    rho = float(np.clip(np.sum(cat_c * det_c) / denom, -1.0, 1.0))
    return float(0.5 + 0.25 * (rho + 1.0))


def _compute_log10_nfa(
    matched_count: int,
    total_catalog_stars: int,
    m_verify: int,
    px_tol_fine: float,
    image_area_px: float,
    num_hypotheses: int,
) -> tuple[float, float]:
    """Compute background Poisson hit probability and a-contrario log10(NFA).

    Three stars fix the 2D similarity hypothesis; remaining ``k - 3`` matched
    stars among ``total_catalog_stars - 3`` catalog points provide independent
    geometric evidence against accidental alignment.
    """
    area = max(1.0, float(image_area_px))
    lam = float(m_verify) * math.pi * (float(px_tol_fine) ** 2) / area
    p_chance = min(max(1.0 - math.exp(-lam), 1e-9), 0.99)

    extra = matched_count - 3
    if extra <= 0:
        return p_chance, 10.0

    n_rem = max(extra, int(total_catalog_stars) - 3)
    log10_comb = math.lgamma(n_rem + 1) - math.lgamma(extra + 1) - math.lgamma(n_rem - extra + 1)
    log10_comb /= math.log(10.0)
    log10_hyp = math.log10(max(1, int(num_hypotheses)))
    log10_nfa = log10_comb + float(extra) * math.log10(p_chance) + log10_hyp
    return p_chance, float(log10_nfa)


def _match_single_constellation(
    rec: ConstellationRecord,
    det_pts_hyp: np.ndarray,
    det_hyp_tree: cKDTree,
    det_pts_verify: np.ndarray,
    det_verify_tree: cKDTree,
    det_desc_tree: cKDTree,
    det_verts: np.ndarray,
    det_chir: np.ndarray,
    image_shape: tuple[int, int],
    diag_px: float,
    match_tolerance_norm: float,
    min_matched_stars: int,
    max_hypotheses: int = 3000,
) -> dict[str, Any] | None:
    """Find the best geometric similarity-transform match for one constellation."""
    cat_pts = rec.projected_xy
    n_cat = len(cat_pts)
    if n_cat < 3:
        return None

    # Prioritize brightest catalog guide stars (vmag ascending) for hypothesis seeding
    bright_order = sorted(
        range(n_cat),
        key=lambda i: (
            1 if rec.stars[i].vmag is None else 0,
            float(rec.stars[i].vmag) if rec.stars[i].vmag is not None else 99.0,
        ),
    )
    k_cat = min(n_cat, 10)
    hyp_indices = np.asarray(bright_order[:k_cat], dtype=np.int32)
    cat_desc, cat_verts_local, cat_chir = compute_triangle_descriptors(cat_pts[hyp_indices])
    if len(cat_desc) == 0:
        return None
    cat_verts = hyp_indices[cat_verts_local]

    cat_diff = cat_pts[:, None, :] - cat_pts[None, :, :]
    cat_span = float(np.max(np.sqrt(np.sum(cat_diff * cat_diff, axis=-1))))
    if cat_span < 1e-6:
        return None

    desc_tol = max(0.015, min(0.055, float(match_tolerance_norm) * 0.65))
    k_nn = min(20, len(det_verts))
    desc_dists, desc_idxs = det_desc_tree.query(cat_desc, k=k_nn, distance_upper_bound=desc_tol)
    if k_nn == 1:
        desc_dists = desc_dists[:, None]
        desc_idxs = desc_idxs[:, None]

    # Collect chirality-compatible descriptor hypotheses ordered by smallest descriptor error
    hyp_pairs: list[tuple[float, int, int]] = []
    n_det_tri = len(det_verts)
    for cat_ti in range(len(cat_desc)):
        c_chir = int(cat_chir[cat_ti])
        for d_val, det_ti in zip(desc_dists[cat_ti], desc_idxs[cat_ti], strict=True):
            di = int(det_ti)
            if di >= n_det_tri or not math.isfinite(float(d_val)):
                break
            if int(det_chir[di]) == c_chir:
                hyp_pairs.append((float(d_val), cat_ti, di))
    hyp_pairs.sort(key=lambda item: item[0])

    img_h, img_w = float(image_shape[0]), float(image_shape[1])
    img_area = max(1.0, img_h * img_w)
    m_verify = len(det_pts_verify)
    norm_rms_limit = 0.020
    rms_px_limit = 5.0
    nfa_log10_limit = -0.15
    min_stage1 = min(4, max(3, min_matched_stars))
    max_hyps_eff = min(800, int(max_hypotheses))
    n_hyp_for_nfa = max(1, min(max_hyps_eff, len(hyp_pairs)))

    best: dict[str, Any] | None = None
    best_key: tuple[int, float, int, float] = (-1, -1.0, 0, -1e9)
    n_det_hyp = det_hyp_tree.n

    for _, cat_ti, det_ti in hyp_pairs[:max_hyps_eff]:
        c_verts = cat_verts[cat_ti]
        d_verts = det_verts[det_ti]
        src_tri = cat_pts[c_verts]
        dst_tri = det_pts_hyp[d_verts]

        scale, rot, trans, _ = estimate_similarity_transform(src_tri, dst_tri)
        const_px_span = scale * cat_span
        if not math.isfinite(const_px_span) or const_px_span < 18.0 or const_px_span > 6.0 * diag_px:
            continue

        # Fast Stage-1 rejection before 1-to-1 sorting & refinement
        px_tol_coarse = max(3.0, min(18.0, float(match_tolerance_norm) * const_px_span))
        proj_all = apply_similarity_transform(cat_pts, scale, rot, trans)
        _raw_d, raw_idx = det_hyp_tree.query(proj_all, distance_upper_bound=px_tol_coarse)
        if int(np.sum(np.asarray(raw_idx) < n_det_hyp)) < min_stage1:
            continue

        pairs = _one_to_one_match(proj_all, det_hyp_tree, px_tol_coarse)
        if len(pairs) < min_stage1:
            continue

        src_in = cat_pts[[p[0] for p in pairs]]
        dst_in = det_pts_hyp[[p[1] for p in pairs]]
        scale, rot, trans, rms = estimate_similarity_transform(src_in, dst_in)
        const_px_span = scale * cat_span
        if not math.isfinite(rms) or const_px_span < 18.0:
            continue

        # Stage 2: Fine verification on expanded detection set with tight pixel tolerance
        px_tol_fine = max(2.5, min(8.0, 0.35 * float(match_tolerance_norm) * const_px_span))
        proj_all = apply_similarity_transform(cat_pts, scale, rot, trans)
        pairs = _one_to_one_match(proj_all, det_verify_tree, px_tol_fine)
        if len(pairs) < 3:
            continue

        src_in = cat_pts[[p[0] for p in pairs]]
        dst_in = det_pts_verify[[p[1] for p in pairs]]
        scale, rot, trans, rms = estimate_similarity_transform(src_in, dst_in)
        const_px_span = scale * cat_span
        if not math.isfinite(rms) or const_px_span < 18.0:
            continue

        # Final re-association under refined fine transform for exact residuals
        px_tol_fine = max(2.5, min(8.0, 0.35 * float(match_tolerance_norm) * const_px_span))
        proj_all = apply_similarity_transform(cat_pts, scale, rot, trans)
        pairs = _one_to_one_match(proj_all, det_verify_tree, px_tol_fine)
        if len(pairs) < 3:
            continue

        src_in = cat_pts[[p[0] for p in pairs]]
        dst_in = det_pts_verify[[p[1] for p in pairs]]
        scale, rot, trans, rms = estimate_similarity_transform(src_in, dst_in)
        const_px_span = scale * cat_span
        if not math.isfinite(rms) or const_px_span < 18.0:
            continue

        in_bounds = (
            (proj_all[:, 0] >= -5.0)
            & (proj_all[:, 0] < img_w + 5.0)
            & (proj_all[:, 1] >= -5.0)
            & (proj_all[:, 1] < img_h + 5.0)
        )
        matched_count = len(pairs)
        visible_catalog_stars = max(matched_count, int(np.sum(in_bounds)))

        cat_to_det = {cat_i: det_i for cat_i, det_i, _ in pairs}
        matched_edges = [
            (cat_to_det[u], cat_to_det[v])
            for u, v in rec.edges_idx
            if u in cat_to_det and v in cat_to_det
        ]

        coverage = matched_count / float(n_cat)
        visible_coverage = matched_count / float(max(1, visible_catalog_stars))
        edge_coverage = len(matched_edges) / float(max(1, len(rec.edges_idx)))
        norm_rms = rms / max(1e-6, const_px_span)

        p_chance, log10_nfa = _compute_log10_nfa(
            matched_count=matched_count,
            total_catalog_stars=n_cat,
            m_verify=m_verify,
            px_tol_fine=px_tol_fine,
            image_area_px=img_area,
            num_hypotheses=n_hyp_for_nfa,
        )
        flux_rank_score = _compute_flux_rank_score(pairs, rec)

        sig_score = min(1.0, max(0.0, -log10_nfa) / 6.0)
        inlier_quality = max(0.0, 1.0 - norm_rms / norm_rms_limit)
        support = min(1.0, matched_count / float(max(4, min_matched_stars)))
        raw_geom_score = support * (
            0.35 * sig_score
            + 0.30 * inlier_quality
            + 0.20 * visible_coverage
            + 0.15 * edge_coverage
        )
        confidence = float(
            np.clip(raw_geom_score * (0.85 + 0.15 * flux_rank_score), 0.0, 1.0)
        )

        passes_gates = (
            matched_count >= min_matched_stars
            and norm_rms <= norm_rms_limit
            and rms <= rms_px_limit
            and log10_nfa <= nfa_log10_limit
        )
        if not passes_gates:
            confidence = min(confidence, 0.39)

        if matched_count < min_matched_stars:
            rej_reason = f"insufficient_inliers ({matched_count} < {min_matched_stars})"
        elif norm_rms > norm_rms_limit or rms > rms_px_limit:
            rej_reason = (
                f"excessive_geometric_residual (rms={rms:.2f}px, norm={norm_rms:.4f})"
            )
        elif log10_nfa > nfa_log10_limit:
            rej_reason = f"chance_alignment_nfa_exceeded (log10_nfa={log10_nfa:.2f})"
        else:
            rej_reason = ""

        key = (1 if passes_gates else 0, confidence, matched_count, -norm_rms)
        if key > best_key:
            best_key = key
            rot_deg = math.degrees(math.atan2(float(rot[1, 0]), float(rot[0, 0])))
            matched_star_pairs = [
                {
                    "detected_index": int(det_i),
                    "catalog_index": int(cat_i),
                    "hip": int(rec.stars[cat_i].hip),
                    "residual_px": round(float(d), 3),
                }
                for cat_i, det_i, d in sorted(pairs, key=lambda x: x[0])
            ]
            best = {
                "iau_code": rec.iau_code,
                "name": rec.name,
                "confidence": round(confidence, 4),
                "match_score": round(confidence, 4),
                "matched_stars": int(matched_count),
                "total_catalog_stars": int(n_cat),
                "visible_catalog_stars": int(visible_catalog_stars),
                "coverage": round(coverage, 4),
                "visible_coverage": round(visible_coverage, 4),
                "matched_edges_count": len(matched_edges),
                "total_catalog_edges": len(rec.edges_idx),
                "edge_coverage": round(edge_coverage, 4),
                "rms_error_px": round(float(rms), 3),
                "norm_rms_error": round(float(norm_rms), 5),
                "p_chance": round(float(p_chance), 6),
                "log10_nfa": round(float(log10_nfa), 3),
                "flux_rank_score": round(float(flux_rank_score), 4),
                "scale_px_per_rad": round(float(scale), 2),
                "rotation_deg": round(float(rot_deg), 2),
                "rejection_reason": rej_reason or None,
                "matched_star_pairs": matched_star_pairs,
                "matched_edges": matched_edges,
            }

    return best


def recognize_constellation(
    stars_xyf: np.ndarray,
    image_shape: tuple[int, int],
    config: Any,
    catalog: OfflineCatalog,
) -> dict[str, Any]:
    """Recognize a constellation from detected star centroids using an offline catalog.

    Parameters
    ----------
    stars_xyf:
        ``(N, 3)`` float array of ``(x_px, y_px, flux_score)`` in working-resolution
        OpenCV coordinates.
    image_shape:
        ``(height, width)`` of the working-resolution image.
    config:
        ``RecognitionConfig`` instance (or dict with matching keys).
    catalog:
        Loaded ``OfflineCatalog`` instance.

    Returns
    -------
    dict[str, Any]
        Structured recognition result conforming to ``pipeline.runner`` contract.
    """
    max_quad_stars = int(_cfg_get(config, "max_quad_stars", 25))
    min_matched_stars = int(_cfg_get(config, "min_matched_stars", 4))
    min_confidence = float(_cfg_get(config, "min_confidence", 0.45))
    max_candidates = int(_cfg_get(config, "max_candidates", 5))
    allow_partial_match = bool(_cfg_get(config, "allow_partial_match", True))
    match_tolerance_norm = float(_cfg_get(config, "match_tolerance_norm", 0.06))
    constellation_filter = _cfg_get(config, "constellations", None)

    geometric_features = extract_geometric_features(
        stars_xyf,
        image_shape=image_shape,
        max_stars=max_quad_stars,
    )

    arr = np.asarray(stars_xyf, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) < max(3, min_matched_stars):
        return {
            "status": "no_match",
            "message": NO_MATCH_MESSAGE,
            "catalog_available": True,
            "best_match": None,
            "candidates": [],
            "matched_star_pairs": [],
            "matched_edges": [],
            "explanation": (
                f"Detected {len(arr) if arr.ndim == 2 else 0} stars; at least "
                f"{max(3, min_matched_stars)} stars are required for geometric matching."
            ),
            "geometric_features": geometric_features,
        }

    m_hyp = min(len(arr), max_quad_stars)
    m_verify = min(len(arr), max(60, max_quad_stars))
    det_pts_hyp = arr[:m_hyp, :2]
    det_pts_verify = arr[:m_verify, :2]
    diag_px = max(1.0, math.hypot(float(image_shape[0]), float(image_shape[1])))

    det_desc, det_verts, det_chir = compute_triangle_descriptors(det_pts_hyp)
    if len(det_desc) == 0:
        return {
            "status": "no_match",
            "message": NO_MATCH_MESSAGE,
            "catalog_available": True,
            "best_match": None,
            "candidates": [],
            "matched_star_pairs": [],
            "matched_edges": [],
            "explanation": "No non-degenerate star triangles could be formed.",
            "geometric_features": geometric_features,
        }

    det_hyp_tree = cKDTree(det_pts_hyp)
    det_verify_tree = cKDTree(det_pts_verify)
    det_desc_tree = cKDTree(det_desc)

    target_constellations = catalog.get_constellations(constellation_filter)
    raw_candidates: list[dict[str, Any]] = []
    for rec in target_constellations:
        cand = _match_single_constellation(
            rec=rec,
            det_pts_hyp=det_pts_hyp,
            det_hyp_tree=det_hyp_tree,
            det_pts_verify=det_pts_verify,
            det_verify_tree=det_verify_tree,
            det_desc_tree=det_desc_tree,
            det_verts=det_verts,
            det_chir=det_chir,
            image_shape=image_shape,
            diag_px=diag_px,
            match_tolerance_norm=match_tolerance_norm,
            min_matched_stars=min_matched_stars,
        )
        if cand is not None:
            raw_candidates.append(cand)

    raw_candidates.sort(
        key=lambda c: (
            0 if c.get("rejection_reason") else 1,
            c["confidence"],
            -c["log10_nfa"],
            c["matched_stars"],
            -c["norm_rms_error"],
        ),
        reverse=True,
    )
    top_raw = raw_candidates[:max_candidates]

    # Public candidate summaries (without duplicating large pair arrays on every candidate)
    candidates_summary = [
        {k: v for k, v in c.items() if k not in {"matched_star_pairs", "matched_edges"}}
        for c in top_raw
    ]

    if not top_raw:
        return {
            "status": "no_match",
            "message": NO_MATCH_MESSAGE,
            "catalog_available": True,
            "best_match": None,
            "candidates": [],
            "matched_star_pairs": [],
            "matched_edges": [],
            "explanation": "No catalog constellation passed geometric triangle verification.",
            "geometric_features": geometric_features,
        }

    top = top_raw[0]
    top_summary = candidates_summary[0]

    if (
        top.get("rejection_reason") is None
        and top["matched_stars"] >= min_matched_stars
        and top["confidence"] >= min_confidence
    ):
        eff_cov = max(float(top["coverage"]), float(top["visible_coverage"]))
        if eff_cov >= 0.70 and float(top["coverage"]) >= 0.55:
            status = "full_match"
            message = (
                f"Matched {top['name']} ({top['iau_code']}) "
                f"({top['matched_stars']}/{top['total_catalog_stars']} stars, "
                f"confidence {top['confidence']:.2f})."
            )
            explanation = (
                f"Verified proper 2D similarity transform for {top['name']} with "
                f"RMS error {top['rms_error_px']:.2f} px ({top['norm_rms_error']:.4f} norm, "
                f"log10(NFA)={top['log10_nfa']:.2f}) and "
                f"{top['matched_edges_count']}/{top['total_catalog_edges']} stick-figure edges."
            )
        elif allow_partial_match:
            status = "partial_match"
            message = (
                f"Partial match: {top['name']} ({top['iau_code']}) "
                f"({top['matched_stars']}/{top['total_catalog_stars']} stars, "
                f"confidence {top['confidence']:.2f})."
            )
            explanation = (
                f"Verified partial 2D similarity transform for {top['name']} "
                f"(catalog coverage {top['coverage']:.0%}, visible coverage {top['visible_coverage']:.0%}, "
                f"RMS error {top['rms_error_px']:.2f} px, log10(NFA)={top['log10_nfa']:.2f})."
            )
        else:
            status = "weak_candidate"
            message = NO_MATCH_MESSAGE
            top_summary["rejection_reason"] = "partial_match_disabled"
            explanation = (
                f"Top candidate {top['name']} has partial coverage ({top['coverage']:.0%}), "
                "but allow_partial_match is disabled."
            )
    elif (
        top["matched_stars"] >= 3
        and top["confidence"] >= 0.25
        and top.get("rejection_reason") is None
    ):
        status = "weak_candidate"
        message = NO_MATCH_MESSAGE
        top_summary["rejection_reason"] = (
            f"below_min_confidence ({top['confidence']:.2f} < {min_confidence:.2f})"
        )
        explanation = (
            f"Weak candidate {top['name']} ({top['matched_stars']} stars, "
            f"confidence {top['confidence']:.2f}) below threshold {min_confidence:.2f}."
        )
    else:
        status = "no_match"
        message = NO_MATCH_MESSAGE
        if not top_summary.get("rejection_reason"):
            top_summary["rejection_reason"] = (
                f"below_min_confidence ({top['confidence']:.2f} < {min_confidence:.2f})"
            )
        explanation = (
            f"Best candidate {top['name']} rejected ({top_summary['rejection_reason']})."
        )

    matched_pairs = top["matched_star_pairs"] if status in {"full_match", "partial_match"} else []
    matched_edges = top["matched_edges"] if status in {"full_match", "partial_match"} else []

    return {
        "status": status,
        "message": message,
        "catalog_available": True,
        "best_match": top_summary if status != "no_match" else None,
        "candidates": candidates_summary,
        "matched_star_pairs": matched_pairs,
        "matched_edges": matched_edges,
        "explanation": explanation,
        "geometric_features": geometric_features,
    }
