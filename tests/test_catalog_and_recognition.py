"""Unit and integration tests for offline catalog loading and geometric recognition."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from constellation_detection.catalog import (
    CatalogUnavailableError,
    load_offline_catalog,
    project_ra_dec_gnomonic,
)
from constellation_detection.pipeline.runner import RecognitionConfig
from constellation_detection.recognition import (
    NO_MATCH_MESSAGE,
    apply_similarity_transform,
    compute_triangle_descriptors,
    estimate_similarity_transform,
    extract_geometric_features,
    recognize_constellation,
)

EXPECTED_CODES = {"Ori", "UMa", "UMi", "Cas", "Cyg", "Lyr", "Aql", "Sco", "Leo", "Tau"}


def _transform_points(
    xy: np.ndarray,
    angle_deg: float,
    scale: float,
    tx: float,
    ty: float,
) -> np.ndarray:
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return apply_similarity_transform(xy, scale, rot, np.array([tx, ty], dtype=np.float64))


def test_load_offline_catalog_bundled() -> None:
    catalog = load_offline_catalog()
    assert set(catalog.constellations.keys()) == EXPECTED_CODES
    assert catalog.coordinate_frame == "ICRS"
    assert catalog.epoch == "J2000.0"
    assert "positions" in catalog.provenance
    assert "line_figures" in catalog.provenance
    for code, rec in catalog.constellations.items():
        assert rec.iau_code == code
        assert len(rec.stars) >= 4
        assert len(rec.edges_idx) >= 3
        assert rec.projected_xy.shape == (len(rec.stars), 2)
        assert np.all(np.isfinite(rec.projected_xy))


def test_load_offline_catalog_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(CatalogUnavailableError):
        load_offline_catalog(tmp_path / "does_not_exist")


def test_gnomonic_projection_chirality() -> None:
    # Reference center at (RA=180, Dec=0); East (+RA) -> -x, North (+Dec) -> -y
    ra = np.array([180.0, 181.0, 180.0], dtype=np.float64)
    dec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    xy, _, _ = project_ra_dec_gnomonic(ra, dec)
    # Star 1 is East of Star 0 -> smaller x
    assert xy[1, 0] < xy[0, 0]
    # Star 2 is North of Star 0 -> smaller y (upward in OpenCV)
    assert xy[2, 1] < xy[0, 1]


def test_similarity_transform_recovers_pose_and_enforces_proper_rotation() -> None:
    src = np.array(
        [[0.0, 0.0], [1.0, 0.2], [0.4, 1.3], [-0.8, 0.7], [0.9, -0.5]],
        dtype=np.float64,
    )
    dst = _transform_points(src, angle_deg=63.0, scale=145.0, tx=310.0, ty=240.0)
    scale, rot, trans, rms = estimate_similarity_transform(src, dst)
    assert math.isclose(scale, 145.0, rel_tol=1e-5)
    assert math.isclose(float(np.linalg.det(rot)), 1.0, abs_tol=1e-6)
    assert rms < 1e-6
    assert np.allclose(trans, np.array([310.0, 240.0]), atol=1e-5)

    # Mirror-reflected target must still yield det(R) = +1 and high RMS error
    dst_mirror = dst.copy()
    dst_mirror[:, 0] = -dst_mirror[:, 0]
    _, rot_m, _, rms_m = estimate_similarity_transform(src, dst_mirror)
    assert math.isclose(float(np.linalg.det(rot_m)), 1.0, abs_tol=1e-6)
    assert rms_m > 20.0


def test_extract_geometric_features_schema() -> None:
    stars = np.array(
        [[100.0, 100.0, 50.0], [200.0, 120.0, 40.0], [150.0, 220.0, 30.0], [260.0, 240.0, 20.0]],
        dtype=np.float32,
    )
    feats = extract_geometric_features(stars, image_shape=(600, 800), max_stars=25)
    assert feats["star_count_used"] == 4
    assert feats["num_triangles"] == 4
    assert feats["num_quads"] == 1
    assert len(feats["graph_edges"]) > 0
    assert feats["descriptors_summary"]["valid_triangle_descriptors"] >= 1


def test_recognize_constellation_invariant_to_rotation_scale_translation_and_distractors() -> None:
    catalog = load_offline_catalog()
    rec = catalog.constellations["Cas"]
    rng = np.random.default_rng(42)

    # Transform Cassiopeia stars into an 800x600 working image with jitter + distractors
    pts = _transform_points(rec.projected_xy, angle_deg=128.0, scale=950.0, tx=400.0, ty=300.0)
    pts = pts + rng.normal(0.0, 0.8, size=pts.shape)

    distractors = rng.uniform(low=[40.0, 40.0], high=[760.0, 560.0], size=(8, 2))
    all_xy = np.vstack([pts, distractors])
    flux = np.linspace(100.0, 20.0, len(all_xy))
    stars_xyf = np.column_stack([all_xy, flux]).astype(np.float32)

    cfg = RecognitionConfig(min_matched_stars=4, min_confidence=0.45, max_quad_stars=20)
    res = recognize_constellation(stars_xyf, image_shape=(600, 800), config=cfg, catalog=catalog)

    assert res["catalog_available"] is True
    assert res["status"] == "full_match"
    assert res["best_match"] is not None
    assert res["best_match"]["iau_code"] == "Cas"
    assert res["best_match"]["confidence"] >= 0.75
    assert len(res["matched_edges"]) >= 3


def test_recognize_constellation_partial_match_toggle() -> None:
    catalog = load_offline_catalog()
    rec = catalog.constellations["Ori"]
    # Keep only 50% of Orion stars (still >= 5 stars)
    keep = max(5, len(rec.stars) // 2)
    pts = _transform_points(rec.projected_xy[:keep], angle_deg=-35.0, scale=800.0, tx=400.0, ty=300.0)
    flux = np.linspace(90.0, 30.0, len(pts))
    stars_xyf = np.column_stack([pts, flux]).astype(np.float32)

    cfg_partial = RecognitionConfig(
        allow_partial_match=True,
        min_matched_stars=4,
        min_confidence=0.40,
        constellations=("Ori",),
    )
    res_partial = recognize_constellation(
        stars_xyf, image_shape=(600, 800), config=cfg_partial, catalog=catalog
    )
    assert res_partial["status"] == "partial_match"
    assert res_partial["best_match"]["iau_code"] == "Ori"

    cfg_strict = RecognitionConfig(
        allow_partial_match=False,
        min_matched_stars=4,
        min_confidence=0.40,
        constellations=("Ori",),
    )
    res_strict = recognize_constellation(
        stars_xyf, image_shape=(600, 800), config=cfg_strict, catalog=catalog
    )
    assert res_strict["status"] in {"weak_candidate", "no_match"}
    assert res_strict["message"] == NO_MATCH_MESSAGE


def test_recognize_constellation_rejects_random_and_mirror_flipped_fields() -> None:
    catalog = load_offline_catalog()
    rng = np.random.default_rng(1234)
    pts = rng.uniform(low=[50.0, 50.0], high=[750.0, 550.0], size=(6, 2))
    stars_xyf = np.column_stack([pts, np.linspace(50.0, 10.0, len(pts))]).astype(np.float32)

    cfg = RecognitionConfig(min_matched_stars=4, min_confidence=0.55)
    res = recognize_constellation(stars_xyf, image_shape=(600, 800), config=cfg, catalog=catalog)
    assert res["status"] in {"no_match", "weak_candidate"}
    assert res["message"] == NO_MATCH_MESSAGE
    assert res["matched_edges"] == []

    # Mirror-flipped Cassiopeia must not match Cassiopeia
    cas = catalog.constellations["Cas"]
    flipped_xy = cas.projected_xy.copy()
    flipped_xy[:, 0] = -flipped_xy[:, 0]
    pts_flip = _transform_points(flipped_xy, angle_deg=20.0, scale=900.0, tx=400.0, ty=300.0)
    stars_flip = np.column_stack([pts_flip, np.linspace(80.0, 40.0, len(pts_flip))]).astype(np.float32)
    cfg_cas = RecognitionConfig(min_matched_stars=4, min_confidence=0.45, constellations=("Cas",))
    res_flip = recognize_constellation(
        stars_flip, image_shape=(600, 800), config=cfg_cas, catalog=catalog
    )
    assert res_flip["status"] in {"no_match", "weak_candidate"}


def test_compute_triangle_descriptors_handles_small_inputs() -> None:
    desc, verts, chir = compute_triangle_descriptors(np.zeros((2, 2), dtype=np.float64))
    assert desc.shape == (0, 2)
    assert verts.shape == (0, 3)
    assert chir.shape == (0,)


def test_recognize_constellation_rejects_dense_random_starfield() -> None:
    catalog = load_offline_catalog()
    rng = np.random.default_rng(2026)
    pts = rng.uniform(low=[30.0, 30.0], high=[770.0, 570.0], size=(30, 2))
    stars_xyf = np.column_stack([pts, np.linspace(120.0, 15.0, len(pts))]).astype(np.float32)

    cfg = RecognitionConfig(min_matched_stars=4, min_confidence=0.45, max_quad_stars=25)
    res = recognize_constellation(stars_xyf, image_shape=(600, 800), config=cfg, catalog=catalog)
    assert res["status"] in {"no_match", "weak_candidate"}
    assert res["message"] == NO_MATCH_MESSAGE
    assert res["matched_edges"] == []
    if res["candidates"]:
        cand = res["candidates"][0]
        assert "log10_nfa" in cand
        assert "visible_catalog_stars" in cand
        assert "rejection_reason" in cand
        assert "rms_error_px" in cand


def test_recognize_large_constellation_beats_small_clutter_bias() -> None:
    catalog = load_offline_catalog()
    ori = catalog.constellations["Ori"]
    rng = np.random.default_rng(77)

    pts = _transform_points(ori.projected_xy, angle_deg=-42.0, scale=850.0, tx=400.0, ty=300.0)
    pts = pts + rng.normal(0.0, 0.7, size=pts.shape)
    clutter = rng.uniform(low=[30.0, 30.0], high=[770.0, 570.0], size=(18, 2))
    all_xy = np.vstack([pts, clutter])
    flux = np.concatenate([np.linspace(200.0, 90.0, len(pts)), np.linspace(80.0, 25.0, len(clutter))])
    stars_xyf = np.column_stack([all_xy, flux]).astype(np.float32)

    cfg = RecognitionConfig(min_matched_stars=4, min_confidence=0.45, max_quad_stars=25)
    res = recognize_constellation(stars_xyf, image_shape=(600, 800), config=cfg, catalog=catalog)
    assert res["status"] == "full_match"
    assert res["best_match"] is not None
    assert res["best_match"]["iau_code"] == "Ori"
    for field in ("log10_nfa", "visible_catalog_stars", "rejection_reason", "rms_error_px"):
        assert field in res["best_match"]
    assert res["best_match"]["rejection_reason"] is None
