"""Unit tests for CV4_AdaptiveHybridStarDetector (Phase 2A)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from constellation_detection.detection.traditional import (
    CV4Config,
    detect_stars_adaptive_hybrid,
)
from constellation_detection.detection.traditional.adaptive_hybrid import (
    DETECTOR_NAME,
    compute_discrete_dog_noise_gain,
    estimate_background_mesh,
)
from constellation_detection.evaluation.compare import run_all_detectors


def _make_gaussian_sky(
    shape: tuple[int, int] = (128, 128),
    stars: list[tuple[float, float, float, float]] | None = None,
    bg_level: float = 0.08,
    gradient: bool = False,
    noise_std: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """Create canonical float32 [0, 1] synthetic starfield with optional gradient/noise."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.full((h, w), float(bg_level), dtype=np.float32)
    if gradient:
        img = img + 0.12 * (xx / float(max(w - 1, 1))) + 0.08 * (yy / float(max(h - 1, 1)))
    if stars:
        for sx, sy, amp, sig in stars:
            img = img + float(amp) * np.exp(
                -(((xx - float(sx)) ** 2 + (yy - float(sy)) ** 2) / (2.0 * float(sig) ** 2))
            )
    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        img = img + rng.normal(0.0, float(noise_std), size=(h, w)).astype(np.float32)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def test_cv4_output_schema_and_compare_compatibility() -> None:
    default_cfg = CV4Config()
    assert default_cfg.snr_threshold == 5.0
    assert default_cfg.nms_min_radius_px == 4.5

    sky = _make_gaussian_sky(
        shape=(128, 128),
        stars=[(30.3, 40.7, 0.7, 1.4), (90.2, 85.4, 0.5, 1.5)],
        noise_std=0.004,
    )
    sky_u8 = np.clip(np.round(sky * 255.0), 0, 255).astype(np.uint8)

    res = detect_stars_adaptive_hybrid(sky_u8)
    assert res["detector"] == DETECTOR_NAME
    assert res["stars_xyf"].dtype == np.float32
    assert res["stars_xyf"].ndim == 2 and res["stars_xyf"].shape[1] == 3
    assert res["preprocessed"].shape == (128, 128) and res["preprocessed"].dtype == np.uint8
    assert res["mask"].shape == (128, 128) and res["mask"].dtype == np.uint8
    assert isinstance(res["latency_ms"], float) and res["latency_ms"] >= 0.0

    # Score monotonicity and finite metadata checks
    scores = res["stars_xyf"][:, 2]
    assert np.all(np.isfinite(scores))
    assert np.all(scores[:-1] >= scores[1:])
    assert np.all(np.isfinite(res["aperture_snr"]))
    assert np.all((res["quality_score"] >= 0.0) & (res["quality_score"] <= 1.0))
    assert "stage_counts" in res and "suppression_diagnostics" in res
    assert "stage1_bg_ms" in res["stage_timings_ms"]

    # Compatible with Phase 1 run_all_detectors runner harness
    run_list = run_all_detectors(sky_u8, detectors=(detect_stars_adaptive_hybrid,))
    assert len(run_list) == 1 and run_list[0]["detector"] == DETECTOR_NAME


def test_dtype_and_intensity_scale_invariance_and_validation() -> None:
    stars = [(28.4, 34.6, 0.65, 1.4), (82.1, 76.3, 0.45, 1.5), (60.0, 95.0, 2.2, 3.0)]
    f32 = _make_gaussian_sky(shape=(128, 128), stars=stars, noise_std=0.002, seed=11)
    u8 = np.clip(np.round(f32 * 255.0), 0, 255).astype(np.uint8)
    u16 = np.clip(np.round(f32 * 65535.0), 0, 65535).astype(np.uint16)

    r_f32 = detect_stars_adaptive_hybrid(f32)
    r_u8 = detect_stars_adaptive_hybrid(u8)
    r_u16 = detect_stars_adaptive_hybrid(u16)

    assert len(r_f32["stars_xyf"]) == 3
    assert len(r_u8["stars_xyf"]) == 3
    assert len(r_u16["stars_xyf"]) == 3
    assert np.allclose(r_f32["stars_xyf"][:, :2], r_u16["stars_xyf"][:, :2], atol=0.15)
    assert np.allclose(r_u8["stars_xyf"][:, :2], r_u16["stars_xyf"][:, :2], atol=0.15)

    # 12-bit uint16 with explicit input_max_value
    u12 = np.clip(np.round(f32 * 4095.0), 0, 4095).astype(np.uint16)
    r_u12 = detect_stars_adaptive_hybrid(u12, config=CV4Config(input_max_value=4095.0))
    assert len(r_u12["stars_xyf"]) == 3 and bool(r_u12["is_saturated"][0]) is True

    # Out-of-range float32 without explicit input_max_value must raise ValueError
    with pytest.raises(ValueError, match="input_max_value"):
        detect_stars_adaptive_hybrid(f32 * 255.0)
    with pytest.raises(ValueError, match="non-finite"):
        bad = f32.copy()
        bad[5, 5] = np.nan
        detect_stars_adaptive_hybrid(bad)


def test_discrete_dog_white_noise_normalization_and_background_mesh() -> None:
    rng = np.random.default_rng(7)
    sigma_sky = 0.02
    noise_img = np.clip(0.2 + rng.normal(0.0, sigma_sky, (192, 192)), 0.0, 1.0).astype(
        np.float32
    )
    bg, sig_map, residual = estimate_background_mesh(noise_img, mesh_size_px=64)
    assert abs(float(np.median(bg)) - 0.2) < 0.005
    assert abs(float(np.median(sig_map)) - sigma_sky) < 0.005

    import cv2

    for sigma1 in (1.0, 1.6, 2.5):
        sigma2 = sigma1 * 1.6
        k1, k2, gain = compute_discrete_dog_noise_gain(sigma1, sigma2)
        g1 = cv2.GaussianBlur(residual, (k1, k1), sigmaX=sigma1, sigmaY=sigma1, borderType=cv2.BORDER_REFLECT_101)
        g2 = cv2.GaussianBlur(residual, (k2, k2), sigmaX=sigma2, sigmaY=sigma2, borderType=cv2.BORDER_REFLECT_101)
        interior = ((g1 - g2) / (sig_map * gain))[20:-20, 20:-20]
        assert abs(float(np.std(interior)) - 1.0) < 0.08


def test_saturated_star_recovery_border_clipping_and_diffraction_spikes() -> None:
    # Saturated interior star at (60.4, 64.7), plus border-clipped star touching x=0
    sky = _make_gaussian_sky(
        shape=(128, 128),
        stars=[(60.4, 64.7, 3.8, 3.2), (1.0, 95.0, 3.5, 3.2)],
        gradient=True,
        noise_std=0.003,
    )
    # Add horizontal/vertical diffraction spikes onto interior bright star
    sky[64:66, 40:81] = np.maximum(sky[64:66, 40:81], 0.55)
    sky[44:85, 59:61] = np.maximum(sky[44:85, 59:61], 0.55)

    res = detect_stars_adaptive_hybrid(sky)
    coords = res["stars_xyf"][:, :2]

    # Interior saturated core recovered accurately despite clipping & spikes
    dists_int = np.hypot(coords[:, 0] - 60.4, coords[:, 1] - 64.7)
    idx_int = int(np.argmin(dists_int))
    assert dists_int[idx_int] < 0.5
    assert bool(res["is_saturated"][idx_int]) is True
    assert bool(res["is_border_clipped"][idx_int]) is False

    # Border-clipped saturated star recovered safely with explicit flag
    dists_edge = np.hypot(coords[:, 0] - 1.0, coords[:, 1] - 95.0)
    idx_edge = int(np.argmin(dists_edge))
    assert dists_edge[idx_edge] < 2.0
    assert bool(res["is_border_clipped"][idx_edge]) is True


def test_close_pairs_companions_halos_and_challenging_profiles() -> None:
    # 1. Two genuine close unsaturated stars (d = 4.8 px)
    # 2. Bright/saturated star (110, 80) + genuine faint companion (119, 80, amp=0.30)
    # 3. Undersampled sharp star (sig=0.75), defocused star (sig=3.2), elongated star
    h, w = 192, 192
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sky = np.full((h, w), 0.05, dtype=np.float32)

    stars = [
        (40.0, 40.0, 0.70, 1.15),   # close star A
        (44.8, 40.0, 0.65, 1.15),   # close star B (d = 4.8 px)
        (110.0, 80.0, 2.80, 2.40),  # saturated bright star
        (119.5, 80.0, 0.35, 1.20),  # genuine faint companion near saturated halo
        (35.0, 140.0, 0.80, 0.75),  # undersampled crisp star
        (95.0, 145.0, 0.55, 3.10),  # wide defocused star
    ]
    for sx, sy, amp, sig in stars:
        sky += float(amp) * np.exp(-(((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * sig**2)))

    # Add an elliptical/aberrated genuine star at (150, 140) and clip to [0, 1]
    sky += 0.60 * np.exp(-(((xx - 150.0) ** 2) / (2.0 * 2.2**2) + ((yy - 140.0) ** 2) / (2.0 * 1.1**2)))
    sky = np.clip(sky, 0.0, 1.0).astype(np.float32)

    res = detect_stars_adaptive_hybrid(sky)
    coords = res["stars_xyf"][:, :2]

    for sx, sy, _, _ in stars:
        min_d = float(np.min(np.hypot(coords[:, 0] - sx, coords[:, 1] - sy)))
        assert min_d < 2.0, f"Missing star at ({sx}, {sy}), min_d={min_d:.2f}"

    # Binary close pair at (40.0, 40.0) and (44.8, 40.0) must both survive cleanly
    for bx, by in ((40.0, 40.0), (44.8, 40.0)):
        min_d_pair = float(np.min(np.hypot(coords[:, 0] - bx, coords[:, 1] - by)))
        assert min_d_pair < 1.0, f"Binary member ({bx}, {by}) lost: {min_d_pair:.2f}"

    # No phantom merged artifact at the dark saddle midpoint (42.3, 40.0)
    min_d_mid = float(np.min(np.hypot(coords[:, 0] - 42.3, coords[:, 1] - 40.0)))
    assert min_d_mid > 1.2, f"Phantom bridge peak survived near midpoint: {min_d_mid:.2f}"
    assert res["stage_counts"]["rejected_dog_bridge"] >= 1
    bridge_diag = res["dog_bridge_diagnostics"]
    assert bridge_diag["rejected_count"] == res["stage_counts"]["rejected_dog_bridge"]
    assert any(
        rec["reason"] == "dog_saddle_bridge"
        and rec["center_to_patch_ratio"] < 0.60
        and rec["stronger_neighbor_count"] >= 1
        and (not rec["is_center_local_max"])
        and 41 <= rec["peak_x"] <= 44
        and 39 <= rec["peak_y"] <= 41
        for rec in bridge_diag["rejected_records"]
    )

    # Elongated genuine star retained via soft weighting (not hard deleted)
    assert float(np.min(np.hypot(coords[:, 0] - 150.0, coords[:, 1] - 140.0))) < 1.5

    # Verify close-pair preservation & duplicate halo suppression diagnostics exist
    near_sat = np.hypot(coords[:, 0] - 110.0, coords[:, 1] - 80.0) <= 5.0
    assert int(np.sum(near_sat)) == 1
    diag = res["suppression_diagnostics"]
    assert diag["suppressed_count"] >= 1 or diag["preserved_close_pair_count"] >= 0
    assert all(
        "reason" in rec and "candidate_id" in rec for rec in diag["suppressed_records"]
    )


def test_diffraction_spike_shoulder_and_post_nms_cap_funnel() -> None:
    # Saturated star with long radial ridge (continuous shoulder) + genuine neighbor separated by dark trough
    h, w = 160, 160
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sky = np.full((h, w), 0.04, dtype=np.float32)
    sky += 3.0 * np.exp(-(((xx - 70.0) ** 2 + (yy - 80.0) ** 2) / (2.0 * 2.5**2)))
    # Monotonic diffraction spike decaying cleanly outward (no saddle valley)
    dist_x = np.maximum(0.0, xx - 70.0)
    spike_mask = (np.abs(yy - 80.0) <= 1.2) & (xx >= 70.0) & (xx <= 82.0)
    sky[spike_mask] = np.maximum(sky[spike_mask], 0.85 * np.exp(-dist_x[spike_mask] / 12.0))
    # Genuine detached star next to spike at (90, 90)
    sky += 0.55 * np.exp(-(((xx - 90.0) ** 2 + (yy - 90.0) ** 2) / (2.0 * 1.2**2)))

    # Also scatter 30 faint/medium grid stars for cap test
    grid_coords = [(20 + 25 * i, 20 + 30 * j) for i in range(5) for j in range(4)]
    for gx, gy in grid_coords:
        if math.hypot(gx - 70.0, gy - 80.0) > 18.0:
            sky += 0.40 * np.exp(-(((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * 1.2**2)))

    sky = np.clip(sky, 0.0, 1.0).astype(np.float32)
    r_cap = detect_stars_adaptive_hybrid(sky, max_candidates=8)
    counts = r_cap["stage_counts"]
    assert counts["post_nms"] > 8
    assert counts["post_cap"] == 8
    assert r_cap["stars_xyf"].shape == (8, 3)

    # Without low cap, genuine star at (90, 90) is preserved
    r_full = detect_stars_adaptive_hybrid(sky, max_candidates=250)
    coords = r_full["stars_xyf"][:, :2]
    assert float(np.min(np.hypot(coords[:, 0] - 90.0, coords[:, 1] - 90.0))) < 1.5


def test_dog_bridge_guard_preserves_isolated_faint_star() -> None:
    rng = np.random.default_rng(42)
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sky = np.full((h, w), 0.05, dtype=np.float32)
    sky += rng.normal(0.0, 0.002, size=(h, w)).astype(np.float32)
    sky += 0.06 * np.exp(-(((xx - 64.3) ** 2 + (yy - 58.7) ** 2) / (2.0 * 1.25**2)))
    sky = np.clip(sky, 0.0, 1.0).astype(np.float32)

    res = detect_stars_adaptive_hybrid(sky)
    coords = res["stars_xyf"][:, :2]
    assert res["stage_counts"]["rejected_dog_bridge"] == 0
    assert res["dog_bridge_diagnostics"]["rejected_count"] == 0
    assert coords.shape[0] >= 1
    min_d = float(np.min(np.hypot(coords[:, 0] - 64.3, coords[:, 1] - 58.7)))
    assert min_d < 1.2
