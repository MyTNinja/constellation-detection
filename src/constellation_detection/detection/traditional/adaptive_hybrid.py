"""CV4 Adaptive Hybrid classical computer-vision star detector (Phase 2A).

Implements the approved ``CV4_AdaptiveHybridStarDetector`` v2 design as an
additive module leaving all frozen Phase 1 baseline detectors untouched.
Uses canonical internal ``float32 [0, 1]`` intensity normalization, a ``64x64``
sigma-clipped MAD background mesh, separate saturated-star recovery (Branch A)
and discrete noise-normalized OpenCV DoG point-source detection (Branch B),
unified heuristic aperture-SNR ranking, soft heuristic quality signals, and
close-pair-aware symmetric overlap NMS without premature candidate truncation.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree

from constellation_detection.image.preprocessing import to_grayscale

__all__ = [
    "DETECTOR_NAME",
    "CV4Config",
    "compute_discrete_dog_noise_gain",
    "detect_stars_adaptive_hybrid",
    "estimate_background_mesh",
]

DETECTOR_NAME = "CV4_AdaptiveHybridStarDetector"


@dataclass(frozen=True)
class CV4Config:
    """Configuration for ``CV4_AdaptiveHybridStarDetector`` and A1-A5 ablations."""

    input_max_value: float | None = None
    saturation_level: float | None = None
    sat_fraction: float = 0.96
    mesh_size_px: int = 64
    sigma_floor_norm: float = 1.5 / 255.0
    min_sat_area_px: int = 4
    max_sat_area_px: int = 2500
    dog_sigmas: tuple[float, ...] = (1.0, 1.6, 2.5)
    dog_sigma_ratio: float = 1.6
    snr_threshold: float = 5.0
    quality_floor: float = 0.25
    nms_min_radius_px: float = 4.5
    nms_overlap_beta: float = 0.85
    nms_hard_min_px: float = 2.2
    nms_valley_ratio: float = 0.78
    nms_min_saddle_snr: float = 2.5
    enable_saturated_branch: bool = True
    enable_dog_bridge_guard: bool = True
    dog_bridge_center_ratio: float = 0.60
    enable_soft_quality_weighting: bool = True
    enable_strict_hotpixel_gate: bool = False
    enable_adaptive_nms: bool = True
    enable_close_pair_valley: bool = True
    fixed_nms_radius_px: float = 10.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return asdict(self)


def _validate_scalar_params(
    min_dist_px: float | None,
    max_candidates: int,
    cfg: CV4Config,
) -> None:
    if min_dist_px is not None:
        if isinstance(min_dist_px, (bool, np.bool_)) or not isinstance(
            min_dist_px, (int, float, np.integer, np.floating)
        ):
            raise TypeError(
                f"min_dist_px must be a real number or None, got {type(min_dist_px).__name__}."
            )
        if not math.isfinite(float(min_dist_px)) or float(min_dist_px) < 0.0:
            raise ValueError(
                f"min_dist_px must be finite and non-negative, got {min_dist_px}."
            )
    if isinstance(max_candidates, (bool, np.bool_)) or not isinstance(
        max_candidates, (int, np.integer)
    ):
        raise TypeError(
            f"max_candidates must be an integer, got {type(max_candidates).__name__}."
        )
    if int(max_candidates) <= 0:
        raise ValueError(
            f"max_candidates must be a positive integer, got {max_candidates}."
        )
    if not (0.0 < float(cfg.sat_fraction) <= 1.0):
        raise ValueError(
            f"sat_fraction must lie in (0, 1], got {cfg.sat_fraction}."
        )
    if float(cfg.snr_threshold) <= 0.0 or not math.isfinite(float(cfg.snr_threshold)):
        raise ValueError(
            f"snr_threshold must be finite and positive, got {cfg.snr_threshold}."
        )


def _validate_and_normalize_image(
    image: np.ndarray,
    cfg: CV4Config,
) -> tuple[np.ndarray, float]:
    """Convert uint8/uint16/float32/float64 inputs into canonical ``[0, 1]`` float32."""
    gray = to_grayscale(image)
    if gray.dtype == np.bool_ or not (
        np.issubdtype(gray.dtype, np.unsignedinteger)
        or np.issubdtype(gray.dtype, np.floating)
    ):
        raise ValueError(
            f"Unsupported image dtype {gray.dtype}; expected uint8, uint16, or float32."
        )

    arr_f32 = gray.astype(np.float32)
    if not bool(np.isfinite(arr_f32).all()):
        raise ValueError("Input image contains non-finite NaN or Inf values.")

    if cfg.input_max_value is not None:
        ref_max = float(cfg.input_max_value)
        if not math.isfinite(ref_max) or ref_max <= 0.0:
            raise ValueError(
                f"input_max_value must be positive and finite, got {cfg.input_max_value}."
            )
        img_norm = np.clip(arr_f32 / ref_max, 0.0, 1.0).astype(np.float32)
    elif gray.dtype == np.uint8:
        ref_max = 255.0
        img_norm = (arr_f32 / 255.0).astype(np.float32)
    elif gray.dtype == np.uint16:
        ref_max = 65535.0
        img_norm = (arr_f32 / 65535.0).astype(np.float32)
    else:
        min_v = float(np.min(arr_f32))
        max_v = float(np.max(arr_f32))
        if min_v < 0.0 or max_v > 1.0:
            raise ValueError(
                f"Floating-point input in [{min_v:.4g}, {max_v:.4g}] exceeds [0.0, 1.0]; "
                "specify CV4Config(input_max_value=...) explicitly."
            )
        ref_max = 1.0
        img_norm = arr_f32

    if cfg.saturation_level is not None:
        sat_lvl = float(cfg.saturation_level)
        if not math.isfinite(sat_lvl) or sat_lvl <= 0.0:
            raise ValueError(
                f"saturation_level must be positive, got {cfg.saturation_level}."
            )
        sat_norm = min(1.0, sat_lvl / ref_max)
    else:
        sat_norm = float(cfg.sat_fraction)

    return img_norm, sat_norm


def estimate_background_mesh(
    image_norm: np.ndarray,
    mesh_size_px: int = 64,
    sigma_floor_norm: float = 1.5 / 255.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate smooth local sky background and MAD noise via a sigma-clipped coarse mesh."""
    height, width = image_norm.shape
    cell = max(8, int(mesh_size_px))
    if min(height, width) < cell:
        cell = max(8, min(height, width))

    ny = max(1, math.ceil(height / cell))
    nx = max(1, math.ceil(width / cell))
    pad_h = ny * cell - height
    pad_w = nx * cell - width
    if pad_h > 0 or pad_w > 0:
        padded = np.pad(image_norm, ((0, pad_h), (0, pad_w)), mode="reflect")
    else:
        padded = image_norm

    cells = (
        padded.reshape(ny, cell, nx, cell)
        .transpose(0, 2, 1, 3)
        .reshape(ny * nx, cell * cell)
    )
    n_cells, m_cell = cells.shape
    bg_vals = np.empty(n_cells, dtype=np.float32)
    sig_vals = np.empty(n_cells, dtype=np.float32)

    sorted_cells = np.sort(cells, axis=1)
    half_m = m_cell // 2
    if m_cell % 2 == 1:
        meds0 = sorted_cells[:, half_m]
        dev0 = np.abs(sorted_cells - meds0[:, None])
        sigs0 = 1.4826 * np.partition(dev0, half_m, axis=1)[:, half_m].astype(np.float64)
    else:
        meds0 = np.float32(0.5) * (
            sorted_cells[:, half_m - 1] + sorted_cells[:, half_m]
        )
        dev0 = np.abs(sorted_cells - meds0[:, None])
        part0 = np.partition(dev0, (half_m - 1, half_m), axis=1)
        sigs0 = (
            1.4826
            * (np.float32(0.5) * (part0[:, half_m - 1] + part0[:, half_m])).astype(
                np.float64
            )
        )

    sigma_floor = float(sigma_floor_norm)
    for k in range(n_cells):
        med = float(meds0[k])
        sig = float(sigs0[k])
        s_row = sorted_cells[k]
        lo = 0
        hi = m_cell
        for _ in range(2):
            tol = 2.5 * max(sig, 1e-6)
            sub = s_row[lo:hi]
            n_sub = hi - lo
            est_lo = max(0, int(np.searchsorted(sub, med - tol, side="left")) - 2)
            est_hi = min(n_sub, int(np.searchsorted(sub, med + tol, side="right")) + 2)
            while est_lo < est_hi and float(np.abs(sub[est_lo : est_lo + 1] - med)[0]) > tol:
                est_lo += 1
            while est_hi > est_lo and float(np.abs(sub[est_hi - 1 : est_hi] - med)[0]) > tol:
                est_hi -= 1
            n_cur = est_hi - est_lo
            if n_cur < 8:
                break
            lo += est_lo
            hi = lo + n_cur
            cur = s_row[lo:hi]
            h_cur = n_cur // 2
            if n_cur % 2 == 1:
                med = float(cur[h_cur])
                dev = np.abs(cur - med)
                sig = 1.4826 * float(np.partition(dev, h_cur)[h_cur])
            else:
                med = float(np.float32(0.5) * (cur[h_cur - 1] + cur[h_cur]))
                dev = np.abs(cur - med)
                p_cur = np.partition(dev, (h_cur - 1, h_cur))
                sig = 1.4826 * float(
                    np.float32(0.5) * (p_cur[h_cur - 1] + p_cur[h_cur])
                )
        bg_vals[k] = med
        sig_vals[k] = max(sig, sigma_floor)

    bg_grid = median_filter(bg_vals.reshape(ny, nx), size=3, mode="nearest").astype(
        np.float32
    )
    sig_grid = median_filter(sig_vals.reshape(ny, nx), size=3, mode="nearest").astype(
        np.float32
    )
    sig_grid = np.maximum(sig_grid, float(sigma_floor_norm))

    hp, wp = ny * cell, nx * cell
    bg_map = cv2.resize(bg_grid, (wp, hp), interpolation=cv2.INTER_LINEAR)[
        :height, :width
    ]
    sigma_map = cv2.resize(sig_grid, (wp, hp), interpolation=cv2.INTER_LINEAR)[
        :height, :width
    ]
    sigma_map = np.maximum(sigma_map, float(sigma_floor_norm)).astype(np.float32)
    residual = (image_norm - bg_map).astype(np.float32)
    return bg_map.astype(np.float32), sigma_map, residual


@lru_cache(maxsize=32)
def compute_discrete_dog_noise_gain(
    sigma1: float,
    sigma2: float,
) -> tuple[int, int, float]:
    """Return odd OpenCV kernel sizes and Frobenius noise gain for a 2D separable DoG."""
    ksize1 = 2 * math.ceil(3.0 * float(sigma1)) + 1
    ksize2 = 2 * math.ceil(3.0 * float(sigma2)) + 1
    g1 = cv2.getGaussianKernel(ksize1, float(sigma1), ktype=cv2.CV_64F)
    g2 = cv2.getGaussianKernel(ksize2, float(sigma2), ktype=cv2.CV_64F)
    k1_2d = g1 @ g1.T
    k2_2d = g2 @ g2.T

    dog_kernel = -k2_2d
    off = (ksize2 - ksize1) // 2
    dog_kernel[off : off + ksize1, off : off + ksize1] += k1_2d
    noise_gain = max(float(np.linalg.norm(dog_kernel)), 1e-8)
    return ksize1, ksize2, noise_gain


@lru_cache(maxsize=64)
def _valley_sample_grid(n_steps: int) -> np.ndarray:
    ts = np.linspace(0.15, 0.85, n_steps)
    ts.setflags(write=False)
    return ts


def _has_intervening_valley(
    res_pos: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    peak1_val: float,
    local_sigma: float,
    valley_ratio: float,
    min_saddle_snr: float,
) -> tuple[bool, float]:
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist <= 1.0:
        return False, 0.0
    n_steps = max(7, min(33, math.ceil(dist * 2.0) + 1))
    ts = _valley_sample_grid(n_steps)
    h, w = res_pos.shape
    xs = np.clip(np.round(x0 + ts * (x1 - x0)).astype(np.int32), 0, w - 1)
    ys = np.clip(np.round(y0 + ts * (y1 - y0)).astype(np.int32), 0, h - 1)
    v_min = float(np.min(res_pos[ys, xs]))
    prom = peak1_val - v_min
    is_valley = (v_min <= valley_ratio * peak1_val) and (
        prom >= max(min_saddle_snr * local_sigma, 0.18 * peak1_val)
    )
    return is_valley, prom


def _find_competing_halo_peaks(
    patch_r: np.ndarray,
    comp_mask: np.ndarray,
    cx_rel: float,
    cy_rel: float,
    core_flux: float,
    local_sigma: float,
) -> list[tuple[int, int]]:
    dil = cv2.dilate(comp_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    max3 = cv2.dilate(patch_r, np.ones((3, 3), np.float32))
    is_pk = (patch_r == max3) & (~dil) & (patch_r >= max(5.0 * local_sigma, 0.02))
    pys, pxs = np.nonzero(is_pk)
    competitors: list[tuple[int, int]] = []
    for py, px in zip(pys, pxs):
        pk_val = float(patch_r[py, px])
        ref_pk = min(pk_val, max(core_flux, pk_val))
        has_v, _ = _has_intervening_valley(
            patch_r,
            cx_rel,
            cy_rel,
            float(px),
            float(py),
            ref_pk,
            local_sigma,
            valley_ratio=0.75,
            min_saddle_snr=2.0,
        )
        if has_v:
            competitors.append((int(px), int(py)))
    return competitors


def _compute_halo_centroid(
    res_pos: np.ndarray,
    sigma_map: np.ndarray,
    labels: np.ndarray,
    label_idx: int,
    x0: int,
    y0: int,
    w: int,
    h: int,
    cx0: float,
    cy0: float,
    r_core: float,
) -> tuple[float, float, float | None]:
    img_h, img_w = res_pos.shape
    rw = min(max(3, round(1.5 * r_core + 2.0)), 20)
    px0, px1 = max(0, round(cx0) - rw), min(img_w, round(cx0) + rw + 1)
    py0, py1 = max(0, round(cy0) - rw), min(img_h, round(cy0) + rw + 1)

    patch_r = res_pos[py0:py1, px0:px1].copy()
    patch_comp = labels[py0:py1, px0:px1] == label_idx
    xs_1d = np.arange(px0, px1, dtype=np.float64)[None, :]
    ys_1d = np.arange(py0, py1, dtype=np.float64)[:, None]

    core_box_comp = labels[y0 : y0 + h, x0 : x0 + w] == label_idx
    core_vals = res_pos[y0 : y0 + h, x0 : x0 + w][core_box_comp]
    core_med = max(float(np.median(core_vals)) if core_vals.size > 0 else 1.0, 1e-6)
    loc_sig = float(sigma_map[min(img_h - 1, round(cy0)), min(img_w - 1, round(cx0))])

    competitors = _find_competing_halo_peaks(
        patch_r,
        patch_comp,
        cx0 - float(px0),
        cy0 - float(py0),
        core_med,
        loc_sig,
    )
    own_mask = np.ones(patch_r.shape, dtype=bool)
    dist2_self = (xs_1d - cx0) ** 2 + (ys_1d - cy0) ** 2
    for cpx, cpy in competitors:
        gx, gy = float(px0 + cpx), float(py0 + cpy)
        dist2_other = (xs_1d - gx) ** 2 + (ys_1d - gy) ** 2
        own_mask &= dist2_self <= dist2_other

    # Clip radial diffraction spikes via azimuthal ring medians outside the core
    rad_int = np.round(np.sqrt(dist2_self)).astype(np.int32)
    r_start = max(1, math.floor(r_core))
    asym_ratios: list[float] = []
    valid_halo = own_mask & (~patch_comp)
    vy, vx = np.nonzero(valid_halo)
    if vy.size >= 6:
        vr = rad_int[vy, vx]
        vv = patch_r[vy, vx]
        order = np.argsort(vr, kind="mergesort")
        vr_s = vr[order]
        vv_s = vv[order]
        vy_s = vy[order]
        vx_s = vx[order]
        splits = np.flatnonzero(vr_s[1:] != vr_s[:-1]) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [vr_s.size]))
        for s_idx, e_idx in zip(starts, ends):
            rv = int(vr_s[s_idx])
            if rv < r_start or rv > rw or (e_idx - s_idx) < 6:
                continue
            vals = vv_s[s_idx:e_idx]
            rmed = float(np.median(vals))
            rmad = 1.4826 * float(np.median(np.abs(vals - rmed)))
            asym_ratios.append(rmad / max(rmed, 1e-6))
            cap = max(2.0 * rmed, rmed + 3.0 * loc_sig)
            patch_r[vy_s[s_idx:e_idx], vx_s[s_idx:e_idx]] = np.minimum(vals, cap)

    weights = np.minimum(patch_r, core_med) * own_mask.astype(np.float32)
    total_w = float(np.sum(weights))
    if total_w > 0.0:
        cx = float(np.sum(xs_1d * weights) / total_w)
        cy = float(np.sum(ys_1d * weights) / total_w)
    else:
        cx, cy = cx0, cy0

    asym = float(np.median(asym_ratios)) if asym_ratios else None
    return cx, cy, asym


def _extract_saturated_candidates(
    image_norm: np.ndarray,
    res_pos: np.ndarray,
    sigma_map: np.ndarray,
    sat_thresh_norm: float,
    cfg: CV4Config,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    height, width = image_norm.shape
    if not cfg.enable_saturated_branch:
        return [], np.zeros((height, width), dtype=bool)

    sat_raw = (image_norm >= sat_thresh_norm).astype(np.uint8) * 255
    sat_closed = cv2.morphologyEx(sat_raw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        sat_closed, connectivity=8
    )

    candidates: list[dict[str, Any]] = []
    sat_core_mask = np.zeros((height, width), dtype=bool)

    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < int(cfg.min_sat_area_px) or area > int(cfg.max_sat_area_px):
            continue

        x0 = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y0 = int(stats[label_idx, cv2.CC_STAT_TOP])
        w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])

        comp_sub = labels[y0 : y0 + h, x0 : x0 + w] == label_idx
        sat_core_mask[y0 : y0 + h, x0 : x0 + w] |= comp_sub
        ys, xs = np.nonzero(comp_sub)
        cx0 = float(x0 + np.mean(xs))
        cy0 = float(y0 + np.mean(ys))
        r_core = max(1.5, math.sqrt(float(area) / math.pi))

        touches_border = (
            x0 == 0 or y0 == 0 or (x0 + w) >= width or (y0 + h) >= height
        )
        if touches_border:
            cx, cy, asym = cx0, cy0, None
        else:
            cx, cy, asym = _compute_halo_centroid(
                res_pos,
                sigma_map,
                labels,
                label_idx,
                x0,
                y0,
                w,
                h,
                cx0,
                cy0,
                r_core,
            )

        candidates.append(
            {
                "x_px": float(min(float(width - 1), max(0.0, cx))),
                "y_px": float(min(float(height - 1), max(0.0, cy))),
                "branch": "A_saturated",
                "is_saturated": True,
                "is_border_clipped": bool(touches_border),
                "r_core_px": float(r_core),
                "dog_peak_snr": None,
                "azimuthal_asymmetry": asym,
            }
        )

    sat_excl = cv2.dilate(sat_core_mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return candidates, sat_excl


def _extract_dog_candidates(
    residual: np.ndarray,
    res_pos: np.ndarray,
    sigma_map: np.ndarray,
    sat_excl_mask: np.ndarray,
    cfg: CV4Config,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract unsaturated Branch B DoG candidates with the Option 1A bridge guard.

    Each scale ``sigma1`` computes centroids and saddle-bridge checks over a square
    patch of half-width ``rad = max(2, round(2.0 * sigma1))`` pixels (full patch
    side ``2 * rad + 1`` clamped to image bounds). When ``enable_dog_bridge_guard``
    is enabled, a scale-space peak ``(iy, ix)`` is rejected as a coarse-scale DoG
    saddle-bridge artifact only if:

    1. ``res_pos[iy, ix]`` is not a 3x3 local maximum of ``res_pos``,
    2. ``res_pos[iy, ix] / max(patch_res_pos) < dog_bridge_center_ratio``, and
    3. At least one stronger 3x3 ``res_pos`` local peak (exceeding
       ``res_pos[iy, ix] / dog_bridge_center_ratio``) lies inside the same
       scale-dependent patch.
    """
    bridge_ratio = float(cfg.dog_bridge_center_ratio)
    if cfg.enable_dog_bridge_guard and not (0.0 < bridge_ratio <= 1.0):
        raise ValueError(
            "dog_bridge_center_ratio must lie in (0, 1], "
            f"got {cfg.dog_bridge_center_ratio}"
        )

    height, width = residual.shape
    sigmas = tuple(float(s) for s in cfg.dog_sigmas)
    n_scales = len(sigmas)
    snr_cube = np.empty((n_scales, height, width), dtype=np.float32)

    blur_cache: dict[tuple[int, float], np.ndarray] = {}

    def _blur_cached(ksize: int, sigma_val: float) -> np.ndarray:
        key = (ksize, sigma_val)
        cached = blur_cache.get(key)
        if cached is not None:
            return cached
        blurred = cv2.GaussianBlur(
            residual,
            (ksize, ksize),
            sigmaX=sigma_val,
            sigmaY=sigma_val,
            borderType=cv2.BORDER_REFLECT_101,
        )
        blur_cache[key] = blurred
        return blurred

    for idx, sigma1 in enumerate(sigmas):
        sigma2 = sigma1 * float(cfg.dog_sigma_ratio)
        k1, k2, gain = compute_discrete_dog_noise_gain(sigma1, sigma2)
        g1 = _blur_cached(k1, sigma1)
        g2 = _blur_cached(k2, sigma2)
        snr_cube[idx] = (g1 - g2) / (sigma_map * float(gain))

    k3 = np.ones((3, 3), dtype=np.float32)
    dil_res_pos = cv2.dilate(res_pos, k3, borderType=cv2.BORDER_REFLECT_101)
    res_pos_local_max = (res_pos == dil_res_pos) & (res_pos > 0.0)

    spatial_peaks = np.zeros_like(snr_cube, dtype=bool)
    for idx in range(n_scales):
        dil = cv2.dilate(snr_cube[idx], k3, borderType=cv2.BORDER_REFLECT_101)
        is_max = (snr_cube[idx] == dil) & (snr_cube[idx] >= float(cfg.snr_threshold))
        if n_scales > 1:
            if idx > 0:
                is_max &= snr_cube[idx] > snr_cube[idx - 1]
            if idx < n_scales - 1:
                is_max &= snr_cube[idx] >= snr_cube[idx + 1]
        spatial_peaks[idx] = is_max & (~sat_excl_mask)

    candidates: list[dict[str, Any]] = []
    rejected_bridge: list[dict[str, Any]] = []
    chunk_size = 2048
    for idx, sigma1 in enumerate(sigmas):
        ys, xs = np.nonzero(spatial_peaks[idx])
        n_pks = int(ys.size)
        if n_pks == 0:
            continue
        rad = max(2, round(2.0 * sigma1))
        offs_int = np.arange(-rad, rad + 1, dtype=np.int64)
        offs_f64 = offs_int.astype(np.float64)
        interior = (
            (ys >= rad) & (ys < height - rad) & (xs >= rad) & (xs < width - rad)
        )

        keep_mask = np.ones(n_pks, dtype=bool)
        cx_all = xs.astype(np.float64)
        cy_all = ys.astype(np.float64)
        bridge_records_by_k: dict[int, dict[str, Any]] = {}

        int_idxs = np.flatnonzero(interior)
        for start in range(0, int_idxs.size, chunk_size):
            idxs = int_idxs[start : start + chunk_size]
            iy_b = ys[idxs].astype(np.int64)
            ix_b = xs[idxs].astype(np.int64)
            wy = iy_b[:, None, None] + offs_int[None, :, None]
            wx = ix_b[:, None, None] + offs_int[None, None, :]
            patches = res_pos[wy, wx].astype(np.float64)

            surv_in_chunk = np.ones(idxs.size, dtype=bool)
            if cfg.enable_dog_bridge_guard:
                is_lmax_b = res_pos_local_max[iy_b, ix_b]
                cval_b = res_pos[iy_b, ix_b].astype(np.float64)
                pmax_b = np.max(patches, axis=(1, 2))
                cratio_b = np.where(
                    pmax_b > 0.0, cval_b / np.maximum(pmax_b, 1e-30), 1.0
                )
                can_bridge = (
                    (~is_lmax_b) & (pmax_b > 0.0) & (cratio_b < bridge_ratio)
                )
                for loc_i_np in np.flatnonzero(can_bridge):
                    loc_i = int(loc_i_np)
                    orig_k = int(idxs[loc_i])
                    iy, ix = int(iy_b[loc_i]), int(ix_b[loc_i])
                    y1, y2 = iy - rad, iy + rad + 1
                    x1, x2 = ix - rad, ix + rad + 1
                    patch = patches[loc_i]
                    center_val = float(cval_b[loc_i])
                    patch_lmax = res_pos_local_max[y1:y2, x1:x2]
                    stronger_mask = patch_lmax & (patch > (center_val / bridge_ratio))
                    ny_locs, nx_locs = np.nonzero(stronger_mask)
                    if ny_locs.size >= 1:
                        surv_in_chunk[loc_i] = False
                        keep_mask[orig_k] = False
                        center_3x3_max = float(
                            np.max(patch[rad - 1 : rad + 2, rad - 1 : rad + 2])
                        )
                        stronger_neighbors = [
                            {
                                "x_px": int(x1 + int(nx_loc)),
                                "y_px": int(y1 + int(ny_loc)),
                                "res_pos_val": float(patch[int(ny_loc), int(nx_loc)]),
                            }
                            for ny_loc, nx_loc in zip(ny_locs, nx_locs)
                        ]
                        bridge_records_by_k[orig_k] = {
                            "peak_x": ix,
                            "peak_y": iy,
                            "sigma_px": float(sigma1),
                            "patch_radius_px": int(rad),
                            "patch_shape": [int(y2 - y1), int(x2 - x1)],
                            "dog_peak_snr": float(snr_cube[idx, iy, ix]),
                            "center_val": center_val,
                            "center_3x3_max": center_3x3_max,
                            "patch_max": float(pmax_b[loc_i]),
                            "center_to_patch_ratio": float(cratio_b[loc_i]),
                            "is_center_local_max": False,
                            "stronger_neighbor_count": int(ny_locs.size),
                            "stronger_neighbors": stronger_neighbors,
                            "reason": "dog_saddle_bridge",
                        }

            if np.any(surv_in_chunk):
                surv_orig = idxs[surv_in_chunk]
                patches_s = patches[surv_in_chunk]
                ix_s = ix_b[surv_in_chunk].astype(np.float64)
                iy_s = iy_b[surv_in_chunk].astype(np.float64)
                row_sums = np.sum(patches_s, axis=2)
                col_sums = np.sum(patches_s, axis=1)
                total_flux = np.sum(row_sums, axis=1)
                pos_flux = total_flux > 0.0
                safe_flux = np.where(pos_flux, total_flux, 1.0)
                cx_s = np.where(
                    pos_flux,
                    np.sum((ix_s[:, None] + offs_f64[None, :]) * col_sums, axis=1)
                    / safe_flux,
                    ix_s,
                )
                cy_s = np.where(
                    pos_flux,
                    np.sum((iy_s[:, None] + offs_f64[None, :]) * row_sums, axis=1)
                    / safe_flux,
                    iy_s,
                )
                cx_all[surv_orig] = cx_s
                cy_all[surv_orig] = cy_s

        for orig_k_np in np.flatnonzero(~interior):
            orig_k = int(orig_k_np)
            iy, ix = int(ys[orig_k]), int(xs[orig_k])
            y1, y2 = max(0, iy - rad), min(height, iy + rad + 1)
            x1, x2 = max(0, ix - rad), min(width, ix + rad + 1)
            patch = res_pos[y1:y2, x1:x2].astype(np.float64)

            if cfg.enable_dog_bridge_guard and patch.size > 0:
                center_val = float(res_pos[iy, ix])
                patch_max = float(np.max(patch))
                center_ratio = (center_val / patch_max) if patch_max > 0.0 else 1.0
                is_center_local_max = bool(res_pos_local_max[iy, ix])
                if (
                    (not is_center_local_max)
                    and (patch_max > 0.0)
                    and (center_ratio < bridge_ratio)
                ):
                    patch_lmax = res_pos_local_max[y1:y2, x1:x2]
                    stronger_mask = patch_lmax & (patch > (center_val / bridge_ratio))
                    ny_locs, nx_locs = np.nonzero(stronger_mask)
                    if ny_locs.size >= 1:
                        keep_mask[orig_k] = False
                        c3_y1, c3_y2 = max(0, iy - 1), min(height, iy + 2)
                        c3_x1, c3_x2 = max(0, ix - 1), min(width, ix + 2)
                        center_3x3_max = float(
                            np.max(res_pos[c3_y1:c3_y2, c3_x1:c3_x2])
                        )
                        stronger_neighbors = [
                            {
                                "x_px": int(x1 + int(nx_loc)),
                                "y_px": int(y1 + int(ny_loc)),
                                "res_pos_val": float(patch[int(ny_loc), int(nx_loc)]),
                            }
                            for ny_loc, nx_loc in zip(ny_locs, nx_locs)
                        ]
                        bridge_records_by_k[orig_k] = {
                            "peak_x": ix,
                            "peak_y": iy,
                            "sigma_px": float(sigma1),
                            "patch_radius_px": int(rad),
                            "patch_shape": [int(y2 - y1), int(x2 - x1)],
                            "dog_peak_snr": float(snr_cube[idx, iy, ix]),
                            "center_val": center_val,
                            "center_3x3_max": center_3x3_max,
                            "patch_max": patch_max,
                            "center_to_patch_ratio": float(center_ratio),
                            "is_center_local_max": False,
                            "stronger_neighbor_count": int(ny_locs.size),
                            "stronger_neighbors": stronger_neighbors,
                            "reason": "dog_saddle_bridge",
                        }
                        continue

            row_sums_b = np.sum(patch, axis=1)
            total_flux = float(np.sum(row_sums_b))
            if total_flux > 0.0:
                col_sums_b = np.sum(patch, axis=0)
                cx_all[orig_k] = float(
                    np.sum(np.arange(x1, x2, dtype=np.float64) * col_sums_b)
                    / total_flux
                )
                cy_all[orig_k] = float(
                    np.sum(np.arange(y1, y2, dtype=np.float64) * row_sums_b)
                    / total_flux
                )

        if bridge_records_by_k:
            for k in sorted(bridge_records_by_k):
                rejected_bridge.append(bridge_records_by_k[k])

        kept_idxs = np.flatnonzero(keep_mask)
        if kept_idxs.size == 0:
            continue
        ys_k = ys[kept_idxs]
        xs_k = xs[kept_idxs]
        cx_k = np.clip(cx_all[kept_idxs], 0.0, float(width - 1))
        cy_k = np.clip(cy_all[kept_idxs], 0.0, float(height - 1))
        snr_k = snr_cube[idx, ys_k, xs_k]
        r_core_val = max(1.2, 1.5 * sigma1)
        for j in range(kept_idxs.size):
            candidates.append(
                {
                    "x_px": float(cx_k[j]),
                    "y_px": float(cy_k[j]),
                    "branch": "B_dog",
                    "is_saturated": False,
                    "is_border_clipped": False,
                    "r_core_px": r_core_val,
                    "dog_peak_snr": float(snr_k[j]),
                    "azimuthal_asymmetry": None,
                }
            )

    return candidates, rejected_bridge


def _measure_candidate_features(
    res_pos: np.ndarray,
    residual: np.ndarray,
    sigma_map: np.ndarray,
    cand: dict[str, Any],
    cfg: CV4Config,
) -> tuple[dict[str, Any], bool]:
    height, width = res_pos.shape
    cx, cy = float(cand["x_px"]), float(cand["y_px"])
    ix = min(width - 1, max(0, round(cx)))
    iy = min(height - 1, max(0, round(cy)))
    loc_sigma = max(float(sigma_map[iy, ix]), 1e-8)

    r_ap = min(15.0, max(2.5, float(cand["r_core_px"])))
    r_win = min(20, max(5, round(1.5 * r_ap)))
    x1, x2 = max(0, ix - r_win), min(width, ix + r_win + 1)
    y1, y2 = max(0, iy - r_win), min(height, iy + r_win + 1)

    patch = res_pos[y1:y2, x1:x2].astype(np.float64)
    dx_1d = (np.arange(x1, x2, dtype=np.float64) - cx)[None, :]
    dy_1d = (np.arange(y1, y2, dtype=np.float64) - cy)[:, None]
    d2 = dx_1d * dx_1d + dy_1d * dy_1d

    ap_mask = d2 <= (r_ap * r_ap)
    n_ap = max(1, int(np.count_nonzero(ap_mask)))
    ap_flux = float(np.sum(patch[ap_mask])) if np.any(ap_mask) else 0.0
    aperture_snr = ap_flux / (math.sqrt(float(n_ap)) * loc_sigma)
    if not math.isfinite(aperture_snr) or aperture_snr < 0.0:
        aperture_snr = 0.0

    # 8-neighbor ring check around integer peak
    nx1, nx2 = max(0, ix - 1), min(width, ix + 2)
    ny1, ny2 = max(0, iy - 1), min(height, iy + 2)
    nb_patch = residual[ny1:ny2, nx1:nx2]
    center_val = max(float(res_pos[iy, ix]), 0.0)
    nb_flat = nb_patch.reshape(-1)
    center_idx = (iy - ny1) * (nx2 - nx1) + (ix - nx1)
    if nb_flat.size > 1:
        nb_ring = np.delete(nb_flat, center_idx).astype(np.float64)
        max_nb_res = float(np.max(nb_ring))
        mean_nb_pos = float(np.mean(np.maximum(0.0, nb_ring)))
    else:
        max_nb_res = 0.0
        mean_nb_pos = center_val
    ring_ratio = mean_nb_pos / max(center_val, 1e-8) if center_val > 0.0 else 0.0

    # Strict optional 1-pixel hot-pixel rejection (disabled by default)
    is_strict_hot = (
        cfg.enable_strict_hotpixel_gate
        and not cand["is_saturated"]
        and max_nb_res <= loc_sigma
        and (cand["dog_peak_snr"] or 0.0) > 10.0
    )
    if is_strict_hot:
        return cand, True

    # Intensity-weighted second moments inside r <= r_ap
    w_ap = np.where(ap_mask, patch, 0.0)
    w_sum = ap_flux
    if w_sum > 0.0:
        mx = float(np.sum(dx_1d * w_ap) / w_sum)
        my = float(np.sum(dy_1d * w_ap) / w_sum)
        dx_c = dx_1d - mx
        dy_c = dy_1d - my
        mu20 = max(0.0, float(np.sum((dx_c * dx_c) * w_ap) / w_sum))
        mu02 = max(0.0, float(np.sum((dy_c * dy_c) * w_ap) / w_sum))
        mu11 = float(np.sum((dx_c * dy_c) * w_ap) / w_sum)
        tr = mu20 + mu02
        det_term = math.sqrt(max(0.0, (mu20 - mu02) ** 2 + 4.0 * mu11 * mu11))
        lam1 = max(0.5 * (tr + det_term), 1e-6)
        lam2 = max(0.5 * (tr - det_term), 1e-6)
        elongation = math.sqrt(lam1 / lam2)
    else:
        elongation = 1.0

    e0 = 2.2 if cand["is_saturated"] else 1.6
    w_e = math.exp(-0.5 * (max(0.0, elongation - e0) ** 2))

    if cand["is_saturated"]:
        concentration = 1.0
        w_c = 1.0
        w_hot = 1.0
    else:
        f_inner = float(np.sum(patch[d2 <= 4.0]))
        f_outer = float(np.sum(patch[d2 <= 25.0]))
        concentration = f_inner / max(f_outer, 1e-8) if f_outer > 0.0 else 0.0
        w_c = min(1.0, max(0.4, concentration / 0.25))
        w_hot = min(1.0, max(0.3, ring_ratio / 0.08))

    heur_quality = (
        max(float(cfg.quality_floor), min(1.0, w_e * w_c * w_hot))
        if cfg.enable_soft_quality_weighting
        else 1.0
    )
    ranking_score = float(aperture_snr * heur_quality)
    if not math.isfinite(ranking_score):
        ranking_score = 0.0

    enriched = dict(cand)
    enriched["aperture_snr"] = float(aperture_snr)
    enriched["quality_score"] = float(heur_quality)
    enriched["ranking_score"] = float(ranking_score)
    enriched["elongation"] = float(elongation)
    enriched["concentration"] = float(concentration)
    enriched["ring_ratio"] = float(ring_ratio)
    enriched["local_sigma"] = float(loc_sigma)
    return enriched, False


_RING_OFFSETS_8: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


def _measure_candidates_batch(
    res_pos: np.ndarray,
    residual: np.ndarray,
    sigma_map: np.ndarray,
    candidates: list[dict[str, Any]],
    cfg: CV4Config,
) -> tuple[list[dict[str, Any]], int]:
    """Vectorized Stage 3 scoring preserving exact candidate formulas and order."""
    n_cands = len(candidates)
    if n_cands == 0:
        return [], 0

    height, width = res_pos.shape
    cx_all = np.array([float(c["x_px"]) for c in candidates], dtype=np.float64)
    cy_all = np.array([float(c["y_px"]) for c in candidates], dtype=np.float64)
    ix_all = np.clip(np.rint(cx_all).astype(np.int64), 0, width - 1)
    iy_all = np.clip(np.rint(cy_all).astype(np.int64), 0, height - 1)
    r_core_all = np.array([float(c["r_core_px"]) for c in candidates], dtype=np.float64)
    r_ap_all = np.clip(r_core_all, 2.5, 15.0)
    r_win_all = np.clip(np.rint(1.5 * r_ap_all).astype(np.int64), 5, 20)
    is_sat_all = np.array([bool(c["is_saturated"]) for c in candidates], dtype=bool)

    interior_unsat = (
        (~is_sat_all)
        & (ix_all >= r_win_all)
        & (ix_all < width - r_win_all)
        & (iy_all >= r_win_all)
        & (iy_all < height - r_win_all)
    )

    results: list[dict[str, Any] | None] = [None] * n_cands
    dropped_flags = np.zeros(n_cands, dtype=bool)

    res_pos_f64 = res_pos.astype(np.float64)
    sigma_f64 = sigma_map.astype(np.float64)
    soft_q = bool(cfg.enable_soft_quality_weighting)
    q_floor = float(cfg.quality_floor)
    strict_hot = bool(cfg.enable_strict_hotpixel_gate)

    batch_indices = np.flatnonzero(interior_unsat)
    if batch_indices.size > 0:
        unique_wins = np.unique(r_win_all[batch_indices])
        chunk_size = 1024
        for r_win_np in unique_wins:
            r_win = int(r_win_np)
            win_idxs = batch_indices[r_win_all[batch_indices] == r_win]
            offs_int = np.arange(-r_win, r_win + 1, dtype=np.int64)
            offs_f64 = offs_int.astype(np.float64)

            for start in range(0, win_idxs.size, chunk_size):
                idxs = win_idxs[start : start + chunk_size]
                ix_b = ix_all[idxs]
                iy_b = iy_all[idxs]
                fx_b = cx_all[idxs] - ix_b.astype(np.float64)
                fy_b = cy_all[idxs] - iy_b.astype(np.float64)
                r_ap_b = r_ap_all[idxs]
                loc_sig_b = np.maximum(sigma_f64[iy_b, ix_b], 1e-8)

                center_val_b = np.maximum(res_pos_f64[iy_b, ix_b], 0.0)
                nb_cols = [
                    residual[iy_b + dy_o, ix_b + dx_o].astype(np.float64)
                    for dy_o, dx_o in _RING_OFFSETS_8
                ]
                nb_stack = np.stack(nb_cols, axis=1)
                mean_nb_pos_b = np.mean(np.maximum(0.0, nb_stack), axis=1)
                ring_ratio_b = np.where(
                    center_val_b > 0.0,
                    mean_nb_pos_b / np.maximum(center_val_b, 1e-8),
                    0.0,
                )

                active_mask = np.ones(idxs.size, dtype=bool)
                if strict_hot:
                    max_nb_b = np.max(nb_stack, axis=1)
                    peak_snr_b = np.array(
                        [float(candidates[int(c_i)]["dog_peak_snr"] or 0.0) for c_i in idxs],
                        dtype=np.float64,
                    )
                    hot_drop = (max_nb_b <= loc_sig_b) & (peak_snr_b > 10.0)
                    if np.any(hot_drop):
                        dropped_flags[idxs[hot_drop]] = True
                        active_mask = ~hot_drop
                        if not np.any(active_mask):
                            continue
                        idxs = idxs[active_mask]
                        ix_b = ix_b[active_mask]
                        iy_b = iy_b[active_mask]
                        fx_b = fx_b[active_mask]
                        fy_b = fy_b[active_mask]
                        r_ap_b = r_ap_b[active_mask]
                        loc_sig_b = loc_sig_b[active_mask]
                        ring_ratio_b = ring_ratio_b[active_mask]

                wy = iy_b[:, None, None] + offs_int[None, :, None]
                wx = ix_b[:, None, None] + offs_int[None, None, :]
                patches = res_pos_f64[wy, wx]

                dx = offs_f64[None, None, :] - fx_b[:, None, None]
                dy = offs_f64[None, :, None] - fy_b[:, None, None]
                d2 = dx * dx + dy * dy

                ap_mask = d2 <= (r_ap_b[:, None, None] ** 2)
                n_ap = np.maximum(1, np.count_nonzero(ap_mask, axis=(1, 2)))
                w_ap = np.where(ap_mask, patches, 0.0)
                ap_flux = np.sum(w_ap, axis=(1, 2))
                ap_snr = ap_flux / (np.sqrt(n_ap.astype(np.float64)) * loc_sig_b)
                ap_snr = np.where(np.isfinite(ap_snr) & (ap_snr >= 0.0), ap_snr, 0.0)

                pos_w = ap_flux > 0.0
                safe_w = np.where(pos_w, ap_flux, 1.0)
                mx = np.sum(dx * w_ap, axis=(1, 2)) / safe_w
                my = np.sum(dy * w_ap, axis=(1, 2)) / safe_w
                dx_c = dx - mx[:, None, None]
                dy_c = dy - my[:, None, None]
                mu20 = np.maximum(0.0, np.sum((dx_c * dx_c) * w_ap, axis=(1, 2)) / safe_w)
                mu02 = np.maximum(0.0, np.sum((dy_c * dy_c) * w_ap, axis=(1, 2)) / safe_w)
                mu11 = np.sum((dx_c * dy_c) * w_ap, axis=(1, 2)) / safe_w
                tr = mu20 + mu02
                det_term = np.sqrt(np.maximum(0.0, (mu20 - mu02) ** 2 + 4.0 * mu11 * mu11))
                lam1 = np.maximum(0.5 * (tr + det_term), 1e-6)
                lam2 = np.maximum(0.5 * (tr - det_term), 1e-6)
                elong_b = np.where(pos_w, np.sqrt(lam1 / lam2), 1.0)

                w_e = np.exp(-0.5 * (np.maximum(0.0, elong_b - 1.6) ** 2))
                f_inner = np.sum(np.where(d2 <= 4.0, patches, 0.0), axis=(1, 2))
                f_outer = np.sum(np.where(d2 <= 25.0, patches, 0.0), axis=(1, 2))
                conc_b = np.where(
                    f_outer > 0.0, f_inner / np.maximum(f_outer, 1e-8), 0.0
                )
                w_c = np.minimum(1.0, np.maximum(0.4, conc_b / 0.25))
                w_hot = np.minimum(1.0, np.maximum(0.3, ring_ratio_b / 0.08))
                if soft_q:
                    qual_b = np.maximum(q_floor, np.minimum(1.0, w_e * w_c * w_hot))
                else:
                    qual_b = np.ones_like(ap_snr)
                rank_b = ap_snr * qual_b
                rank_b = np.where(np.isfinite(rank_b), rank_b, 0.0)

                for j, orig_i in enumerate(idxs):
                    enriched = dict(candidates[int(orig_i)])
                    enriched["aperture_snr"] = float(ap_snr[j])
                    enriched["quality_score"] = float(qual_b[j])
                    enriched["ranking_score"] = float(rank_b[j])
                    enriched["elongation"] = float(elong_b[j])
                    enriched["concentration"] = float(conc_b[j])
                    enriched["ring_ratio"] = float(ring_ratio_b[j])
                    enriched["local_sigma"] = float(loc_sig_b[j])
                    results[int(orig_i)] = enriched

    for orig_i in np.flatnonzero(~interior_unsat):
        idx_int = int(orig_i)
        enriched_s, dropped_s = _measure_candidate_features(
            res_pos, residual, sigma_map, candidates[idx_int], cfg
        )
        if dropped_s:
            dropped_flags[idx_int] = True
        else:
            results[idx_int] = enriched_s

    scored = [
        res_item
        for res_item, dropped in zip(results, dropped_flags)
        if (not dropped) and (res_item is not None)
    ]
    return scored, int(np.count_nonzero(dropped_flags))


def _adaptive_nms_candidates(
    candidates: list[dict[str, Any]],
    res_pos: np.ndarray,
    sat_core_mask: np.ndarray,
    r_min_eff: float,
    cfg: CV4Config,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    if not candidates:
        return [], [], []

    ordered = sorted(candidates, key=lambda c: float(c["ranking_score"]), reverse=True)
    for idx, cand in enumerate(ordered):
        cand["candidate_id"] = idx

    if r_min_eff <= 0.0:
        return ordered, [], []

    n = len(ordered)
    coords = np.array([[c["x_px"], c["y_px"]] for c in ordered], dtype=np.float32)
    tree = cKDTree(coords)
    radii_arr = np.array([float(c["r_core_px"]) for c in ordered], dtype=np.float64)
    beta = float(cfg.nms_overlap_beta)
    if cfg.enable_adaptive_nms:
        r_per_pt = np.maximum(r_min_eff, beta * (radii_arr + float(np.max(radii_arr))))
    else:
        r_per_pt = float(cfg.fixed_nms_radius_px)
    all_neighbors = tree.query_ball_point(coords, r=r_per_pt)

    height, width = res_pos.shape
    xs_arr = coords[:, 0].astype(np.float64)
    ys_arr = coords[:, 1].astype(np.float64)
    is_sat_arr = np.array([bool(c["is_saturated"]) for c in ordered], dtype=bool)
    sigma_arr = np.array([float(c["local_sigma"]) for c in ordered], dtype=np.float64)
    ix_arr = np.clip(np.rint(xs_arr).astype(np.int32), 0, width - 1)
    iy_arr = np.clip(np.rint(ys_arr).astype(np.int32), 0, height - 1)
    in_sat_core_arr = sat_core_mask[iy_arr, ix_arr] & (~is_sat_arr)
    dil_res_pos_3x3 = cv2.dilate(
        res_pos,
        np.ones((3, 3), dtype=np.float32),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    peak_arr = dil_res_pos_3x3[iy_arr, ix_arr].astype(np.float64)

    suppressed = np.zeros(n, dtype=bool)
    kept: list[dict[str, Any]] = []
    suppressed_records: list[dict[str, Any]] = []
    preserved_close_pairs: list[dict[str, Any]] = []
    use_adaptive = bool(cfg.enable_adaptive_nms)
    use_valley = bool(cfg.enable_adaptive_nms and cfg.enable_close_pair_valley)
    hard_min_px = float(cfg.nms_hard_min_px)
    valley_ratio = float(cfg.nms_valley_ratio)
    min_saddle_snr = float(cfg.nms_min_saddle_snr)
    fixed_nms_r = float(cfg.fixed_nms_radius_px)

    for i in range(n):
        if suppressed[i]:
            continue
        kept.append(ordered[i])
        xi = float(xs_arr[i])
        yi = float(ys_arr[i])
        ri = float(radii_arr[i])
        neighbors = all_neighbors[i]

        for nb in neighbors:
            if nb <= i or suppressed[nb]:
                continue
            dist = math.hypot(xi - float(xs_arr[nb]), yi - float(ys_arr[nb]))
            ov_r = (
                max(r_min_eff, beta * (ri + float(radii_arr[nb])))
                if use_adaptive
                else fixed_nms_r
            )
            if dist > ov_r:
                continue

            if use_valley:
                if dist <= hard_min_px:
                    suppressed[nb] = True
                    suppressed_records.append(
                        {
                            "candidate_id": int(nb),
                            "suppressed_by_id": int(i),
                            "distance_px": round(dist, 3),
                            "overlap_radius_px": round(ov_r, 3),
                            "reason": "within_hard_core_radius",
                        }
                    )
                    continue

                if not bool(in_sat_core_arr[nb]):
                    is_val, prom = _has_intervening_valley(
                        res_pos,
                        xi,
                        yi,
                        float(xs_arr[nb]),
                        float(ys_arr[nb]),
                        float(peak_arr[nb]),
                        float(sigma_arr[nb]),
                        valley_ratio,
                        min_saddle_snr,
                    )
                    if is_val:
                        preserved_close_pairs.append(
                            {
                                "pair_ids": [int(i), int(nb)],
                                "distance_px": round(dist, 3),
                                "overlap_radius_px": round(ov_r, 3),
                                "valley_prominence": round(prom, 6),
                                "reason": "preserved_independent_valley",
                            }
                        )
                        continue

            suppressed[nb] = True
            suppressed_records.append(
                {
                    "candidate_id": int(nb),
                    "suppressed_by_id": int(i),
                    "distance_px": round(dist, 3),
                    "overlap_radius_px": round(ov_r, 3),
                    "reason": (
                        "symmetric_overlap_no_valley"
                        if use_adaptive
                        else "fixed_radius_nms"
                    ),
                }
            )

    return kept, suppressed_records, preserved_close_pairs


def detect_stars_adaptive_hybrid(
    image: np.ndarray,
    min_dist_px: float | None = None,
    max_candidates: int = 500,
    *,
    config: CV4Config | None = None,
) -> dict[str, Any]:
    """Detect stars using ``CV4_AdaptiveHybridStarDetector`` (v2 specification).

    Note on score semantics:
        ``stars_xyf[:, 2]`` contains the unified heuristic ``ranking_score``
        (``aperture_snr * quality_score``). Neither ``aperture_snr`` nor
        ``quality_score`` represents calibrated statistical significance or
        posterior probability.
    """
    cfg = config if config is not None else CV4Config()
    _validate_scalar_params(min_dist_px=min_dist_px, max_candidates=max_candidates, cfg=cfg)
    t_total0 = time.perf_counter()

    img_norm, sat_norm = _validate_and_normalize_image(image, cfg)
    height, width = img_norm.shape

    t0 = time.perf_counter()
    bg_map, sigma_map, residual = estimate_background_mesh(
        img_norm,
        mesh_size_px=cfg.mesh_size_px,
        sigma_floor_norm=cfg.sigma_floor_norm,
    )
    res_pos = np.maximum(residual, 0.0).astype(np.float32)
    t_bg_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    branch_a, sat_excl_mask = _extract_saturated_candidates(
        img_norm, res_pos, sigma_map, sat_norm, cfg
    )
    t_sat_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    branch_b, bridge_rejected = _extract_dog_candidates(
        residual, res_pos, sigma_map, sat_excl_mask, cfg
    )
    t_dog_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    merged = branch_a + branch_b
    scored, rejected_hot = _measure_candidates_batch(
        res_pos, residual, sigma_map, merged, cfg
    )
    t_score_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    if min_dist_px is not None:
        r_min_eff = float(min_dist_px)
    elif cfg.enable_adaptive_nms:
        scale_factor = max(1.0, float(max(height, width)) / 800.0)
        r_min_eff = max(2.5, float(cfg.nms_min_radius_px) * scale_factor)
    else:
        r_min_eff = float(cfg.fixed_nms_radius_px)

    if r_min_eff == 0.0 and min_dist_px is not None:
        kept_all = sorted(scored, key=lambda c: float(c["ranking_score"]), reverse=True)
        supp_records: list[dict[str, Any]] = []
        close_pairs: list[dict[str, Any]] = []
    else:
        kept_all, supp_records, close_pairs = _adaptive_nms_candidates(
            scored, res_pos, sat_excl_mask, r_min_eff=r_min_eff, cfg=cfg
        )

    final_kept = kept_all[: int(max_candidates)]
    t_nms_ms = (time.perf_counter() - t0) * 1000.0

    if final_kept:
        stars_xyf = np.array(
            [[c["x_px"], c["y_px"], c["ranking_score"]] for c in final_kept],
            dtype=np.float32,
        )
    else:
        stars_xyf = np.empty((0, 3), dtype=np.float32)

    p995 = float(np.percentile(res_pos, 99.5))
    disp_max = max(p995, float(np.max(sigma_map)) * 6.0, 1e-4)
    preprocessed = np.clip(np.round((res_pos / disp_max) * 255.0), 0.0, 255.0).astype(
        np.uint8
    )

    mask = np.zeros((height, width), dtype=np.uint8)
    for c in final_kept:
        rad_draw = max(2, min(20, round(float(c["r_core_px"]))))
        cv2.circle(
            mask,
            (round(float(c["x_px"])), round(float(c["y_px"]))),
            rad_draw,
            255,
            -1,
        )

    latency_ms = (time.perf_counter() - t_total0) * 1000.0
    return {
        "detector": DETECTOR_NAME,
        "stars_xyf": stars_xyf,
        "preprocessed": preprocessed,
        "mask": mask,
        "latency_ms": float(latency_ms),
        "quality_score": np.array(
            [c["quality_score"] for c in final_kept], dtype=np.float32
        ),
        "aperture_snr": np.array(
            [c["aperture_snr"] for c in final_kept], dtype=np.float32
        ),
        "dog_peak_snr": [c["dog_peak_snr"] for c in final_kept],
        "is_saturated": np.array([c["is_saturated"] for c in final_kept], dtype=bool),
        "is_border_clipped": np.array(
            [c["is_border_clipped"] for c in final_kept], dtype=bool
        ),
        "radii_px": np.array([c["r_core_px"] for c in final_kept], dtype=np.float32),
        "branch": [c["branch"] for c in final_kept],
        "stage_counts": {
            "raw_branch_a": len(branch_a),
            "raw_branch_b_peaks": len(branch_b) + len(bridge_rejected),
            "rejected_dog_bridge": len(bridge_rejected),
            "raw_branch_b": len(branch_b),
            "raw_total": len(merged),
            "rejected_hotpixel": rejected_hot,
            "post_hard_gate": len(scored),
            "post_nms": len(kept_all),
            "post_cap": len(final_kept),
        },
        "stage_timings_ms": {
            "stage1_bg_ms": round(t_bg_ms, 2),
            "stage2a_sat_ms": round(t_sat_ms, 2),
            "stage2b_dog_ms": round(t_dog_ms, 2),
            "stage3_scoring_ms": round(t_score_ms, 2),
            "stage4_nms_ms": round(t_nms_ms, 2),
        },
        "background_stats": {
            "median_bg_norm": round(float(np.median(bg_map)), 6),
            "median_sigma_norm": round(float(np.median(sigma_map)), 6),
        },
        "suppression_diagnostics": {
            "suppressed_count": len(supp_records),
            "preserved_close_pair_count": len(close_pairs),
            "suppressed_records": supp_records,
            "preserved_close_pairs": close_pairs,
        },
        "dog_bridge_diagnostics": {
            "rejected_count": len(bridge_rejected),
            "rejected_records": bridge_rejected,
        },
    }
