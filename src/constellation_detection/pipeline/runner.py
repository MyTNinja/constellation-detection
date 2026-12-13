"""Streamlit-independent core pipeline runner for Constellation Detection."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, overload

import cv2
import numpy as np

from constellation_detection.detection.traditional import (
    CV4Config,
    detect_stars_adaptive_hybrid,
    detect_stars_adaptive_tophat,
    detect_stars_global_threshold,
    detect_stars_multiscale_dog,
)
from constellation_detection.evaluation.diagnostics import compute_star_annulus_snr
from constellation_detection.evaluation.matching import scale_working_stars_to_native
from constellation_detection.image.preprocessing import (
    PreprocessingConfig,
    run_preprocessing_pipeline,
    to_grayscale,
)
from constellation_detection.image.validation import (
    ImageValidationError,
    to_uint8_bgr_or_gray,
    validate_and_load_image,
)

__all__ = [
    "RecognitionConfig",
    "run_analysis",
]

_DETECTOR_ALIASES: dict[str, str] = {
    "cv4": "CV4_AdaptiveHybridStarDetector",
    "adaptive_hybrid": "CV4_AdaptiveHybridStarDetector",
    "cv4_adaptivehybridstardetector": "CV4_AdaptiveHybridStarDetector",
    "cv1": "global_threshold",
    "cv1_globalthreshold": "global_threshold",
    "global_threshold": "global_threshold",
    "cv2": "CV2_AdaptiveTopHat",
    "cv2_adaptivetophat": "CV2_AdaptiveTopHat",
    "adaptive_tophat": "CV2_AdaptiveTopHat",
    "tophat": "CV2_AdaptiveTopHat",
    "cv3": "CV3_MultiScaleDoG",
    "cv3_multiscaledog": "CV3_MultiScaleDoG",
    "multiscale_dog": "CV3_MultiScaleDoG",
    "dog": "CV3_MultiScaleDoG",
    "dl": "dl",
    "pytorch": "dl",
    "starcenterunetmini": "dl",
    "star_center_unet_mini": "dl",
    "hybrid": "hybrid",
    "hybridfusion": "hybrid",
    "hybrid_fusion": "hybrid",
}


def _is_real_int(value: Any) -> bool:
    return not isinstance(value, (bool, np.bool_)) and isinstance(
        value, (int, np.integer)
    )


def _validate_max_candidates(value: Any) -> int:
    if not _is_real_int(value):
        raise TypeError(
            f"max_candidates must be an integer, got {type(value).__name__}."
        )
    iv = int(value)
    if iv <= 0:
        raise ValueError(
            f"max_candidates must be a positive integer, got {value}."
        )
    return iv


@overload
def _validate_min_dist_px(value: Any, *, default: float) -> float: ...


@overload
def _validate_min_dist_px(value: Any, *, default: None) -> float | None: ...


def _validate_min_dist_px(value: Any, *, default: float | None) -> float | None:
    if value is None:
        return default
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(
            f"min_dist_px must be a real number or None, got {type(value).__name__}."
        )
    fv = float(value)
    if not math.isfinite(fv) or fv < 0.0:
        raise ValueError(
            f"min_dist_px must be finite and non-negative, got {value}."
        )
    return fv


@dataclass(frozen=True)
class RecognitionConfig:
    """Configuration for offline geometric constellation recognition."""

    enabled: bool = True
    catalog_dir: str | Path | None = None
    allow_partial_match: bool = True
    min_matched_stars: int = 4
    min_confidence: float = 0.45
    max_candidates: int = 5
    max_quad_stars: int = 25
    match_tolerance_norm: float = 0.06
    constellations: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate recognition parameters."""
        if not isinstance(self.enabled, bool):
            raise TypeError(f"enabled must be bool, got {type(self.enabled).__name__}.")
        if not isinstance(self.allow_partial_match, bool):
            raise TypeError(
                f"allow_partial_match must be bool, got {type(self.allow_partial_match).__name__}."
            )
        if not _is_real_int(self.min_matched_stars) or int(self.min_matched_stars) < 3:
            raise ValueError(
                f"min_matched_stars must be an integer >= 3, got {self.min_matched_stars!r}."
            )
        if isinstance(self.min_confidence, (bool, np.bool_)) or not isinstance(
            self.min_confidence, (int, float, np.integer, np.floating)
        ):
            raise TypeError("min_confidence must be a real number.")
        mc = float(self.min_confidence)
        if not math.isfinite(mc) or mc < 0.0 or mc > 1.0:
            raise ValueError(
                f"min_confidence must lie in [0.0, 1.0], got {self.min_confidence}."
            )
        if not _is_real_int(self.max_candidates) or int(self.max_candidates) < 1:
            raise ValueError(
                f"max_candidates must be >= 1, got {self.max_candidates!r}."
            )
        if not _is_real_int(self.max_quad_stars) or int(self.max_quad_stars) < 4:
            raise ValueError(
                f"max_quad_stars must be >= 4, got {self.max_quad_stars!r}."
            )
        if isinstance(self.match_tolerance_norm, (bool, np.bool_)) or not isinstance(
            self.match_tolerance_norm, (int, float, np.integer, np.floating)
        ):
            raise TypeError("match_tolerance_norm must be a real number.")
        tol = float(self.match_tolerance_norm)
        if not math.isfinite(tol) or tol <= 0.0:
            raise ValueError(
                f"match_tolerance_norm must be finite and positive, got {self.match_tolerance_norm}."
            )
        if self.constellations is not None and (
            not isinstance(self.constellations, tuple)
            or any(
                not isinstance(c, str) or not c.strip() for c in self.constellations
            )
        ):
            raise ValueError(
                "constellations must be None or a tuple of non-empty strings."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-friendly dictionary."""
        out = asdict(self)
        if self.catalog_dir is not None:
            out["catalog_dir"] = str(self.catalog_dir)
        if self.constellations is not None:
            out["constellations"] = list(self.constellations)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RecognitionConfig:
        """Construct ``RecognitionConfig`` from a mapping, rejecting unknown keys."""
        if not isinstance(data, Mapping):
            raise TypeError(
                f"Expected mapping for RecognitionConfig, got {type(data).__name__}."
            )
        valid_fields = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(data.keys()) - valid_fields)
        if unknown:
            raise ValueError(f"Unknown RecognitionConfig field(s): {unknown}.")

        kwargs = dict(data)
        if "constellations" in kwargs and isinstance(kwargs["constellations"], list):
            kwargs["constellations"] = tuple(str(c) for c in kwargs["constellations"])
        return cls(**kwargs)


def _normalize_detection_method(detection_method: str) -> str:
    if not isinstance(detection_method, str) or not detection_method.strip():
        raise ValueError(
            f"detection_method must be a non-empty string, got {detection_method!r}."
        )
    key = detection_method.strip().lower()
    canonical = _DETECTOR_ALIASES.get(key)
    if canonical is None:
        supported = [
            "CV4_AdaptiveHybridStarDetector",
            "global_threshold",
            "CV2_AdaptiveTopHat",
            "CV3_MultiScaleDoG",
            "dl",
            "hybrid",
        ]
        raise ValueError(
            f"Unsupported detection_method {detection_method!r}. "
            f"Supported methods: {supported}."
        )
    return canonical


def _coerce_preprocessing_config(
    cfg: PreprocessingConfig | Mapping[str, Any] | None,
) -> PreprocessingConfig:
    if cfg is None:
        return PreprocessingConfig()
    if isinstance(cfg, PreprocessingConfig):
        return cfg
    return PreprocessingConfig.from_dict(cfg)


def _coerce_recognition_config(
    cfg: RecognitionConfig | Mapping[str, Any] | None,
) -> RecognitionConfig:
    if cfg is None:
        return RecognitionConfig()
    if isinstance(cfg, RecognitionConfig):
        return cfg
    return RecognitionConfig.from_dict(cfg)


def _run_cv1_cv2_cv3(
    method: str,
    detector_input: np.ndarray,
    detector_params: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    params = dict(detector_params or {})
    allowed = {"min_dist_px", "max_candidates"}
    unknown = sorted(set(params.keys()) - allowed)
    if unknown:
        raise ValueError(
            f"Unsupported detector_params for {method}: {unknown}."
        )
    min_dist_px = _validate_min_dist_px(params.get("min_dist_px"), default=10.0)
    max_candidates = _validate_max_candidates(params.get("max_candidates", 250))

    u8_input = to_uint8_bgr_or_gray(detector_input)
    if method == "global_threshold":
        raw_res = detect_stars_global_threshold(
            u8_input,
            min_dist_px=min_dist_px,
            max_candidates=max_candidates,
        )
    elif method == "CV2_AdaptiveTopHat":
        raw_res = detect_stars_adaptive_tophat(
            u8_input,
            min_dist_px=min_dist_px,
            max_candidates=max_candidates,
        )
    else:
        raw_res = detect_stars_multiscale_dog(
            u8_input,
            min_dist_px=min_dist_px,
            max_candidates=max_candidates,
        )
    used_params = {"min_dist_px": min_dist_px, "max_candidates": max_candidates}
    return raw_res, used_params


def _run_cv4(
    detector_input: np.ndarray,
    detector_params: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    params = dict(detector_params or {})
    cv4_fields = set(CV4Config.__dataclass_fields__.keys())
    allowed = {"min_dist_px", "max_candidates", "config"} | cv4_fields
    unknown = sorted(set(params.keys()) - allowed)
    if unknown:
        raise ValueError(
            f"Unsupported detector_params for CV4_AdaptiveHybridStarDetector: {unknown}."
        )

    min_dist_px = _validate_min_dist_px(params.pop("min_dist_px", None), default=None)
    max_candidates = _validate_max_candidates(params.pop("max_candidates", 500))
    cfg_raw = params.pop("config", None)

    if cfg_raw is None:
        cfg = CV4Config(**params)
    elif isinstance(cfg_raw, CV4Config):
        if params:
            merged = cfg_raw.to_dict()
            merged.update(params)
            cfg = CV4Config(**merged)
        else:
            cfg = cfg_raw
    elif isinstance(cfg_raw, Mapping):
        unknown_cfg = sorted(set(cfg_raw.keys()) - cv4_fields)
        if unknown_cfg:
            raise ValueError(f"Unsupported CV4Config field(s): {unknown_cfg}.")
        merged = dict(cfg_raw)
        merged.update(params)
        cfg = CV4Config(**merged)
    else:
        raise TypeError(
            f"CV4 config must be CV4Config, Mapping, or None, got {type(cfg_raw).__name__}."
        )

    cv4_input = detector_input
    if cfg.input_max_value is None and np.issubdtype(detector_input.dtype, np.floating):
        min_v = float(np.min(detector_input))
        max_v = float(np.max(detector_input))
        if min_v < 0.0 or max_v > 1.0:
            if min_v >= -1e-5 and max_v <= 1.0 + 1e-5:
                cv4_input = np.clip(detector_input, 0.0, 1.0)
            else:
                cv4_input = to_uint8_bgr_or_gray(detector_input)

    raw_res = detect_stars_adaptive_hybrid(
        cv4_input,
        min_dist_px=min_dist_px,
        max_candidates=max_candidates,
        config=cfg,
    )
    used_params = {
        "min_dist_px": min_dist_px,
        "max_candidates": max_candidates,
        "config": cfg.to_dict(),
    }
    return raw_res, used_params


def _run_dl_detector(
    detector_input: np.ndarray,
    dl_checkpoint_path: str | Path | None,
    detector_params: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Lazily invoke M2 safe PyTorch DL detector without importing torch at module load."""
    ckpt_str = str(dl_checkpoint_path) if dl_checkpoint_path is not None else None
    try:
        from constellation_detection.detection.dl import (
            detect_stars_dl_safe,
            get_dl_checkpoint_status,
        )
    except ImportError:
        reason = (
            "No trained PyTorch checkpoint available "
            "(safe DL inference wrapper not yet installed; M2 pending)."
            if dl_checkpoint_path is None or not Path(dl_checkpoint_path).is_file()
            else "Safe PyTorch DL checkpoint inference wrapper (detect_stars_dl_safe) is not installed yet (M2 pending)."
        )
        return {
            "detector": "dl",
            "available": False,
            "unavailable_reason": reason,
            "checkpoint_status": {
                "available": False,
                "checkpoint_path": ckpt_str,
                "model_name": "star_center_unet_mini",
                "reason": reason,
                "verified_sha256": None,
            },
            "stars_xyf": np.empty((0, 3), dtype=np.float32),
            "latency_ms": 0.0,
            "params": dict(detector_params or {}),
            "extra": {},
        }

    ckpt_status = get_dl_checkpoint_status(dl_checkpoint_path)
    dl_kwargs = dict(detector_params or {})
    dl_out = detect_stars_dl_safe(
        detector_input,
        checkpoint_path=dl_checkpoint_path,
        **dl_kwargs,
    )
    available = bool(dl_out.get("available", ckpt_status.get("available", False)))
    stars_raw = dl_out.get("stars_xyf", np.empty((0, 3), dtype=np.float32))
    stars_xyf = (
        np.asarray(stars_raw, dtype=np.float32).reshape((-1, 3))
        if np.asarray(stars_raw).size > 0
        else np.empty((0, 3), dtype=np.float32)
    )
    reason = None if available else str(
        dl_out.get("reason")
        or ckpt_status.get("reason")
        or "PyTorch DL checkpoint unavailable."
    )
    return {
        "detector": str(dl_out.get("detector", "dl")),
        "available": available,
        "unavailable_reason": reason,
        "checkpoint_status": ckpt_status,
        "stars_xyf": stars_xyf,
        "latency_ms": float(dl_out.get("latency_ms", 0.0)),
        "params": dl_kwargs,
        "extra": {
            k: v
            for k, v in dl_out.items()
            if k
            not in {
                "detector",
                "available",
                "reason",
                "stars_xyf",
                "latency_ms",
                "checkpoint_status",
            }
        },
    }


def _dispatch_detector(
    method: str,
    detector_input: np.ndarray,
    *,
    dl_checkpoint_path: str | Path | None = None,
    hybrid_methods: Sequence[str] | None = None,
    detector_params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if method in ("global_threshold", "CV2_AdaptiveTopHat", "CV3_MultiScaleDoG"):
        raw_res, used_params = _run_cv1_cv2_cv3(method, detector_input, detector_params)
        return {
            "detector": str(raw_res["detector"]),
            "available": True,
            "unavailable_reason": None,
            "checkpoint_status": None,
            "stars_xyf": np.asarray(raw_res["stars_xyf"], dtype=np.float32),
            "latency_ms": float(raw_res.get("latency_ms", 0.0)),
            "params": used_params,
            "raw_result": raw_res,
            "extra": {},
        }

    if method == "CV4_AdaptiveHybridStarDetector":
        raw_res, used_params = _run_cv4(detector_input, detector_params)
        return {
            "detector": str(raw_res["detector"]),
            "available": True,
            "unavailable_reason": None,
            "checkpoint_status": None,
            "stars_xyf": np.asarray(raw_res["stars_xyf"], dtype=np.float32),
            "latency_ms": float(raw_res.get("latency_ms", 0.0)),
            "params": used_params,
            "raw_result": raw_res,
            "extra": {
                "stage_counts": raw_res.get("stage_counts"),
                "background_stats": raw_res.get("background_stats"),
            },
        }

    if method == "dl":
        return _run_dl_detector(detector_input, dl_checkpoint_path, detector_params)

    # Hybrid fusion
    try:
        from constellation_detection.detection.hybrid import fuse_detections
    except ImportError:
        return {
            "detector": "hybrid",
            "available": False,
            "unavailable_reason": "Hybrid fusion module (constellation_detection.detection.hybrid) is not installed yet (M2 pending).",
            "checkpoint_status": None,
            "stars_xyf": np.empty((0, 3), dtype=np.float32),
            "latency_ms": 0.0,
            "params": {"hybrid_methods": list(hybrid_methods) if hybrid_methods else None},
            "extra": {},
        }

    raw_methods = (
        tuple(hybrid_methods)
        if hybrid_methods is not None
        else ("CV4_AdaptiveHybridStarDetector", "CV2_AdaptiveTopHat")
    )
    if not raw_methods:
        raise ValueError("hybrid_methods must contain at least one detector method.")

    normalized_components: list[str] = []
    for comp in raw_methods:
        canon = _normalize_detection_method(comp)
        if canon == "hybrid":
            raise ValueError("hybrid_methods cannot recursively include 'hybrid'.")
        normalized_components.append(canon)

    component_results: list[dict[str, Any]] = []
    for comp_method in normalized_components:
        comp_res = _dispatch_detector(
            comp_method,
            detector_input,
            dl_checkpoint_path=dl_checkpoint_path,
            hybrid_methods=None,
            detector_params=None,
        )
        component_results.append(comp_res)

    fusion_kwargs: dict[str, Any] = {}
    if detector_params:
        allowed_fusion = {"match_radius_px", "min_dist_px", "max_candidates"}
        unknown_fusion = sorted(set(detector_params.keys()) - allowed_fusion)
        if unknown_fusion:
            raise ValueError(
                f"Unsupported detector_params for hybrid fusion: {unknown_fusion}."
            )
        fusion_kwargs = dict(detector_params)

    fused = fuse_detections(component_results, **fusion_kwargs)
    available = bool(fused.get("available", True))
    stars_raw = fused.get("stars_xyf", np.empty((0, 3), dtype=np.float32))
    stars_xyf = (
        np.asarray(stars_raw, dtype=np.float32).reshape((-1, 3))
        if np.asarray(stars_raw).size > 0
        else np.empty((0, 3), dtype=np.float32)
    )
    reason = None if available else str(
        fused.get("reason")
        or fused.get("unavailable_reason")
        or "Hybrid fusion unavailable because a requested component detector is unavailable."
    )
    return {
        "detector": str(fused.get("detector", "hybrid")),
        "available": available,
        "unavailable_reason": reason,
        "checkpoint_status": fused.get("checkpoint_status"),
        "stars_xyf": stars_xyf,
        "latency_ms": float(fused.get("latency_ms", 0.0)),
        "params": {
            "hybrid_methods": normalized_components,
            **fusion_kwargs,
        },
        "extra": {
            "component_methods": normalized_components,
            **{
                k: v
                for k, v in fused.items()
                if k
                not in {
                    "detector",
                    "available",
                    "reason",
                    "unavailable_reason",
                    "stars_xyf",
                    "latency_ms",
                    "checkpoint_status",
                }
            },
        },
    }


def _build_per_star_records(
    stars_xyf: np.ndarray,
    stars_xyf_native: np.ndarray,
    raw_result: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    n = len(stars_xyf)
    if n == 0:
        return []

    raw = raw_result or {}
    ap_snr = raw.get("aperture_snr")
    q_score = raw.get("quality_score")
    is_sat = raw.get("is_saturated")
    is_bclip = raw.get("is_border_clipped")
    radii = raw.get("radii_px")
    branches = raw.get("branch")

    records: list[dict[str, Any]] = []
    for i in range(n):
        records.append(
            {
                "star_id": int(i),
                "rank": int(i + 1),
                "x_px": float(stars_xyf[i, 0]),
                "y_px": float(stars_xyf[i, 1]),
                "x_native_px": float(stars_xyf_native[i, 0]),
                "y_native_px": float(stars_xyf_native[i, 1]),
                "flux_score": float(stars_xyf[i, 2]),
                "aperture_snr": float(ap_snr[i]) if ap_snr is not None and i < len(ap_snr) else None,
                "quality_score": float(q_score[i]) if q_score is not None and i < len(q_score) else None,
                "is_saturated": bool(is_sat[i]) if is_sat is not None and i < len(is_sat) else None,
                "is_border_clipped": bool(is_bclip[i]) if is_bclip is not None and i < len(is_bclip) else None,
                "radius_px": float(radii[i]) if radii is not None and i < len(radii) else None,
                "branch": str(branches[i]) if branches is not None and i < len(branches) else None,
            }
        )
    return records


def _extract_fallback_geometric_features(
    stars_xyf: np.ndarray,
    image_shape: tuple[int, int],
    max_quad_stars: int,
) -> dict[str, Any]:
    """Compute deterministic detected-star spatial graph preview (not constellation edges)."""
    m = min(len(stars_xyf), int(max_quad_stars))
    diag = max(1.0, math.hypot(float(image_shape[0]), float(image_shape[1])))
    edges: list[tuple[int, int, float]] = []

    if m >= 2:
        pts = stars_xyf[:m, :2].astype(np.float64)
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

    return {
        "star_count_used": m,
        "num_quads": math.comb(m, 4) if m >= 4 else 0,
        "num_triangles": math.comb(m, 3) if m >= 3 else 0,
        "graph_edges": edges,
        "descriptors_summary": {
            "source": "detected_star_spatial_graph_preview",
            "norm_scale_diag_px": round(diag, 2),
            "edge_count": len(edges),
        },
    }


def _run_features_and_recognition(
    stars_xyf: np.ndarray,
    working_shape: tuple[int, int],
    rec_cfg: RecognitionConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute geometric features and lazily invoke M3 catalog + recognizer."""
    try:
        from constellation_detection.recognition import extract_geometric_features

        geometric_features = extract_geometric_features(
            stars_xyf,
            image_shape=working_shape,
            max_stars=rec_cfg.max_quad_stars,
        )
    except (ImportError, AttributeError):
        geometric_features = _extract_fallback_geometric_features(
            stars_xyf,
            image_shape=working_shape,
            max_quad_stars=rec_cfg.max_quad_stars,
        )

    if not rec_cfg.enabled:
        return geometric_features, {
            "status": "disabled",
            "message": "Constellation recognition disabled.",
            "catalog_available": False,
            "best_match": None,
            "candidates": [],
            "matched_star_pairs": [],
            "matched_edges": [],
            "explanation": "Recognition disabled in RecognitionConfig.",
        }

    try:
        from constellation_detection.catalog import (
            CatalogUnavailableError,
            load_offline_catalog,
        )
        from constellation_detection.recognition import recognize_constellation
    except ImportError:
        return geometric_features, {
            "status": "catalog_unavailable",
            "message": "No reliable constellation match found.",
            "catalog_available": False,
            "best_match": None,
            "candidates": [],
            "matched_star_pairs": [],
            "matched_edges": [],
            "explanation": (
                "Offline astronomical catalog and geometric recognizer are not "
                "installed yet (M3 pending)."
            ),
        }

    try:
        catalog = load_offline_catalog(rec_cfg.catalog_dir)
    except (CatalogUnavailableError, FileNotFoundError, ValueError, OSError) as exc:
        return geometric_features, {
            "status": "catalog_unavailable",
            "message": "No reliable constellation match found.",
            "catalog_available": False,
            "best_match": None,
            "candidates": [],
            "matched_star_pairs": [],
            "matched_edges": [],
            "explanation": str(exc),
        }

    rec_out = recognize_constellation(
        stars_xyf,
        image_shape=working_shape,
        config=rec_cfg,
        catalog=catalog,
    )
    status = str(rec_out.get("status", "no_match"))
    message = str(rec_out.get("message") or "No reliable constellation match found.")
    if status in {"no_match", "weak_candidate"} and not rec_out.get("message"):
        message = "No reliable constellation match found."

    if isinstance(rec_out.get("geometric_features"), dict):
        geometric_features = rec_out["geometric_features"]

    matched_edges = [
        (int(u), int(v)) for u, v in rec_out.get("matched_edges", [])
    ]

    return geometric_features, {
        "status": status,
        "message": message,
        "catalog_available": bool(rec_out.get("catalog_available", True)),
        "best_match": rec_out.get("best_match"),
        "candidates": list(rec_out.get("candidates", [])),
        "matched_star_pairs": list(rec_out.get("matched_star_pairs", [])),
        "matched_edges": matched_edges,
        "explanation": str(rec_out.get("explanation", "")),
    }


def _to_rgb_uint8(working_raw: np.ndarray) -> np.ndarray:
    u8 = to_uint8_bgr_or_gray(working_raw)
    if u8.ndim == 2:
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
    if u8.shape[2] == 1:
        return cv2.cvtColor(u8[:, :, 0], cv2.COLOR_GRAY2RGB)
    if u8.shape[2] == 3:
        return cv2.cvtColor(u8, cv2.COLOR_BGR2RGB)
    if u8.shape[2] == 4:
        return cv2.cvtColor(u8, cv2.COLOR_BGRA2RGB)
    raise ValueError(f"Unsupported channel count for RGB conversion: {u8.shape[2]}.")


def _render_overlays(
    working_raw: np.ndarray,
    stars_xyf: np.ndarray,
    per_star: list[dict[str, Any]],
    recognition: dict[str, Any],
) -> dict[str, np.ndarray]:
    base_rgb = _to_rgb_uint8(working_raw)
    height, width = base_rgb.shape[:2]

    det_overlay = base_rgb.copy()
    for idx, star in enumerate(stars_xyf):
        cx = int(np.clip(round(float(star[0])), 0, width - 1))
        cy = int(np.clip(round(float(star[1])), 0, height - 1))
        is_sat = idx < len(per_star) and bool(per_star[idx].get("is_saturated"))
        color = (255, 190, 60) if is_sat else (0, 230, 255)
        cv2.circle(det_overlay, (cx, cy), 6, color, 1, lineType=cv2.LINE_AA)
        if idx < 25:
            cv2.putText(
                det_overlay,
                str(idx + 1),
                (min(width - 18, cx + 6), max(12, cy - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 240, 140),
                1,
                lineType=cv2.LINE_AA,
            )

    const_overlay = base_rgb.copy()
    for star in stars_xyf:
        cx = int(np.clip(round(float(star[0])), 0, width - 1))
        cy = int(np.clip(round(float(star[1])), 0, height - 1))
        cv2.circle(const_overlay, (cx, cy), 3, (130, 165, 205), 1, lineType=cv2.LINE_AA)

    matched_edges = recognition.get("matched_edges") or []
    rec_status = recognition.get("status")
    n_stars = len(stars_xyf)

    if rec_status in {"full_match", "partial_match"} and len(matched_edges) > 0:
        matched_indices: set[int] = set()
        for u, v in matched_edges:
            iu, iv = int(u), int(v)
            if 0 <= iu < n_stars and 0 <= iv < n_stars:
                pt1 = (
                    int(np.clip(round(float(stars_xyf[iu, 0])), 0, width - 1)),
                    int(np.clip(round(float(stars_xyf[iu, 1])), 0, height - 1)),
                )
                pt2 = (
                    int(np.clip(round(float(stars_xyf[iv, 0])), 0, width - 1)),
                    int(np.clip(round(float(stars_xyf[iv, 1])), 0, height - 1)),
                )
                cv2.line(const_overlay, pt1, pt2, (80, 200, 255), 2, lineType=cv2.LINE_AA)
                matched_indices.add(iu)
                matched_indices.add(iv)

        for idx in matched_indices:
            pt = (
                int(np.clip(round(float(stars_xyf[idx, 0])), 0, width - 1)),
                int(np.clip(round(float(stars_xyf[idx, 1])), 0, height - 1)),
            )
            cv2.circle(const_overlay, pt, 7, (255, 215, 0), 2, lineType=cv2.LINE_AA)

        best = recognition.get("best_match") or {}
        label = str(best.get("name") or best.get("iau_code") or rec_status)
        conf = best.get("confidence")
        badge = f"{label} ({float(conf):.2f})" if conf is not None else label
        cv2.putText(
            const_overlay,
            badge,
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 215, 0),
            2,
            lineType=cv2.LINE_AA,
        )
    else:
        caption = str(recognition.get("message") or "No reliable constellation match found.")
        cv2.putText(
            const_overlay,
            caption[:64],
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 210, 225),
            1,
            lineType=cv2.LINE_AA,
        )

    return {
        "detection_overlay_rgb": det_overlay,
        "constellation_overlay_rgb": const_overlay,
    }


def _build_validation_error_result(
    exc: ImageValidationError,
    canonical_method: str,
    pre_cfg: PreprocessingConfig,
    t_val_ms: float,
    t_total_ms: float,
) -> dict[str, Any]:
    empty_xyf = np.empty((0, 3), dtype=np.float32)
    empty_img = np.zeros((16, 16), dtype=np.uint8)
    empty_rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    return {
        "status": "error",
        "error": {
            "type": type(exc).__name__,
            "reason_code": exc.reason_code,
            "message": str(exc),
            "details": exc.details,
        },
        "image_metadata": {
            "source_path": None,
            "format": None,
            "file_size_bytes": None,
            "native_shape": [0, 0, 0],
            "working_shape": [0, 0],
            "scale_x": 0.0,
            "scale_y": 0.0,
            "coordinate_frame": "opencv_top_left_px",
        },
        "preprocessing": {
            "config": pre_cfg.to_dict(),
            "intermediates": {},
            "final_gray_uint8": empty_img,
        },
        "detections": {
            "stars_xyf": empty_xyf,
            "stars_xyf_native": empty_xyf.copy(),
            "count": 0,
            "top30_snr": 0.0,
            "per_star": [],
        },
        "detector_metadata": {
            "method": canonical_method,
            "available": False,
            "unavailable_reason": str(exc),
            "checkpoint_status": None,
            "params": {},
            "extra": {},
        },
        "geometric_features": {
            "star_count_used": 0,
            "num_quads": 0,
            "num_triangles": 0,
            "graph_edges": [],
            "descriptors_summary": {},
        },
        "recognition": {
            "status": "no_match",
            "message": "No reliable constellation match found.",
            "catalog_available": False,
            "best_match": None,
            "candidates": [],
            "matched_star_pairs": [],
            "matched_edges": [],
            "explanation": str(exc),
        },
        "timings_ms": {
            "validation": round(t_val_ms, 3),
            "preprocessing": 0.0,
            "detection": 0.0,
            "features_and_recognition": 0.0,
            "visualization": 0.0,
            "total": round(t_total_ms, 3),
        },
        "visualizations": {
            "detection_overlay_rgb": empty_rgb,
            "constellation_overlay_rgb": empty_rgb.copy(),
        },
    }


def run_analysis(
    image: str | os.PathLike[str] | np.ndarray | bytes | bytearray | memoryview,
    detection_method: str = "CV4_AdaptiveHybridStarDetector",
    preprocessing_config: PreprocessingConfig | Mapping[str, Any] | None = None,
    recognition_config: RecognitionConfig | Mapping[str, Any] | None = None,
    *,
    dl_checkpoint_path: str | Path | None = None,
    hybrid_methods: Sequence[str] | None = None,
    detector_params: Mapping[str, Any] | None = None,
    raise_on_validation_error: bool = True,
) -> dict[str, Any]:
    """Run the Streamlit-independent star detection and constellation recognition pipeline.

    Coordinate conventions (`ADR-011`):
        - Top-left ``(0, 0)``, ``+x`` rightward, ``+y`` downward.
        - ``stars_xyf`` stores detections at working resolution; ``stars_xyf_native``
          scales them back to native resolution via ``scale_working_stars_to_native``.

    Validation behavior:
        - When ``raise_on_validation_error=True`` (default), invalid/corrupt inputs
          raise ``ImageValidationError`` (a subclass of ``ValueError``).
        - When ``raise_on_validation_error=False``, validation errors return a
          structured dictionary with ``status="error"`` and an ``"error"`` summary.
    """
    t_total0 = time.perf_counter()

    canonical_method = _normalize_detection_method(detection_method)
    pre_cfg = _coerce_preprocessing_config(preprocessing_config)
    rec_cfg = _coerce_recognition_config(recognition_config)

    t_val0 = time.perf_counter()
    try:
        validated = validate_and_load_image(image)
    except ImageValidationError as exc:
        t_val_ms = (time.perf_counter() - t_val0) * 1000.0
        if raise_on_validation_error:
            raise
        t_total_ms = (time.perf_counter() - t_total0) * 1000.0
        return _build_validation_error_result(
            exc,
            canonical_method=canonical_method,
            pre_cfg=pre_cfg,
            t_val_ms=t_val_ms,
            t_total_ms=t_total_ms,
        )
    t_val_ms = (time.perf_counter() - t_val0) * 1000.0

    t_pre0 = time.perf_counter()
    pre_out = run_preprocessing_pipeline(validated.array, pre_cfg)
    t_pre_ms = (time.perf_counter() - t_pre0) * 1000.0

    working_raw = pre_out["working_raw"]
    native_h, native_w, native_c = validated.native_shape
    working_h, working_w = int(working_raw.shape[0]), int(working_raw.shape[1])
    scale_x = float(working_w) / float(native_w)
    scale_y = float(working_h) / float(native_h)

    active_filters = pre_cfg.has_active_filters()
    if active_filters:
        detector_input = pre_out["final_gray_uint8"]
        detector_input_source = "preprocessed_final_gray_uint8"
    else:
        detector_input = working_raw
        detector_input_source = "working_raw"

    t_det0 = time.perf_counter()
    det_res = _dispatch_detector(
        canonical_method,
        detector_input,
        dl_checkpoint_path=dl_checkpoint_path,
        hybrid_methods=hybrid_methods,
        detector_params=detector_params,
    )
    t_det_ms = (time.perf_counter() - t_det0) * 1000.0

    stars_xyf = np.asarray(det_res["stars_xyf"], dtype=np.float32)
    if stars_xyf.size == 0:
        stars_xyf = np.empty((0, 3), dtype=np.float32)
    else:
        stars_xyf = stars_xyf.reshape((-1, 3))

    stars_xyf_native = scale_working_stars_to_native(
        stars_xyf,
        working_shape=(working_h, working_w),
        native_shape=(native_h, native_w),
    )

    snr_gray = to_grayscale(to_uint8_bgr_or_gray(detector_input))
    top30_snr = (
        compute_star_annulus_snr(snr_gray, stars_xyf, top_k=30)
        if len(stars_xyf) > 0
        else 0.0
    )
    per_star = _build_per_star_records(
        stars_xyf,
        stars_xyf_native,
        det_res.get("raw_result"),
    )

    t_rec0 = time.perf_counter()
    geometric_features, recognition = _run_features_and_recognition(
        stars_xyf,
        working_shape=(working_h, working_w),
        rec_cfg=rec_cfg,
    )
    t_rec_ms = (time.perf_counter() - t_rec0) * 1000.0

    t_vis0 = time.perf_counter()
    visualizations = _render_overlays(
        working_raw,
        stars_xyf,
        per_star,
        recognition,
    )
    t_vis_ms = (time.perf_counter() - t_vis0) * 1000.0

    t_total_ms = (time.perf_counter() - t_total0) * 1000.0

    detector_available = bool(det_res["available"])
    top_status = "ok" if detector_available else "detector_unavailable"

    extra_meta = dict(det_res.get("extra") or {})
    extra_meta["detector_input_source"] = detector_input_source

    return {
        "status": top_status,
        "image_metadata": {
            "source_path": validated.source_path,
            "format": validated.image_format,
            "file_size_bytes": validated.file_size_bytes,
            "native_shape": [native_h, native_w, native_c],
            "working_shape": [working_h, working_w],
            "scale_x": scale_x,
            "scale_y": scale_y,
            "coordinate_frame": "opencv_top_left_px",
        },
        "preprocessing": {
            "config": pre_out["config"],
            "intermediates": pre_out["intermediates"],
            "final_gray_uint8": pre_out["final_gray_uint8"],
        },
        "detections": {
            "stars_xyf": stars_xyf,
            "stars_xyf_native": stars_xyf_native,
            "count": len(stars_xyf),
            "top30_snr": float(top30_snr),
            "per_star": per_star,
        },
        "detector_metadata": {
            "method": canonical_method,
            "available": detector_available,
            "unavailable_reason": det_res.get("unavailable_reason"),
            "checkpoint_status": det_res.get("checkpoint_status"),
            "params": det_res.get("params", {}),
            "extra": extra_meta,
        },
        "geometric_features": geometric_features,
        "recognition": recognition,
        "timings_ms": {
            "validation": round(t_val_ms, 3),
            "preprocessing": round(t_pre_ms, 3),
            "detection": round(t_det_ms, 3),
            "features_and_recognition": round(t_rec_ms, 3),
            "visualization": round(t_vis_ms, 3),
            "total": round(t_total_ms, 3),
        },
        "visualizations": visualizations,
    }
