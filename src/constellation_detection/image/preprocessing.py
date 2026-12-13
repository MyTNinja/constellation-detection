"""Image preprocessing utilities for star and constellation detection."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np

from constellation_detection.image.validation import to_uint8_bgr_or_gray

__all__ = [
    "PreprocessingConfig",
    "apply_gaussian_blur",
    "preprocess_image",
    "run_preprocessing_pipeline",
    "to_grayscale",
]

_VALID_BG_MODES = frozenset({"none", "tophat", "median_mesh"})
_VALID_THRESH_MODES = frozenset({"none", "global", "adaptive"})
_VALID_MORPH_OPS = frozenset({"none", "open", "close", "dilate", "erode"})
_VALID_NORM_MODES = frozenset({"none", "minmax_uint8", "percentile_float"})


def _is_real_int(value: Any) -> bool:
    return not isinstance(value, (bool, np.bool_)) and isinstance(
        value, (int, np.integer)
    )


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration for the configurable Preprocessing Laboratory pipeline."""

    target_max_dim: int | None = 800
    grayscale: bool = True
    gaussian_blur_ksize: int = 0  # 0 disables; odd >=3 enables
    gaussian_sigma: float = 0.0
    median_ksize: int = 0  # 0 disables; odd >=3 enables
    clahe_enabled: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    background_subtraction: str = "none"  # "none" | "tophat" | "median_mesh"
    background_kernel_size: int = 19
    threshold_mode: str = "none"  # "none" | "global" | "adaptive"
    threshold_value: int = 127
    morph_op: str = "none"  # "none" | "open" | "close" | "dilate" | "erode"
    morph_kernel_size: int = 3
    normalize_mode: str = "minmax_uint8"  # "none" | "minmax_uint8" | "percentile_float"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate all preprocessing parameters."""
        if self.target_max_dim is not None and (
            not _is_real_int(self.target_max_dim) or int(self.target_max_dim) <= 0
        ):
            raise ValueError(
                f"target_max_dim must be None or a positive int, got {self.target_max_dim!r}."
            )

        if not isinstance(self.grayscale, bool):
            raise TypeError(f"grayscale must be bool, got {type(self.grayscale).__name__}.")

        if not _is_real_int(self.gaussian_blur_ksize):
            raise TypeError("gaussian_blur_ksize must be an integer.")
        gb = int(self.gaussian_blur_ksize)
        if gb != 0 and (gb < 3 or gb % 2 == 0):
            raise ValueError(
                f"gaussian_blur_ksize must be 0 or an odd integer >= 3, got {gb}."
            )

        if isinstance(self.gaussian_sigma, (bool, np.bool_)) or not isinstance(
            self.gaussian_sigma, (int, float, np.integer, np.floating)
        ):
            raise TypeError("gaussian_sigma must be a real number.")
        gs = float(self.gaussian_sigma)
        if not np.isfinite(gs) or gs < 0.0:
            raise ValueError(
                f"gaussian_sigma must be finite and non-negative, got {self.gaussian_sigma}."
            )

        if not _is_real_int(self.median_ksize):
            raise TypeError("median_ksize must be an integer.")
        mk = int(self.median_ksize)
        if mk != 0 and (mk < 3 or mk % 2 == 0):
            raise ValueError(
                f"median_ksize must be 0 or an odd integer >= 3, got {mk}."
            )

        if not isinstance(self.clahe_enabled, bool):
            raise TypeError(
                f"clahe_enabled must be bool, got {type(self.clahe_enabled).__name__}."
            )

        if isinstance(self.clahe_clip_limit, (bool, np.bool_)) or not isinstance(
            self.clahe_clip_limit, (int, float, np.integer, np.floating)
        ):
            raise TypeError("clahe_clip_limit must be a real number.")
        clip = float(self.clahe_clip_limit)
        if not np.isfinite(clip) or clip <= 0.0:
            raise ValueError(
                f"clahe_clip_limit must be finite and positive, got {self.clahe_clip_limit}."
            )

        if (
            not isinstance(self.clahe_tile_grid_size, tuple)
            or len(self.clahe_tile_grid_size) != 2
            or any(
                not _is_real_int(v) or int(v) < 1
                for v in self.clahe_tile_grid_size
            )
        ):
            raise ValueError(
                f"clahe_tile_grid_size must be a 2-tuple of positive ints, got {self.clahe_tile_grid_size!r}."
            )

        if self.background_subtraction not in _VALID_BG_MODES:
            raise ValueError(
                f"background_subtraction must be one of {sorted(_VALID_BG_MODES)}, "
                f"got {self.background_subtraction!r}."
            )

        if not _is_real_int(self.background_kernel_size):
            raise TypeError("background_kernel_size must be an integer.")
        bk = int(self.background_kernel_size)
        if bk < 3 or bk % 2 == 0:
            raise ValueError(
                f"background_kernel_size must be an odd integer >= 3, got {bk}."
            )

        if self.threshold_mode not in _VALID_THRESH_MODES:
            raise ValueError(
                f"threshold_mode must be one of {sorted(_VALID_THRESH_MODES)}, "
                f"got {self.threshold_mode!r}."
            )

        if not _is_real_int(self.threshold_value):
            raise TypeError("threshold_value must be an integer.")
        tv = int(self.threshold_value)
        if tv < 0 or tv > 255:
            raise ValueError(f"threshold_value must be in [0, 255], got {tv}.")

        if self.morph_op not in _VALID_MORPH_OPS:
            raise ValueError(
                f"morph_op must be one of {sorted(_VALID_MORPH_OPS)}, got {self.morph_op!r}."
            )

        if not _is_real_int(self.morph_kernel_size):
            raise TypeError("morph_kernel_size must be an integer.")
        mork = int(self.morph_kernel_size)
        if mork < 3 or mork % 2 == 0:
            raise ValueError(
                f"morph_kernel_size must be an odd integer >= 3, got {mork}."
            )

        if self.normalize_mode not in _VALID_NORM_MODES:
            raise ValueError(
                f"normalize_mode must be one of {sorted(_VALID_NORM_MODES)}, "
                f"got {self.normalize_mode!r}."
            )

    def has_active_filters(self) -> bool:
        """Return ``True`` if any optional filtering/threshold/enhancement stage is enabled."""
        return bool(
            self.gaussian_blur_ksize > 0
            or self.median_ksize > 0
            or self.clahe_enabled
            or self.background_subtraction != "none"
            or self.threshold_mode != "none"
            or self.morph_op != "none"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-friendly dictionary."""
        out = asdict(self)
        out["clahe_tile_grid_size"] = list(self.clahe_tile_grid_size)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PreprocessingConfig:
        """Construct ``PreprocessingConfig`` from a mapping, rejecting unknown keys."""
        if not isinstance(data, Mapping):
            raise TypeError(
                f"Expected mapping for PreprocessingConfig, got {type(data).__name__}."
            )
        valid_fields = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(data.keys()) - valid_fields)
        if unknown:
            raise ValueError(f"Unknown PreprocessingConfig field(s): {unknown}.")

        kwargs = dict(data)
        if "clahe_tile_grid_size" in kwargs and isinstance(
            kwargs["clahe_tile_grid_size"], list
        ):
            kwargs["clahe_tile_grid_size"] = tuple(
                int(x) for x in kwargs["clahe_tile_grid_size"]
            )
        return cls(**kwargs)


def _validate_image_array(image: np.ndarray) -> None:
    """Validate that the input is a non-empty 2D or 3D NumPy array."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected image to be a numpy.ndarray, got {type(image).__name__}.")

    if image.ndim not in (2, 3):
        raise ValueError(
            f"Expected 2D (H, W) or 3D (H, W, C) image array, got {image.ndim}D array "
            f"with shape {image.shape}."
        )

    if image.size == 0 or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError(f"Image array must not be empty, got shape {image.shape}.")


def _normalize_kernel_size(kernel_size: int | tuple[int, int]) -> tuple[int, int]:
    """Validate and normalize Gaussian kernel size to a ``(kx, ky)`` pair of odd positive ints."""
    if isinstance(kernel_size, bool):
        raise TypeError("kernel_size must be an int or a 2-tuple of ints, not bool.")

    if isinstance(kernel_size, (int, np.integer)):
        k = int(kernel_size)
        kx, ky = k, k
    elif isinstance(kernel_size, tuple) and len(kernel_size) == 2:
        if any(
            isinstance(v, bool) or not isinstance(v, (int, np.integer))
            for v in kernel_size
        ):
            raise TypeError("kernel_size tuple elements must be integers.")
        kx, ky = int(kernel_size[0]), int(kernel_size[1])
    else:
        raise ValueError(
            f"kernel_size must be an odd positive integer or a 2-tuple of odd positive "
            f"integers, got {kernel_size!r}."
        )

    if kx <= 0 or ky <= 0 or kx % 2 == 0 or ky % 2 == 0:
        raise ValueError(
            f"Gaussian kernel dimensions must be positive odd integers, got ({kx}, {ky})."
        )

    return kx, ky


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR (or BGRA / single-channel 3D) image to a 2D grayscale array.

    If the input image is already a 2D grayscale array, returns a copy of the array.

    Args:
        image: Input image as a NumPy ``ndarray`` of shape ``(H, W)`` or ``(H, W, C)``.
            3-channel images are assumed to follow OpenCV's BGR channel ordering.

    Returns:
        2D grayscale NumPy ``ndarray`` of shape ``(H, W)`` with the same dtype as ``image``.

    Raises:
        TypeError: If ``image`` is not a NumPy ``ndarray``.
        ValueError: If ``image`` is empty, is not 2D or 3D, or has an unsupported
            number of channels.
    """
    _validate_image_array(image)

    if image.ndim == 2:
        return image.copy()

    channels = image.shape[2]
    if channels == 1:
        return image[:, :, 0].copy()
    if channels == 3:
        if image.dtype == np.float64:
            return (
                0.114 * image[:, :, 0]
                + 0.587 * image[:, :, 1]
                + 0.299 * image[:, :, 2]
            ).astype(np.float64, copy=False)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if channels == 4:
        if image.dtype == np.float64:
            return (
                0.114 * image[:, :, 0]
                + 0.587 * image[:, :, 1]
                + 0.299 * image[:, :, 2]
            ).astype(np.float64, copy=False)
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

    raise ValueError(
        f"Unsupported number of channels for grayscale conversion: {channels}. "
        "Expected 1, 3 (BGR), or 4 (BGRA)."
    )


def apply_gaussian_blur(
    image: np.ndarray,
    kernel_size: int | tuple[int, int] = (5, 5),
    sigma_x: float = 0.0,
) -> np.ndarray:
    """Apply Gaussian smoothing to an image.

    Args:
        image: Input 2D ``(H, W)`` or 3D ``(H, W, C)`` NumPy ``ndarray``.
        kernel_size: Gaussian kernel size in pixels, specified either as a single
            positive odd integer ``k`` (for a ``(k, k)`` kernel) or a 2-tuple of
            positive odd integers ``(kx, ky)``. Defaults to ``(5, 5)``.
        sigma_x: Gaussian kernel standard deviation in the X direction. When ``0.0``
            (default), OpenCV computes sigma automatically from ``kernel_size``.

    Returns:
        Smoothed NumPy ``ndarray`` with the same shape and dtype as ``image``.

    Raises:
        TypeError: If ``image`` is not a ``numpy.ndarray``, ``kernel_size`` has an
            invalid type, or ``sigma_x`` is not a real number.
        ValueError: If ``image`` has invalid dimensions, ``kernel_size`` is not
            positive and odd, or ``sigma_x`` is not finite and non-negative.
    """
    _validate_image_array(image)
    kx, ky = _normalize_kernel_size(kernel_size)

    if isinstance(sigma_x, (bool, np.bool_)) or not isinstance(
        sigma_x, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"sigma_x must be a real number, got {type(sigma_x).__name__}.")

    sigma_val = float(sigma_x)
    if not np.isfinite(sigma_val) or sigma_val < 0.0:
        raise ValueError(f"sigma_x must be finite and non-negative, got {sigma_x}.")

    return cv2.GaussianBlur(image, (kx, ky), sigmaX=sigma_val)


def preprocess_image(
    image: np.ndarray,
    kernel_size: int | tuple[int, int] = (5, 5),
    sigma_x: float = 0.0,
) -> np.ndarray:
    """Convert an image to 2D grayscale and apply Gaussian smoothing.

    Args:
        image: Input 2D grayscale or 3D BGR image array.
        kernel_size: Positive odd integer or 2-tuple ``(kx, ky)`` for Gaussian blur.
            Defaults to ``(5, 5)``.
        sigma_x: Gaussian standard deviation along X. Defaults to ``0.0``.

    Returns:
        2D blurred grayscale ``np.ndarray`` of shape ``(H, W)``.
    """
    gray = to_grayscale(image)
    return apply_gaussian_blur(gray, kernel_size=kernel_size, sigma_x=sigma_x)


def _estimate_median_mesh_uint8(gray_u8: np.ndarray, mesh_step_px: int) -> np.ndarray:
    """Estimate smooth sky background on a coarse tile-median grid."""
    height, width = gray_u8.shape
    step = max(8, int(mesh_step_px))
    ny = max(2, min(height, int(np.ceil(height / step))))
    nx = max(2, min(width, int(np.ceil(width / step))))

    y_edges = np.linspace(0, height, ny + 1, dtype=int)
    x_edges = np.linspace(0, width, nx + 1, dtype=int)
    grid = np.zeros((ny, nx), dtype=np.float32)

    for iy in range(ny):
        y0, y1 = int(y_edges[iy]), max(int(y_edges[iy]) + 1, int(y_edges[iy + 1]))
        for ix in range(nx):
            x0, x1 = int(x_edges[ix]), max(int(x_edges[ix]) + 1, int(x_edges[ix + 1]))
            grid[iy, ix] = float(np.median(gray_u8[y0:y1, x0:x1]))

    bg_smooth = cv2.resize(grid, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.clip(np.round(bg_smooth), 0.0, 255.0).astype(np.uint8)


def run_preprocessing_pipeline(
    image: np.ndarray,
    config: PreprocessingConfig | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the configurable Preprocessing Laboratory pipeline, retaining intermediates.

    Does not mutate ``image``. Always returns ``intermediates``, ``final_gray_uint8``
    (2D ``uint8``), and ``working_raw`` (unstretched working-resolution array for
    Phase 1 and CV4 parity).
    """
    _validate_image_array(image)
    if config is None:
        cfg = PreprocessingConfig()
    elif isinstance(config, PreprocessingConfig):
        cfg = config
    else:
        cfg = PreprocessingConfig.from_dict(config)

    native_h, native_w = int(image.shape[0]), int(image.shape[1])

    if cfg.target_max_dim is not None:
        from constellation_detection.evaluation.compare import resize_to_max_dim

        working_raw = resize_to_max_dim(image, max_dim=int(cfg.target_max_dim))
        if (
            np.issubdtype(image.dtype, np.floating)
            and float(np.min(image)) >= 0.0
            and float(np.max(image)) <= 1.0
        ):
            working_raw = np.clip(working_raw, 0.0, 1.0).astype(
                working_raw.dtype, copy=False
            )
    else:
        working_raw = image.copy()

    working_h, working_w = int(working_raw.shape[0]), int(working_raw.shape[1])
    working_u8 = to_uint8_bgr_or_gray(working_raw)

    intermediates: dict[str, np.ndarray] = {
        "working_input": working_raw.copy(),
    }
    if not cfg.grayscale and working_u8.ndim == 3:
        intermediates["color_working"] = working_u8.copy()

    current = to_grayscale(working_u8)
    intermediates["grayscale"] = current.copy()

    if cfg.gaussian_blur_ksize > 0:
        current = apply_gaussian_blur(
            current,
            kernel_size=int(cfg.gaussian_blur_ksize),
            sigma_x=float(cfg.gaussian_sigma),
        )
        intermediates["gaussian_blur"] = current.copy()

    if cfg.median_ksize > 0:
        current = cv2.medianBlur(current, int(cfg.median_ksize))
        intermediates["median_filter"] = current.copy()

    if cfg.clahe_enabled:
        clahe = cv2.createCLAHE(
            clipLimit=float(cfg.clahe_clip_limit),
            tileGridSize=(
                int(cfg.clahe_tile_grid_size[0]),
                int(cfg.clahe_tile_grid_size[1]),
            ),
        )
        current = clahe.apply(current)
        intermediates["clahe"] = current.copy()

    if cfg.background_subtraction == "tophat":
        k_bg = int(cfg.background_kernel_size)
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg, k_bg))
        bg_est = cv2.morphologyEx(current, cv2.MORPH_OPEN, se)
        current = cv2.subtract(current, bg_est)
        intermediates["background_estimate"] = bg_est.copy()
        intermediates["background_subtracted"] = current.copy()
    elif cfg.background_subtraction == "median_mesh":
        bg_est = _estimate_median_mesh_uint8(current, int(cfg.background_kernel_size))
        current = cv2.subtract(current, bg_est)
        intermediates["background_estimate"] = bg_est.copy()
        intermediates["background_subtracted"] = current.copy()

    if cfg.threshold_mode == "global":
        _, current = cv2.threshold(
            current, int(cfg.threshold_value), 255, cv2.THRESH_BINARY
        )
        intermediates["threshold"] = current.copy()
    elif cfg.threshold_mode == "adaptive":
        block_size = max(3, int(cfg.background_kernel_size) | 1)
        current = cv2.adaptiveThreshold(
            current,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            -10.0,
        )
        intermediates["threshold"] = current.copy()

    if cfg.morph_op != "none":
        mk = int(cfg.morph_kernel_size)
        morph_kernel = np.ones((mk, mk), dtype=np.uint8)
        morph_map = {
            "open": cv2.MORPH_OPEN,
            "close": cv2.MORPH_CLOSE,
            "dilate": cv2.MORPH_DILATE,
            "erode": cv2.MORPH_ERODE,
        }
        current = cv2.morphologyEx(current, morph_map[cfg.morph_op], morph_kernel)
        intermediates["morphology"] = current.copy()

    if cfg.normalize_mode == "none":
        norm_arr = current.copy()
        final_gray_uint8 = current.copy()
    elif cfg.normalize_mode == "minmax_uint8":
        c_min = float(np.min(current))
        c_max = float(np.max(current))
        if c_max <= c_min:
            norm_arr = np.zeros(current.shape, dtype=np.uint8)
        else:
            scaled = ((current.astype(np.float32) - c_min) / (c_max - c_min)) * 255.0
            norm_arr = np.clip(np.round(scaled), 0.0, 255.0).astype(np.uint8)
        final_gray_uint8 = norm_arr.copy()
    else:
        arr_f32 = current.astype(np.float32)
        p_lo, p_hi = np.percentile(arr_f32, [1.0, 99.8])
        if float(p_hi) <= float(p_lo):
            norm_arr = np.zeros(current.shape, dtype=np.float32)
        else:
            norm_arr = np.clip(
                (arr_f32 - float(p_lo)) / (float(p_hi) - float(p_lo)),
                0.0,
                1.0,
            ).astype(np.float32)
        final_gray_uint8 = np.clip(np.round(norm_arr * 255.0), 0.0, 255.0).astype(
            np.uint8
        )

    intermediates["normalized"] = norm_arr.copy()

    return {
        "config": cfg.to_dict(),
        "intermediates": intermediates,
        "final_gray_uint8": final_gray_uint8,
        "working_raw": working_raw,
        "native_shape": [native_h, native_w],
        "working_shape": [working_h, working_w],
        "scale_x": float(working_w) / float(native_w),
        "scale_y": float(working_h) / float(native_h),
    }
