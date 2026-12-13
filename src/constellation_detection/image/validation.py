"""Strict image loading and validation for Constellation Detection."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

__all__ = [
    "DEFAULT_MAX_FILE_SIZE_BYTES",
    "DEFAULT_MAX_PIXELS",
    "DEFAULT_MIN_DIM_PX",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "ImageValidationError",
    "ValidatedImage",
    "to_uint8_bgr_or_gray",
    "validate_and_load_image",
]

SUPPORTED_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
)
DEFAULT_MAX_FILE_SIZE_BYTES: int = 50 * 1024 * 1024  # 50 MiB
DEFAULT_MAX_PIXELS: int = 40_000_000  # Safe working ceiling for 8 GB local RAM
DEFAULT_MIN_DIM_PX: int = 16

_SUPPORTED_DTYPES: tuple[np.dtype[Any], ...] = (
    np.dtype(np.uint8),
    np.dtype(np.uint16),
    np.dtype(np.float32),
    np.dtype(np.float64),
)

_EXT_TO_FORMAT: dict[str, str] = {
    ".jpg": "JPG",
    ".jpeg": "JPG",
    ".png": "PNG",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}


class ImageValidationError(ValueError):
    """Raised when an image input fails format, integrity, or resource validation."""

    def __init__(
        self,
        message: str,
        *,
        reason_code: str = "validation_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.reason_code = str(reason_code)
        self.details = dict(details or {})


@dataclass(frozen=True)
class ValidatedImage:
    """Validated image payload with provenance and OpenCV coordinate metadata."""

    array: np.ndarray
    source_path: str | None
    image_format: str
    file_size_bytes: int | None
    native_shape: tuple[int, int, int]
    dtype: str
    coordinate_frame: str = "opencv_top_left_px"

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly metadata summary."""
        return {
            "source_path": self.source_path,
            "format": self.image_format,
            "file_size_bytes": self.file_size_bytes,
            "native_shape": [
                int(self.native_shape[0]),
                int(self.native_shape[1]),
                int(self.native_shape[2]),
            ],
            "dtype": self.dtype,
            "coordinate_frame": self.coordinate_frame,
        }


def _sniff_magic_format(header: bytes) -> str | None:
    """Identify JPEG, PNG, or TIFF format from leading file magic bytes."""
    if len(header) >= 3 and header[:3] == b"\xff\xd8\xff":
        return "JPG"
    if len(header) >= 8 and header[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if len(header) >= 4 and header[:4] in (
        b"II*\x00",
        b"MM\x00*",
        b"II+\x00",
        b"MM\x00+",
    ):
        return "TIFF"
    return None


def _validate_decoded_array(
    arr: np.ndarray,
    *,
    max_pixels: int,
    min_dim_px: int,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Validate array shape, channels, pixel budget, dtype, and numerical finiteness."""
    if not isinstance(arr, np.ndarray):
        raise ImageValidationError(
            f"Expected numpy.ndarray, got {type(arr).__name__}.",
            reason_code="invalid_array_type",
        )

    if arr.ndim not in (2, 3):
        raise ImageValidationError(
            f"Expected 2D (H, W) or 3D (H, W, C) image, got {arr.ndim}D shape {arr.shape}.",
            reason_code="invalid_dimensions",
            details={"ndim": int(arr.ndim), "shape": list(arr.shape)},
        )

    if arr.size == 0 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ImageValidationError(
            f"Image array must not be empty, got shape {arr.shape}.",
            reason_code="empty_array",
        )

    height, width = int(arr.shape[0]), int(arr.shape[1])
    if height < min_dim_px or width < min_dim_px:
        raise ImageValidationError(
            f"Image dimensions ({width}x{height}) are below minimum {min_dim_px}x{min_dim_px} px.",
            reason_code="dimensions_too_small",
            details={"height": height, "width": width, "min_dim_px": int(min_dim_px)},
        )

    pixel_count = height * width
    if pixel_count > max_pixels:
        raise ImageValidationError(
            f"Image pixel count ({pixel_count:,}) exceeds limit ({max_pixels:,}).",
            reason_code="pixel_limit_exceeded",
            details={"pixel_count": pixel_count, "max_pixels": int(max_pixels)},
        )

    if arr.ndim == 2:
        channels = 1
    else:
        channels = int(arr.shape[2])
        if channels not in (1, 3, 4):
            raise ImageValidationError(
                f"Unsupported channel count {channels}; expected 1, 3 (BGR), or 4 (BGRA).",
                reason_code="invalid_channels",
                details={"channels": channels},
            )

    if arr.dtype not in _SUPPORTED_DTYPES:
        raise ImageValidationError(
            f"Unsupported image dtype {arr.dtype}; expected uint8, uint16, float32, or float64.",
            reason_code="unsupported_dtype",
            details={"dtype": str(arr.dtype)},
        )

    if np.issubdtype(arr.dtype, np.floating) and not bool(np.isfinite(arr).all()):
        raise ImageValidationError(
            "Floating-point image contains non-finite NaN or Inf values.",
            reason_code="non_finite_values",
        )

    return arr.copy(), (height, width, channels)


def to_uint8_bgr_or_gray(image: np.ndarray) -> np.ndarray:
    """Return a non-mutated ``uint8`` copy of a validated 2D/3D image array.

    - ``uint8`` inputs are returned as an exact copy.
    - ``uint16`` inputs are scaled cleanly by ``/ 257.0`` into ``[0, 255]``.
    - ``float32`` / ``float64`` inputs in ``[0, 1]`` are scaled by ``* 255.0``;
      inputs in ``[0, 255]`` are rounded and clipped; other finite ranges are
      min-max scaled with a zero-variance guard.
    """
    if not isinstance(image, np.ndarray):
        raise ImageValidationError(
            f"Expected numpy.ndarray, got {type(image).__name__}.",
            reason_code="invalid_array_type",
        )

    if image.dtype == np.uint8:
        return image.copy()

    if image.dtype == np.uint16:
        scaled = np.round(image.astype(np.float32) / 257.0)
        return np.clip(scaled, 0.0, 255.0).astype(np.uint8)

    if image.dtype in (np.float32, np.float64):
        arr = image.astype(np.float64, copy=False)
        if not bool(np.isfinite(arr).all()):
            raise ImageValidationError(
                "Floating-point image contains non-finite NaN or Inf values.",
                reason_code="non_finite_values",
            )
        min_v = float(np.min(arr))
        max_v = float(np.max(arr))
        if min_v >= 0.0 and max_v <= 1.0:
            return np.clip(np.round(arr * 255.0), 0.0, 255.0).astype(np.uint8)
        if min_v >= 0.0 and max_v <= 255.0:
            return np.clip(np.round(arr), 0.0, 255.0).astype(np.uint8)
        if max_v <= min_v:
            return np.zeros(image.shape, dtype=np.uint8)
        norm = (arr - min_v) / (max_v - min_v)
        return np.clip(np.round(norm * 255.0), 0.0, 255.0).astype(np.uint8)

    raise ImageValidationError(
        f"Unsupported image dtype {image.dtype} for uint8 conversion.",
        reason_code="unsupported_dtype",
    )


def validate_and_load_image(
    source: str | os.PathLike[str] | np.ndarray | bytes | bytearray | memoryview,
    *,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    min_dim_px: int = DEFAULT_MIN_DIM_PX,
    allowed_extensions: frozenset[str] | set[str] | tuple[str, ...] = (
        SUPPORTED_IMAGE_EXTENSIONS
    ),
) -> ValidatedImage:
    """Validate and load a night-sky image from path, bytes, or NumPy array.

    The input array or file on disk is never modified; returned ``ValidatedImage.array``
    is always an independent defensive copy in OpenCV top-left ``(0, 0)`` coordinates.
    """
    if max_file_size_bytes <= 0:
        raise ValueError("max_file_size_bytes must be positive.")
    if max_pixels <= 0:
        raise ValueError("max_pixels must be positive.")
    if min_dim_px <= 0:
        raise ValueError("min_dim_px must be positive.")

    norm_exts = frozenset(str(ext).lower() for ext in allowed_extensions)

    if isinstance(source, np.ndarray):
        arr_copy, native_shape = _validate_decoded_array(
            source,
            max_pixels=int(max_pixels),
            min_dim_px=int(min_dim_px),
        )
        return ValidatedImage(
            array=arr_copy,
            source_path=None,
            image_format="ARRAY",
            file_size_bytes=None,
            native_shape=native_shape,
            dtype=str(arr_copy.dtype),
        )

    if isinstance(source, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(source)
        byte_len = len(raw_bytes)
        if byte_len == 0:
            raise ImageValidationError(
                "Image byte buffer is empty (0 bytes).",
                reason_code="empty_bytes",
            )
        if byte_len > int(max_file_size_bytes):
            raise ImageValidationError(
                f"Image buffer size ({byte_len:,} bytes) exceeds limit ({max_file_size_bytes:,} bytes).",
                reason_code="file_too_large",
                details={"file_size_bytes": byte_len, "max_file_size_bytes": int(max_file_size_bytes)},
            )

        magic_fmt = _sniff_magic_format(raw_bytes[:16])
        if magic_fmt is None:
            raise ImageValidationError(
                "Unsupported or corrupt image byte header; expected JPG, PNG, or TIFF.",
                reason_code="invalid_magic_bytes",
            )

        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        decoded = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if decoded is None or decoded.size == 0:
            raise ImageValidationError(
                f"Failed to decode {magic_fmt} image byte buffer.",
                reason_code="decode_failed",
            )

        arr_copy, native_shape = _validate_decoded_array(
            decoded,
            max_pixels=int(max_pixels),
            min_dim_px=int(min_dim_px),
        )
        return ValidatedImage(
            array=arr_copy,
            source_path=None,
            image_format=magic_fmt,
            file_size_bytes=byte_len,
            native_shape=native_shape,
            dtype=str(arr_copy.dtype),
        )

    if isinstance(source, (str, os.PathLike)):
        raw_str = str(source).strip()
        if not raw_str:
            raise ImageValidationError(
                "Image path must not be empty.",
                reason_code="empty_path",
            )

        image_path = Path(source).expanduser()
        if not image_path.exists():
            raise ImageValidationError(
                f"Image file not found: {image_path}",
                reason_code="file_not_found",
                details={"source_path": str(image_path)},
            )
        if not image_path.is_file():
            raise ImageValidationError(
                f"Image path is not a regular file: {image_path}",
                reason_code="not_a_file",
                details={"source_path": str(image_path)},
            )

        ext = image_path.suffix.lower()
        if ext not in norm_exts:
            raise ImageValidationError(
                f"Unsupported image extension {ext!r}; supported extensions: {sorted(norm_exts)}.",
                reason_code="unsupported_extension",
                details={"extension": ext, "allowed_extensions": sorted(norm_exts)},
            )

        file_size = int(image_path.stat().st_size)
        if file_size == 0:
            raise ImageValidationError(
                f"Image file is empty (0 bytes): {image_path}",
                reason_code="empty_file",
                details={"source_path": str(image_path)},
            )
        if file_size > int(max_file_size_bytes):
            raise ImageValidationError(
                f"Image file size ({file_size:,} bytes) exceeds limit ({max_file_size_bytes:,} bytes): {image_path}",
                reason_code="file_too_large",
                details={
                    "source_path": str(image_path),
                    "file_size_bytes": file_size,
                    "max_file_size_bytes": int(max_file_size_bytes),
                },
            )

        with image_path.open("rb") as fh:
            header = fh.read(16)
        magic_fmt = _sniff_magic_format(header)
        expected_fmt = _EXT_TO_FORMAT.get(ext)
        if magic_fmt is None or (expected_fmt is not None and magic_fmt != expected_fmt):
            raise ImageValidationError(
                f"File header does not match expected {expected_fmt or ext} image format: {image_path}",
                reason_code="invalid_magic_bytes",
                details={
                    "source_path": str(image_path),
                    "extension": ext,
                    "detected_header_format": magic_fmt,
                },
            )

        raw_bytes = image_path.read_bytes()
        decoded = (
            cv2.imdecode(
                np.frombuffer(raw_bytes, dtype=np.uint8),
                cv2.IMREAD_UNCHANGED,
            )
            if raw_bytes
            else None
        )
        if decoded is None or decoded.size == 0:
            raise ImageValidationError(
                f"Failed to decode image file: {image_path}",
                reason_code="decode_failed",
                details={"source_path": str(image_path)},
            )

        arr_copy, native_shape = _validate_decoded_array(
            decoded,
            max_pixels=int(max_pixels),
            min_dim_px=int(min_dim_px),
        )
        return ValidatedImage(
            array=arr_copy,
            source_path=str(image_path),
            image_format=magic_fmt,
            file_size_bytes=file_size,
            native_shape=native_shape,
            dtype=str(arr_copy.dtype),
        )

    raise ImageValidationError(
        f"Unsupported image input type {type(source).__name__}; expected path, ndarray, or bytes.",
        reason_code="unsupported_input_type",
        details={"input_type": type(source).__name__},
    )
