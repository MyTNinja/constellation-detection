"""Image I/O, validation, and preprocessing module."""

from __future__ import annotations

from constellation_detection.image.io import load_image
from constellation_detection.image.preprocessing import (
    PreprocessingConfig,
    apply_gaussian_blur,
    preprocess_image,
    run_preprocessing_pipeline,
    to_grayscale,
)
from constellation_detection.image.validation import (
    DEFAULT_MAX_FILE_SIZE_BYTES,
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_DIM_PX,
    SUPPORTED_IMAGE_EXTENSIONS,
    ImageValidationError,
    ValidatedImage,
    to_uint8_bgr_or_gray,
    validate_and_load_image,
)

__all__ = [
    "DEFAULT_MAX_FILE_SIZE_BYTES",
    "DEFAULT_MAX_PIXELS",
    "DEFAULT_MIN_DIM_PX",
    "SUPPORTED_IMAGE_EXTENSIONS",
    "ImageValidationError",
    "PreprocessingConfig",
    "ValidatedImage",
    "apply_gaussian_blur",
    "load_image",
    "preprocess_image",
    "run_preprocessing_pipeline",
    "to_grayscale",
    "to_uint8_bgr_or_gray",
    "validate_and_load_image",
]
