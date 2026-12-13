"""Streamlit-independent end-to-end constellation detection and recognition pipeline."""

from __future__ import annotations

from constellation_detection.image.preprocessing import PreprocessingConfig
from constellation_detection.pipeline.runner import (
    RecognitionConfig,
    run_analysis,
)

__all__ = [
    "PreprocessingConfig",
    "RecognitionConfig",
    "run_analysis",
]
