"""Offline geometric star-pattern recognition package."""

from __future__ import annotations

from constellation_detection.recognition.geometry import (
    apply_similarity_transform,
    compute_triangle_descriptors,
    estimate_similarity_transform,
    extract_geometric_features,
)
from constellation_detection.recognition.matcher import (
    NO_MATCH_MESSAGE,
    recognize_constellation,
)

__all__ = [
    "NO_MATCH_MESSAGE",
    "apply_similarity_transform",
    "compute_triangle_descriptors",
    "estimate_similarity_transform",
    "extract_geometric_features",
    "recognize_constellation",
]
