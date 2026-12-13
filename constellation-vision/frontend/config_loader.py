"""Configuration and sample manifest loading helpers for Constellation Vision."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_RELPATH = Path("constellation-vision/config/default_config.json")
SAMPLES_MANIFEST_RELPATH = Path("constellation-vision/config/samples_manifest.json")


def get_repo_root() -> Path:
    """Return the repository root directory containing ``app.py`` and ``data/``."""
    # This file lives at <repo_root>/constellation-vision/frontend/config_loader.py
    return Path(__file__).resolve().parents[2]


def load_default_config(repo_root: Path | None = None) -> dict[str, Any]:
    """Load ``default_config.json`` from the repository."""
    root = repo_root if repo_root is not None else get_repo_root()
    cfg_path = root / DEFAULT_CONFIG_RELPATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {cfg_path}.")
    return data


def load_samples_manifest(repo_root: Path | None = None) -> dict[str, Any]:
    """Load ``samples_manifest.json`` from the repository."""
    root = repo_root if repo_root is not None else get_repo_root()
    manifest_path = root / SAMPLES_MANIFEST_RELPATH
    with manifest_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {manifest_path}.")
    return data


def resolve_sample_path(
    sample_entry: dict[str, Any],
    *,
    repo_root: Path | None = None,
    data_dir: str | Path = "data",
) -> Path:
    """Resolve a sample manifest entry's ``data_relpath`` to a local filesystem path."""
    root = repo_root if repo_root is not None else get_repo_root()
    rel = str(sample_entry.get("data_relpath", "")).strip()
    if not rel:
        raise ValueError("Sample entry is missing 'data_relpath'.")
    base_data = Path(data_dir)
    if not base_data.is_absolute():
        base_data = root / base_data
    return (base_data / rel).resolve()
