"""Offline astronomical reference catalog package (ADR-017)."""

from __future__ import annotations

from constellation_detection.catalog.loader import (
    DEFAULT_CATALOG_FILENAME,
    DEFAULT_CATALOG_PATH,
    CatalogUnavailableError,
    ConstellationRecord,
    ConstellationStar,
    OfflineCatalog,
    load_offline_catalog,
    project_ra_dec_gnomonic,
)

__all__ = [
    "DEFAULT_CATALOG_FILENAME",
    "DEFAULT_CATALOG_PATH",
    "CatalogUnavailableError",
    "ConstellationRecord",
    "ConstellationStar",
    "OfflineCatalog",
    "load_offline_catalog",
    "project_ra_dec_gnomonic",
]
