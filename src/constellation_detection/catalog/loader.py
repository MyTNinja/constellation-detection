"""Offline astronomical reference catalog loader and tangent-plane projector.

Loads the bundled or user-specified JSON reference catalog (built from Hipparcos
I/239 and Stellarium modern stick-figure lines) completely offline (ADR-017) and
projects each constellation's ICRS J2000 (RA, Dec) coordinates onto a local
gnomonic tangent plane in OpenCV-consistent chirality (North = -y, East = -x).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_CATALOG_FILENAME = "reference_constellations_v1.json"
DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent / "data" / DEFAULT_CATALOG_FILENAME


class CatalogUnavailableError(RuntimeError):
    """Raised when the offline reference constellation catalog cannot be loaded."""


@dataclass(frozen=True)
class ConstellationStar:
    """Single reference star in ICRS J2000 coordinates."""

    hip: int
    ra_deg: float
    dec_deg: float
    vmag: float | None = None


@dataclass(frozen=True)
class ConstellationRecord:
    """Offline reference constellation with tangent-plane coordinates and edges."""

    iau_code: str
    name: str
    stars: tuple[ConstellationStar, ...]
    edges_hip: tuple[tuple[int, int], ...]
    edges_idx: tuple[tuple[int, int], ...]
    projected_xy: np.ndarray  # shape (N, 2), float64, radians in tangent plane
    center_ra_deg: float
    center_dec_deg: float


@dataclass(frozen=True)
class OfflineCatalog:
    """In-memory representation of the offline reference constellation catalog."""

    schema_version: str
    catalog_id: str
    coordinate_frame: str
    epoch: str
    provenance: dict[str, Any]
    constellations: dict[str, ConstellationRecord]
    source_path: Path

    def get_constellations(
        self, filter_names: Sequence[str] | None = None
    ) -> list[ConstellationRecord]:
        """Return all constellations, or a filtered subset by IAU code or name."""
        if filter_names is None:
            return list(self.constellations.values())
        wanted = {str(item).strip().lower() for item in filter_names if str(item).strip()}
        matched: list[ConstellationRecord] = []
        for rec in self.constellations.values():
            if rec.iau_code.lower() in wanted or rec.name.lower() in wanted:
                matched.append(rec)
        return matched


def project_ra_dec_gnomonic(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Project (RA, Dec) in degrees to a local gnomonic tangent plane.

    Uses OpenCV image chirality when viewing the celestial sphere from Earth:
    North (+Dec) points upward (-y) and East (+RA) points leftward (-x).

    Parameters
    ----------
    ra_deg, dec_deg:
        1D arrays of length N in degrees (ICRS J2000).

    Returns
    -------
    xy:
        ``(N, 2)`` float64 array in tangent-plane radians.
    center_ra_deg, center_dec_deg:
        Tangent point (unit-vector centroid) in degrees.
    """
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    if ra.size == 0:
        return np.empty((0, 2), dtype=np.float64), 0.0, 0.0

    ux = np.cos(dec) * np.cos(ra)
    uy = np.cos(dec) * np.sin(ra)
    uz = np.sin(dec)
    u = np.stack([ux, uy, uz], axis=1)

    mean_vec = np.mean(u, axis=0)
    norm = float(np.linalg.norm(mean_vec))
    if norm < 1e-12:
        c = u[0].copy()
    else:
        c = mean_vec / norm

    ra0 = math.atan2(float(c[1]), float(c[0])) % (2.0 * math.pi)
    dec0 = math.asin(max(-1.0, min(1.0, float(c[2]))))

    # Local East (+RA) and North (+Dec) tangent basis vectors
    e_east = np.array([-math.sin(ra0), math.cos(ra0), 0.0], dtype=np.float64)
    e_north = np.array(
        [
            -math.sin(dec0) * math.cos(ra0),
            -math.sin(dec0) * math.sin(ra0),
            math.cos(dec0),
        ],
        dtype=np.float64,
    )

    denom = np.clip(u @ c, 1e-6, None)
    xi = (u @ e_east) / denom
    eta = (u @ e_north) / denom

    # OpenCV image frame looking up at the sky: East is -x, North is -y.
    xy = np.stack([-xi, -eta], axis=1).astype(np.float64)
    return xy, math.degrees(ra0), math.degrees(dec0)


def _resolve_catalog_path(catalog_dir: str | Path | None) -> Path:
    if catalog_dir is None:
        return DEFAULT_CATALOG_PATH
    p = Path(catalog_dir)
    if p.is_file():
        return p
    if p.is_dir():
        candidate = p / DEFAULT_CATALOG_FILENAME
        if candidate.is_file():
            return candidate
        json_files = sorted(p.glob("*.json"))
        if len(json_files) == 1:
            return json_files[0]
        raise CatalogUnavailableError(
            f"No offline catalog file '{DEFAULT_CATALOG_FILENAME}' found in {p}."
        )
    raise CatalogUnavailableError(f"Offline catalog path does not exist: {p}.")


def load_offline_catalog(catalog_dir: str | Path | None = None) -> OfflineCatalog:
    """Load and validate the offline reference constellation catalog.

    Parameters
    ----------
    catalog_dir:
        Optional directory containing ``reference_constellations_v1.json`` or direct
        path to a catalog JSON file. If ``None``, loads the bundled catalog.

    Raises
    ------
    CatalogUnavailableError
        If the catalog file is missing, unreadable, or fails schema validation.
    """
    path = _resolve_catalog_path(catalog_dir)
    if not path.is_file():
        raise CatalogUnavailableError(
            f"Offline reference catalog not found at {path}. "
            "Run scripts/build_offline_catalog.py to generate it."
        )

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CatalogUnavailableError(
            f"Failed to read offline catalog {path}: {exc}"
        ) from exc

    if not isinstance(raw, dict):
        raise CatalogUnavailableError(f"Invalid catalog JSON root in {path}.")

    raw_constellations = raw.get("constellations")
    if not isinstance(raw_constellations, list) or len(raw_constellations) == 0:
        raise CatalogUnavailableError(
            f"Offline catalog {path} contains no constellations."
        )

    constellations: dict[str, ConstellationRecord] = {}
    for entry in raw_constellations:
        if not isinstance(entry, dict):
            raise CatalogUnavailableError("Invalid constellation entry in catalog.")
        code = str(entry.get("iau_code", "")).strip()
        name = str(entry.get("name", "")).strip()
        if not code or not name:
            raise CatalogUnavailableError("Constellation entry missing iau_code or name.")

        raw_stars = entry.get("stars", [])
        if not isinstance(raw_stars, list) or len(raw_stars) < 3:
            raise CatalogUnavailableError(
                f"Constellation {code} must have at least 3 stars."
            )

        stars: list[ConstellationStar] = []
        hip_to_idx: dict[int, int] = {}
        ra_list: list[float] = []
        dec_list: list[float] = []
        for idx, s in enumerate(raw_stars):
            try:
                hip = int(s["hip"])
                ra_deg = float(s["ra_deg"])
                dec_deg = float(s["dec_deg"])
                vmag_raw = s.get("vmag")
                vmag = None if vmag_raw is None else float(vmag_raw)
            except (KeyError, TypeError, ValueError) as exc:
                raise CatalogUnavailableError(
                    f"Malformed star record in {code}: {exc}"
                ) from exc
            if not (0.0 <= ra_deg <= 360.0) or not (-90.0 <= dec_deg <= 90.0):
                raise CatalogUnavailableError(
                    f"Out-of-range coordinates for HIP {hip} in {code}: "
                    f"RA={ra_deg}, Dec={dec_deg}."
                )
            stars.append(
                ConstellationStar(hip=hip, ra_deg=ra_deg, dec_deg=dec_deg, vmag=vmag)
            )
            hip_to_idx[hip] = idx
            ra_list.append(ra_deg)
            dec_list.append(dec_deg)

        edges_hip: list[tuple[int, int]] = []
        edges_idx: list[tuple[int, int]] = []
        for edge in entry.get("edges_hip", []):
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                continue
            ha, hb = int(edge[0]), int(edge[1])
            if ha in hip_to_idx and hb in hip_to_idx and ha != hb:
                edges_hip.append((ha, hb))
                edges_idx.append((hip_to_idx[ha], hip_to_idx[hb]))

        projected_xy, center_ra, center_dec = project_ra_dec_gnomonic(
            np.asarray(ra_list, dtype=np.float64),
            np.asarray(dec_list, dtype=np.float64),
        )
        constellations[code] = ConstellationRecord(
            iau_code=code,
            name=name,
            stars=tuple(stars),
            edges_hip=tuple(edges_hip),
            edges_idx=tuple(edges_idx),
            projected_xy=projected_xy,
            center_ra_deg=center_ra,
            center_dec_deg=center_dec,
        )

    return OfflineCatalog(
        schema_version=str(raw.get("schema_version", "1.0.0")),
        catalog_id=str(raw.get("catalog_id", "constellation_reference_v1")),
        coordinate_frame=str(raw.get("coordinate_frame", "ICRS")),
        epoch=str(raw.get("epoch", "J2000.0")),
        provenance=dict(raw.get("provenance", {})),
        constellations=constellations,
        source_path=path,
    )
