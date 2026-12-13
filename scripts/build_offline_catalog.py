"""Build the offline reference constellation catalogue (10 initial AGENTS.md targets).

Two-step, reproducible workflow (ADR-017: internet only for manual acquisition,
runtime is fully offline):

1. ``--fetch`` (manual, one-off, needs internet): downloads
   * Stellarium "modern" sky-culture constellation line figures
     (``skycultures/modern/index.json``; HIP identifiers of stick-figure stars), and
   * Hipparcos main catalogue records (ESA 1997, VizieR ``I/239/hip_main``) for every
     HIP identifier used by the 10 target figures: ICRS RA/Dec (epoch J1991.25),
     proper motions, and Johnson V magnitude.
   Raw responses are stored verbatim under ``data/catalogs/source/``.
2. Build (offline): propagates positions to J2000.0 with linear proper motion and
   writes ``src/constellation_detection/catalog/data/reference_constellations_v1.json``.

No coordinates are typed by hand; every value comes from the downloaded sources.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "data" / "catalogs" / "source"
STELLARIUM_FILE = SOURCE_DIR / "stellarium_modern_index.json"
HIP_FILE = SOURCE_DIR / "hipparcos_i239_targets.tsv"
OUT_FILE = (
    PROJECT_ROOT / "src" / "constellation_detection" / "catalog" / "data"
    / "reference_constellations_v1.json"
)
STELLARIUM_URL = (
    "https://raw.githubusercontent.com/Stellarium/stellarium/master/"
    "skycultures/modern/index.json"
)
VIZIER_TAP_URL = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
VIZIER_ASU_MIRRORS = (
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
    "https://vizier.cds.unistra.fr/viz-bin/asu-tsv",
)

TARGETS = {
    "Ori": "Orion",
    "UMa": "Ursa Major",
    "UMi": "Ursa Minor",
    "Cas": "Cassiopeia",
    "Cyg": "Cygnus",
    "Lyr": "Lyra",
    "Aql": "Aquila",
    "Sco": "Scorpius",
    "Leo": "Leo",
    "Tau": "Taurus",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_figures() -> dict[str, list[list[int]]]:
    data = json.loads(STELLARIUM_FILE.read_text(encoding="utf-8"))
    figures: dict[str, list[list[int]]] = {}
    for con in data["constellations"]:
        code = str(con["id"]).split()[-1]
        if code in TARGETS:
            figures[code] = [[int(h) for h in poly] for poly in con["lines"]]
    missing = sorted(set(TARGETS) - set(figures))
    if missing:
        raise RuntimeError(f"Stellarium file lacks figures for: {missing}")
    return figures


def fetch() -> None:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    if not STELLARIUM_FILE.is_file():
        urllib.request.urlretrieve(STELLARIUM_URL, STELLARIUM_FILE)
    figures = _load_figures()
    hips = sorted({h for polys in figures.values() for poly in polys for h in poly})
    hip_list = ", ".join(str(h) for h in hips)
    query = (
        "SELECT HIP, RAICRS, DEICRS, pmRA, pmDE, Vmag, Plx "
        f'FROM "I/239/hip_main" WHERE HIP IN ({hip_list})'
    )
    headers = {"User-Agent": "constellation-detection-catalog-builder/1.0"}
    last_err: Exception | None = None

    # 1. Try TAPVizieR ADQL (POST)
    tap_data = urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "tsv", "QUERY": query}
    ).encode("utf-8")
    try:
        req = urllib.request.Request(VIZIER_TAP_URL, data=tap_data, headers=headers)
        with urllib.request.urlopen(req, timeout=20) as resp:
            HIP_FILE.write_bytes(resp.read())
        print(f"Fetched {len(hips)} HIP ids via TAPVizieR -> {HIP_FILE}")
        return
    except (OSError, urllib.error.URLError) as exc:
        last_err = exc
        print(f"TAPVizieR failed ({exc}); trying VizieR ASU mirrors...", file=sys.stderr)

    # 2. Fallback to VizieR ASU-TSV mirrors (e.g. Harvard CfA)
    asu_params = {
        "-source": "I/239/hip_main",
        "-out": "HIP,RAICRS,DEICRS,pmRA,pmDE,Vmag,Plx",
        "-out.max": "unlimited",
        "HIP": ",".join(str(h) for h in hips),
    }
    asu_qs = urllib.parse.urlencode(asu_params)
    for mirror in VIZIER_ASU_MIRRORS:
        try:
            req = urllib.request.Request(f"{mirror}?{asu_qs}", headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                HIP_FILE.write_bytes(resp.read())
            print(f"Fetched {len(hips)} HIP ids via {mirror} -> {HIP_FILE}")
            return
        except (OSError, urllib.error.URLError) as exc:
            last_err = exc
            print(f"Mirror {mirror} failed ({exc})", file=sys.stderr)

    raise RuntimeError(f"All VizieR endpoints failed: {last_err}") from last_err


def _parse_hip_tsv() -> dict[int, dict[str, float]]:
    rows: dict[int, dict[str, float]] = {}
    header: list[str] | None = None
    for line in HIP_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = [p.strip().strip('"') for p in line.split("\t")]
        if header is None:
            header = parts
            continue
        if set(line.strip()) <= {"-", "\t", " "} or not parts[0].isdigit():
            continue
        rec = dict(zip(header, parts, strict=False))
        try:
            rows[int(rec["HIP"])] = {
                "ra_deg_j1991": float(rec["RAICRS"]),
                "dec_deg_j1991": float(rec["DEICRS"]),
                "pmra_mas_yr": float(rec["pmRA"]) if rec.get("pmRA") else 0.0,
                "pmdec_mas_yr": float(rec["pmDE"]) if rec.get("pmDE") else 0.0,
                "vmag": float(rec["Vmag"]) if rec.get("Vmag") else float("nan"),
            }
        except (KeyError, ValueError):
            continue
    return rows


def build() -> dict:
    figures = _load_figures()
    hip_rows = _parse_hip_tsv()
    dt_yr = 2000.0 - 1991.25
    constellations = []
    for code, name in TARGETS.items():
        polys = figures[code]
        hips = sorted({h for poly in polys for h in poly})
        missing = [h for h in hips if h not in hip_rows]
        if missing:
            raise RuntimeError(f"{code}: HIP ids missing from Hipparcos extract: {missing}")
        stars = []
        for h in hips:
            r = hip_rows[h]
            dec0 = r["dec_deg_j1991"]
            # pmRA in I/239 is mu_alpha* = mu_alpha cos(dec) (mas/yr).
            cosd = max(1e-9, math.cos(math.radians(dec0)))
            ra = r["ra_deg_j1991"] + (r["pmra_mas_yr"] * dt_yr / 3.6e6) / cosd
            dec = dec0 + r["pmdec_mas_yr"] * dt_yr / 3.6e6
            stars.append(
                {
                    "hip": h,
                    "ra_deg": round(ra % 360.0, 7),
                    "dec_deg": round(dec, 7),
                    "vmag": None if math.isnan(r["vmag"]) else round(r["vmag"], 2),
                }
            )
        edges = sorted(
            {
                (min(a, b), max(a, b))
                for poly in polys
                for a, b in itertools.pairwise(poly)
                if a != b
            }
        )
        constellations.append(
            {
                "iau_code": code,
                "name": name,
                "stars": stars,
                "edges_hip": [list(e) for e in edges],
            }
        )
    payload = {
        "schema_version": "1.0.0",
        "catalog_id": "constellation_reference_v1",
        "coordinate_frame": "ICRS",
        "epoch": "J2000.0",
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": {
            "positions": {
                "source": "Hipparcos Main Catalogue (ESA 1997), VizieR I/239/hip_main",
                "citation": "ESA (1997), The Hipparcos and Tycho Catalogues, ESA SP-1200",
                "url": "https://cdsarc.cds.unistra.fr/viz-bin/cat/I/239",
                "native_epoch": "J1991.25 (ICRS)",
                "epoch_propagation": "linear proper motion to J2000.0",
                "raw_file": "data/catalogs/source/hipparcos_i239_targets.tsv",
                "raw_sha256": _sha256(HIP_FILE),
            },
            "line_figures": {
                "source": "Stellarium 'modern' sky culture constellation lines",
                "url": STELLARIUM_URL,
                "license": "Stellarium sky-culture data (GPL-2.0-or-later project)",
                "raw_file": "data/catalogs/source/stellarium_modern_index.json",
                "raw_sha256": _sha256(STELLARIUM_FILE),
            },
            "notes": (
                "Line figures are cultural stick figures, not IAU boundaries. Only the "
                "10 initial AGENTS.md targets are included; the schema is extensible."
            ),
        },
        "constellations": constellations,
    }
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    n_stars = sum(len(c["stars"]) for c in constellations)
    print(f"Wrote {OUT_FILE} ({len(constellations)} constellations, {n_stars} stars)")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true", help="download raw sources (internet)")
    args = ap.parse_args()
    if args.fetch:
        fetch()
    if not (STELLARIUM_FILE.is_file() and HIP_FILE.is_file()):
        print("Raw sources missing; run with --fetch once.", file=sys.stderr)
        return 2
    build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
