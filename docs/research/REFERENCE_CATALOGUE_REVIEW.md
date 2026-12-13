# Authoritative Astronomical Reference Catalogue Review (Part C)

> **Date:** 2026-11-22  
> **Integrity Separation:** This review explicitly distinguishes artifacts **currently present in the repository** (`Section 1`) from authoritative external catalogues and boundary tables **researched via primary documentation and NOT YET DOWNLOADED** (`Section 2`). Do not treat external sources as locally ingested until acquired and SHA-256 verified under `data/catalogs/`.

---

## 1. Reference Sources Currently Present in Repository

Only **one** astronomical source catalogue has any representation in the workspace today:

- **ESA Gaia DR3 (`gaiadr3.gaia_source` subset, embedded inside `ds01-v1.0` only):**
  - **Where:** Projected per-image subsets (`GAIA_DR3_<source_id>`) inside `data/annotations/ztf_pilot/*.json` queried via `https://gea.esac.esa.int/tap-server/tap/sync` in [prepare_phase2_pilot_dataset.py](file:///d:/projects/constellation-detection/scripts/prepare_phase2_pilot_dataset.py#L251-L282).
  - **Fields Recorded Locally:** `catalog_id`, `ra_deg`, `dec_deg`, `mag` (`phot_g_mean_mag`, `G <= 19.0`), plus projected image coordinates `x_native_px`, `y_native_px`, `is_saturated`, `is_blended`.
  - **Primary Citation:** Gaia Collaboration, Vallenari, A., Brown, A. G. A., et al. (2023), *"Gaia Data Release 3: Summary of the content and survey properties"*, *Astronomy & Astrophysics*, 674, A1. DOI: [`10.1051/0004-6361/202243940`](https://doi.org/10.1051/0004-6361/202243940) (`CC BY 4.0`).
  - **Why Insufficient as Constellation Catalogue:**
    1. **Bright-End Saturation Incompleteness:** Gaia's CCD processing is incomplete for the brightest naked-eye stars (`G < 3`, affecting constellation anchors such as Sirius, Vega, Capella, Rigel, Betelgeuse, Altair, Aldebaran).
    2. **Local Scope:** Stored data only covers `24` tiny `~0.28°` cutouts (`13` stars total with `G <= 6.5`), not an all-sky bright-star table.
    3. **Epoch / Missing PM:** Local JSONs contain ICRS coordinates at Gaia epoch `J2016.0` without stored proper-motion vectors (`pmra`, `pmdec`).

---

## 2. Researched Authoritative Reference Sources (`NOT YET DOWNLOADED`)

To construct a 100% offline, deterministic Phase 3 geometric recognition reference store (`RO3`, `ADR-002`, `ADR-017`) covering the initial **10 approved constellations** (`Ori, UMa, UMi, Cas, Cyg, Lyr, Aql, Sco, Leo, Tau`) in an extensible 88-constellation schema, the following primary catalogues and boundary standards were verified:

### 2.1 Candidate Star Catalogues

| Resource | Official Publication & Primary Citation | Stable Identifiers / Links | Required Fields | Coord System & Epoch | Magnitude & Completeness | Licensing & Attribution | Local Storage Fit |
|---|---|---|---|---|---|---|---|
| **Hipparcos, the New Reduction** (`CDS I/311`) *(Superseding astrometry of `I/239`)* | F. van Leeuwen (2007), *"Validation of the new Hipparcos reduction"*, *A&A* 474(2), 653–664; original mission: M. A. C. Perryman et al. (1997), *"The HIPPARCOS Catalogue"*, *A&A* 323, L49–L52 | DOI: [`10.1051/0004-6361:20078357`](https://doi.org/10.1051/0004-6361:20078357); arXiv: [`0708.1752`](https://arxiv.org/abs/0708.1752); Bibcode (`I/239`): `1997A&A...323L..49P`; VizieR: [`I/311`](https://vizier.cds.unistra.fr/viz-bin/VizieR?-source=I/311) | `HIP`, `RArad`/`RAdeg`, `DErad`/`DEdeg`, `pmRA` ($\mu_\alpha \cos\delta$), `pmDE` ($\mu_\delta$), `Plx`, `Hpmag`, `B-V` | **ICRS, Epoch `J1991.25`** (propagate linearly via `pmRA/pmDE` to `J2000.0` & modern epochs) | `~117,955` stars; survey completeness `V <= 7.3–9.0`; **includes all naked-eye bright anchors `V < 3` missing/saturated in Gaia** | Open scientific database access via CDS/VizieR (acknowledgment: `DOI: 10.26093/cds/vizier` + van Leeuwen 2007) | **Primary Astrometric Backbone.** Filtered to `Hpmag <= 8.5` (`~40k–50k` rows) stored locally in `< 4 MB` CSV/JSON |
| **Yale Bright Star Catalogue, 5th Rev. Ed.** (`CDS V/50`) | D. Hoffleit & W. H. Warren Jr. (1991), *The Bright Star Catalogue, 5th Revised Ed.* (Preliminary Version), Astronomical Data Center / CDS | VizieR: [`V/50`](https://vizier.cds.unistra.fr/viz-bin/VizieR?-source=V/50) | `HR` (`1–9110`), `HD`, `Name` (Bayer/Flamsteed), `RAJ2000`, `DEJ2000`, `Vmag`, `B-V`, `pmRA`, `pmDE`, multiplicity flags | **Equatorial `J2000.0`** | `9,110` entries; naked-eye threshold `V <= ~6.5` (contains a small number of novae/clusters/non-stellar HR entries to filter) | Historical scientific catalogue distributed openly via CDS/VizieR & NASA HEASARC (`DOI: 10.26093/cds/vizier`) | **Primary Naked-Eye Metadata Layer (`< 1 MB`).** Cross-matched by sky position/HD/HIP to attach human-readable Bayer/Flamsteed names (`Betelgeuse`, `Vega`, etc.) and clean `Vmag` |
| **Tycho-2 Catalogue** (`CDS I/259`) | E. Høg et al. (2000), *"The Tycho-2 Catalogue of the 2.5 million brightest stars"*, *A&A* 355, L27; *"Construction and verification"*, *A&A* 357, 367 | VizieR: [`I/259`](https://vizier.cds.unistra.fr/viz-bin/VizieR?-source=I/259) | `TYC1-3`, `HIP`, `RAmdeg`, `DEmdeg`, `pmRA`, `pmDE`, `BTmag`, `VTmag` | **ICRS, Epoch `J2000.0`** | `2,539,913` stars; `~99%` complete to `V ~ 11.0`, `~90%` complete to `V ~ 11.5`; `96%` have PM (`~2.5 mas/yr`) | Open scientific access via CDS/VizieR (`DOI: 10.26093/cds/vizier` + Høg et al. 2000) | **Optional Telephoto Supplement (`V <= 10.0`).** Useful later if narrow/telephoto frames (`2°–5°` FOV) need `V ∈ [7.5, 10.5]` stars; omit for initial naked-eye/wide-field `<= 5 MB` core |
| **Gaia DR3** | Gaia Collaboration, Vallenari, A., et al. (2023), *A&A* 674, A1 | DOI: [`10.1051/0004-6361/202243940`](https://doi.org/10.1051/0004-6361/202243940); Archive: [`gea.esac.esa.int`](https://gea.esac.esa.int/archive/) | `source_id`, `ra`, `dec`, `pmra`, `pmdec`, `phot_g_mean_mag` | **ICRS, Epoch `J2016.0`** | `G ≈ 3` to `G ≈ 21`; incomplete for `G < 3` | **`CC BY 4.0`** (ESA Gaia DPAC acknowledgment) | **Deep-Field / GT Projection Supplement Only.** Already used in `ds01-v1.0` and future blind-solved `G ∈ [6, 16]` GT generation; **not** primary bright-star matcher |

### 2.2 Constellation Boundaries vs. Asterism Topologies (`IAU Standards`)

A foundational distinction must be preserved in our offline catalogue schema (`ADR-002`, `ADR-017`):

| Asset | Authoritative Standard / Citation | Coordinate Frame & Epoch | Licensing & Attribution | What It Provides vs. Does NOT Provide |
|---|---|---|---|---|
| **Official IAU Constellation Polygons** | Eugène Delporte (1930), *Délimitation scientifique des constellations*; **N. G. Roman (1987)**, *"Identification of a Constellation From Position"*, *PASP* 99, 695 (DOI: [`10.1086/132034`](https://doi.org/10.1086/132034), Bibcode `1987PASP...99..695R`, VizieR `VI/42`); **A. C. Davenhall & S. K. Leggett (1989)**, *"Catalogue of Constellation Boundary Data"*, VizieR [`VI/49`](https://vizier.cds.unistra.fr/viz-bin/VizieR?-source=VI/49) | Defined on **B1875.0** RA/Dec meridians and parallels; `VI/49` distributes both `B1875` (`bound_18.dat`) and precessed **`J2000.0`** (`bound_20.dat`) boundary tables | Open scientific access via CDS/VizieR (`DOI: 10.26093/cds/vizier`) | Provides the **only official IAU sky-region definition** mapping any sky coordinate `(RA, Dec)` unambiguously to one of the 88 IAU constellation codes. **Does NOT define stick-figure visual lines.** |
| **Constellation Stick-Figure Line Topologies** | **No official IAU stick-figure standard exists.** IAU resources commonly display *Sky & Telescope* figures (Alan MacRobert); open digital equivalents exist in **Stellarium Sky Cultures** (`Stellarium/stellarium-skycultures`, Western sky culture variants: IAU/S&T, H. A. Rey) | Star-ID edge graphs keyed cleanly by **Hipparcos IDs (`HIP`)** (epoch-independent topological edge list `[(HIP_a, HIP_b), ...]`) | **Stellarium Sky Cultures** data/lines: **`CC BY-SA`** (Western constellation artwork is FAL and not needed; core Stellarium C++ app is GPLv2 and not bundled) | Provides clean visual overlay graphs for the **10 approved target constellations** (`Ori, UMa, UMi, Cas, Cyg, Lyr, Aql, Sco, Leo, Tau`) for Phase 3/5 overlays and anchor-star selection; must stay schema-separated from `VI/49` boundaries |

---

## 3. Epoch, Coordinate Frame & Proper-Motion Considerations

1. **Canonical Internal Reference Frame:** Align all local Phase 3 reference tables to **ICRS at Epoch `J2000.0`** (`(ra_j2000_deg, dec_j2000_deg)` in decimal degrees) to match `TanSipWcs` (`fits_wcs.py`) and [ARCHITECTURE.md §21.4](file:///d:/projects/constellation-detection/docs/context/ARCHITECTURE.md#L422).
2. **Epoch Propagation from Hipparcos `J1991.25` to `J2000.0` (and Modern `~J2025.0`):**
   - Propagation from `J1991.25` to `J2000.0` ($\Delta t = +8.75\text{ yr}$) and to contemporary camera observations ($\sim\text{J2026}$, $\Delta t \approx +34.75\text{ yr}$ from Hipparcos) matters for nearby bright high-proper-motion stars (e.g., Sirius $\mu \approx 1.34''/\text{yr} \implies \sim 46.5''$ shift over 34.75 yr; Altair $\sim 0.66''/\text{yr} \implies \sim 23''$).
   - Standard linearized spherical propagation ($\Delta t$ in years, proper motions `pmRA` $= \mu_{\alpha*} = \mu_\alpha \cos\delta$, `pmDE` $= \mu_\delta$ in `mas/yr`):
     $$\Delta \alpha^\circ = \frac{\mu_{\alpha*} \cdot \Delta t}{3.6 \times 10^6 \cdot \cos\delta_0}, \qquad \Delta \delta^\circ = \frac{\mu_{\delta} \cdot \Delta t}{3.6 \times 10^6}$$
   - Over wide-field camera images (`15''–120''/px`), a `20''–46''` PM shift represents `<= 1–3 px`, while storing `(pmra_mas_yr, pmdec_mas_yr)` alongside `(ra_j2000_deg, dec_j2000_deg)` lets both `J2000.0` template construction and `J2025.0` verification remain accurate to sub-arcsecond tolerance (or arbitrary observation epoch when WCS headers supply `DATE-OBS`/`MJD-OBS`, purely for offline evaluation/GT prep without sensor dependency at inference).

---

## 4. Recommended Local Offline Storage Plan (`data/catalogs/`, Future Approval Gate)

Per `ADR-017` (zero runtime external APIs, minimal dependencies, `8 GB` RAM CPU budget):

```text
data/catalogs/                          # Gitignored offline reference bundle (total <= 5 MB)
├── catalog_manifest_v1.json            # Version, build params, source VizieR IDs/citations, SHA-256 checksums
├── bright_stars_hip_bsc5_v1.csv        # ~10k–40k stars (Hipparcos I/311 up to Hpmag <= 8.0 + Yale V/50 cross-IDs/Vmag, J2000.0 + PM)
├── iau_boundaries_j2000_v1.json        # Precessed J2000.0 polygon vertices from VI/49 (B1875.0 source preserved in manifest)
├── constellations_asterisms_v1.json    # Extensible 88-ready schema; initial 10 target constellations (HIP edge lists + anchor IDs)
└── quad_index_v1.npz                   # Precomputed local k-d index / quad records (reproducible offline build, ~1–2 MB)
```

### Licensing & Attribution Safeguards
- Do **not** bundle any `GPL`-licensed binary/code (such as *Astrometry.net*'s combined GPLv3 library) into `src/constellation_detection/`.
- Use public-domain/open scientific CDS VizieR tables (`I/311`, `V/50`, `VI/49`) with required CDS bibliographic acknowledgment (`DOI: 10.26093/cds/vizier`) and original author citations cleanly recorded in `catalog_manifest_v1.json`.
- If Stellarium Western asterism line edges are ingested, record attribution under **`CC BY-SA`** (or author/verify clean minimal `HIP`-pair lists keyed directly against *Sky & Telescope* / public-domain star positions and explicitly attribute source).
- Do **not** commit large downloaded catalogue binaries to Git; commit only deterministic ingestion scripts, schema validators, and compact reproducible build manifests.
