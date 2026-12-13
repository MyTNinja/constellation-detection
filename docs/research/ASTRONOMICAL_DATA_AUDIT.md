# Astronomical Data Audit Report (Part B & Part D)

> **Date:** 2026-11-22  
> **Milestone Status:** Research & Data Audit Complete (`feat/phase2a-cv4-detector` @ `8132271`)  
> **Governing Policy:** `ADR-001` (Vision-Only), `ADR-008` (Strict GT Separation), `ADR-011` (Coordinates), `ADR-017` (Fully Local Execution)

---

## Executive Summary

This audit inspects all image files, FITS headers, ground-truth annotations, split manifests, coordinate projection utilities, and auxiliary metadata currently stored in the repository (`d:\projects\constellation-detection`) to determine what real astronomical data exists and whether existing images can support geometric constellation recognition.

**Core Audit Conclusions:**
1. **Verified Point-Source Star Detection Dataset Exists (`ds01-v1.0`):** `24` real ZTF sky cutouts with genuine ICRS/J2000 FITS `RA---TPV` astrometry and `17,455` projected Gaia DR3 stars (`G ∈ [2.11, 19.00]`) exist locally with leakage-free sky-field splits (`16 train / 4 val / 4 test`).
2. **No Existing Image Currently Supports Quantitative Constellation Recognition:**
   - The `24` ZTF cutouts (`0.17°–0.29°` FOV) cover less than one-tenth of a square degree—**`20×–100×` too narrow** to capture macroscopic constellation asterisms (`5°–35°+`) and contain **`0–3` naked-eye stars (`G <= 6.5`) per cutout**.
   - The `5` ESA/Hubble wide-field JPEGs depict recognizable constellations visually (`Cas`, `Cyg/Lyr/Aql`, `Ori`, `UMa`, `UMi/UMa`), **but contain zero WCS calibration, zero FOV/scale/focal-length metadata, zero verified star-to-pixel associations**, a burned-in text watermark (`orion_opo0205b.jpg`), and third-party copyright restrictions (`Akira Fujii`).
3. **Offline Reference Catalogues Are Absent:** `data/catalogs/` does not yet exist. No bright-star catalogue (`Hipparcos` / `Yale BSC5`), IAU constellation boundary table, or asterism stick-figure table is currently ingested.

---

## 1. Complete Repository Astronomical Data Inventory (Part B)

### 1.1 Existing Files & Modules

| Asset / Path | Count & Format | Provenance | Coord System & Epoch | Units | Data Coverage | Limitations | Constellation Recognition Suitability |
|---|---|---|---|---|---|---|---|
| [data/raw/ztf_pilot/](file:///d:/projects/constellation-detection/data/raw/ztf_pilot/) (`*.png`) | `24` lossless 8-bit PNGs (`611×624` to `1025×1025`) | Downloaded from NASA/IPAC IRSA ZTF IBE (`ZTF_g`, `ZTF_r`) via [prepare_phase2_pilot_dataset.py](file:///d:/projects/constellation-detection/scripts/prepare_phase2_pilot_dataset.py) | Native OpenCV top-left pixels `(0,0)` (`W×H`) | Pixels (`uint8 [0, 255]`) | Narrow-field ZTF CCD quadrants (`21 ZTF_g`, `3 ZTF_r`) | Linear arcsinh/percentile 8-bit render (`render_fits_to_uint8`) saturates bright cores; ultra-narrow `~0.28°` FOV | **No** (FOV far narrower than constellation patterns) |
| [data/raw/ztf_fits_cache/](file:///d:/projects/constellation-detection/data/raw/ztf_fits_cache/) (`*.fits`) | `25` FITS primary HDUs (`494×807` to `1025×1025`) | NASA/IPAC IRSA ZTF science cutouts (`sciimg.fits`, `Masci et al. 2019`) | `RADESYS=ICRS`, `EQUINOX=2000.0`, `CTYPE1=RA---TPV`, `OBSJD` in `2458346.8–2460409.7` (`2018.6–2024.3`) | `deg` sky, `1-based` FITS pixels (`1.0124–1.0128 "/px`) | `24` manifested fields + **`1` un-manifested file** (`ztf_f18_aur_f000744_zr_c08_q4.fits`, `494×807`, `FOV 0.139°×0.227°`) | `ztf_f18_aur` lacks PNG, JSON GT, and manifest entry; all fields have `FOV <= 0.288° × 0.288°` | **No** for bright-star constellations; exact WCS usable only as unit-test FITS/TPV fixtures |
| [data/annotations/ztf_pilot/](file:///d:/projects/constellation-detection/data/annotations/ztf_pilot/) (`*.json`) | `24` JSONs (`schema_version = 1.0.0`) | `ztf_fits_wcs_gaia_dr3_projected` (`GAIA_DR3_<source_id>` via ESA Gaia TAP cone query `G <= 19.0`, `TOP 5000`) | Pixel: `native_opencv_top_left_px`; Sky: ICRS `(ra_deg, dec_deg)` at Gaia DR3 epoch `J2016.0` | Pixels (`float`), decimal degrees, Gaia `G` mag | `17,455` total stars (`32–4,759`/img), `G ∈ [2.114, 19.00]`, `483` saturated; **only `13` stars `G <= 6.5` total across 24 images** | Proper motions (`pmra`, `pmdec`) were not queried/propagated from `J2016.0` to `OBSJD`; **no `constellations` label field**; `15/24` images have zero `G <= 6.5` stars | **No** for Phase 3 constellation matching; **Yes** for Phase 2 star detection & unknown-field rejection tests |
| [data/splits/dataset_manifest_v1.0.json](file:///d:/projects/constellation-detection/data/splits/dataset_manifest_v1.0.json) | `1` JSON (`24` samples) | Generated deterministically (`seed=42`) via [manifest.py](file:///d:/projects/constellation-detection/src/constellation_detection/datasets/manifest.py) | Field-level group IDs (`ztf_field_*`), SHA-256 checksums for PNG & JSON | — | `16` train / `4` val (`f19_mon, f25_tri, f26_ari, f27_com`) / `4` test (`f01_ngp, f11_peg, f15_tau, f20_hya`) | Audited narrow-field star detection splits only | Supports negative/out-of-scope rejection testing once Phase 3 catalogues exist |
| [fits_wcs.py](file:///d:/projects/constellation-detection/src/constellation_detection/datasets/fits_wcs.py) | Python module (`529` lines) | Repository core WCS projection utility (`TanSipWcs`) | Converts `1-based` FITS pixels `(x_fits, y_fits)` ↔ OpenCV `(x_px, y_px) = (x_fits - 1, y_fits - 1)` and ICRS `(RA, Dec)` | Decimal degrees (`RA, Dec`), pixels | Supports `TAN`, `TAN-SIP`, and `TPV` FITS projections (`world_to_pixel`, `pixel_to_world`, `pixel_scale_arcsec`) | Pure gnomonic/SIP/TPV math only; does not apply proper-motion epoch shifts or blind plate solving | **Core building block** for Phase 3 WCS projection & verification |
| [data/raw/](file:///d:/projects/constellation-detection/data/raw/) (`5` `*.jpg` files) | `5` JPEG RGB images (`770×631` to `4863×3353`) | Downloaded via [download_phase1_samples.py](file:///d:/projects/constellation-detection/scripts/download_phase1_samples.py) from `cdn.esahubble.org` | Pixel grid only; **no WCS, no equinox, no celestial transform** | Pixels (`uint8 RGB`) | Depictions of Cassiopeia, Cygnus/Lyra/Aquila, Orion, Ursa Major, Ursa Minor/Ursa Major | **No EXIF focal length, GPS, pixel scale, or orientation**; burned-in watermark (`orion_opo0205b.jpg`); copyrighted (`Akira Fujii`, `UD-008`); zero GT star labels | **No** without independent blind WCS calibration + open replacement for benchmarks |
| [outputs/predictions/](file:///d:/projects/constellation-detection/outputs/predictions/) (`15` `*.csv`) | `15` CSVs (`rank,x_px,y_px,flux_score`) | Phase 1 outputs (`CV1`, `CV2`, `CV3` on the 5 ESA/Hubble JPEGs) | Working resolution (`max_dim=800`), NOT native JPEG coordinates | Working pixels | Quantitative detector outputs only | **Explicitly prohibited as GT (`ADR-008`)** | **Never usable as reference data or GT** |

### 1.2 Observed Data Gaps & Anomalies

1. **Missing Local Catalogue Directory:** `data/catalogs/`, `src/constellation_detection/catalog/`, and `src/constellation_detection/recognition/` do not exist.
2. **Epoch Offset in ZTF Annotations (`ds01-v1.0`):** ZTF exposure `OBSJD` spans `2018.6–2024.3`, whereas `GAIA_DR3` TAP queries used raw `(ra, dec)` at Gaia reference epoch `J2016.0` without proper-motion propagation (`up to ~8.3 yr` delta; negligible for most distant background stars within `±3 px`, relevant for nearby high-PM bright stars in future wide-field datasets).
3. **Orphaned ZTF Cache Cutout:** `data/raw/ztf_fits_cache/ztf_f18_aur_f000744_zr_c08_q4.fits` exists on disk without corresponding PNG, annotation JSON, or manifest entry (likely left over when `prepare_phase2_pilot_dataset.py` skipped or stopped at `num_fields=24`).
4. **Wide-Field Target Coverage Gap:** None of the 10 approved target constellations (`Orion, Ursa Major, Ursa Minor, Cassiopeia, Cygnus, Lyra, Aquila, Scorpius, Leo, Taurus`) currently have a single calibrated, openly licensed, full-pattern image with verified star/constellation annotations.

---

## 2. Detailed Image & Source Metadata Findings (Part B + Part D)

### 2.1 `ds01-v1.0` ZTF Cutouts — Per-Split Breakdown

Across all `25` FITS files in `data/raw/ztf_fits_cache/`:
- **Astrometric Standard:** `RADESYS = 'ICRS'`, `EQUINOX = 2000.0`, `CTYPE1 = 'RA---TPV'` (`25/25`).
- **Plate Scale & Angular Extent:** Pixel scale ranges narrowly from `1.0124"/px` (`cas`, `lac`) to `1.0128"/px` (`hya`, `tri`). Full cutout angular width spans `0.139°` (`494 px`) to `0.288°` (`1025 px`).
- **Bright-Star Density Deficiency:** Across `17,455` catalogued stars in `24` annotated cutouts, only **`13` stars** have `G <= 6.5` (and **`28` stars** have `G <= 8.0`). Even in ZTF cutouts named after constellation targets (`f02_uma`, `f05_leo`, `f09_cyg`, `f13_cas`, `f15_tau`, `f16_ori`), maximum bright-star count per cutout is `3` (`f16_ori`), which geometrically cannot form even a 4-star quad covering the constellation figure.

**Verdict for `ds01-v1.0`:** Suitable **exclusively** for (a) Phase 2 point-source detection evaluation (`RO1/RO2`), and (b) future Phase 3 negative/out-of-scope rejection checks (verifying that a narrow-field sub-degree starfield rejects all 10 constellations as `"Unknown"` rather than hallucinatory matches). **Not usable for positive constellation recognition.**

### 2.2 ESA/Hubble Akira Fujii Photographs — Per-Image Assessment (Part D)

Inspection via `PIL.Image` EXIF and XMP bytes confirmed that all `5` files carry prose captions (`EXIF Tag 270` and `photoshop:Credit/Source`) and **zero metric camera metadata** (`FocalLength`, `FocalLengthIn35mmFilm`, `GPS`, `Make/Model`, and `WCS` are all absent):

| Image File | Native Dims (`W×H`) & SHA-256[:16] | Verified Metadata Found | Calibration Gaps (FOV / Scale / Orientation / WCS) | Reference Star Association | Constellation Suitability Verdict & Required Remediation |
|---|---|---|---|---|---|
| `cassiopeia_opo0613c.jpg` | `770×631`, `3795d9c02e04750d` | `EXIF 270`: *"back-yard view of the constellation Cassiopeia was taken by Akira Fujii..."*; `XMP`: `Source="ESA/Hubble"`, `Credit="A. Fujii"` | **All Unknown:** No FOV, pixel scale (`"/px`), camera focal length, North/East parity, or WCS solution | **None** (`0` verified Gaia/Hipparcos pixel matches; edge-on galaxy near `x≈767` unlabelled) | **Unsuitable as-is.** Requires independent blind WCS plate solve + bright-star cross-match for qualitative visual check only; replace with open `CC0`/`CC-BY` photo for benchmarks. |
| `cygnus_heic0720c.jpg` | `4863×3353`, `9fab51b924a5ce1b` | `EXIF 270`: *"...Summer Triangle... composed of... Vega, Altair and Deneb..."*; `XMP`: `Credit="A. Fujii"`, `DateCreated="2007-12-11T10:00:00"` | **All Unknown:** Very wide field (`~30°–50°` inferred visually, unverified); optical distortion unmodeled; no WCS | **None** (depicts multiple constellations: `Cyg + Lyr + Aql`) | **Unsuitable as-is.** Significant wide-angle barrel/gnomonic projection curvature expected; requires `TAN-SIP` blind solve + multi-constellation GT labels; copyrighted (`UD-008`). |
| `orion_opo0205b.jpg` | `1598×2000`, `f18d39ca981d434a` | `EXIF 270`: *"Ground-based image of the Constellation of Orion... Great Nebula in Orion"*; `XMP`: `Source="ESA/Hubble"`, `Credit="Akira Fujii"` | **All Unknown:** No FOV, scale, orientation, or WCS; burned-in cyan watermark at bottom (`Akira Fujii`) | **None** (saturated guide stars `Betelgeuse`, `Rigel` + M42 nebula clutter) | **Unsuitable as-is.** Needs blind WCS plate solve; watermark triggers detector FPs; copyrighted third-party asset (`UD-008`). |
| `ursa_major_opo0706b.jpg` | `1293×1623`, `5b2b3f299822fbe8` | `EXIF 270`: *"...taken by Akira Fujii with a backyard telescope, shows the location... near the Big Dipper"*; `XMP`: `DateCreated="2007-03-06T19:00:00"` | **All Unknown:** No FOV, scale, orientation, or WCS; **cropped Big Dipper asterism only** (partial constellation) | **None** (includes close visual double Mizar/Alcor) | **Unsuitable as-is.** Filename implies full `UMa`, content shows partial Plough/Big Dipper only; requires blind WCS + open replacement for held-out testing. |
| `ursa_minor_heic0401g.jpg` | `2812×2778`, `b14d132aa34e7938` | `EXIF 270`: *"...shows the Plough (Ursa Major) in the lower right, and Ursa Minor to the left of centre"*; `XMP`: `Credit="Akira Fujii"` | **All Unknown:** No FOV, scale, orientation, or WCS | **None** (multi-constellation framing: `UMi` + partial `UMa`) | **Unsuitable as-is.** Multi-constellation framing contradicts filename alone; requires blind `TAN-SIP` WCS solve + multi-label GT + open license replacement. |

> **Important Epistemic Guardrail:** Filename tags (e.g., `ursa_major_opo0706b.jpg`) and `EXIF 270` marketing prose **do not constitute astrometric ground truth**. Neither image orientation (North-up / East-left vs. mirrored/rotated), optical focal length, nor exact star positions are verified until an independent WCS solution aligns image stars to an external astrometric catalogue within bounded residuals.

---

## 3. Exact Calibration Prerequisites for Uncalibrated Night-Sky Photos

To turn any real wide-field photograph into a valid recognition test sample (`data/annotations/` schema v1.0+ extended per [ARCHITECTURE.md §20.2](file:///d:/projects/constellation-detection/docs/context/ARCHITECTURE.md#L362-L386)), the following data is strictly required:
1. **Verified License Metadata:** Explicit `CC0`, `CC-BY`, or public-domain/NASA-PD provenance recorded per image before ingestion.
2. **Blind Astrometric WCS Calibration:** Solved offline `TAN` / `TAN-SIP` FITS WCS header (`CRVAL1/2`, `CRPIX1/2`, `CD1_1..CD2_2`, distortion coefficients `A_p_q`, `B_p_q`) produced independently of the recognition matcher under test (e.g., offline `Astrometry.net` solver or verified human-seeded calibration).
3. **Reference-to-Pixel Star Projection:** Propagated bright-star catalogue coordinates (`HIP` / `Yale BSC5`, `Vmag` within image limiting magnitude) projected into native OpenCV `(x_native_px, y_native_px)` coordinates and visually/residual-verified (`<= 2 px` median alignment residual).
4. **IAU Constellation Presence Labels:** Verified visible constellation codes (filtered against the 10-target list vs. non-target distractors) computed objectively from visible sky footprint + bright anchor visibility (`>= K` un-occluded asterism vertices in bounds), not from image filenames alone.

---

## 4. Summary of Data Readiness & Supported vs. Unsupported Experiments

| Category | Verified Concrete Status |
|---|---|
| **Verified Existing Data** | • `24` lossless ZTF cutouts (`ds01-v1.0`, `16 train / 4 val / 4 test`, `0.17°–0.29°` FOV)<br>• `17,455` Gaia DR3 projected point-source annotations (`schema_version 1.0.0`, `G ∈ [2.11, 19.00]`)<br>• `25` FITS headers (`ICRS`, `EQUINOX=2000.0`, `RA---TPV`, `1.0124–1.0128"/px`, including un-manifested `ztf_f18_aur`)<br>• `5` uncalibrated Akira Fujii ESA/Hubble Outreach JPEGs (`data/raw/*.jpg`) usable for visual/smoke checks only |
| **Missing Data** | • `data/catalogs/` bright-star catalogue (`Hipparcos I/311` + `Yale BSC5 V/50`)<br>• Official IAU constellation boundary polygons (`VI/49` / `VI/42`)<br>• Versioned `HIP`-keyed asterism stick-figure table for the 10 approved target constellations<br>• Openly licensed (`CC0`/`CC-BY`) wide-field astrophotography & smartphone night-sky images (`5°–60°` FOV) with verified WCS + constellation labels |
| **Data Needing Acquisition (Not Yet Downloaded)** | 1. Offline bright-star & boundary catalogue bundle (`V <= 8.0` Hipparcos `I/311` + Yale `V/50` cross-IDs + `VI/49` IAU boundaries + attributed asterism edges for the 10 target constellations — `< 5 MB` local).<br>2. Openly licensed wide-field evaluation corpus (`25–40` independent `CC0`/`CC-BY` DSLR + smartphone night-sky photos spanning all 10 constellations plus negative/non-target sky fields) with offline blind WCS calibration. |
| **Feasible Experiments Now** | • Phase 1 (`CV1/CV2/CV3`) & Phase 2A (`CV4`) point-source star detection ablation and latency/memory benchmarking on `ds01-v1.0`.<br>• Offline WCS math & FITS header unit tests (`TanSipWcs`).<br>• Optional PyTorch CPU (`StarCenterUNetMini`) training/timing feasibility checks on `ds01-v1.0`.<br>• Purely qualitative smoke runs of star detectors on `data/raw/*.jpg` (`latency_ms`, `top30_snr`). |
| **Unsupported Experiments Right Now** | • **Positive constellation recognition accuracy / F1 / confusion matrix** for any of the 10 target constellations (`Ori, UMa, UMi, Cas, Cyg, Lyr, Aql, Sco, Leo, Tau`).<br>• Quantitative evaluation of wide-field geometric distortion, multi-constellation disambiguation (`Cygnus + Lyra + Aquila`), partial occlusion sensitivity on real photos, or smartphone domain generalization (`RQ4`).<br>• End-to-end Phase 3 matcher false-match rate benchmarking against real sky catalogues (awaiting offline catalogue + calibrated wide-field benchmark). |
