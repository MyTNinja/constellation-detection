# Datasets and Astronomical Reference Catalogues

## 1. Ground-Truth Separation Policy (`ADR-008`)

- **Predictions** (`outputs/predictions/`, CSV columns `rank,x_px,y_px,flux_score`) are **never** treated as ground truth.
- **Verified Ground Truth** (`data/annotations/`) must originate from independently verified astrometric cross-matches (e.g., FITS WCS + Gaia DR3) or audited manual/plate-solved annotations.
- **Synthetic Starfields** are used strictly for unit tests, coordinate-transform verification, and demo fallbacks—never to claim real-sky detection or recognition accuracy.

## 2. Local Datasets & Provenance

| Dataset / Asset | Location (Local Only, Git-Ignored) | Status | Provenance & Use |
|---|---|---|---|
| Phase 1 ESA/Hubble Sample Images | `data/raw/` (via `scripts/download_phase1_samples.py`) | **Unannotated** | Qualitative Phase 1 CV visualization & latency checks only; **no** star-level GT |
| `ds01-v1.0` ZTF + Gaia DR3 Pilot (`24` cutouts) | `data/raw/`, `data/annotations/`, `data/splits/` (via `scripts/prepare_phase2_pilot_dataset.py`) | **Verified Local Pilot** | FITS WCS projection cross-matched to Gaia DR3; used for supervised star-detection benchmarking |
| Wide-Field Annotated Constellation Benchmark | `data/` | **Planned** | Required before claiming real-sky constellation recognition accuracy across all 10 target constellations |

## 3. Local Offline Astronomical Catalogue

- **Scope (`Phase 3` Milestone 1):** Covers **10 prominent constellations**: Orion (`Ori`), Ursa Major (`UMa`), Ursa Minor (`UMi`), Cassiopeia (`Cas`), Cygnus (`Cyg`), Lyra (`Lyr`), Aquila (`Aql`), Scorpius (`Sco`), Leo (`Leo`), and Taurus (`Tau`).
- **Offline Operation (`ADR-017`):** All catalogue tables and asterism definitions reside locally; no runtime online queries (e.g., SIMBAD/Vizier/Astrometry.net API) occur during normal execution.
- **Extensible Schema:** Additional IAU constellations can be appended to the local catalogue without changing the core matcher, though all 88 IAU constellations are not currently claimed.

## 4. Split Integrity & Zero Leakage

- Train/validation/test splits are partitioned strictly at the **image / sky-field / observing-session** level and audited via `constellation_detection.datasets.manifest` and `audit.py`.
- Normalization statistics, detection thresholds, and hyperparameters are never fit on validation or test partitions.
- Copyrighted night-sky photographs (e.g., Akira Fujii imagery) are never redistributed in Git.
