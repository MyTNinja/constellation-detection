# Project Scope — Fully Local Vision-Based Constellation Detection and Recognition (`PROJECT_SCOPE.md`)

> **Last Updated:** 2026-11-22  
> **Repository Baseline:** `constellation-detection v0.1.0` (`main` @ `2fa1e13`)  
> **Governing Decision:** [ADR-017](./DECISIONS.md#adr-017-fully-local-cpu-first-execution-geometric-recognition-priority-and-feasibility-gated-ml)

---

## 1. Approved Project Title & Identity

**Approved Title:**  
**Fully Local Vision-Based Constellation Detection and Recognition Using Computer Vision, Geometric Pattern Matching, and Lightweight Machine Learning**

**Core Identity:** A 100% local, offline, sensor-free astronomical computer-vision system developed, executed, evaluated, and deployed strictly on local CPU hardware without cloud computing, hosted services, or runtime external APIs.

---

## 2. Primary Technical Architecture

The primary end-to-end architecture prioritizes deterministic classical computer vision and geometric pattern matching on local CPU hardware:

1. **Traditional CV Star Detection** — Preserved Phase 1 baseline detectors (`CV1`, `CV2`, `CV3`) plus a proposed improved classical CV detector addressing saturated guide-star recovery, sky background modeling, and scale-aware NMS (`[EXISTING Phase 1 + PROPOSED Core A]`).
2. **Geometric Star-Pattern Construction** — Construction of scale-, rotation-, translation-, and chirality-respecting geometric descriptors (e.g., normalized triangle invariants and/or 4-star quad geometric hashes) from detected `(x, y, flux)` star coordinates (`[PROPOSED Core B]`).
3. **Local Offline Astronomical Reference Catalogue** — Versioned local star table (Yale Bright Star Catalogue / Hipparcos subset) and IAU asterism/constellation definitions stored under `data/catalogs/` (`[PROPOSED]`).
4. **Geometric Constellation Recognition** — Candidate pattern matching against the offline local catalogue using spatial indexing (`cKDTree`) and geometric voting (`[PROPOSED Core C]`).
5. **Robust Correspondence Verification** — Geometric alignment (similarity/affine/RANSAC verification) verifying reprojection error and matched-star consistency (`[PROPOSED Core C]`).
6. **Confidence Scoring & Unknown-Pattern Rejection** — Calibrated match confidence estimation and explicit rejection of low-confidence, ambiguous, or out-of-scope sky fields (`[PROPOSED Core C]`).
7. **Fully Local Application** — Offline desktop/browser-local Python UI (e.g., Streamlit candidate) for image upload, star detection, constellation recognition overlay, confidence inspection, and local export (`[PROPOSED Core E]`).

> **Optional Feasibility-Gated Machine Learning (`Optional D`):**  
> Lightweight classical ML (future optional `scikit-learn`) and compact PyTorch CPU models (such as the existing `StarCenterUNetMini` infrastructure) remain **strictly optional** and may be adopted into the main pipeline **only if** local CPU timing, memory, and held-out verified ground-truth benchmarks justify their inclusion over classical CV alone.

---

## 3. Approved Research Objectives (`RO1–RO6`)

| ID | Research Objective | Implementation Status |
|---|---|---|
| **RO1** | Preserve and benchmark the existing Phase 1 traditional CV detectors (`global_threshold`, `CV2_AdaptiveTopHat`, `CV3_MultiScaleDoG`). | `[EXISTING]` Implemented in `src/` and benchmarked on `ds01-v1.0` |
| **RO2** | Develop an improved classical CV star detector addressing saturated guide-star loss, extended-source FPs, and scale-unaware NMS. | `[PROPOSED]` Planned Core A (`Phase 2`) |
| **RO3** | Develop scale-, rotation-, and translation-invariant geometric star-pattern descriptors and local offline reference data. | `[PROPOSED]` Planned Core B & `catalog/` (`Phase 3`) |
| **RO4** | Implement and evaluate geometric constellation recognition with robust correspondence matching and unknown-pattern rejection. | `[PROPOSED]` Planned Core C (`Phases 3–4`) |
| **RO5** | Investigate lightweight CPU-compatible ML (classical ML and/or compact PyTorch CPU) only if justified by feasibility and verified performance gains. | `[OPTIONAL / GATED]` PyTorch CPU infra `[EXISTING]`; `scikit-learn` & benchmarks `[PROPOSED]` |
| **RO6** | Develop a fully local offline application to upload night-sky photos, inspect overlays, and save outputs locally. | `[PROPOSED]` Planned Core E (`Phase 5`) |

---

## 4. Approved Initial Constellation Scope (`Phase 3` Milestone 1)

The first recognition milestone explicitly targets **ten prominent northern/seasonal constellations**:

1. **Orion** (`Ori`)
2. **Ursa Major** (`UMa`)
3. **Ursa Minor** (`UMi`)
4. **Cassiopeia** (`Cas`)
5. **Cygnus** (`Cyg`)
6. **Lyra** (`Lyr`)
7. **Aquila** (`Aql`)
8. **Scorpius** (`Sco`)
9. **Leo** (`Leo`)
10. **Taurus** (`Tau`)

**Scope & Architecture Boundaries:**
- The local reference-data schema and matcher must remain **extensible** so additional IAU constellations can be added later without redesigning the core pipeline.
- The system explicitly **does NOT claim** support for all 88 IAU constellations until catalogue entries, verified wide-field evaluation sets, and rejection benchmarks cover them.

---

## 5. Target Hardware & Fully Local Operational Constraints

- **Target Local Machine:** Windows 11 (`AMD64`), Intel Core i3-8130U @ `2.20 GHz` (`2` physical cores / `4` threads), `8 GB` RAM (`7.91 GiB` physical total), Intel UHD Graphics 620 (no CUDA-capable GPU), local disk storage (`~1.14 TB` in project brief; `~198 GiB` free across mounted `C:\` and `D:\` during audit).
- **Explicit Exclusions (`ADR-001`, `ADR-003`, `ADR-007`, `ADR-008`, `ADR-017`):**
  - **No Google Colab**, **no cloud GPU training**, **no Google Drive dependencies**, **no cloud storage dependencies**, **no hosted inference**.
  - **No runtime external API calls**, **no remote databases**, and **no online catalogue lookups** during normal application operation (internet may be used manually offline/beforehand to fetch static data stored locally).
  - **No device sensors** (GPS, compass/magnetometer, gyroscope, accelerometer, clock ephemeris).
  - **No heavy DL frameworks or backbones** (no TensorFlow/Keras/JAX; no `VGG`/`ResNet`/`YOLO`/`ViT`).
  - **No fabricated ground truth** and **no unverified predictions used as ground truth**.

---

## 6. Preserved Technical Assets & Future Optional Dependencies

- **Preserved Existing Assets (`src/`, `tests/`, `scripts/`, `data/`):**
  - Phase 1 CV detectors, shared `cKDTree` NMS, SNR diagnostics, CSV export, and Phase 1 demo notebook.
  - WCS/FITS projection, verified annotation schema validator, group-split manifest checker, dataset integrity auditor, and `ds01-v1.0` local pilot dataset (`24` ZTF+Gaia DR3 cutouts).
  - Hungarian one-to-one evaluator (`matching.py`), CPU-compatible artifact manager (`manager.py`), runtime seeder/device verifier (`runtime/`), Phase 2 visualizations (`phase2_diagnostics.py`), and `StarCenterUNetMini` + PyTorch CPU training/inference suite retained for the Optional D feasibility study.
- **Future Optional Dependencies (Not Yet Installed):**
  - `scikit-learn`: candidate future optional dependency for lightweight classical ML experiments (`Optional D / Phase 2–4`), pending approval when that phase starts.
  - `streamlit`: candidate future optional dependency for the offline local web/desktop application (`Core E / Phase 5`), pending approval when Phase 5 starts.
