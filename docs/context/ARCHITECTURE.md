# System Architecture — Fully Local Vision-Based Constellation Detection and Recognition

> **Last Updated:** 2026-11-22  
> **Repository Baseline:** `constellation-detection v0.1.0` (`main` @ `2fa1e13`)  
> **Project Title:** Fully Local Vision-Based Constellation Detection and Recognition Using Computer Vision, Geometric Pattern Matching, and Lightweight Machine Learning

---

## 1. Document Purpose & Source Authority

This document is the permanent, repository-resident technical architecture reference for the project. It consolidates verified code facts, approved Fully Local specifications, and historical provenance into a single authoritative reference.

### Source Priority Hierarchy
When interpreting or extending the architecture, sources are weighed strictly in the following order:
1. **Actual existing implementation:** [src/constellation_detection/](../../src/constellation_detection/__init__.py), [tests/](../../tests/__init__.py), [scripts/](../../scripts/prepare_phase2_pilot_dataset.py), [pyproject.toml](../../pyproject.toml), [requirements-local-cpu.txt](../../requirements-local-cpu.txt), [notebooks/phase1_traditional_cv_demo.ipynb](../../notebooks/phase1_traditional_cv_demo.ipynb).
2. **Approved Fully Local Direction (`2026-11-22`, `ADR-017`):** [PROJECT_SCOPE.md](./PROJECT_SCOPE.md), [RESEARCH_QUESTIONS.md](./RESEARCH_QUESTIONS.md), [DEVELOPMENT_ROADMAP.md](./DEVELOPMENT_ROADMAP.md), and [DECISIONS.md](./DECISIONS.md).
3. **Prior project briefs (historical planning context only):** `project-brief_v2.md` *(superseded on cloud/mandatory-DL assumptions by `ADR-017`)* and `project-brief.md` *(superseded)*.
4. **Repository policy & legacy notebooks:** [README.md](../../README.md), [AGENTS.md](../../AGENTS.md), and external reference notebooks (`01_Project_Initialization_and_CV_Detectors.ipynb`, `constellation-extraction.ipynb`, `combined-deep-learning-notebook.ipynb`).
5. **Audit baseline:** Complete Repository Intelligence Audit + Local CPU Environment Baseline ([ENVIRONMENT.md](../ENVIRONMENT.md)).

### Status Tag Legend
- **`[IMPLEMENTED]`** — Verified present in active tracked code and executed locally.
- **`[HISTORICAL REFERENCE]`** — Preserved in pre-migration notebooks outside the repository for provenance only.
- **`[PROPOSED]`** — Planned in `project-brief_v2.md` or recommended by Task 01 audit; **not yet built**.
- **`[DISCREPANCY]`** — Documented contradiction between briefs, legacy notebooks, and/or active code (preserved transparently rather than overwritten).

---

## 2. Project Overview

The project investigates a **purely vision-based** system that detects stars in uploaded night-sky photographs and recognizes constellation patterns using image-derived visual evidence, geometric/graph spatial relationships, astronomical reference catalogues, and deep learning.

- **Included Input Modality:** Single or multi-frame night-sky photographs spanning DSLR/CCD astrophotography and consumer smartphone captures.
- **Excluded Modalities:** **Sensor-based identification is strictly excluded.** The system must never rely on GPS coordinates, timestamps/clock lookups for sky ephemeris, magnetometers/compasses, gyroscopes, accelerometers, or device orientation metadata to infer which constellation is visible.
- **Role of Astronomical Catalogues:** Celestial star catalogues and IAU constellation definitions are permitted strictly as **geometric reference templates/priors** matched against star patterns extracted visually from the photograph.

---

## 3. Research Objectives

Aligned with [PROJECT_SCOPE.md](./PROJECT_SCOPE.md) and `ADR-017`:

| ID | Approved Research Objective (`2026-11-22`) | Target Phase | Current Status |
|---|---|---|---|
| **RO1** | Preserve and benchmark the existing Phase 1 traditional CV detectors | Phase 1 | **`[IMPLEMENTED — FROZEN]`** Benchmarks recorded on 5 Hubble images & `ds01-v1.0` |
| **RO2** | Develop an improved classical CV star detector | Phase 2 | **`[PROPOSED]`** Core A additive detector (preserving Phase 1) |
| **RO3** | Develop scale-, rotation-, and translation-invariant geometric star-pattern descriptors and local offline reference data | Phase 3 | **`[PROPOSED]`** Mandatory core (`data/catalogs/`, initial 10 constellations) |
| **RO4** | Implement and evaluate geometric constellation recognition with robust correspondence matching and unknown-pattern rejection | Phases 3–4 | **`[PROPOSED]`** Mandatory core |
| **RO5** | Investigate lightweight CPU-compatible ML (classical ML and/or compact PyTorch CPU) only if justified by feasibility and performance | Phases 2–4 | **`[OPTIONAL / GATED]`** PyTorch CPU infra `[IMPLEMENTED]`; CPU feasibility benchmark `[PROPOSED]` |
| **RO6** | Develop a fully local offline application | Phase 5 | **`[PROPOSED]`** Offline CPU upload & visualization UI |

---

## 4. Research Questions

Defined in full with required evidence gates in [RESEARCH_QUESTIONS.md](./RESEARCH_QUESTIONS.md):

- **RQ1:** How effectively do traditional and improved classical computer-vision star detectors perform across varying sky backgrounds, star brightnesses (including saturated guide stars), and noise levels when evaluated against verified astrometric ground truth?
- **RQ2:** Which scale- and rotation-invariant geometric star-pattern representations (e.g., normalized triangle descriptors vs. geometric-hash quads) and correspondence verification schemes provide the highest constellation recognition accuracy and robustness to false stars and partial visibility?
- **RQ3:** Can lightweight, CPU-feasible machine learning (tabular classical ML candidate filtering and/or compact PyTorch CPU models) measurably improve star detection or downstream constellation recognition over traditional CV within an `8 GB` CPU-only budget?
- **RQ4:** How well does a fully local CV + geometric matching pipeline generalize from controlled astrophotography to noisy, wide-field, or partially occluded night-sky photographs under offline desktop execution?

---

## 5. Current Phase & Progressive Development Roadmap

Full exit gates live in [DEVELOPMENT_ROADMAP.md](./DEVELOPMENT_ROADMAP.md):

| Phase | Scope | Status (`main` @ `2fa1e13`) | Role in System |
|---|---|---|---|
| **Phase 0** | Literature review & legacy notebook audit | Completed | Preparation |
| **Phase 1** | Traditional CV baseline (`CV1`, `CV2`, `CV3`, NMS, SNR, CSV, plots) | **`[IMPLEMENTED — FROZEN]`** | Preserved control baseline (`RO1`) |
| **Phase 2** | Core A improved CV + verified GT benchmarking + Optional D CPU feasibility study | **`[IN PROGRESS — INFRA READY]`** | Local `ds01-v1.0` & PyTorch/matching infra built; Core A & CPU feasibility next |
| **Phase 3** | Offline local catalogue (`data/catalogs/`) + Core B/C geometric recognition (10 initial constellations) | **`[PROPOSED]`** | Primary recognition core (`RO3–RO4`) |
| **Phase 4** | Perturbation stress tests, multi-constellation wide-field & conditional Optional D integration | **`[PROPOSED]`** | Robustness & justified hybrid gating |
| **Phase 5** | Fully local offline Python CPU UI application | **`[PROPOSED]`** | End-user offline deployment (`RO6`) |

---

## 6. Completed Components (`[IMPLEMENTED — Phase 1]`)

Every active production, configuration, utility, notebook, and test artifact verified inside the repository:

| Component / Module | Role | Key Public Symbols / Scope | Test Coverage |
|---|---|---|---|
| [src/constellation_detection/\_\_init\_\_.py](../../src/constellation_detection/__init__.py) | Package metadata | `__version__ = "0.1.0"` | Tested across suite |
| [src/constellation_detection/config.py](../../src/constellation_detection/config.py) | Portable path resolution (`CONSTELLATION_*` env vars, JSON config) | `ProjectPaths`, `get_default_project_root()`, `is_colab_runtime()` | [tests/test_config.py](../../tests/test_config.py) |
| [src/constellation_detection/runtime/](../../src/constellation_detection/runtime/__init__.py) | Deterministic seeding, env snapshots & CPU/device verification | `seed_everything()`, `resolve_device()`, `collect_env_snapshot()` | [tests/test_runtime.py](../../tests/test_runtime.py) |
| [src/constellation_detection/artifacts/](../../src/constellation_detection/artifacts/__init__.py) | Atomic run bundles, SHA-256 checksums, `weights_only=True` CPU parity | `RunArtifactManager`, `load_weights_artifact()`, `verify_imported_bundle()` | [tests/test_artifacts.py](../../tests/test_artifacts.py) |
| [src/constellation_detection/image/io.py](../../src/constellation_detection/image/io.py) | OpenCV image loading & file validation (`uint8` and raw image arrays) | `load_image(path, grayscale=False)` | [tests/test_image_io.py](../../tests/test_image_io.py) |
| [src/constellation_detection/image/preprocessing.py](../../src/constellation_detection/image/preprocessing.py) | Grayscale conversion & Gaussian smoothing | `to_grayscale()`, `apply_gaussian_blur()`, `preprocess_image()` | [tests/test_preprocessing.py](../../tests/test_preprocessing.py) |
| [src/constellation_detection/detection/nms.py](../../src/constellation_detection/detection/nms.py) | Vectorized spatial Non-Maximum Suppression via `cKDTree` | `fast_nms_stars(stars_list, min_dist_px=10.0, max_candidates=250)` | [tests/test_nms.py](../../tests/test_nms.py) |
| [src/constellation_detection/detection/traditional/threshold.py](../../src/constellation_detection/detection/traditional/threshold.py) | CV1 Global Threshold detector baseline (`RO1`) | `DETECTOR_NAME = "global_threshold"`, `detect_stars_global_threshold()` | [tests/test_threshold.py](../../tests/test_threshold.py) |
| [src/constellation_detection/detection/traditional/tophat.py](../../src/constellation_detection/detection/traditional/tophat.py) | CV2 Adaptive Top-Hat detector baseline (`RO1`) | `DETECTOR_NAME = "CV2_AdaptiveTopHat"`, `detect_stars_adaptive_tophat()` | [tests/test_tophat.py](../../tests/test_tophat.py) |
| [src/constellation_detection/detection/traditional/dog.py](../../src/constellation_detection/detection/traditional/dog.py) | CV3 Multi-Scale DoG detector baseline (`RO1`) | `DETECTOR_NAME = "CV3_MultiScaleDoG"`, `detect_stars_multiscale_dog()` | [tests/test_dog.py](../../tests/test_dog.py) |
| [src/constellation_detection/datasets/](../../src/constellation_detection/datasets/__init__.py) | FITS/TAN-SIP/TPV WCS projection, schema v1.0.0 GT validation, split leakage audit & `StarHeatmapDataset` | `TanSipWcs`, `validate_annotation_record()`, `verify_split_disjointness()`, `audit_pilot_dataset()`, `StarHeatmapDataset` | [tests/test_datasets.py](../../tests/test_datasets.py) |
| [src/constellation_detection/detection/dl/](../../src/constellation_detection/detection/dl/__init__.py) | Optional compact PyTorch CPU architecture & tiled peak extractor (`RO5`) | `StarCenterUNetMini`, `build_model()`, `detect_stars_dl()`, `extract_peaks_from_heatmap()` | [tests/test_dl_pipeline.py](../../tests/test_dl_pipeline.py) |
| [src/constellation_detection/training/](../../src/constellation_detection/training/__init__.py) | Optional CPU/deterministic PyTorch training engine & focal/offset loss (`RO5`) | `TrainingConfig`, `StarCenterLoss`, `run_training()` | [tests/test_dl_pipeline.py](../../tests/test_dl_pipeline.py) |
| [src/constellation_detection/evaluation/diagnostics.py](../../src/constellation_detection/evaluation/diagnostics.py) | Ground-truth-free annulus SNR & summary helpers | `compute_star_annulus_snr()`, `summarize_detector_result()` | [tests/test_diagnostics.py](../../tests/test_diagnostics.py) |
| [src/constellation_detection/evaluation/export.py](../../src/constellation_detection/evaluation/export.py) | Unverified prediction CSV serialization & schema loader | `PREDICTION_CSV_COLUMNS`, `build_image_output_stem()`, `export_predictions_csv()`, `load_predictions_csv()` | [tests/test_compare_and_export.py](../../tests/test_compare_and_export.py) |
| [src/constellation_detection/evaluation/compare.py](../../src/constellation_detection/evaluation/compare.py) | Deterministic resizing, multi-detector execution, leaderboard aggregation | `resize_to_max_dim()`, `run_all_detectors()`, `evaluate_image_detectors()`, `build_detector_leaderboard()` | [tests/test_compare_and_export.py](../../tests/test_compare_and_export.py) |
| [src/constellation_detection/evaluation/matching.py](../../src/constellation_detection/evaluation/matching.py) | Verified GT Hungarian one-to-one matching, PR-AUC, `saturated_recall`, val threshold sweep | `match_detections_to_ground_truth()`, `compute_average_precision()`, `select_best_threshold()`, `evaluate_phase1_baselines_on_manifest()` | [tests/test_matching.py](../../tests/test_matching.py) |
| [src/constellation_detection/visualization/](../../src/constellation_detection/visualization/__init__.py) | Headless Agg Phase 1 1×4 CV panels & Phase 2 loss/GT-match overlays | `DETECTOR_COLORS`, `plot_detector_diagnostics()`, `plot_training_curves()`, `plot_star_detection_matches()` | [tests/test_overlays.py](../../tests/test_overlays.py), [tests/test_phase2_visualization.py](../../tests/test_phase2_visualization.py) |
| [scripts/](../../scripts/prepare_phase2_pilot_dataset.py) | Phase 1 sample downloader & local offline `ds01-v1.0` ZTF+Gaia pilot builder | `download_phase1_samples()`, `prepare_phase2_pilot_dataset` | [tests/test_download_samples.py](../../tests/test_download_samples.py) |
| [notebooks/phase1_traditional_cv_demo.ipynb](../../notebooks/phase1_traditional_cv_demo.ipynb) | 4-cell executed Phase 1 benchmark/demo (with deterministic synthetic fallback) | Calls package APIs; writes gitignored `outputs/` | Verified locally |
| [notebooks/experiments/phase2_pytorch_star_detection.ipynb](../../notebooks/experiments/phase2_pytorch_star_detection.ipynb) | Thin orchestration notebook for Phase 1 GT baseline vs. optional `StarCenterUNetMini` | Calls `constellation_detection` (`RUN_TRAINING` dry-run verified) | AST/JSON validated (`main`) |

---

## 7. Proposed Components (`[PROPOSED — Phases 2–5]`)

All modules below remain **to be built** on a dedicated feature branch under [AGENTS.md](../../AGENTS.md) §9:

| Proposed Module / Package | Target Phase | Intended Responsibility |
|---|---|---|
| `src/constellation_detection/detection/traditional/` *(additive Core A module)* | Phase 2 (`RO2`) | Improved classical CV star detector: 2D sky background estimation, saturated guide-star recovery, PSF/roundness filtering, scale-aware NMS (preserving frozen Phase 1 detectors untouched). |
| Optional CPU feasibility & classical ML refiner *(e.g. `detection/ml/`, gated)* | Phase 2 / 4 (`RO5`) | Local CPU timing/RAM benchmark comparing frozen CV, Core A CV, optional `scikit-learn` candidate classifier (future dependency), and existing `StarCenterUNetMini` CPU path. |
| `src/constellation_detection/catalog/` + `data/catalogs/` | Phase 3 (`RO3`) | Offline local astronomical reference catalogue (Yale BSC5 / Hipparcos bright subset) + canonical IAU asterism edges for the **10 initial constellations** (extensible schema). |
| `src/constellation_detection/recognition/` | Phases 3–4 (`RO3–RO4`) | Scale/rotation/chirality-invariant geometric star descriptors (triangles / quad hashes), `cKDTree` matching, similarity/RANSAC verification, calibrated confidence & `"Unknown / Low Confidence"` rejection. |
| `src/constellation_detection/app/` | Phase 5 (`RO6`) | 100% offline local Python CPU UI (Streamlit candidate, future dependency) with upload validation, RAM caps, visual asterism overlay & local export. |

---

## 8. Full System Architecture

The end-to-end architecture emphasizes **Traditional CV + Geometric Constellation Matching** locally on CPU, with **Optional Feasibility-Gated ML**:

```mermaid
flowchart TD
    A["Input Night-Sky Photo (Local Disk / Upload) [IMPLEMENTED: image.io]"] --> B["Validation, Scale Metadata & Preprocessing [IMPLEMENTED + PROPOSED]"]
    B --> C1["Phase 1 Frozen CV Baselines: CV1, CV2, CV3 [IMPLEMENTED]"]
    B --> C2["Core A: Improved Classical CV Detector (Background + Saturated Core + Scale NMS) [PROPOSED]"]
    C2 -. "Optional D (RO5 Gated): Lightweight ML Refiner / Compact PyTorch CPU [OPTIONAL]" .-> D["Unified Star Candidates: stars_xyf (N, 3) [IMPLEMENTED CONTRACT]"]
    C1 --> D
    D --> E["Core B: Invariant Geometric Pattern Descriptors (Triangles / Quads) [PROPOSED: recognition/]"]
    F["Local Offline Reference Catalogue (Yale BSC5 + IAU 10 Constellations in data/catalogs/) [PROPOSED: catalog/]"] --> G["Core C: Geometric Lookup, RANSAC Verification & Unknown Rejection [PROPOSED: recognition/]"]
    E --> G
    D --> H1["Verified Detection Evaluation & CPU Timing/RAM Benchmarks [IMPLEMENTED: matching.py]"]
    G --> H2["Verified Recognition Evaluation & Perturbation Stress Tests [PROPOSED]"]
    G --> I["Core E: Offline Local UI App (Overlay, Confidence, Local Save) [PROPOSED: app/]"]
```

---

## 9. Traditional CV Architecture (`[IMPLEMENTED — Phase 1 Baseline]`)

### 9.1 Historical Prototype (`[HISTORICAL REFERENCE]`)
The original pre-Phase-1 prototype (`d:\potential captone\notebooks\reference\constellation-extraction.ipynb`, 13 cells, Sem V IVP Mini Project) demonstrated a basic manual sequence on two unbundled images (`cassiopeia.jpg` and `ursaminor.jpg`):
- `cv2.imread()` (displayed via `plt.imshow` without BGR→RGB conversion) → `cv2.cvtColor(BGR2GRAY)` → `GaussianBlur((5,5), 0)` → fixed `cv2.threshold(blur, 127, 255, THRESH_BINARY)` → `MORPH_OPEN` with `(4,4)` `MORPH_ELLIPSE` → `cv2.findContours(RETR_EXTERNAL, CHAIN_APPROX_NONE)` → `getSortedAreaCoordinates()` (integer `int(m10/m00)` centroids keyed in a dict by contour area with a `area + 0.0001` collision bug) → all-pairs Euclidean distance connection using hardcoded per-image constants (`max_distance = 225` for Cassiopeia, `140` for Ursa Minor).
- It detected 5 stars in Cassiopeia and 7 stars in Ursa Minor, performing **no** constellation identification, **no** sub-pixel centroiding, **no** background modeling, and **no** quantitative evaluation.

### 9.2 Shared Phase 1 Preprocessing & Working-Resolution Normalization (`[IMPLEMENTED]`)
1. **Image Ingestion (`load_image`):** Validates path existence/non-emptiness and decodes 8-bit `uint8` BGR (`(H, W, 3)`) or grayscale (`(H, W)`) via OpenCV ([io.py](../../src/constellation_detection/image/io.py)).
2. **Proportional Downscaling (`resize_to_max_dim`):** When `max(H, W) > max_dim` (`800` default), scales using `scale = max_dim / max(H, W)` and `cv2.INTER_AREA` to `(round(W * scale), round(H * scale))` ([compare.py](../../src/constellation_detection/evaluation/compare.py#L61-L94)).
3. **Grayscale & Smoothing (`preprocessing.py`):** `to_grayscale()` handles 2D, 1-channel, 3-channel BGR, and 4-channel BGRA inputs; `apply_gaussian_blur()` executes `cv2.GaussianBlur`.

> **Documented Discrepancy — CLAHE (`[DISCREPANCY]`):**  
> `project-brief_v2.md` (line 169) states that Phase 1 includes *"CLAHE enhancement"*. However, direct inspection proves **CLAHE is absent from both `01_Project_Initialization_and_CV_Detectors.ipynb` and `src/constellation_detection/`**. Line 163 of the Colab baseline explicitly records the deliberate rejection of CLAHE: `# Normalize Top-Hat response to full [0, 255] dynamic range without CLAHE noise amplification`. This decision is recorded in [ADR-006](./DECISIONS.md#adr-006-reject-clahe-in-phase-1-top-hat-preprocessing).

### 9.3 Shared Vectorized Non-Maximum Suppression (`[IMPLEMENTED]`)
Implemented identically in Colab Cell 2 and [nms.py](../../src/constellation_detection/detection/nms.py#L13-L76):
- **Function:** `fast_nms_stars(stars_list, min_dist_px=10.0, max_candidates=250) -> np.ndarray` (`float32`, shape `(N, 3)`).
- **Procedure:**
  1. Sort candidates descending by `brightness_score = s[2]`.
  2. **Truncate raw candidate pool to `max_candidates * 2` (`500` by default) *before* spatial NMS.**
  3. Build `scipy.spatial.cKDTree` on `(x, y)` coordinates (`float32`).
  4. Greedily retain highest-scoring unsuppressed candidate `i` (up to `max_candidates = 250`) and suppress all lower-ranked neighbors (`nb > i`) within Euclidean radius `<= min_dist_px` (`10.0` px inclusive).

### 9.4 Three Implemented Phase 1 Detectors (`[IMPLEMENTED]`)

| Property | CV1: Global Threshold | CV2: Adaptive Top-Hat | CV3: Multi-Scale DoG |
|---|---|---|---|
| **Colab Class (`name`)** | `GlobalThresholdDetector` (`"CV1_GlobalThreshold"`) | `AdaptiveTopHatDetector` (`"CV2_AdaptiveTopHat"`) | `MultiScaleDoGDetector` (`"CV3_MultiScaleDoG"`) |
| **Package Function (`DETECTOR_NAME`)** | `detect_stars_global_threshold()` (`"global_threshold"`) | `detect_stars_adaptive_tophat()` (`"CV2_AdaptiveTopHat"`) | `detect_stars_multiscale_dog()` (`"CV3_MultiScaleDoG"`) |
| **Source File** | [threshold.py](../../src/constellation_detection/detection/traditional/threshold.py) | [tophat.py](../../src/constellation_detection/detection/traditional/tophat.py) | [dog.py](../../src/constellation_detection/detection/traditional/dog.py) |
| **Background / Enhancement** | `GaussianBlur((5,5), sigmaX=0)` | Elliptical `19×19` White Top-Hat → `GaussianBlur((3,3), sigmaX=0.8)` → `NORM_MINMAX` to `[0,255]` `uint8` | Elliptical `19×19` White Top-Hat → `GaussianBlur((3,3), sigmaX=0.8)` → `NORM_MINMAX` to `[0,255]` `uint8` → `float32 / 255.0` |
| **Detection Mechanism** | Binary threshold `clip(mean + 2.5*std, 55.0, 180.0)` → `(2,2)` `MORPH_OPEN` → `findContours(RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)` | `adaptiveThreshold(GAUSSIAN_C, blockSize=31, C=-18.0)` **AND** global gate `max(28.0, median + 3.2*std)` → `(2,2)` `MORPH_OPEN` → `connectedComponentsWithStats(connectivity=8)` | `skimage.feature.blob_dog(min_sigma=1.1, max_sigma=4.0, sigma_ratio=1.5, threshold=0.16)` |
| **Size Filter** | Reject `area > 350.0` | Keep `2 <= area <= 180` | Dynamic patch radius `max(2, round(sigma * sqrt(2)))` |
| **Centroid Calculation** | `cv2.moments(cnt)`; if `m00 == 0`: vertex mean (`src/`) or `cnt[0][0]` (Colab) | Flux-weighted centroid over component pixels on `norm_th` (`float64` in `src/`) | Flux-weighted centroid over clipped square patch on `norm_th` (`float64` in `src/`) |
| **Brightness Score** | `blurred[iy, ix] * sqrt(max(1.0, min(area, 25.0)))` | `peak_val * sqrt(min(area, 20.0))` | `peak_val * sigma` |
| **NMS Defaults** | `min_dist_px=10.0, max_candidates=250` | `min_dist_px=10.0, max_candidates=250` | `min_dist_px=10.0, max_candidates=250` |
| **Mask Output** | Binary mask after `(2,2)` opening | Combined binary mask after `(2,2)` opening | Zero-filled mask with radius-4 circles at final detections (`thickness=-1` in `src/`, `1` in Colab) |

### 9.5 Colab-to-Package Migration Fidelity & Differences
Running the Colab baseline and the local package on the same 5 ESA/Hubble images yields **exact 15-for-15 numerical parity** on both `total_stars` and `top30_snr`. Minor structural and bug-fix differences introduced during modularization ([ADR-016](./DECISIONS.md#adr-016-phase-1-colab-to-package-migration-adjustments)):
- **API Parameterization (`[KNOWN LIMITATION]`):** Colab exposed detector hyperparameters via class `__init__`; `src/` replaced classes with functions exposing only `min_dist_px` and `max_candidates`, hardcoding detector thresholds/kernels as module constants.
- **Name Drift (`[DISCREPANCY]`):** CV1's string identifier changed from `"CV1_GlobalThreshold"` in Colab to `"global_threshold"` in [threshold.py](../../src/constellation_detection/detection/traditional/threshold.py#L20) (both names are mapped in `DETECTOR_COLORS` inside [overlays.py](../../src/constellation_detection/visualization/overlays.py#L23-L28)).
- **`resolution` Metadata Bug Fixed:** Colab `metrics_df` logged **native** image dimensions (e.g., `4863x3353`) even though predictions were in working resolution (`800x552`); [compare.py](../../src/constellation_detection/evaluation/compare.py#L155-L185) fixes this to report working dimensions.
- **Edge-Case & Export Hardening:** `threshold.py` uses contour vertex mean on `m00==0`; `tophat.py` falls back to unweighted pixel mean instead of skipping `total_flux <= 0`; `dog.py` uses `round(bx/by)` instead of `int(bx/by)`; `export.py` preserves unrounded `float64` coordinates and writes header-only CSVs for empty detections.

---

## 10. Optional Machine Learning Architecture (`[IMPLEMENTED SCAFFOLDING / OPTIONAL GATED — RO5]`)

Under `ADR-017`, machine learning is **optional, CPU-first, and strictly feasibility-gated** against improved classical CV (`Core A`):

1. **Candidate Track 1 — Lightweight Classical ML (`[PROPOSED]`, `scikit-learn` future optional):** Extracted candidate feature vectors (radial intensity ratios, local SNR, second-moment elongation, saturation ratio, multi-scale DoG response) scored by Random Forest / Gradient Boosting / regularized linear models to reject non-stellar artifacts (`~1–30 s` CPU training, `< 5 ms` inference).
2. **Candidate Track 2 — Compact PyTorch CPU (`[IMPLEMENTED INFRA — UNTRAINED]`, `ADR-003`):**
   - PyTorch is the sole deep-learning framework when DL is evaluated (`TensorFlow`, `Keras`, and `JAX` are prohibited). External `combined-deep-learning-notebook.ipynb` remains rejected (`ADR-013`).
   - `StarCenterUNetMini` ([models.py](../../src/constellation_detection/detection/dl/models.py), `~195k` params) + tiled CPU inference (`detect_stars_dl`, `map_location="cpu"`, `torch.inference_mode()`) and `StarCenterLoss` are implemented and unit-tested locally, but **untrained** on full `ds01-v1.0` pending local CPU feasibility timing/RAM measurement.
3. **Adoption Rule (`ADR-017`):** Neural networks or tabular ML enter the primary pipeline **only if** controlled held-out evaluation proves measurable detection/recognition improvement within the Core i3-8130U / `8 GB` RAM budget.

---

## 11. Recognition Architecture (`[PROPOSED — Phase 3]`)

Phase 3 has **not started**. Architectural constraints and candidate mechanisms specified in `project-brief_v2.md` §3, §4, §7 & §11:

1. **Core Constraint:** Sensor-free purely visual recognition separating star detection (`(x, y, score)` or `(x, y, score, confidence)`) from geometric pattern identification. Arbitrary fixed pixel-distance thresholds (as in `constellation-extraction.ipynb`) are explicitly rejected.
2. **Astronomical Reference Layer (`[PROPOSED]`):** Ingest bright-star astrometric positions (`RA`, `Dec`, visual magnitude) and IAU constellation boundary + canonical stick-figure topology into normalized local reference files (`data/catalogs/`, gitignored or versioned according to license).
3. **Candidate Geometric & Learned Approaches (from `project-brief_v2.md` §4 & §7):**
   - Scale-, translation-, and rotation-invariant descriptors constructed from bright detected stars (pairwise distance ratios, triangle invariants, quad geometric hashing).
   - Normalized inter-star distances and angular relationships between star tuples.
   - Graph-based constellation representations (subgraph isomorphism / graph matching / GNN exploration).
   - Reference-template matching, affine/similarity alignment + geometric verification (e.g., RANSAC / inlier vote scoring) producing explicit confidence estimates.
4. **Scope Progression:**
   - First milestone: single-constellation recognition pipeline (`project-brief_v2.md` §3).
   - Target expansion: multiple constellations in wide-field frames (verified necessary even on the 5 sample images, where `cygnus_heic0720c.jpg` and `ursa_minor_heic0401g.jpg` span multiple constellations) and partially visible / occluded constellations.

---

## 12. Hybrid Architecture (`[PROPOSED — Phase 4]`)

Phase 4 integrates the best experimentally validated Phase 1–3 components:
- **Motivating Evidence from Task 01 Audit:** Phase 1 `CV2_AdaptiveTopHat` and `CV3_MultiScaleDoG` detect faint stars effectively under Milky Way gradients, **but** their `19×19` Top-Hat hollows bright saturated guide stars (**Betelgeuse**, **Rigel**) while triggering **15–22 false positives** on Orion's text watermark and rank `#1` on Cassiopeia's edge galaxy. Conversely, `global_threshold` runs in `~36 ms` locally but drops `area > 350` guide stars and misses stars in Milky Way glow.
- **Proposed Hybrid Roles (`[PROPOSED]`):**
  - *Saturated Guide-Star Recovery + Faint-Star Fusion:* Combine large-core CV extraction (for saturated primary stars needed as geometric anchors) with PyTorch deep-learning star heatmaps / learned false-positive suppression (filtering nebulosity, galaxies, hot pixels, and text watermarks).
  - *End-to-End Integration:* Feed calibrated star coordinates & scores into Phase 3 catalogue-assisted geometric verification, selecting the final pipeline strictly via controlled Phase 2–4 ablation metrics rather than assuming DL superiority (`project-brief_v2.md` §11.2).

---

## 13. Application Architecture (`[PROPOSED — Phase 5]`)

`project-brief_v2.md` §3, §9 & §10 outline the final deployment tier:
- **Target Interface:** Local Python CPU web/desktop application, with **Streamlit** proposed as the primary image-upload UI candidate.
- **Pipeline Responsibilities:**
  1. Upload local night-sky photograph with strict validation and configurable path handling.
  2. Run hybrid star detection + geometric constellation recognition locally on CPU (with optional **ONNX Runtime** acceleration if justified by CPU latency benchmarks).
  3. Render visual overlay showing detected stars, matched constellation asterism edges, catalogue labels, and confidence scores without network sensor dependencies.

---

## 14. Technology Stack

| Category | `[IMPLEMENTED]` (`pyproject.toml` & Audited `venv/`) | `[PROPOSED]` (Future Phases) | Status / Notes |
|---|---|---|---|
| **Language** | Python `>=3.10` (active `venv/`: `3.13.17`) | Python `3.13` local | Implemented |
| **Image Processing** | `opencv-python>=4.7` (`5.1.0.95`), `scikit-image>=0.20` (`0.26.0`) | — | Implemented |
| **Numerical / Spatial** | `numpy>=1.23` (`2.5.4`), `scipy>=1.9` (`1.18.1`) | — | Implemented (`cKDTree`, Hungarian matching) |
| **Data & Viz** | `pandas>=1.5` (`3.1.1`), `matplotlib>=3.6` (`3.11.2`) | — | Implemented |
| **Deep Learning (Optional)** | `torch 2.15.0+cpu`, `torchvision 0.29.2+cpu` in `venv/` (`[dl]` optional extra) | Optional CPU feasibility benchmark only | Optional & gated (`ADR-017`; `cuda=False`) |
| **Classical ML (Future Optional)** | Not installed | `scikit-learn` (future optional extra) | Pending approval before Optional D ML phase |
| **UI / App (Future Optional)** | Not installed | `streamlit` (candidate future optional extra) | Pending approval before Phase 5 |
| **Quality / Testing** | `pytest>=7.2` (`9.2.0`), `ruff>=0.3` (`0.17.6`), `ipykernel` (`7.4.0`), `psutil` (`7.2.2`) | Offline local pytest/ruff | Implemented locally (`158` passing tests) |

---

## 15. Hardware Constraints

Comparison between documented planning specs (`project-brief_v2.md` §9) and direct Windows environment audits:

| Resource | Brief Specification | Verified Local Baseline (`venv/`) | Operational Consequence |
|---|---|---|---|
| **OS / Arch** | Windows PC (implied) | Windows 11 (`AMD64`) | Keep OS paths out of `src/` (`AGENTS.md` §5) |
| **CPU** | Intel Core i3-8130U, `2.20 GHz` | `2` physical cores / `4` threads (`torch.get_num_threads() == 2`) | Prioritize fast CV + geometric matching; gate ML strictly |
| **System RAM** | `8 GB RAM` | **`7.91 GiB` total** (`~0.21–2.15 GiB` idle headroom) | Restrict batch sizes, bound/tile high-res images, profile peak RSS |
| **GPU / CUDA** | Intel UHD Graphics 620 (integrated) | **No NVIDIA GPU, no CUDA (`cuda_available == False`)** | 100% CPU-first workflow (`ADR-017`) |
| **Disk Storage** | `~1.14 TB storage` (`[DISCREPANCY]`) | Mounted `C:\` + `D:\`: `333.74 GB` (`~198 GiB` free combined) | Discrepancy likely reflects unmounted/external drive; keep large raw/runs data gitignored |

---

## 16. Fully Local Execution Strategy (`ADR-017`)

Aligned with [AGENTS.md](../../AGENTS.md) §5, [ENVIRONMENT.md](../ENVIRONMENT.md), and [README.md](../../README.md):
- **100% Offline Local Compute:** All software development, dataset curation, baseline & improved CV execution, local CPU feasibility testing, geometric constellation matching, `pytest`/`ruff` checks, and the final Phase 5 UI execute strictly locally on the Windows host.
- **Strict Network Exclusion at Runtime:** Internet access may be used manually beforehand to fetch static open imagery or catalogues, which are stored locally under `data/` (`SHA-256` verified). Normal application execution makes zero cloud, Drive, remote DB, or external API calls.
- **Environment Independence:** `src/constellation_detection/` never imports `google.colab` or hardcodes personal paths. All I/O resolves through [config.py](../../src/constellation_detection/config.py) (`ProjectPaths`) or explicit arguments.
- **Memory & CPU Discipline (`Core i3` / `8 GB RAM`):** Use bounded working dimensions or tiled windows for multi-megapixel inputs, `torch.inference_mode()` with `map_location="cpu"` for optional PyTorch models, and explicit multi-trial warmup benchmarks (`mean_latency_ms` + `psutil` peak RSS).

---

## 17. Deprecated Cloud / Colab Strategy (`[DEPRECATED — Historical Reference Only]`)

> **Superseded by `ADR-017` (`2026-11-22`).** Prior project documentation (`ADR-010`, [LOCAL_COLAB_WORKFLOW.md](../LOCAL_COLAB_WORKFLOW.md), and [requirements-colab.txt](../../requirements-colab.txt)) planned a split Google Colab GPU training + local CPU inference workflow. Google Colab, cloud GPU training, and cloud storage are now **excluded** from the project. Legacy Colab artifacts remain explicitly labeled deprecated for historical provenance only.

---

## 18. Data Flows

### 18.1 Current Phase 1 Data Flow (`[IMPLEMENTED]`)
1. **Input Acquisition:** Optional sample download (`scripts/download_phase1_samples.py` → `data/raw/*.jpg`) OR demo fallback seeded synthetic `512×640` starfield.
2. **Decode & Resize:** `load_image()` reads `uint8` BGR → `evaluate_image_detectors()` calls `resize_to_max_dim(max_dim=800)` via `cv2.INTER_AREA` → converts working image via `to_grayscale()`.
3. **Parallel Baseline Detection:** `run_all_detectors()` passes the **identical working BGR image** to `detect_stars_global_threshold`, `detect_stars_adaptive_tophat`, and `detect_stars_multiscale_dog`, each calling `fast_nms_stars(min_dist_px=10.0, max_candidates=250)`.
4. **Diagnostics & Export:** `compute_star_annulus_snr(gray_working, stars_xyf, top_k=30)` computes heuristic SNR; `export_predictions_csv()` writes `outputs/predictions/<stem>_<ext>_<detector>_predictions.csv`; `plot_detector_diagnostics()` renders 4-panel PNGs under `outputs/visualizations/`.
5. **Leaderboard:** `build_detector_leaderboard()` averages per-image metrics grouped by `detector`.

### 18.2 Proposed Fully Local End-to-End Data Flow (`[PROPOSED — Phases 2–5]`)
1. **Offline Benchmarking & Training Path (Local CPU):** Verified local datasets (`data/raw/`, `data/annotations/`, `data/splits/` — starting with `ds01-v1.0` and expanding to openly licensed wide-field images) → Frozen Phase 1 CV + Core A Improved CV + Optional D CPU-feasible ML → held-out evaluation (`matching.py`) & run logs (`outputs/runs/`, gitignored).
2. **Offline Inference & Recognition Path (Local CPU App):** Local user photograph → upload/pixel validation & scale tracker → Core A CV detector (plus Optional D only if justified) → native-space `(x_native, y_native, score)` stars → Core B invariant triangle/quad descriptors → offline local reference catalogue (`data/catalogs/`, initial 10 constellations) → Core C RANSAC verification, confidence & rejection → Phase 5 visual overlay & local save (`outputs/`).
3. **Strict Isolation Invariant:** Ground truth (`data/annotations/`) is **never** co-located with or populated from `outputs/predictions/`.

---

## 19. Current Input / Output Schemas (`[IMPLEMENTED — Phase 1]`)

### 19.1 Detector Input Contract
- `image`: `np.ndarray`, dtype `np.uint8`, shape `(H, W)` (2D grayscale), `(H, W, 1)`, `(H, W, 3)` (BGR), or `(H, W, 4)` (BGRA). Enforced by `_validate_parameters()` and `to_grayscale()`.
- `min_dist_px`: finite non-negative float (`10.0` default).
- `max_candidates`: positive integer (`250` default).

### 19.2 Standardized Detector Result Dictionary
Returned by all three functions in `detection/traditional/`:
```python
{
    "detector": str,          # "global_threshold" | "CV2_AdaptiveTopHat" | "CV3_MultiScaleDoG"
    "stars_xyf": np.ndarray,  # shape (N, 3), dtype float32, sorted descending by score: [x, y, score]
    "preprocessed": np.ndarray, # shape (H, W), dtype uint8 (blurred gray for CV1; norm_th for CV2/CV3)
    "mask": np.ndarray,       # shape (H, W), dtype uint8 binary mask
    "latency_ms": float,      # single-run wall-clock milliseconds
}
```

### 19.3 Prediction CSV Schema (`[IMPLEMENTED — UNVERIFIED PREDICTIONS ONLY]`)
- **Path Pattern:** `outputs/predictions/<image_stem>_<ext>_<detector>_predictions.csv` (e.g., `cassiopeia_opo0613c_jpg_CV2_AdaptiveTopHat_predictions.csv`), managed via `export.py`.
- **Exact Headers (`PREDICTION_CSV_COLUMNS`):**
  ```text
  rank,x_px,y_px,flux_score
  ```
- **Semantics:** `rank` (`int64`, `1..N`, brightest-first), `x_px` (`float64`, **working-resolution** X), `y_px` (`float64`, **working-resolution** Y), `flux_score` (`float64`, detector-specific unnormalized score). Empty detections write header-only CSV.

### 19.4 Per-Image Metrics & Leaderboard DataFrames
- **`METRICS_COLUMNS` (`compare.py`):** `image_file, resolution, detector, total_stars, top30_snr, latency_ms, saved_csv` (`resolution` = working `f"{width}x{height}"`).
- **`LEADERBOARD_COLUMNS` (`compare.py`):** `detector, total_stars, top30_snr, latency_ms` (grouped arithmetic mean rounded to 2 decimal places).

### 19.5 Diagnostic PNG Output (`overlays.py`)
- **Path Pattern:** `outputs/visualizations/<image_stem>_<ext>_<detector>_diagnostics.png`.
- **Format:** `20×5` inches at `120 dpi` (`2400×600` px) 1×4 grid: `[Input RGB + sky mean/std | Preprocessed | Mask | Overlay (top 35 markers + proximity lines among top 14 within 0.22 * max(H, W))]`. *(Note: `outputs/visualizations/phase1_detector_comparison_summary.png` is an orphaned chart from commit `f1ec613`.)*

---

## 20. Proposed Future Schemas (`[PROPOSED — Phases 2–5]`)

These schemas are architectural proposals required before Phase 2 dataset ingestion; none are implemented yet:

### 20.1 Coordinate-Transform & Experiment Run Metadata Sidecar (`[PROPOSED]`)
```json
{
  "image_id": "ursa_major_opo0706b_jpg",
  "native_width": 1293,
  "native_height": 1623,
  "working_width": 637,
  "working_height": 800,
  "scale_x": 0.49265274555297755,
  "scale_y": 0.4929143561306223,
  "detector": "CV2_AdaptiveTopHat",
  "detector_params": {},
  "seed": 42,
  "git_commit": "71bc41b"
}
```

### 20.2 Verified Ground-Truth Star & Constellation Annotation Schema (`[PROPOSED]`)
Stored strictly under `data/annotations/` (never `outputs/predictions/`):
```json
{
  "image_id": "string",
  "split": "train | val | test",
  "native_width": 0,
  "native_height": 0,
  "ground_truth_provenance": "wcs_plate_solve | expert_verified",
  "wcs_metadata": { "solver": "astrometry.net", "pixel_scale_arcsec": 0.0 },
  "limiting_magnitude": 6.5,
  "constellations": ["UMa"],
  "stars": [
    {
      "x_native_px": 0.0,
      "y_native_px": 0.0,
      "catalog_id": "HIP_65378",
      "ra_deg": 200.9814,
      "dec_deg": 54.9254,
      "vmag": 2.23,
      "is_saturated": false,
      "verification_status": "verified"
    }
  ]
}
```

### 20.3 Phase 2–4 Inference & Recognition Contracts (`[PROPOSED]`)
- **Phase 2 PyTorch Star Detector Output:** Must conform to the standardized detector dict (`detector`, `stars_xyf` `(N, 3)` in `[x, y, confidence_or_score]`, optional `"heatmap"`, `"scale_factor"`, `"model_version"`, `"latency_ms"`).
- **Phase 3/4 Recognition Result Schema:**
  ```json
  {
    "image_id": "string",
    "detected_constellations": [
      {
        "iau_code": "Ori",
        "name": "Orion",
        "confidence": 0.0,
        "matched_star_count": 0,
        "mean_reprojection_err_px": 0.0,
        "vertex_matches": [{ "det_idx": 0, "catalog_id": "HIP_27989", "x_native_px": 0.0, "y_native_px": 0.0 }]
      }
    ]
  }
  ```

---

## 21. Coordinate Conventions

1. **Pixel Origin & Axis Orientation (`[IMPLEMENTED]`):** Follows standard OpenCV / NumPy image coordinates:
   - Origin `(0.0, 0.0)` is at the **top-left** pixel.
   - `x` increases rightward (`0 <= x < width`, column index `j`).
   - `y` increases downward (`0 <= y < height`, row index `i`).
   - Array indexing is `image[iy, ix]` (`row, col`), whereas `stars_xyf` columns and CSV exports store `[x_px, y_px, score]` (`col, row`).
2. **Sub-Pixel Convention (`[IMPLEMENTED]`):** All Phase 1 detectors store continuous sub-pixel centroids in `float32` (`stars_xyf`) and export full-precision `float64` in CSVs; integer pixel sampling rounds via `round()` clipped to `[0, W-1]` and `[0, H-1]`.
3. **Working vs. Native Image Coordinates (`[IMPLEMENTED — KNOWN GAP]`):**
   - Current predictions in `outputs/predictions/*.csv` are strictly in **working resolution** (`max(W_work, H_work) <= 800`), **not** native image coordinates.
   - Because scale factors are not yet written to CSVs, recovering native coordinates requires:
     $$x_{\text{native}} = x_{\text{work}} \cdot \frac{W_{\text{native}}}{W_{\text{work}}}, \qquad y_{\text{native}} = y_{\text{work}} \cdot \frac{H_{\text{native}}}{H_{\text{work}}}$$
4. **Celestial Coordinates (`[PROPOSED — Phase 3]`):** Astronomical catalogues use Right Ascension (`RA`) and Declination (`Dec`) in decimal degrees in ICRS / J2000, projected into image tangent-plane `(x, y)` via gnomonic/WCS projection during Phase 2 ground-truth generation and Phase 3 verification.

---

## 22. Dataset Requirements

1. **Current 5-Image Sample Set Limitation (`[IMPLEMENTED SAMPLE ONLY]`):** The 5 ESA/Hubble images downloaded by `scripts/download_phase1_samples.py` (`data/raw/`) are strictly a **qualitative Phase 1 smoke-test set**. They have **no ground-truth star annotations**, come from a single astrophotographer, include a burned-in watermark (`orion_opo0205b.jpg`), and contain multi-constellation framing (`cygnus_heic0720c.jpg`, `ursa_minor_heic0401g.jpg`). They **cannot** be used to train or claim supervised benchmark accuracy for deep learning.
2. **Proposed Phase 2–4 Dataset Requirements (`[PROPOSED]`):**
   - **Scale & Diversity:** Minimum dozens to hundreds of real night-sky photographs covering varied FOVs, focal lengths, optical distortions, ISO/sensor noise, light pollution, clouds/haze, Milky Way backgrounds, and both DSLR astrophotography and handheld smartphone captures (RQ5).
   - **Independently Verified Ground Truth:** Star coordinates obtained via blind astrometric plate solving (WCS mapping verified catalogues such as Hipparcos/Gaia down to an image-appropriate limiting magnitude) and/or independent human QA—never copied from Phase 1 CSVs (`project-brief_v2.md` §7 line 196; `AGENTS.md` §1).
   - **Multi-Label Constellation Annotations:** Support multiple constellation tags per wide-field image alongside partial visibility flags.
   - **Zero Data Leakage Splits (`AGENTS.md` §1):** Partition strictly at the **sky-field / capture-session level** (never splitting crops/tiles or bursts of the same photograph across `train`, `val`, and `test`). Compute all normalization/threshold statistics strictly on `train`.

---

## 23. Evaluation Methodology

### 23.1 Implemented Phase 1 Diagnostics (`[IMPLEMENTED — GT-Free Only]`)
Implemented in [diagnostics.py](../../src/constellation_detection/evaluation/diagnostics.py) and [compare.py](../../src/constellation_detection/evaluation/compare.py):
- **`top30_snr`:** Evaluates up to the top `30` ranked stars (excluding detections within `11 px` of any border without backfilling):
  $$\text{SNR}_k = \frac{\max_{p \in \text{core}}(I(p)) - \operatorname{median}_{q \in \text{annulus}}(I(q))}{\max\left(\operatorname{std}_{q \in \text{annulus}}(I(q)),\, 1.0\right)}$$
  where core $r^2 \le 9$ ($r \le 3\text{ px}$) and sky annulus $36 \le r^2 \le 100$ ($6 \le r \le 10\text{ px}$) within a $21 \times 21$ patch centered on `(round(x), round(y))`.
- **Verified Phase 1 Baseline Numbers (5 ESA/Hubble Images @ `max_dim=800`):**

| Detector | Mean `total_stars` | Mean `top30_snr` | Local CPU `latency_ms` (`16:46` notebook run) | Colab `latency_ms` (`01_Project_Init...`) |
|---|---|---|---|---|
| `global_threshold` (`CV1_GlobalThreshold`) | `192.2` | `22.61` | `36.31 ms` | `21.03 ms` |
| `CV2_AdaptiveTopHat` | `250.0` *(saturated)* | `25.19` | `80.39 ms` | `91.68 ms` |
| `CV3_MultiScaleDoG` | `185.4` | `26.78` | `314.52 ms` | `230.09 ms` |

- **Per-Image `total_stars` / `top30_snr` (Exact Parity Between Colab & Local):**
  - Cassiopeia (`770×631`): CV1 `250 / 9.89`, CV2 `250 / 12.60`, CV3 `169 / 15.39`
  - Cygnus (`800×552`): CV1 `97 / 9.48`, CV2 `250 / 13.94`, CV3 `163 / 14.80`
  - Orion (`639×800`): CV1 `250 / 9.13`, CV2 `250 / 9.46`, CV3 `250 / 8.95`
  - Ursa Major (`637×800`): CV1 `250 / 31.74`, CV2 `250 / 34.14`, CV3 `250 / 28.24`
  - Ursa Minor (`800×790`): CV1 `114 / 52.79`, CV2 `250 / 55.82`, CV3 `95 / 66.51`

### 23.2 Proposed Supervised & Recognition Evaluation (`[PROPOSED — Phases 2–4]`)
Per `project-brief_v2.md` §6 (none implemented yet because verified GT is absent):
- **Star Detection:** Bipartite one-to-one matching (e.g., Hungarian algorithm) against verified GT centroids within pixel radius $\tau$ → **Precision**, **Recall**, **F1-score**, **False Positives per Image**, and **Localization Error** (RMSE / MAE in pixels, reported separately for faint vs. saturated guide stars).
- **Constellation Recognition:** Single-label **Accuracy**, **Precision/Recall/F1**, **Confusion Matrix**, **Top-$k$ Accuracy**; multi-constellation **macro/micro F1** and angular/reprojection error.
- **System Performance:** Warmed-up multi-trial CPU inference latency (ms), peak RAM (MB), checkpoint disk size (MB), and stratified robustness across sky backgrounds, scale, rotation, partial crop, and smartphone noise.

---

## 24. External Data Sources

### 24.1 Active Sample Images (`data/raw/` via [scripts/download_phase1_samples.py](../../scripts/download_phase1_samples.py))

| Local File | Colab File | ESA/Hubble ID | Source URL | Native (`W×H`) | Working (`max_dim=800`) | Scale Factor | Observed Content |
|---|---|---|---|---|---|---|---|
| `cassiopeia_opo0613c.jpg` | `01_cassiopeia_opo0613c.jpg` | `opo0613c` | `https://cdn.esahubble.org/archives/images/large/opo0613c.jpg` | `770×631` | `770×631` | `1.00×` | Cassiopeia, Milky Way, open cluster, edge galaxy |
| `ursa_major_opo0706b.jpg` | `02_ursa_major_opo0706b.jpg` | `opo0706b` | `https://cdn.esahubble.org/archives/images/large/opo0706b.jpg` | `1293×1623` | `637×800` | `2.03×` | Big Dipper, blended Mizar + Alcor |
| `ursa_minor_heic0401g.jpg` | `03_ursa_minor_heic0401g.jpg` | `heic0401g` | `https://cdn.esahubble.org/archives/images/large/heic0401g.jpg` | `2812×2778` | `800×790` | `3.52×` | Both Ursa Minor & Ursa Major (Plough) |
| `orion_opo0205b.jpg` | `04_orion_opo0205b.jpg` | `opo0205b` | `https://cdn.esahubble.org/archives/images/large/opo0205b.jpg` | `1598×2000` | `639×800` | `2.50×` | Orion, M42 Nebula, burned-in cyan `"Photo credit: Akira Fujii"` |
| `cygnus_heic0720c.jpg` | `05_cygnus_heic0720c.jpg` | `heic0720c` | `https://cdn.esahubble.org/archives/images/large/heic0720c.jpg` | `4863×3353` | `800×552` | `6.08×` | Wide-field Summer Triangle (Cygnus + Lyra + Aquila) + dense Milky Way |

> **Copyright & Attribution Discrepancy (`[DISCREPANCY]`):**  
> The docstring of [scripts/download_phase1_samples.py](../../scripts/download_phase1_samples.py#L4) describes these images as `"Public-domain / CC-BY ESA/Hubble archive images"`. However, Task 01 inspection of embedded XMP metadata found `photoshop:Credit = "A. Fujii" / "Akira Fujii"` and `photoshop:Source = "ESA/Hubble"` with **no embedded CC or public-domain license metadata**, and third-party photographs by Akira Fujii on ESA/Hubble are **copyrighted** (licensed to ESA/Hubble for outreach/press release rather than unrestricted public-domain redistribution). Keep these images gitignored under `data/raw/` and do not redistribute them without verifying permissions.

### 24.2 Missing Historical Images & Proposed Catalogues
- **Missing Legacy Images (`constellation-extraction.ipynb`):** Unbundled `'cassiopeia.jpg'` and `'ursaminor.jpg'` with no recorded URLs or provenance.
- **Proposed Reference Catalogues (`[PROPOSED — Phase 3]`):** Yale Bright Star Catalogue (`V/50`), Hipparcos (`I/239`), Gaia DR3, IAU Constellation Boundaries & official constellation list, and blind WCS calibration via Astrometry.net (detailed with stable URLs in [research/INDEX.md](../../research/INDEX.md)).

---

## 25. Dependencies

Defined in [pyproject.toml](../../pyproject.toml) and [requirements-local-cpu.txt](../../requirements-local-cpu.txt), governed by [AGENTS.md](../../AGENTS.md) §4 and `ADR-017`:
- **Core Runtime Dependencies (`[project.dependencies]`):** `numpy>=1.23`, `pandas>=1.5`, `opencv-python>=4.7`, `scipy>=1.9`, `scikit-image>=0.20`, `matplotlib>=3.6`.
- **Development Extras (`[project.optional-dependencies.dev]`):** `pytest>=7.2`, `ruff>=0.3`.
- **Deep Learning Extras (`[project.optional-dependencies.dl]`):** `torch>=2.0`, `torchvision>=0.15` (CPU wheels installed in local `venv/`; TensorFlow/Keras/JAX prohibited; DL optional and feasibility-gated).
- **Future Optional Dependencies (Not Yet Installed):** `scikit-learn` (candidate classical ML extra under `RO5`), `streamlit` (candidate Phase 5 offline local UI extra under `RO6`). Both require explicit approval before installation.
- **Deprecated Manifest:** [requirements-colab.txt](../../requirements-colab.txt) is marked deprecated under `ADR-017`.
- **Packaging Note (`[KNOWN ISSUE]`):** Legacy Phase 1 `.venv` metadata contains stale `src/constellation_detection.egg-info/requires.txt` (`14-11-2026`); active `venv/` is clean and locked in [requirements-local-cpu.lock.txt](../../requirements-local-cpu.lock.txt).

---

## 26. Security & Compliance Requirements

1. **Image Upload Validation (`[IMPLEMENTED + PROPOSED]`):** [io.py](../../src/constellation_detection/image/io.py) currently checks path type, existence, regular file status, and non-zero size. Before exposing a Phase 5 upload UI, enforce strict MIME/extension allowlists, maximum file-size & decoded-pixel caps (to prevent decompression bombs / `8 GB` RAM exhaustion), and `build_image_output_stem()` filename sanitization against path traversal.
2. **Download Safety (`[IMPLEMENTED]`):** [scripts/download_phase1_samples.py](../../scripts/download_phase1_samples.py) uses atomic temporary file replacement (`os.replace`) and `Content-Length` verification; extend Phase 2–3 catalog/dataset downloaders with SHA-256 checksum verification.
3. **Checkpoint Deserialization (`[PROPOSED — Phase 2]`):** Never load untrusted `.pt`/`.pth` pickle payloads with arbitrary code execution enabled; prefer `torch.load(..., map_location="cpu", weights_only=True)` or `safetensors` / ONNX.
4. **Data Privacy & Secret Hygiene (`[IMPLEMENTED]`):** [.gitignore](../../.gitignore) excludes `.env`, `*.pem`, `*.key`, `secrets/`, `credentials.json`, `data/`, `outputs/`, and model checkpoints. User-uploaded photos in Phase 5 stay entirely on the local host (no sensor telemetry or cloud upload required).
5. **Licensing Compliance:** Do not commit third-party copyrighted astrophotography (`Akira Fujii`) or unverified datasets into Git.

---

## 27. Performance Requirements

- **Measured Phase 1 Baseline (`max_dim=800`, single-run CPU):** `36.31 ms` (`global_threshold`), `80.39 ms` (`CV2_AdaptiveTopHat`), `314.52 ms` (`CV3_MultiScaleDoG`) on the local Windows laptop (`7.91 GiB` RAM, no GPU).
- **Operational Targets (`[PROPOSED — Phases 2–5]`):**
  - Keep local end-to-end Phase 5 inference + geometric matching feasible in interactive desktop timescales (benchmarking multi-trial warmed-up CPU latency and peak RSS memory on the `8 GB` Core i3 target).
  - Restrict local inference peak RAM headroom given OS baseline pressure (`~0.2–2 GB` practical budget for app + model weights + tiled tensors).
  - Measure runtime rigorously with warmup + repeated iterations rather than single-shot timing.

---

## 28. Known Limitations

### 28.1 Audited Algorithmic & Diagnostic Limitations (`[IMPLEMENTED — Phase 1]`)
1. **Bright Saturated Guide Stars Dropped or Demoted (Critical for Phase 3):**
   - `global_threshold` rejects `area > 350`, completely eliminating **Betelgeuse** (`527 px`, nearest detection `32.27 px`), **Rigel** (`579 px`, nearest detection `27.03 px`), and **Gamma Cas** (`nearest = 19.15 px`).
   - `CV2_AdaptiveTopHat` & `CV3_MultiScaleDoG` use a fixed `19×19` elliptical White Top-Hat that attenuates wide flat-topped saturated cores (`Betelgeuse` drops `255 → 151`, `Rigel` `255 → 144` pre-threshold), demoting them to ranks `56` & `59` in CV2 with `4.4–6.2 px` centroid shift.
2. **False Positives on Watermarks & Extended Astronomical Objects:**
   - Burned-in cyan text `"Photo credit: Akira Fujii"` in `orion_opo0205b.jpg` causes **15 false positives in CV1** (ranks 20, 26, 27, 32 inside top 35), **22 in CV2**, and **21 in CV3** (rank 33 in top 35).
   - Edge-on galaxy near the right edge of `cassiopeia_opo0613c.jpg` (`x ≈ 767`) ranks **#1 in CV2** and **#12 in CV1**; M42 Orion Nebula & Milky Way knots flood candidate pools.
3. **Candidate Pool Truncation & Cap Saturation:** `CV2` saturates `max_candidates = 250` on `5/5` images; raw pre-NMS candidates exceed `fast_nms_stars`'s `2 * 250 = 500` pre-truncation cap on `5/5` images for `CV2` (`665–879` candidates), `2/5` for `CV1` (`525, 693`), and Orion for `CV3` (`539`).
4. **Scale-Unaware Fixed `10.0 px` NMS & `19×19` Kernel:** Downscaling ranges from `1.00×` (`Cassiopeia`) to `6.08×` (`Cygnus`). Fixed `10 px` NMS spans `60.8 native px` on Cygnus (merging true close binaries like Mizar/Alcor) yet fails to suppress multi-peak rings around bloated saturated stars.
5. **Missing Scale Provenance in CSVs:** `export_predictions_csv()` saves working-resolution coordinates without native dimensions or scale ratios.
6. **Diagnostic SNR Biases & Ties:** `compute_star_annulus_snr()` excludes stars `< 11 px` from borders without backfilling up to `top_k=30` (dropping up to 5/30 on audited runs), suffers background inflation in crowded fields, and encounters `1–8` identical-score ties in the top 30 on every image/detector (order depends on contour/component scan order).
7. **Multi-Constellation Images Without Labels:** `cygnus_heic0720c.jpg` (Cygnus/Lyra/Aquila) and `ursa_minor_heic0401g.jpg` (Ursa Minor + Ursa Major) contain multiple constellations.

### 28.2 Repository & Validation Limitations
- Local `ds01-v1.0` (`24` ZTF+Gaia cutouts) verifies narrow-field point-source star detection; verified **wide-field constellation ground truth** covering the 10 approved constellations and smartphone captures is still missing.
- Phase 2 PyTorch `StarCenterUNetMini` CPU training & Core A improved classical CV have not yet completed a full benchmark on `ds01-v1.0`.
- `src/constellation_detection.egg-info/` still carries older metadata in legacy `.venv`; `outputs/visualizations/phase1_detector_comparison_summary.png` is an orphaned chart from commit `f1ec613`.

---

## 29. Architecture Decisions & Remaining Approvals

Authoritative decisions (`ADR-001` through `ADR-017`, including `ADR-017` Fully Local policy and superseded `ADR-010`) alongside remaining open questions (`UD-001`, `UD-002`, `UD-003` Phase 3 wide-field GT, `UD-004` Optional ML CPU gate, `UD-005`, `UD-006`, `UD-008`) are tracked in [DECISIONS.md](./DECISIONS.md#5-unresolved-questions-and-new-decisions-requiring-user-approval).
