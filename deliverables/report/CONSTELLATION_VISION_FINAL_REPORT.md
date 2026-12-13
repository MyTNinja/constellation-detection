# Fully Local Vision-Based Constellation Detection and Recognition Using Computer Vision, Geometric Pattern Matching, and Lightweight Machine Learning

**Capstone Technical & Research Report**  
**Repository:** `constellation-detection` (branch `feat/constellation-vision-system` @ `086a926`)  
**Execution Policy:** 100% Local, Offline, CPU-First (`ADR-017`), Sensor-Free (`ADR-001`)  
**Target Hardware:** Windows 11 (`AMD64`), Intel Core i3-8130U @ `2.20 GHz` (`2` cores / `4` threads), `8 GB` RAM, Intel UHD Graphics 620 (no CUDA GPU)  

---

## Abstract

This report presents the design, implementation, experimental evaluation, and packaging of **Constellation Vision**, a 100% local, offline, and sensor-free astronomical computer-vision system for star detection and constellation recognition from night-sky photographs. Unlike mobile stargazing tools that infer pointing direction from GPS, magnetometers, gyroscopes, and clock ephemerides, this system derives celestial pattern identifications purely from visual star centroids matched against an offline astronomical reference catalogue constructed from the Hipparcos Main Catalogue (`ESA 1997, VizieR I/239/hip_main`, propagated to ICRS `J2000.0`) and Stellarium `modern` stick-figure topology covering ten initial target constellations (`Ori`, `UMa`, `UMi`, `Cas`, `Cyg`, `Lyr`, `Aql`, `Sco`, `Leo`, `Tau`).

To address hardware constraints (`Core i3-8130U`, `8 GB` RAM, zero CUDA) and scientific integrity gaps identified during repository auditing, the project freezes three Phase 1 computer-vision baselines (`global_threshold`, `CV2_AdaptiveTopHat`, `CV3_MultiScaleDoG`), introduces an improved classical hybrid detector (`CV4_AdaptiveHybridStarDetector`), provides a complete CPU-compatible PyTorch `StarCenterUNetMini` (`487,747` parameters) framework and spatial-NMS hybrid fusion module (`fuse_detections`), and implements an invariant geometric matcher combining bright-first triangle descriptors, two-stage proper 2D similarity registration (`Umeyama, det(R) = +1`), visible-in-frame accounting, and *a-contrario* Poisson Number of False Alarms (`NFA`) rejection.

Across the held-out ZTF + Gaia DR3 narrow-field test split (`n = 4` fields), `CV4` achieves `0.4882` F1 (`Precision = 0.4076`, `Recall = 0.6084`) with `0.388 px` centroid RMSE, `Hybrid (CV4+CV2)` reaches `0.4906` F1 (`0.706 px` RMSE), and *a-contrario* NFA + geometric residual gating reduces unrelated-field false-positive recognition from `3/4 (75%)` to `0/4 (0%)` for `CV4`, `CV2`, `CV3`, and `CV1` (`1/4 = 25%` for `Hybrid`). Across the five uncalibrated ESA/Hubble wide-field constellation photographs, Top-1 recognition improves from `1/5 (20%)` to `4/5 (80%)`, while honestly rejecting `cygnus_heic0720c.jpg` rather than forcing an incorrect match. Because PyTorch CPU training was interrupted at epoch `11/40` (`best_val_loss = 1.5750`) with no completed production checkpoint, deep-learning mode remains implemented and verified structurally while honestly reporting `Unavailable` at runtime.

---

## Chapter 1: Introduction

### 1.1 Background

Automated star detection and constellation recognition from optical photographs sit at the intersection of astronomical image processing and geometric point-pattern matching. Most consumer astronomy applications bypass visual sky recognition by querying device GPS coordinates, magnetometers, accelerometers, gyroscopes, and system time to look up the visible hemisphere from an ephemeris. While convenient on smartphones, sensor-assisted approaches fail when analyzing archived astrophotographs, EXIF-stripped camera captures, uncalibrated telescope/camera cutouts, or sensor-denied environments.

Vision-only constellation recognition eliminates hardware sensor dependencies completely (`ADR-001`) by extracting point-source star centroids directly from image intensities and solving the 2D geometric correspondence problem against an offline celestial reference catalogue (`ADR-017`).

### 1.2 Problem Statement

Inspecting the earlier repository prototypes (`constellation-extraction.ipynb` and `01_Project_Initialization_and_CV_Detectors.ipynb`) revealed three fundamental technical gaps:

1. **Detection vulnerability to saturation and background gradients:** Fixed global thresholding eliminated bright saturated guide stars via oversized component pruning, while naive Top-Hat and Difference-of-Gaussians (`DoG`) detectors suppressed saturated stellar cores and accepted extended nebula/watermark artifacts.
2. **Non-generalizable recognition heuristics:** Early prototype line drawing relied on fixed pixel-distance thresholds (`max_distance = 225 / 140 px`), which break under arbitrary image scale, rotation, cropping, and star clutter. Moreover, initial triangle-coverage scoring (`matched_stars / total_catalog_stars`) suffered from severe small-constellation bias (allowing 5-star constellations such as `Cas` and `Lyr` to outscore larger constellations and trigger a `75%` false-positive rate on unrelated narrow-field images).
3. **Compute-host mismatch:** Initial project plans assumed cloud GPU training on Google Colab and TensorFlow/PyTorch exploration without verified ground truth, whereas final governance (`ADR-017`) mandates 100% local, offline CPU execution on a `Core i3-8130U` (`8 GB` RAM) workstation.

### 1.3 Motivation

Building an auditable, local-only system serves both practical and scientific goals: users can inspect every preprocessing intermediate, star centroid, geometric correspondence, residual error, and statistical rejection rationale without network dependencies or opaque cloud APIs, while adhering to strict ground-truth provenance (`ADR-008`) where unverified detections are never conflated with astrometric ground truth.

### 1.4 Research Objectives (`RO1–RO6`)

| Objective | Description | Delivery Status |
| :--- | :--- | :--- |
| **RO1** | Preserve and benchmark Phase 1 traditional CV baselines (`global_threshold`, `CV2_AdaptiveTopHat`, `CV3_MultiScaleDoG`). | **Achieved** (frozen baselines preserved; verified against `8132271` with empty diff). |
| **RO2** | Develop an improved classical CV star detector (`CV4_AdaptiveHybridStarDetector`) addressing saturated guide stars, local sky background, and adaptive NMS. | **Achieved** (`0.388 px` RMSE, `0.4882` F1 on ZTF test split). |
| **RO3** | Construct scale-, rotation-, and translation-invariant star-pattern descriptors and a local offline reference catalogue for 10 initial constellations. | **Achieved** (Hipparcos `I/239` J2000.0 + Stellarium stick figures; triangle ratios). |
| **RO4** | Implement and evaluate geometric constellation recognition with correspondence verification, confidence scoring, and unknown-pattern rejection. | **Achieved** (two-stage Umeyama + Poisson NFA; `4/5` wide-field, `0/4` `CV4` ZTF FPR). |
| **RO5** | Investigate lightweight CPU-compatible PyTorch ML (`StarCenterUNetMini`) gated by local CPU feasibility and verified gains. | **Implemented, Experimentally Pending** (pipeline & CPU training built; run interrupted at epoch 11/40). |
| **RO6** | Package a fully local offline Python application (`app.py`) for image upload, visualization, recognition, and local export. | **Achieved** (dark-mode Streamlit dashboard + CSV/JSON/PNG/Markdown exports). |

### 1.5 Research Questions (`RQ1–RQ4`)

- **RQ1:** How effectively do traditional (`CV1–CV3`) and improved classical (`CV4`) star detectors perform across varying backgrounds and brightnesses when evaluated against independent Gaia DR3 astrometric ground truth?
- **RQ2:** How do invariant triangle descriptors paired with proper 2D similarity registration (`det(R) = +1`) and *a-contrario* Poisson NFA rejection perform across wide-field images, unrelated star fields, and controlled geometric/photometric perturbations?
- **RQ3:** Is compact PyTorch detection (`StarCenterUNetMini`) computationally practical on a local 2-core CPU, and how does hybrid multi-detector fusion compare against standalone CV?
- **RQ4:** What generalization gaps remain between controlled synthetic perturbations, narrow-field survey cutouts, and uncalibrated wide-field photographs in a fully local desktop application?

### 1.6 Project Scope and Exclusions

The system supports offline image validation (`JPG`, `JPEG`, `PNG`, `TIF`, `TIFF`), traditional CV detection (`CV1–CV4`), hybrid multi-detector NMS fusion, PyTorch CPU inference (when a verified checkpoint is supplied), geometric recognition over ten initial constellations (`Orion`, `Ursa Major`, `Ursa Minor`, `Cassiopeia`, `Cygnus`, `Lyra`, `Aquila`, `Scorpius`, `Leo`, `Taurus`), and local Streamlit visualization.

Per `ADR-001` and `ADR-017`, the project explicitly excludes: GPS/compass/gyroscope/clock metadata, support claims for all 88 IAU constellations, Google Colab, cloud GPUs, Google Drive storage, TensorFlow/Keras/JAX, runtime web APIs, and fabricated ground truth.

---

## Chapter 2: Literature Review and Technical Background

> **Citation Discipline:** Every academic paper, catalogue, and documentation source cited below reflects primary sources catalogued in [research/INDEX.md](file:///d:/projects/constellation-detection/research/INDEX.md) and catalogue metadata recorded during offline dataset construction.

### 2.1 Astronomical Source Extraction and Scale-Space Detection

Classical astronomical photometry extracts point sources above a spatially varying sky background. Bertin & Arnouts (1996, *SExtractor*, *A&A Suppl. Ser.* 117, 393–404; [DOI: 10.1051/aas:1996164](https://doi.org/10.1051/aas:1996164)) introduced mesh-based local background estimation with iterative sigma clipping to suppress sky gradients without erasing faint stars—an approach directly adapted in `CV4`'s sigma-clipped Median Absolute Deviation (MAD) mesh background model. For crowded stellar fields, Stetson (1987, *DAOPHOT*, *PASP* 99, 191–222; [DOI: 10.1086/131977](https://doi.org/10.1086/131977)) established crowded-field point-spread function (PSF) fitting and close-neighbor separation, highlighting why fixed-radius non-maximum suppression merges binary pairs or bright-star companions.

In computer vision, Lindeberg (1998, *IJCV* 30(2), 79–116; [DOI: 10.1023/A:1008045108935](https://doi.org/10.1023/A:1008045108935)) formalized scale-normalized Laplacian-of-Gaussian (`LoG`) extrema for multi-scale blob detection, while Lowe (2004, *IJCV* 60(2), 91–110; [DOI: 10.1023/B:VISI.0000029664.99615.94](https://doi.org/10.1023/B:VISI.0000029664.99615.94)) approximated `LoG` efficiently via Difference-of-Gaussians (`DoG`) pyramids (`CV3` and `CV4` Branch B), noting the vulnerability of `DoG` extrema along elongated edges and saddle ridges (motivating `CV4`'s saddle-bridge guard).

### 2.2 Deep Learning Point-Source Detection

Encoder-decoder architectures with skip connections (Ronneberger et al., 2015, *U-Net*, [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)) preserve fine spatial localization required for small stellar profiles. Anchor-free keypoint prediction via Gaussian center heatmaps and sub-pixel local offsets was formalized in *Objects as Points* (Zhou et al., 2019, [arXiv:1904.07850](https://arxiv.org/abs/1904.07850)), avoiding the anchor-box scale mismatch of natural-image object detectors on 2–4 px stars. Domain-specific CNN detectors such as *DEEPSOURCE* (Vafaei Sadr et al., 2019, *MNRAS* 484(2), 2793–2806; [DOI: 10.1093/mnras/stz131](https://doi.org/10.1093/mnras/stz131)) and Mask R-CNN deblending (Burke et al., 2019, *MNRAS* 490(3), 3952–3965; [DOI: 10.1093/mnras/stz2845](https://doi.org/10.1093/mnras/stz2845)) reinforce the need for clean star-vs.-extended-object ground truth before making neural superiority claims.

### 2.3 Blind Geometric Registration and Astronomical Catalogues

Sensor-free star identification matches geometric invariants formed by brightest detected stars against an offline star table. *Astrometry.net* (Lang et al., 2010, *The Astronomical Journal* 139(5), 1782–1800; [DOI: 10.1088/0004-6256/139/5/1782](https://doi.org/10.1088/0004-6256/139/5/1782)) demonstrated blind scale- and rotation-invariant geometric hashing of four-star quads paired with Bayesian verification, while the *Pyramid* algorithm (Mortari et al., 2004, *Navigation* 51(3), 171–183; [DOI: 10.1002/j.2161-4296.2004.tb00349.x](https://doi.org/10.1002/j.2161-4296.2004.tb00349.x)) used triangle/polygon invariants to reject false stars via combinatorial likelihoods. For 2D point-set alignment, proper similarity estimation enforcing `det(R) = +1` (Umeyama, 1991, *IEEE TPAMI* 13(4), 376–380) prevents mirror-reflected sky patterns from producing spurious matches. Reference astrometry relies on the **Hipparcos Main Catalogue** (ESA, 1997, *ESA SP-1200*, VizieR `I/239/hip_main`) combined with public constellation stick-figure topology from Stellarium's `modern` sky culture.

---

## Chapter 3: Research Methodology

### 3.1 Research Design

The project follows an iterative engineering and empirical validation methodology governed by three strict rules (`AGENTS.md`): (1) **Baseline Preservation** (`CV1–CV3` remain frozen and regression-tested); (2) **Ground-Truth Separation** (`ADR-008`: detector predictions never serve as labels for training or evaluation); and (3) **Leakage-Free Partitioning** (`manifest.py` assigns splits strictly by disjoint sky field and verifies SHA-256 uniqueness across splits).

### 3.2 Datasets and Provenance

| Dataset | Scope & Contents | Ground Truth / Labels | Usage in Study |
| :--- | :--- | :--- | :--- |
| **`ds01-v1.0` ZTF Pilot** (`data/splits/dataset_manifest_v1.0.json`) | 24 ZTF cutouts (`0.17°–0.29°` FOV), `16 train / 4 val / 4 test`, disjoint sky fields (`17,455` total catalog stars across pilot). | Verified Gaia DR3 astrometric projections via FITS WCS (`data/annotations/ztf_pilot/*.json`). | Verified star detection precision, recall, F1, centroid RMSE; narrow-field **negative** recognition FPR (`n=4` test fields). |
| **ESA/Hubble Wide-Field Samples** (`data/raw/*.jpg`) | 5 uncalibrated wide-field photographs by Akira Fujii (`cassiopeia_opo0613c`, `cygnus_heic0720c`, `orion_opo0205b`, `ursa_major_opo0706b`, `ursa_minor_heic0401g`). | Constellation identity known from archive descriptions; **no** per-star pixel GT or WCS header. | End-to-end wide-field constellation recognition diagnostic (`n=5`) and qualitative overlays. Copyrighted by A. Fujii; not redistributed. |
| **Offline Reference Catalogue** (`reference_constellations_v1.json`) | 10 initial `AGENTS.md` constellations (`109` unique HIP star records across figures). | Hipparcos `I/239` (J1991.25 propagated via linear proper motion to `J2000.0` ICRS) + Stellarium `modern` lines. | Offline geometric matching and stick-figure graph verification (`SHA-256` verified). |

### 3.3 Coordinate Conventions (`ADR-011`)

All image-plane coordinates obey OpenCV top-left conventions: `(0, 0)` at top-left, `+x` rightward `[0, W-1]`, `+y` downward `[0, H-1]`, and NumPy array indexing `image[iy, ix]`. Working-resolution coordinates (`max_dim = 800`, resized via `cv2.INTER_AREA`) are explicitly mapped back to native image dimensions via `scale_working_stars_to_native()` prior to Gaia DR3 ground-truth evaluation. Celestial reference positions `(RA, Dec)` use gnomonic tangent-plane projection with sky-facing chirality (`East = -x`, `North = -y`).

### 3.4 Preprocessing and Star Detection Methods

- **Configurable Preprocessing (`image/preprocessing.py`):** Preserves working raw inputs by default (`has_active_filters() == False`), while allowing users to toggle grayscale conversion, Gaussian blur, median filtering, CLAHE, morphological Top-Hat/background subtraction, adaptive/global thresholding, morphological open/close, and normalization, storing every intermediate array for inspection.
- **Frozen Phase 1 Detectors (`CV1–CV3`):** `global_threshold` (blur + binary threshold `127` + component filtering), `CV2_AdaptiveTopHat` (`19x19` elliptical White Top-Hat without CLAHE per `ADR-006` + `mean + 5*std` threshold + moments), and `CV3_MultiScaleDoG` (`skimage.feature.blob_dog` over clipped luminance).
- **Improved Classical Detector (`CV4_AdaptiveHybridStarDetector`):** Operates on canonical float32 `[0, 1]` inputs with sigma-clipped MAD mesh background subtraction, **Branch A** saturated-star halo centroiding (recovering bright guide stars hollowed out by Top-Hat/DoG), **Branch B** multi-scale discrete-noise-normalized DoG with Option 1A saddle-bridge rejection (`center_3x3_max / max(patch_res_pos) < 0.60`), unified heuristic `aperture_snr` ranking, soft heuristic quality weighting, and symmetric overlap-aware adaptive NMS (`max_candidates = 500` applied post-NMS).

### 3.5 Geometric Recognition Methodology

1. **Invariant Triangle Indexing (`recognition/geometry.py`):** Up to `K_cat = min(n_cat, 10)` brightest catalog stars (sorted by `vmag`) and top `max_quad_stars = 25` detected stars form non-collinear triangles sorted by edge length `(s0 <= s1 <= s2)`, yielding translation/rotation/scale-invariant descriptor `(s0/s2, s1/s2)` and chirality sign `(+1 / -1)`.
2. **Coarse-to-Fine Umeyama Verification (`recognition/matcher.py`):** Up to `800` chirality-compatible descriptor nearest neighbors (`k=20`) initialize a 2D similarity transform (`det(R) = +1`). Stage 1 checks `min(4, min_matched_stars)` coarse hits (`<= 18 px`). Stage 2 refines the similarity transform against top `max(60, max_quad_stars)` detected stars under a crisp tolerance `px_tol_fine = clip(0.35 * match_tolerance_norm * span, 2.5, 8.0)`.
3. **False-Positive Rejection & Ranking:** For `k` matched stars, Poisson chance hit probability `p_chance = 1 - exp(-M_verify * pi * px_tol_fine^2 / (W * H))` yields `log10(NFA)` over `n_cat - 3` remaining catalog stars and `N_hyp` evaluated hypotheses. Candidates fail unless `matched_stars >= min_matched_stars`, `rms_error_px <= 5.0`, `norm_rms_error <= 0.020`, `log10_nfa <= -0.15`, and `confidence >= min_confidence`.

### 3.6 Evaluation Metrics

- **Detection (on `ds01-v1.0` test split):** Optimal one-to-one Hungarian matching at native `tolerance_px = 3.0` measuring Precision, Recall, F1, and localization centroid RMSE (px).
- **Recognition:** Top-1 accuracy and Top-k candidate recall on wide-field images (`n=5`), False-Positive Recognition Rate (`FPR`) on unrelated ZTF test fields (`n=4`), and controlled synthetic perturbation pass rate (`n=5` constellations x 6 transforms + 25-star random rejection).
- **Compute:** End-to-end wall latency (`ms`) on local `Core i3-8130U` CPU.

---

## Chapter 4: System Design and Implementation

### 4.1 End-to-End Architecture

```mermaid
flowchart LR
    A["Input Image (JPG/PNG/TIFF)"] --> B["Image Validation (image/validation.py)"]
    B --> C["Configurable Preprocessing (image/preprocessing.py)"]
    C --> D{"Detector Dispatch"}
    D -->|"CV1 / CV2 / CV3 / CV4"| E1["Classical CV Star Centroids"]
    D -->|"dl (CPU, if ckpt valid)"| E2["StarCenterUNetMini"]
    D -->|"hybrid"| E3["Spatial Match + NMS Fusion (hybrid.py)"]
    E1 --> F["Working & Native Coordinates (ADR-011)"]
    E2 --> F
    E3 --> F
    F --> G["Triangle Invariants + Umeyama + Poisson NFA (recognition/)"]
    H["Offline Hipparcos + Stellarium Catalog (catalog/)"] --> G
    G --> I["Structured Result, Overlays & Exports"]
    I --> J["Streamlit Dashboard (app.py)"]
```

### 4.2 Software Module Organization

- **Core Pipeline (`src/constellation_detection/pipeline/runner.py`):** Exposes Streamlit-independent `run_analysis(image, detection_method, preprocessing_config, recognition_config, ...)` returning `image_metadata`, `preprocessing`, `detections` (`stars_xyf`, `stars_xyf_native`, `per_star`), `detector_metadata`, `geometric_features`, `recognition`, `timings_ms`, and `visualizations`.
- **Traditional CV & Fusion (`src/constellation_detection/detection/`):** Frozen Phase 1 (`threshold.py`, `tophat.py`, `dog.py`), Phase 2A (`adaptive_hybrid.py`), shared `cKDTree` NMS (`nms.py`), and `hybrid.py` (`fuse_detections` using `cKDTree` matching, consensus score boost, and NMS).
- **Deep Learning Infrastructure (`src/constellation_detection/detection/dl/` & `training/`):** `StarCenterUNetMini` (`487,747` float32 parameters predicting peak heatmap + 2D sub-pixel offset), Focal + L1 `StarCenterLoss`, `StarHeatmapDataset` (chirality-safe 90° rotations, no mirror flips), and `get_dl_checkpoint_status` / `detect_stars_dl_safe` validating file SHA-256 and `state_dict` strictly before inference.
- **Offline Catalogue & Recognition (`src/constellation_detection/catalog/`, `recognition/`):** `load_offline_catalog()` resolves `Path(__file__).resolve().parent / "data" / "reference_constellations_v1.json"` independently of the caller's working directory (with `constellation-vision/config/default_config.json` setting `recognition.catalog_dir = null` so default runs load the bundled catalogue automatically while invalid explicit paths raise `CatalogUnavailableError`).
- **Evaluation (`src/constellation_detection/evaluation/`):** `matching.py` (Hungarian evaluator), `benchmarking.py` (latency, memory, and perturbation harness), and `scripts/benchmark_recognition_generalization.py`.
- **Streamlit Frontend (`app.py`, `constellation-vision/frontend/`):** Dark-mode observatory UI with sidebar controls, Overview metrics, Upload Workspace, Preprocessing Lab, Star Detection overlay & CSV table, Constellation Connection overlay (drawn strictly from `matched_edges`), Recognition Results, honest Model Information, Experimental Comparison, Pipeline Status, and CSV/JSON/PNG/Markdown exports.

---

## Chapter 5: Experimental Results

All measurements below were executed locally on Windows 11 (`Intel Core i3-8130U`, Python `3.13.17`, PyTorch `2.15.0+cpu`, OpenCV `5.1.0`) and recorded in [recognition_generalization_v1.json](file:///d:/projects/constellation-detection/deliverables/experimental_results/recognition_generalization_v1.json) and [reproducibility_audit.json](file:///d:/projects/constellation-detection/deliverables/experimental_results/reproducibility_audit.json).

### 5.1 Star Detection & Unrelated-Field Rejection (`ds01-v1.0` Test Split, `n = 4` Fields)

![Detector Comparison on Held-Out ZTF Test Split](../experimental_results/figures/fig1_detector_ztf_comparison.png)

| Detector | Precision | Recall | F1-Score | Localization RMSE | ZTF Unrelated-Field FPR (`n=4`) | Median E2E Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CV4_AdaptiveHybridStarDetector`** | `0.4076` | **`0.6084`** | `0.4882` | **`0.388 px`** | **`0/4 (0.0%)`** | `4119.61 ms` |
| **`hybrid` (`CV4 + CV2`)** | `0.4129` | `0.6042` | **`0.4906`** | `0.706 px` | `1/4 (25.0%)` | `4301.40 ms` |
| **`CV2_AdaptiveTopHat`** | **`0.6205`** | `0.2168` | `0.3214` | `1.469 px` | **`0/4 (0.0%)`** | `1058.31 ms` |
| **`CV3_MultiScaleDoG`** | `0.4204` | `0.2168` | `0.2861` | `0.571 px` | **`0/4 (0.0%)`** | `3466.03 ms` |
| **`global_threshold` (`CV1`)** | `0.6121` | `0.2126` | `0.3156` | `2.158 px` | **`0/4 (0.0%)`** | `901.71 ms` |
| **`dl` (`StarCenterUNetMini`)** | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable | N/A |

### 5.2 Wide-Field Recognition Results (`n = 5` Uncalibrated ESA/Hubble Images)

![Recognition Before vs. After Upgrade](../experimental_results/figures/fig2_recognition_before_after.png)

| Metric / Detector | Pre-Upgrade Baseline (`CV4`) | Updated `CV4` | Updated `CV2` / `CV3` | Updated `Hybrid` | Updated `CV1` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Wide-Field Top-1 Accuracy (`n=5`)** | `1/5 (20%)` | **`4/5 (80%)`** | **`4/5 (80%)`** | **`4/5 (80%)`** | `2/5 (40%)` |
| **Wide-Field Top-k Recall (`n=5`)** | — | `4/5 (80%)` | `5/5 (100%)` | `5/5 (100%)` | `4/5 (80%)` |
| **Unrelated ZTF Test FPR (`n=4`)** | `3/4 (75%)` | **`0/4 (0%)`** | **`0/4 (0%)`** | `1/4 (25%)` | **`0/4 (0%)`** |
| **Wide-Field Median Latency** | — | `5147.75 ms` | `4652.70 / 4594.91 ms` | `4962.27 ms` | `5218.87 ms` |

Per-image `CV4` wide-field outcomes:
- `cassiopeia_opo0613c.jpg`: **`full_match` -> `Cas`** (`5/5` stars, `0.297 px` RMS, `log10_nfa = -1.716`).
- `orion_opo0205b.jpg`: **`partial_match` -> `Ori`** (`13/21` catalog stars, `3.357 px` RMS, `log10_nfa = -8.778`).
- `ursa_major_opo0706b.jpg`: **`full_match` -> `UMa`** (`11/18` catalog stars, `2.071 px` RMS, `log10_nfa = -6.335`).
- `ursa_minor_heic0401g.jpg`: **`full_match` -> `UMi`** (`6/7` catalog stars, `0.816 px` RMS, `log10_nfa = -2.835`).
- `cygnus_heic0720c.jpg`: **`no_match`** (honestly rejected; previously misclassified as `Lyr` at `8.16 px` RMS).

![End-to-End Diagnostic Overlays](../experimental_results/figures/fig4_diagnostic_overlays.png)

### 5.3 Controlled Synthetic Robustness (`CV4` + Geometric Matcher)

![Controlled Synthetic Robustness](../experimental_results/figures/fig3_synthetic_robustness.png)

Across five target constellations (`Ori`, `UMa`, `UMi`, `Cas`, `Cyg`) rendered synthetically with `18` random clutter stars per frame:
- `clean_rot35_scale1.0`: **`5/5 (100%)`**
- `rot_142_scale_0.65`: **`5/5 (100%)`**
- `high_noise_std12`: **`5/5 (100%)`**
- `gaussian_blur_1.6`: **`5/5 (100%)`**
- `low_contrast_gain0.55`: **`5/5 (100%)`**
- `partial_crop_65pct`: **`3/5 (60%)`**
- `synthetic_random_25_stars_rejected`: **Rejected (`no_match`)**

### 5.4 PyTorch Deep Learning Status

`StarCenterUNetMini` (`487,747` float32 parameters) and CPU training (`scripts/train_dl_detector.py`) are implemented and verified by unit tests. During earlier local experimentation, run `dl_cpu_unetmini_ds01_s42_v1` executed `11` of `40` epochs (`best_val_loss = 1.5750` at epoch `11`, `~9.5 min` wall time before interruption) without completing `metrics/training_summary.json` or test-split evaluation. Consequently, no completed production checkpoint exists, default `get_dl_checkpoint_status(None)` returns `available = False`, and PyTorch detection is documented as **implemented and unit/smoke-verified, experimentally pending full training**.

### 5.5 Reproducibility & Verification Summary

- `venv\Scripts\python.exe -m pytest -q`: **`291 passed, 1 warning in 89.52s`**
- `venv\Scripts\ruff.exe check .`: **`All checks passed!`**
- Phase 1 baseline integrity (`git diff 8132271 -- threshold.py tophat.py dog.py`): **Empty diff**
- Catalogue SHA-256 verification: Hipparcos (`18daffa8...`) and Stellarium (`1f2f5ffd...`) match `reference_constellations_v1.json`.
- **Streamlit local server launch & live UI verification:** `/_stcore/health` returned `HTTP 200: ok`, manual UI verified, and live Chromium CDP verification confirmed zero exceptions across `Image Workspace`, `Preprocessing Lab`, `Star Detection`, `Constellation Overlay`, `Recognition`, `Model Info`, `Exports`, and `Upload Image`, capturing four genuine UI screenshots under `deliverables/screenshots/`.

![Live Streamlit Constellation Overlay on Orion](../screenshots/02_streamlit_orion_constellation_overlay.png)

![Live Streamlit Recognition Results on Ursa Minor and Honest DL Unavailable Status](../screenshots/03_streamlit_ursa_minor_recognition.png)

---

## Chapter 6: Discussion

### 6.1 Interpretation of Results & Honest `CV4` vs. `Hybrid` Trade-off

Introducing bright-first triangle seeding, coarse-to-fine Umeyama refinement, and Poisson NFA rejection eliminated `75%` false-positive recognition on unrelated ZTF star fields (`0/4` FPR for standalone CV) while lifting wide-field Top-1 recognition from `1/5` to `4/5`. Comparing `CV4` against `Hybrid (CV4+CV2)` highlights a clear engineering trade-off: `Hybrid` gained `0.0024` F1 (`0.4906` vs. `0.4882`) on ZTF stars, but degraded localization RMSE (`0.706 px` vs. `0.388 px`) by blending lower-accuracy `CV2` centroids and introduced `1/4 (25%)` false-positive recognition (`ztf_f15_tau` -> `UMa`) while slightly reducing throughput (`4.30 s` vs. `4.12 s` on ZTF). Consequently, `CV4` remains the strongest default standalone detector.

### 6.2 Methodological Scope Caveats and Limitations

1. **Sample-size constraints:** Positive recognition was evaluated on only **five** uncalibrated wide-field images (`n=5`), and negative false-positive rejection on only **four** held-out ZTF fields (`n=4`). An `80% (4/5)` wide-field result **does not establish broad real-world generalization** across consumer DSLR/smartphone optics, light pollution, or the remaining five catalogue targets (`Lyr`, `Aql`, `Sco`, `Leo`, `Tau`).
2. **Synthetic vs. real robustness:** Achieving `100%` across synthetic rotation, scaling, Gaussian noise, blur, and contrast shifts verifies geometric code invariance only; it **does not establish real-camera robustness** where hot pixels, lens distortion, clouds, and atmospheric extinction occur.
3. **Wide-field tangent distortion (`cygnus_heic0720c.jpg`):** `Cygnus` spans large angular distances (`>35°`) where non-linear wide-angle lens distortion exceeds strict `5.0 px` similarity residual bounds (`no_match`).
4. **Partial cropping (`3/5 = 60%` at `65%` crop):** When compact 5–7 star constellations lose `35%+` of their brightest stars, fewer than 4 visible stars remain above the combinatorial chance-alignment floor.
5. **CPU latency (`4.6–5.1 s` wide-field):** Multi-constellation triangle matching over 500-star detections exceeds real-time (`<300 ms`) interaction budgets on the dual-core Core i3-8130U.

---

## Chapter 7: Conclusion and Future Work

### 7.1 Achievement Summary

Constellation Vision delivers a complete, reproducible, 100% local, and sensor-free software and research workbench uniting preserved Phase 1 CV baselines (`CV1–CV3`), an improved classical hybrid detector (`CV4`), spatial-NMS multi-detector fusion, a complete CPU PyTorch pipeline, an offline Hipparcos/Stellarium reference catalogue (`10` constellations), *a-contrario* geometric constellation matching, automated benchmarking, and a Streamlit observatory application—backed by `291` passing tests and zero lint errors.

### 7.2 Future Work

1. **Wide-field astrometric evaluation dataset:** Acquire and plate-solve (offline WCS) independent multi-camera night-sky photographs covering all `10` target constellations under varying optical distortions and horizon occlusion.
2. **Radial-distortion / homography refinement:** Follow similarity seeding with tangent-plane radial distortion estimation for ultra-wide-field lenses (`Cygnus`, Milky Way mosaics).
3. **Complete offline CPU DL training & evaluation:** Complete a full 40-epoch `StarCenterUNetMini` CPU training run (~35 min estimated on Core i3-8130U) and compare held-out ZTF F1, localization RMSE, and latency directly against `CV4`.
4. **Geometric hashing speedups:** Pre-index catalog triangle hashes using quantized continuous hash bins or quad invariants to bring E2E CPU recognition under `1.0 s`.

---

## References

1. Bertin, E., & Arnouts, S. (1996). SExtractor: Software for source extraction. *Astronomy and Astrophysics Supplement Series*, 117, 393–404. https://doi.org/10.1051/aas:1996164
2. Burke, C. J., Aleo, P. D., Chen, Y.-C., Liu, X., Peterson, J. R., Sembroski, G. H., & Lin, J. Y.-Y. (2019). Deblending and classifying astronomical sources with Mask R-CNN deep learning. *Monthly Notices of the Royal Astronomical Society*, 490(3), 3952–3965. https://doi.org/10.1093/mnras/stz2845
3. ESA (1997). *The Hipparcos and Tycho Catalogues*, ESA SP-1200 (VizieR Catalogue `I/239/hip_main`). https://cdsarc.cds.unistra.fr/viz-bin/cat/I/239
4. Lang, D., Hogg, D. W., Mierle, K., Blanton, M., & Roweis, S. (2010). Astrometry.net: Blind astrometric calibration of arbitrary astronomical images. *The Astronomical Journal*, 139(5), 1782–1800. https://doi.org/10.1088/0004-6256/139/5/1782
5. Lindeberg, T. (1998). Feature detection with automatic scale selection. *International Journal of Computer Vision*, 30(2), 79–116. https://doi.org/10.1023/A:1008045108935
6. Lowe, D. G. (2004). Distinctive image features from scale-invariant keypoints. *International Journal of Computer Vision*, 60(2), 91–110. https://doi.org/10.1023/B:VISI.0000029664.99615.94
7. Mortari, D., Samaan, M. A., Bruccoleri, C., & Junkins, J. L. (2004). The pyramid star identification technique. *Navigation*, 51(3), 171–183. https://doi.org/10.1002/j.2161-4296.2004.tb00349.x
8. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI 2015* / [arXiv:1505.04597](https://arxiv.org/abs/1505.04597).
9. Stellarium Contributors. Modern sky-culture constellation line definitions (`skycultures/modern/index.json`). https://raw.githubusercontent.com/Stellarium/stellarium/master/skycultures/modern/index.json
10. Stetson, P. B. (1987). DAOPHOT: A computer program for crowded-field stellar photometry. *Publications of the Astronomical Society of the Pacific*, 99, 191–222. https://doi.org/10.1086/131977
11. Umeyama, S. (1991). Least-squares estimation of transformation parameters between two point patterns. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 13(4), 376–380.
12. Vafaei Sadr, A., Vos, E. E., Bassett, B. A., Hosenie, Z., Oozeer, N., & Lochner, M. (2019). DEEPSOURCE: point source detection using deep learning. *Monthly Notices of the Royal Astronomical Society*, 484(2), 2793–2806. https://doi.org/10.1093/mnras/stz131
13. Zhou, X., Wang, D., & Krähenbühl, P. (2019). Objects as points. [arXiv:1904.07850](https://arxiv.org/abs/1904.07850).

---

## Appendices

### Appendix A: Verified Runtime Environment (`venv/`)

- **OS:** `Windows-11-10.0.26200-SP0`
- **Python:** `3.13.17`
- **Core Packages:** `torch 2.15.0+cpu` (`cuda_available=False`), `opencv-python 5.1.0`, `numpy 2.5.4`, `scipy 1.18.1`, `scikit-image 0.26.0`, `pandas 3.1.1`, `matplotlib 3.11.2`, `streamlit 1.68.0`, `scikit-learn 1.10.0`, `psutil 7.2.2`, `pytest 9.2.0`, `ruff 0.17.6`.

### Appendix B: Core Verification Commands

```powershell
venv\Scripts\python.exe -m pytest -q
venv\Scripts\ruff.exe check .
venv\Scripts\python.exe scripts\benchmark_recognition_generalization.py
venv\Scripts\python.exe scripts\generate_capstone_figures.py
venv\Scripts\streamlit.exe run app.py
```
