# Constellation Vision — Capstone Presentation (15 Slides)

**Title:** Fully Local Vision-Based Constellation Detection and Recognition Using Computer Vision, Geometric Pattern Matching, and Lightweight Machine Learning  
**Target Hardware:** Windows 11, Intel Core i3-8130U @ `2.20 GHz` (`2` cores / `4` threads), `8 GB` RAM, zero CUDA  
**Branch:** `feat/constellation-vision-system` (`086a926`)

---

## Slide 1 — Title

**Fully Local Vision-Based Constellation Detection and Recognition**  
*Using Computer Vision, Geometric Pattern Matching, and Lightweight Machine Learning*

- 100% Local & Offline (`ADR-017`) — Zero Cloud / Colab / Online APIs  
- Strictly Vision-Only (`ADR-001`) — Zero GPS, Compass, Gyroscope, or Clock Ephemeris  
- 10 Initial Target Constellations: `Ori`, `UMa`, `UMi`, `Cas`, `Cyg`, `Lyr`, `Aql`, `Sco`, `Leo`, `Tau`

---

## Slide 2 — Problem Statement

- Consumer stargazing tools rely on smartphone hardware sensors rather than image evidence.
- Sensor-based identification fails on archived images, EXIF-stripped uploads, and sensor-denied setups.
- Early repository prototypes suffered from:
  - Saturated guide-star loss (`area > 350` pruning & `19x19` Top-Hat hollowing).
  - Non-invariant fixed pixel-distance rules (`max_distance = 225 / 140 px`).
  - Combinatorial small-constellation bias (`1/5 = 20%` Top-1, `3/4 = 75%` narrow-field FPR).

---

## Slide 3 — Motivation

- **Scientific Rigor:** Strict separation of predictions vs. Gaia DR3 astrometric ground truth (`ADR-008`).
- **Accessibility & Privacy:** Runs offline on modest CPU laptops (`Core i3-8130U`, `8 GB` RAM).
- **Interpretability:** Exposes every intermediate image stage, star residual (`px`), `log10(NFA)` significance, and explicit rejection reason instead of forcing black-box labels.

---

## Slide 4 — Research Objectives (`RO1–RO6`)

1. **RO1:** Preserve & benchmark Phase 1 baselines (`CV1`, `CV2`, `CV3`) — *Achieved*.
2. **RO2:** Develop an improved classical CV star detector (`CV4`) — *Achieved*.
3. **RO3:** Construct invariant star-pattern descriptors & offline 10-constellation catalogue — *Achieved*.
4. **RO4:** Implement robust geometric matching & false-positive rejection — *Achieved*.
5. **RO5:** Gate lightweight CPU PyTorch ML on measured feasibility & verified benchmarks — *Implemented, Experimentally Pending*.
6. **RO6:** Deliver a local offline Streamlit application — *Achieved*.

---

## Slide 5 — Research Questions (`RQ1–RQ4`)

- **RQ1 (Detection):** How do `CV1–CV4` perform against Gaia DR3 ground truth across background variation and star brightnesses?
- **RQ2 (Recognition):** How well do invariant triangles + proper 2D similarity + *a-contrario* Poisson NFA improve recognition and reject unrelated star fields?
- **RQ3 (ML & Fusion):** Is compact PyTorch feasible on a 2-core CPU, and how does spatial-NMS hybrid fusion compare with `CV4`?
- **RQ4 (Generalization):** What gaps remain between synthetic invariance, narrow-field survey cutouts, and uncalibrated wide-field photos?

---

## Slide 6 — Existing Approaches & Limitations

| Approach | Strength | Key Limitation in Legacy Code |
| :--- | :--- | :--- |
| `CV1` (`global_threshold`) | Fast (`901.7 ms` ZTF) | Rejects large saturated guide stars; high localization error (`2.158 px`). |
| `CV2` (`CV2_AdaptiveTopHat`) | High precision (`0.6205`) | Low recall (`0.2168`); `19x19` Top-Hat attenuates bright star cores. |
| `CV3` (`CV3_MultiScaleDoG`) | Tight centers (`0.571 px`) | Low recall (`0.2168`) and high latency (`3.47 s` ZTF). |
| Baseline Geometric Matcher | Scale/rotation similarity | Small-constellation bias & missing NFA -> `20%` wide-field, `75%` FPR. |

---

## Slide 7 — Proposed System Architecture

1. **Validation & Preprocessing** (`image/validation.py`, `preprocessing.py`): JPG/PNG/TIFF checks + optional filter stages retaining intermediates.
2. **Star Detection Dispatch** (`pipeline/runner.py`): `CV1–CV4`, CPU PyTorch `dl` (strict checkpoint check), or spatial-NMS `hybrid`.
3. **Coordinate Calibration** (`ADR-011`): Explicit working (`max_dim=800`) vs. native pixel scaling.
4. **Offline Catalogue & Geometric Matcher** (`catalog/`, `recognition/`): Hipparcos `I/239` (J2000.0) + Stellarium `modern` -> Triangle invariants -> Umeyama (`det(R)=+1`) -> Poisson NFA.
5. **Streamlit Observatory UI** (`app.py`): 10 workspace sections + CSV/JSON/PNG/Markdown exports.

---

## Slide 8 — Traditional CV Implementation (`CV4_AdaptiveHybridStarDetector`)

- Canonical `float32 [0, 1]` input representation.
- Sigma-clipped MAD background mesh estimation (inspired by *SExtractor*).
- **Branch A:** Saturated-star halo centroid recovery for bright guide stars.
- **Branch B:** Multi-scale discrete-noise-normalized DoG with **Option 1A saddle-bridge guard** (`center_3x3_max / patch_max < 0.60`).
- Unified heuristic `aperture_snr` ranking + symmetric overlap-aware adaptive NMS (`max_candidates=500`).
- Held-out ZTF test split: **`0.4882` F1**, **`0.6084` Recall**, **`0.388 px` RMSE** (lowest centroid error).

---

## Slide 9 — Deep Learning Architecture & Honest Status

- **Architecture:** `StarCenterUNetMini` (`487,747` float32 parameters, `1.86 MiB`, CPU-only) predicting star-center heatmaps and 2D sub-pixel offsets trained with Focal + L1 `StarCenterLoss`.
- **Anti-Leakage & Provenance:** `manifest.py` enforces disjoint ZTF sky-field splits (`16 train / 4 val / 4 test`, Gaia DR3 labels); chirality-safe 90° augmentations only.
- **Honest Experimental Status:** Full CPU pipeline and training script (`scripts/train_dl_detector.py`) implemented and unit-tested; local CPU run `dl_cpu_unetmini_ds01_s42_v1` reached epoch `11/40` (`best_val_loss = 1.5750`) before interruption without completed test evaluation.
- **Runtime Integrity:** Default `dl` mode reports `Unavailable` honestly (`No trained PyTorch checkpoint path provided.`)—zero fabricated metrics or silent CV fallback.

---

## Slide 10 — Constellation Recognition Methodology

1. **Offline Provenance:** 109 Hipparcos `I/239` stars propagated to ICRS `J2000.0` + Stellarium `modern` lines (`SHA-256` verified).
2. **Bright-First Indexing:** Catalog triangles formed from top `10` brightest (`vmag`) guide stars to prevent hypothesis starvation on large constellations (`Ori`, `UMa`).
3. **Coarse-to-Fine Umeyama Verification:** Stage-1 fast spatial check (`<= 18 px`) followed by Stage-2 fine verification (`2.5–8.0 px`) across up to `60` detected stars with `det(R) = +1`.
4. **Statistical Rejection:** *A-contrario* Poisson NFA (`log10_nfa <= -0.15`), `rms_error_px <= 5.0`, `norm_rms_error <= 0.020`, visible-in-frame accounting, and soft photometric rank consistency.

---

## Slide 11 — Frontend Demonstration & Live UI Captures

![Live Streamlit Orion Constellation Overlay](../screenshots/02_streamlit_orion_constellation_overlay.png)

![Live Streamlit Ursa Minor Recognition Results](../screenshots/03_streamlit_ursa_minor_recognition.png)

- Dark-mode Streamlit dashboard (`venv\Scripts\streamlit.exe run app.py`, verified live via CDP with zero exceptions across all 9 tabs and `Upload Image` mode).
- Also captured: [01_streamlit_orion_overview.png](../screenshots/01_streamlit_orion_overview.png) (Overview & Metadata), [04_streamlit_dl_unavailable.png](../screenshots/04_streamlit_dl_unavailable.png) (honest DL unavailable state), and [fig4_diagnostic_overlays.png](../experimental_results/figures/fig4_diagnostic_overlays.png) (4-panel diagnostic overlays).

---

## Slide 12 — Experimental Results

![Detector Benchmark on ZTF Test Split](../experimental_results/figures/fig1_detector_ztf_comparison.png)

![Recognition & Rejection Before vs. After](../experimental_results/figures/fig2_recognition_before_after.png)

| Metric | Value | Scope / Context |
| :--- | :---: | :--- |
| Pre-upgrade -> Updated Wide-Field Top-1 | `1/5 (20%)` -> **`4/5 (80%)`** | `n = 5` uncalibrated ESA/Hubble samples (`Cas`, `Ori`, `UMa`, `UMi`; `Cyg` rejected). |
| Unrelated-Field FPR (`CV4` / `Hybrid`) | `3/4 (75%)` -> **`0/4` (`CV4`) / `1/4` (`Hybrid`)** | `n = 4` held-out ZTF narrow-field test cutouts. |
| Detection F1 / RMSE (`CV4` vs. `Hybrid`) | **`0.4882` / `0.388 px`** vs. **`0.4906` / `0.706 px`** | `ds01-v1.0` Gaia DR3 GT (`tau = 3.0 px`). |
| Synthetic Robustness (`CV4`) | **`100%`** (`5/5`) rot/scale/noise/blur/contrast; **`60%`** (`3/5`) 65% crop | Controlled synthetic perturbations only (not real-camera validation). |
| Median Local CPU E2E Latency | **`~4.6 – 5.1 s`** | Wide-field images on Intel Core i3-8130U (`8 GB` RAM). |

---

## Slide 13 — Limitations

- **Small Evaluation Sets:** Only `5` wide-field constellation images and `4` unrelated ZTF fields; **`80%` is NOT a broad real-world accuracy guarantee**.
- **Synthetic vs. Real Gap:** Synthetic robustness (`100%` / `60%`) does not capture real lens distortion, clouds, light pollution, or smartphone sensors (`fig3` below).
- **Wide-Field Distortion:** Ultra-wide-angle plates such as `cygnus_heic0720c.jpg` exceed strict `5.0 px` similarity residual bounds (`no_match`).
- **DL & Latency:** PyTorch DL has no completed trained checkpoint (`Unavailable`); multi-constellation matching averages `~4.6–5.1 s` on local CPU.

![Controlled Synthetic Robustness](../experimental_results/figures/fig3_synthetic_robustness.png)

---

## Slide 14 — Conclusion

- Delivered an auditable, 100% local, offline, sensor-free constellation detection and recognition workbench on constrained CPU hardware.
- Eliminated narrow-field clutter false positives (`75% -> 0%` with `CV4`) and raised wide-field constellation recognition from `20% -> 80%` without constellation-specific rules or fabricated labels.
- Verified with `291/291` passing `pytest` tests, `0` Ruff errors, preserved Phase 1 baselines, and verified Hipparcos/Stellarium SHA-256 provenance.

---

## Slide 15 — Future Work & Key References

- **Future Work:** Curate plate-solved multi-camera wide-field benchmarks across all `10` constellations; add radial-distortion refinement post-similarity; complete 40-epoch local CPU training of `StarCenterUNetMini` for `RO5` evaluation; index catalog hashes for `<1 s` recognition.
- **Key References:** Bertin & Arnouts (*SExtractor*, 1996); Stetson (*DAOPHOT*, 1987); Lindeberg (1998); Lowe (2004); Mortari et al. (*Pyramid*, 2004); Lang et al. (*Astrometry.net*, 2010); Umeyama (1991); Ronneberger et al. (*U-Net*, 2015); Zhou et al. (2019); ESA Hipparcos (`I/239`); Stellarium Sky Cultures.
