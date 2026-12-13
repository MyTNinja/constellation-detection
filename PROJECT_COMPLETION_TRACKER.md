# Project Completion Tracker (`PROJECT_COMPLETION_TRACKER.md`)

> **Last Updated:** 2026-11-22  
> **Active Branch:** `feat/phase2a-cv4-detector` (`8132271`) — branched from `main` @ `21c6390`  
> **Direction:** Fully Local Vision-Based Constellation Detection & Recognition (`ADR-017`, CPU-first on Windows 11 Core i3-8130U / 8 GB RAM)

---

## 1. Phase Status Overview

| Phase | Milestone Scope | Status | Verification Evidence & Key Commits |
|---|---|---|---|
| **Phase 0** | Legacy brief/notebook audit & governance migration (`ADR-001`–`ADR-017`) | **COMPLETED** | [`d7a53a2`](https://github.com/MyTNinja/constellation-detection/commit/d7a53a2) (`main`, 12 governance/docs files migrated to Fully Local scope) |
| **Phase 1** | Traditional CV star detection baselines (`CV1`, `CV2`, `CV3`, shared NMS, SNR diagnostics, CSV export, overlays) | **COMPLETED (FROZEN BASELINE)** | `src/constellation_detection/detection/traditional/{threshold,tophat,dog}.py`; `108 passed in 5.00s` Phase 1 regression suite (`threshold/tophat/dog/nms/preprocessing/compare`) |
| **Phase 2 (Local Prep)** | Local CPU notebook conversion (`phase2_pytorch_star_detection.ipynb`) & `PyTorch 2.15.0+cpu` setup + `ds01-v1.0` ZTF+Gaia pilot (`24` fields) | **COMPLETED** | [`21c6390`](https://github.com/MyTNinja/constellation-detection/commit/21c6390) (`main`); backup SHA-256 `C4098C7FCB9404F9DBF3C0F761F0200F36AE923954472AEEB8A608BAB67E58F3` verified intact |
| **Phase 2A (Core A CV)** | `CV4_AdaptiveHybridStarDetector` (v2 design + Option 1A Saddle-Bridge Guard + defaults `(5.0, 4.5)` + vectorized CPU optimizations) | **COMPLETED ON FEATURE BRANCH** *(Awaiting merge review to `main`)* | [`8132271`](https://github.com/MyTNinja/constellation-detection/commit/8132271) on `feat/phase2a-cv4-detector`; `ruff` `All checks passed!`, `165 passed` full suite, `val` & `test` ablations completed |
| **Phase 2B (Optional ML Gate)** | `StarCenterUNetMini` (`487,747` params, `1.86 MiB`) CPU timing/RAM feasibility benchmark | **TIMING BENCHMARK COMPLETE / FULL TRAINING OPTIONAL-GATED** | `outputs/benchmarks/p2_cpu_feasibility_unetmini_ds01_s42_20261121-190453Z/benchmark_results.json` (`3.27–7.68 s/img` tiled native CPU inference vs CV4 `0.14–0.31 s/img`) |
| **Phase 3A (Data & Catalogue Prep)** | Astronomical data audit, authoritative catalogue review, & geometric recognition specification | **AUDIT COMPLETE (CURRENT MILESTONE)** | [ASTRONOMICAL_DATA_AUDIT.md](./docs/research/ASTRONOMICAL_DATA_AUDIT.md), [REFERENCE_CATALOGUE_REVIEW.md](./docs/research/REFERENCE_CATALOGUE_REVIEW.md), [GEOMETRIC_RECOGNITION_METHODOLOGY.md](./docs/research/GEOMETRIC_RECOGNITION_METHODOLOGY.md) |
| **Phase 3B (Implementation)** | Local offline catalogue (`data/catalogs/`, Hipparcos `I/311` + Yale `V/50` + IAU `VI/49`), openly licensed wide-field corpus + blind WCS GT, Core B/C geometric quad recognizer | **NOT STARTED (PENDING APPROVAL)** | Requires user approval to acquire catalogue/wide-field corpus & implement `catalog/` + `recognition/` |
| **Phase 4** | Perturbation stress tests, wide-field multi-constellation recognition (`Cygnus+Lyra+Aquila`), optional gated `scikit-learn`/PyTorch evaluation | **PLANNED** | Gated on Phase 3B baseline results (`RQ2`, `RQ3`, `RQ4`) |
| **Phase 5** | 100% offline local Python CPU UI application (`src/constellation_detection/app/`) | **PLANNED** | Gated on Phases 2–4 & UI dependency approval (`RO6`) |

---

## 2. Quantitative Summary of Completed Star Detection Milestones (`Phase 1` & `Phase 2A`)

### 2.1 Held-Out `ds01-v1.0` Test Split (`4` disjoint ZTF `zg` fields, `tolerance_px=3.0`)

*(Accuracy numbers locked prior to optimization; numerical equivalence audit verified exact parity `0.0 px` / `val_metrics_equal == True` on `ds01-v1.0` after optimization.)*

| Detector / Cap | Micro Precision | Micro Recall | Micro F1 | Micro PR-AUC | FPPI | RMSE (px) | Saturated Recall | Warm Mean / Median Latency on `test` |
|---|---|---|---|---|---|---|---|---|
| `global_threshold` (Phase 1 baseline) | 0.6121 | 0.2126 | 0.3156 | 0.1973 | 16.00 | 2.1579 | 0.6000 | `14.84 ms` (mean) |
| `CV2_AdaptiveTopHat` (Phase 1 baseline) | 0.6205 | 0.2168 | 0.3214 | 0.2043 | 15.75 | 1.4689 | 0.5600 | `48.69 ms` (mean) |
| `CV3_MultiScaleDoG` (Phase 1 baseline) | 0.4204 | 0.2168 | 0.2861 | 0.0949 | 35.50 | 0.5714 | **0.8400** | `279.44 ms` (mean) |
| `CV4` (`5.0, 4.5`, `@250`) | 0.4875 | **0.6968** | **0.5737** | **0.3497** | 87.00 | **0.4254** | 0.7200 (`18/25`) | Post-opt: **253.73 ms** mean / **280.63 ms** med |
| `CV4` (`5.0, 4.5`, `@500` default) | 0.4649 | **0.6968** | 0.5577 | 0.3482 | 95.25 | **0.4254** | 0.7200 (`18/25`) | *(Range `141.82–311.84 ms`; peak RSS `+2.93 MiB`)* |

### 2.2 Optional ML CPU Feasibility Comparison (`StarCenterUNetMini` vs. CV4)

- **`StarCenterUNetMini`** ([benchmark_results.json](file:///d:/projects/constellation-detection/outputs/benchmarks/p2_cpu_feasibility_unetmini_ds01_s42_20261121-190453Z/benchmark_results.json)): `487,747` params (`1.86 MiB`), `~11.7–14.6 s` per training epoch (`bs=1–4` over `16` `256×256` crops), **`3,273.71–7,675.89 ms/image`** tiled native CPU inference (`932.86 MiB` peak working set). Remains strictly optional/gated (`RO5`, `UD-004`).
- **`CV4` Optimized:** **`141.82–311.84 ms`** on `test` (`253.73 ms` mean, `280.63 ms` median, `196.80 MiB` peak working set) and **`473.40–1,083.14 ms`** on dense ESA/Hubble frames (down from `2,888–6,291 ms` unoptimized).

---

## 3. Data & Recognition Readiness Status

### Verified Existing Data
- `24` lossless ZTF PNGs + `17,455` Gaia DR3 projected star annotations (`ds01-v1.0`, `16/4/4` splits, `0.17°–0.29°` FOV).
- `25` cached FITS headers (`ICRS`, `EQUINOX=2000.0`, `RA---TPV`; includes 1 un-manifested file `ztf_f18_aur_f000744_zr_c08_q4.fits`).
- `5` uncalibrated ESA/Hubble Akira Fujii JPEGs (`data/raw/*.jpg`, zero WCS/FOV/EXIF telemetry, watermarked/copyrighted outreach photos only).

### Missing Data / Pending Acquisition
- **Local Bright-Star & Boundary Store (`data/catalogs/`):** Hipparcos New Reduction (`I/311`), Yale Bright Star Catalogue (`V/50`) cross-IDs, IAU boundaries (`VI/49`), and `HIP`-keyed asterism topology for the **10 approved target constellations** (`Ori, UMa, UMi, Cas, Cyg, Lyr, Aql, Sco, Leo, Tau`).
- **Calibrated Wide-Field Benchmark Corpus (`UD-003`):** `25–40+` openly licensed (`CC0`/`CC-BY`/`NASA-PD`) DSLR and smartphone wide-field night-sky photos (`5°–60°` FOV) spanning all 10 constellations plus negative non-target sky fields, independently blind-solved with verified WCS + constellation labels.

### Feasible vs. Unsupported Experiments Today

| Supported Right Now | NOT Yet Supported (Blocked on Phase 3B Data & Code) |
|---|---|
| Phase 1 vs. Phase 2A (`CV4`) point-source detection ablations on `ds01-v1.0` | End-to-end constellation classification accuracy, confusion matrices, or vertex-match F1 |
| CPU latency / RSS memory profiling on ZTF & dense outreach images | Real wide-field gnomonic/lens distortion evaluation & multi-constellation framing (`Cygnus + Lyra + Aquila`) |
| Optional PyTorch `StarCenterUNetMini` CPU vs. CV4 detection benchmark on `ds01-v1.0` | Smartphone night-sky recognition accuracy (`RQ4`) or real false-match rejection benchmarking |

---

## 4. Open Decisions & Next Milestone Checklist

| Open Decision | Summary Status |
|---|---|
| **Merge `CV4` (`8132271`) -> `main`** | Ready on `feat/phase2a-cv4-detector` with clean `165 passed` tests & `ruff` clean; awaiting user merge authorization |
| **`UD-001` & `UD-002`** | External pre-migration archive disposal (`d:\potential captone\`), stale `.egg-info` / orphaned summary chart cleanup pending decision |
| **`UD-003` *(Phase 3 Wide-Field GT)*** | **Next Priority Gate:** Approve offline catalogue download (`I/311`, `V/50`, `VI/49`) and openly licensed (`CC0`/`CC-BY`) wide-field constellation benchmark curation + blind WCS calibration |
| **`UD-004` *(Optional ML Gate)*** | Decide whether to skip/defer heavy `StarCenterUNetMini` training in favor of Phase 3 geometric recognition first, or run `CV4` vs. PyTorch/`sklearn` comparison cleanly on `ds01-v1.0` |
| **`UD-005` / `UD-006`** | `UD-005` addressed cleanly by additive `adaptive_hybrid.py` (Phase 1 frozen); `UD-006` (`"global_threshold"` vs `"CV1_GlobalThreshold"`) open |
| **`UD-008` *(Sample Copyright)*** | Remediate misleading `"Public-domain / CC-BY"` docstring in `scripts/download_phase1_samples.py` and keep Akira Fujii JPEGs out of Phase 3 public benchmarks |

**Immediate Next Action Plan (`Phase 3A` Approval Request):**
1. Fast-forward merge approved CV4 work (`8132271`) into `main` (preserving `d7a53a2`, `21c6390`, backups, and Phase 1 baselines).
2. Approve downloading static `Hipparcos I/311` (`Hpmag <= 8.5`) + `Yale V/50` + `IAU VI/49` into local gitignored `data/catalogs/` (`< 5 MB`) and implementing `src/constellation_detection/catalog/`.
3. Curate & blind-calibrate an openly licensed (`CC0`/`CC-BY`/`NASA-PD`) wide-field constellation evaluation dataset before implementing `src/constellation_detection/recognition/` (4-star gnomonic quad hashing + similarity/RANSAC verification + Poisson log-odds unknown rejection).
