# Development Roadmap — Fully Local Constellation Detection & Recognition (`DEVELOPMENT_ROADMAP.md`)

> **Last Updated:** 2026-11-22  
> **Repository Baseline:** `constellation-detection v0.1.0` (`main` @ `2fa1e13`)  
> **Governing Scope:** [PROJECT_SCOPE.md](./PROJECT_SCOPE.md) | **Decision:** [ADR-017](./DECISIONS.md#adr-017-fully-local-cpu-first-execution-geometric-recognition-priority-and-feasibility-gated-ml)

---

## Overview

All development, training, evaluation, and application deployment execute **100% locally** on Windows 11 (`Intel Core i3-8130U @ 2.20 GHz`, `8 GB RAM`, no CUDA GPU).

| Phase | Scope & Focus | Status | Mandatory vs. Optional |
|---|---|---|---|
| **Phase 1** | Preserved traditional CV star detection baseline (`CV1`, `CV2`, `CV3`, `nms`, `diagnostics`, `export`, `overlays`) | **`[IMPLEMENTED — FROZEN]`** | Mandatory Baseline |
| **Phase 2** | **Detection Strengthening & Local CPU Feasibility:** Core A improved classical CV detector + verified GT benchmarks (`ds01-v1.0`) + Optional D CPU timing/RAM feasibility benchmark | **`[IN PROGRESS — INFRA READY]`** | Core A Mandatory; PyTorch/`sklearn` Optional/Gated |
| **Phase 3** | **Local Catalogue & Geometric Constellation Recognition:** Offline Yale BSC5/Hipparcos + IAU 10-constellation reference store, Core B descriptors, Core C matcher + RANSAC + confidence/rejection | **`[PROPOSED]`** | Mandatory Core |
| **Phase 4** | **Robustness, Wide-Field Multi-Constellation & Optional ML Integration:** Perturbation stress tests, real wide-field benchmarks, and conditional integration of Optional D only if verified better | **`[PROPOSED]`** | Robustness Mandatory; ML Conditional |
| **Phase 5** | **Offline Local Python Application:** Interactive upload UI, upload safety checks, visual star + asterism overlays, confidence reporting, local PNG/JSON/CSV export | **`[PROPOSED]`** | Mandatory Deliverable |

---

## Detailed Phase Gates & Exit Criteria

### Phase 1 — Traditional CV Baseline (`[IMPLEMENTED — FROZEN]`)
- **Existing Code:** `image/{io,preprocessing}.py`, `detection/{nms.py, traditional/{threshold,tophat,dog}.py}`, `evaluation/{compare,diagnostics,export}.py`, `visualization/overlays.py`.
- **Policy:** Never modify baseline formulas or defaults (`ADR-005`). Preserved as permanent comparison control (`RO1`).

### Phase 2 — Core A Improved Classical CV & Optional D CPU Feasibility Study (`[IN PROGRESS]`)
- **Preserved Pre-Built Infra (`[EXISTING @ 2fa1e13]`):** `datasets/`, `evaluation/matching.py`, `artifacts/manager.py`, `runtime/`, `detection/dl/`, `training/`, `visualization/phase2_diagnostics.py`, local `ds01-v1.0` pilot dataset (`24` ZTF+Gaia fields, `16/4/4`).
- **Next Planned Work (`[PROPOSED]`):**
  1. **Local CPU Feasibility Benchmark:** Measure warmed-up CPU speed (`ms/image`), epoch time (`s/epoch`), peak RSS RAM (`MB`), and `ds01-v1.0` detection metrics across existing `StarCenterUNetMini` (`195k` params) vs. frozen Phase 1 CV. Evaluate whether adding `scikit-learn` (tabular candidate classifier) is justified.
  2. **Core A Improved CV Detector (`RO2`):** Implement additive classical CV detector in a new module (e.g., 2D mesh/morphological background estimation, multi-scale / bright-core saturated-star preservation, candidate PSF/roundness filtering, scale-aware NMS) keeping Phase 1 baselines untouched.
  3. **Exit Gate:** Quantitative side-by-side table on held-out `ds01-v1.0` (`P/R/F1/PR-AUC/FPPI/RMSE/saturated_recall` + CPU latency + peak RAM), plus recorded decision on Optional D inclusion or rejection.

### Phase 3 — Local Catalogue & Geometric Constellation Recognition (`[PROPOSED]`)
- **Modules (`[PROPOSED]`):** `src/constellation_detection/catalog/` and `src/constellation_detection/recognition/` + offline data under `data/catalogs/`.
- **Initial Supported Targets (10 Constellations):** Orion, Ursa Major, Ursa Minor, Cassiopeia, Cygnus, Lyra, Aquila, Scorpius, Leo, Taurus — using an extensible schema that does not hardcode a closed 10-class limit or falsely claim all 88 constellations.
- **Planned Work:**
  1. Ingest and verify local offline bright-star catalogue (`Vmag <= ~6.5–8.0`) + canonical IAU asterism edge lists with SHA-256 verification and chirality-consistent projection checks.
  2. Implement Core B scale/rotation/translation-invariant pattern descriptors (normalized triangles / 4-star quad hashes via `cKDTree`).
  3. Implement Core C similarity/projective correspondence verification (RANSAC / inlier voting), confidence calibration, and explicit `"Unknown / Low Confidence"` rejection threshold tuned without test leakage.
  4. Curate an openly licensed local wide-field constellation benchmark set (`wcs_plate_solve` / `expert_verified` labels; zero copyrighted Akira Fujii redistribution).
- **Exit Gate:** Reproducible held-out recognition metrics (accuracy, confusion matrix, reprojection RMSE, false-match rejection rate) plus local CPU latency/RAM under interactive budget.

### Phase 4 — Robustness Evaluation & Conditional Hybrid Integration (`[PROPOSED]`)
- **Planned Work:**
  1. Stress-test recognition under synthetic & natural degradations (rotation, scale change, missing anchor stars, added false stars, partial crop, sensor noise, background gradients).
  2. Support multi-constellation detection cleanly in wide-field frames (`Cygnus + Lyra + Aquila`, `Ursa Minor + Ursa Major`).
  3. If Optional D (`scikit-learn` artifact filter or compact CPU PyTorch refiner) passed the Phase 2 gate, run controlled ablation comparing Pure CV + Geometric vs. CV + Optional ML + Geometric on wide-field detection and end-to-end recognition.
- **Exit Gate:** Verified ablation evidence establishing final recognizer configuration.

### Phase 5 — Fully Local Offline Application (`[PROPOSED]`)
- **Module (`[PROPOSED]`):** `src/constellation_detection/app/`.
- **Planned Work:**
  1. Request explicit approval before installing `streamlit` (or choosing an already-installed lightweight local GUI/CLI + HTML/Tkinter alternative if preferred).
  2. Build offline local upload workflow enforcing strict file validation, pixel/size caps (`8 GB` RAM safety), native-to-working coordinate tracking, constellation overlay rendering, confidence display, rejection warnings, and local output saving under `outputs/`.
- **Exit Gate:** Offline end-to-end verification on i3-8130U Windows host with automated tests covering validation, pipeline execution, and output export.
