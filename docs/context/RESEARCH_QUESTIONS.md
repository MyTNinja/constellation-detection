# Research Questions & Scientific Evaluation Criteria (`RESEARCH_QUESTIONS.md`)

> **Last Updated:** 2026-11-22  
> **Repository Baseline:** `constellation-detection v0.1.0` (`main` @ `2fa1e13`)  
> **Governing Decisions:** [PROJECT_SCOPE.md](./PROJECT_SCOPE.md), [ADR-017](./DECISIONS.md#adr-017-fully-local-cpu-first-execution-geometric-recognition-priority-and-feasibility-gated-ml)

---

## 1. Approved Revised Research Questions (`RQ1–RQ4`)

### RQ1 — Traditional & Improved Classical CV Star Detection *(Maps to RO1, RO2)*
> **How effectively do traditional and improved classical computer-vision star detectors perform across varying sky backgrounds, star brightnesses (including saturated guide stars), and noise levels when evaluated against verified astrometric ground truth?**

- **Baseline Reference (`[EXISTING]`):** Frozen Phase 1 detectors (`global_threshold`, `CV2_AdaptiveTopHat`, `CV3_MultiScaleDoG`).
- **Audited Hypothesis Targets (`[PROPOSED Core A]`):** Recovering saturated guide stars dropped by `area > 350` or attenuated by `19×19` Top-Hat, suppressing extended artifacts/text watermarks, and making NMS scale-aware.
- **Minimum Required Evidence:**
  - Verified ground-truth Hungarian matching (`τ = 3.0 px` primary + tolerance curve) on `ds01-v1.0` held-out test split and wide-field test imagery.
  - Reported metrics: Precision, Recall, F1, PR-AUC, False Positives per Image (`FPPI`), centroid RMSE/MAE, and **stratified `saturated_recall`** (crucial because bright guide stars anchor Phase 3 geometry) plus warmed-up local CPU latency & peak RSS memory.

### RQ2 — Scale- & Rotation-Invariant Geometric Constellation Recognition *(Maps to RO3, RO4)*
> **Which scale- and rotation-invariant geometric star-pattern representations (e.g., normalized triangle descriptors vs. geometric-hash quads) and correspondence verification schemes provide the highest constellation recognition accuracy and robustness to false stars and partial visibility?**

- **Prior Reference Rejected (`ADR-007`):** Fixed pixel-distance line connection (`constellation-extraction.ipynb`).
- **Primary Architecture (`[PROPOSED Core B & Core C]`):** Discrete invariant pattern construction over extracted star coordinates, matched against the offline local catalogue for the **10 approved target constellations**, with geometric RANSAC verification and calibrated unknown rejection.
- **Minimum Required Evidence:**
  - Top-1 accuracy, macro/micro Precision, Recall, F1, confusion matrix over the 10 target classes + `"Unknown / Rejected"`, reprojection RMSE (px), False Match Rate on unsupported/random starfields, and controlled perturbation sensitivity (in-plane rotation, scale factor, missing bright stars, injected false positives, and partial framing).

### RQ3 — CPU Feasibility & Merit of Lightweight Local ML *(Maps to RO5)*
> **Can lightweight, CPU-feasible machine learning (tabular classical ML candidate filtering and/or compact PyTorch CPU models) measurably improve star detection or downstream constellation recognition over traditional CV within an `8 GB` CPU-only budget?**

- **Why Reframed from Mandatory Deep Learning (`ADR-017`):**  
  Training dense CNNs/U-Nets was originally framed around external cloud GPUs (`ADR-010`, now superseded). On the target `Core i3-8130U` (`2` physical cores, `8 GB` RAM, zero CUDA), mandatory deep learning creates disproportionate compute cost without established evidence over tuned classical CV + geometric matching.
- **Honest Scientific Standard:** Optional ML (`scikit-learn` candidate classifier or compact CPU PyTorch models like `StarCenterUNetMini`) must earn inclusion via a controlled local CPU feasibility benchmark. A well-controlled **negative result** (showing improved CV outperforms or matches ML at lower CPU latency/RAM) is an acceptable and valuable research finding.
- **Minimum Required Evidence:**
  - Controlled ablation on identical leakage-free splits comparing Core A classical CV vs. Optional D candidates on held-out `F1`, `saturated_recall`, `FPPI`, downstream recognition accuracy, CPU training time, warmed-up per-image inference latency, and peak RAM (`psutil`).

### RQ4 — Domain Generalization & Offline End-to-End Practicality *(Maps to RO2–RO6)*
> **How well does a fully local CV + geometric matching pipeline generalize from controlled astrophotography to noisy, wide-field, or partially occluded night-sky photographs under offline desktop execution?**

- **Minimum Required Evidence:**
  - Stratified recognition and detection performance across curated local astrophotography vs. wide-field / smartphone-like noise & distortion conditions, alongside measured end-to-end offline CPU latency and memory footprint in the Core E local application.

---

## 2. Scientific Integrity & Separation Rules (`[ENFORCED]`)

- **No Circular Pseudo-Labels (`ADR-008`):** Unverified predictions in `outputs/predictions/` are never treated as ground truth for training or metric calculation.
- **Strict Split Isolation:** Evaluation splits (`train`/`val`/`test`) are grouped by independent sky field / observing session (`manifest.py` + `audit.py`); validation-only threshold selection (`select_best_threshold`) precedes any held-out `test` reporting.
- **Transparent Scope Claims:** Support claims cover only the **10 approved target constellations** until verified expansion data exists for others.
