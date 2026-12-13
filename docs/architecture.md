# System Architecture

> **Governing Decisions:** `ADR-001` (Sensor-Free), `ADR-003` (PyTorch-only optional DL), `ADR-005` (Frozen Phase 1 Baselines), `ADR-008` (Strict GT Separation), `ADR-011` (Coordinate Conventions), `ADR-017` (100% Local CPU-First Execution).

## 1. Architectural Overview

The system is a modular, 100% local, offline Python pipeline designed for CPU-only Windows hardware (Intel Core i3-8130U, 8 GB RAM, no CUDA). It takes a single night-sky photograph as input—with **zero** GPS, compass, gyroscope, or clock-ephemeris metadata—and produces detected star centroids, optional constellation recognition hypotheses with calibrated confidence, and diagnostic overlays.

```text
Local Image (PNG/JPG/FITS)
   │
   ▼
[1. Image I/O & Preprocessing]  (src/constellation_detection/image/)
   │  working resolution (max_dim=800, INTER_AREA) or native resolution
   ▼
[2. Star Detection]             (src/constellation_detection/detection/)
   │  - Frozen Phase 1 CV baselines (CV1, CV2, CV3)      [Implemented & Validated]
   │  - Improved Classical CV detector                   [Implemented]
   │  - Optional PyTorch CPU / Classical ML candidate    [Dataset/Model-Dependent]
   ▼
[3. Offline Local Catalogue]    (src/constellation_detection/catalog/)
   │  - 10 initial target constellations (Ori, UMa, UMi, Cas, Cyg, Lyr, Aql, Sco, Leo, Tau)
   │  - J2000/ICRS (RA, Dec) in degrees -> local tangent-plane projections
   ▼
[4. Geometric Recognition]      (src/constellation_detection/recognition/)
   │  - Scale/rotation/translation-invariant geometric descriptors
   │  - Spatial-index voting + similarity/RANSAC verification
   │  - Confidence scoring & unknown-pattern rejection
   ▼
[5. Pipeline, Evaluation & UI]
   - End-to-end runner          (src/constellation_detection/pipeline/)
   - Benchmarking & logging     (src/constellation_detection/evaluation/benchmarking.py)
   - Local Streamlit UI         (app.py -> venv\Scripts\streamlit.exe run app.py)
```

## 2. Coordinate Conventions (`ADR-011`)

- **Image Pixels (OpenCV convention):** Origin `(0, 0)` at top-left, `+x` rightward in `[0, W - 1]`, `+y` downward in `[0, H - 1]`, NumPy array indexing `image[iy, ix]`.
- **Working vs. Native Resolution:** Phase 1 prediction CSVs use working resolution (`max_dim=800`). Supervised evaluation explicitly scales working coordinates to native pixels via `scale_working_stars_to_native`.
- **Celestial Coordinates:** Reference catalogue stars use J2000/ICRS `(RA, Dec)` in degrees, projected onto local gnomonic (tangent-plane) coordinates for geometric matching.
- **Chirality:** Mirror reflections are **not** valid sky rotations; geometric descriptors and alignment transforms preserve handedness.

## 3. Module Status Matrix

| Module | Status | Responsibility |
|---|---|---|
| `detection/traditional/` | **Implemented & Validated** | Frozen Phase 1 baselines (`CV1`, `CV2`, `CV3`) |
| `detection/nms.py` | **Implemented & Validated** | `cKDTree` fast NMS (`min_dist_px=10.0`, `max_candidates=250`) |
| `detection/dl/` & `training/` | **Dataset/Model-Dependent** | Optional compact `StarCenterUNetMini` PyTorch CPU scaffolding |
| `catalog/` | **Implemented** | Offline local bright-star & 10-constellation asterism catalogue |
| `recognition/` | **Implemented** | Geometric pattern descriptors, matching, verification & rejection |
| `evaluation/matching.py` | **Implemented & Validated** | Hungarian 1-to-1 matching, PR-AUC, threshold selection |
| `evaluation/benchmarking.py` | **Implemented & Validated** | CPU latency, RSS/tracemalloc memory, perturbations & JSON/CSV logging |
| `pipeline/` & `app.py` | **Implemented** | Unified local inference runner and offline Streamlit UI |
| Full 88-IAU multi-constellation wide-field solver | **Planned** | Future extension once verified wide-field GT is assembled |
