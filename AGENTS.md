# Project Instructions and Engineering Rules (`AGENTS.md`)

This document defines the authoritative workspace rules for **Fully Local Vision-Based Constellation Detection and Recognition Using Computer Vision, Geometric Pattern Matching, and Lightweight Machine Learning** (`constellation-detection` v0.1.0). Specialized procedures and domain standards live in `.agents/rules/` and `.agents/skills/`.

## 1. Project Identity & Research Objectives

- **Identity**: A **100% local, offline, sensor-free** vision-based astronomical star-detection and constellation-recognition research repository operating exclusively on locally provided night-sky photographs.
- **Sensor Exclusion (`ADR-001`)**: Sensor-based identification using GPS, compass, gyroscope, accelerometer, or device orientation/clock ephemeris metadata is strictly prohibited.
- **Fully Local Policy (`ADR-017`, Superseding `ADR-010`)**: Google Colab, cloud GPU training, Google Drive or cloud storage dependencies, hosted inference, runtime external API calls, remote databases, and online catalogue lookups during normal operation are **excluded**. All training, inference, evaluation, data storage, and UI execution run locally on the user's Windows PC.
- **Primary Objectives (`RO1–RO6`)**:
  1. Preserve and benchmark completed Phase 1 traditional CV baselines (`RO1`) and build an improved classical CV star detector (`RO2`).
  2. Construct invariant geometric star-pattern descriptors over a local offline astronomical catalogue (`RO3`) covering an initial **10 target constellations** (Orion, Ursa Major, Ursa Minor, Cassiopeia, Cygnus, Lyra, Aquila, Scorpius, Leo, Taurus — extensible schema, without claiming all 88 IAU constellations).
  3. Implement robust geometric constellation recognition with correspondence verification, calibrated confidence, and unknown-pattern rejection (`RO4`).
  4. Investigate optional lightweight CPU-compatible ML (future optional `scikit-learn` or compact PyTorch CPU) only if justified by measured CPU feasibility and held-out benchmark gains (`RO5`).
  5. Package a fully local offline Python application (`RO6`).

## 2. Current Project Phase

| Phase | Scope | Status |
| :--- | :--- | :--- |
| **Phase 0** | Research preparation and legacy audit | **COMPLETED** |
| **Phase 1** | Traditional CV star detection baseline (`src/constellation_detection/`) | **COMPLETED (FROZEN BASELINE)** |
| **Phase 2** | Core A improved CV + verified GT benchmarking + Optional ML CPU feasibility study | **IN PROGRESS** (local infra & `ds01-v1.0` pilot ready; training & Core A pending) |
| **Phase 3** | Offline local catalogue (`data/catalogs/`) + geometric star-pattern recognition (10 initial constellations) | **PLANNED** |
| **Phase 4** | Perturbation robustness, wide-field multi-constellation & optional gated ML integration | **PLANNED** |
| **Phase 5** | Fully local offline Python application | **PLANNED** |

### Completed Phase 1 Baseline (`src/constellation_detection/`)

- **Detectors** (`src/constellation_detection/detection/traditional/`):
  - `global_threshold` (`detect_stars_global_threshold`, legacy Colab identifier `CV1_GlobalThreshold`)
  - `CV2_AdaptiveTopHat` (`detect_stars_adaptive_tophat`, `19x19` elliptical White Top-Hat; **no CLAHE** per `ADR-006`)
  - `CV3_MultiScaleDoG` (`detect_stars_multiscale_dog`, `skimage.feature.blob_dog`)
- **Shared Pipeline**: `resize_to_max_dim(max_dim=800, cv2.INTER_AREA)`, `fast_nms_stars(min_dist_px=10.0, max_candidates=250, pre-cap=500, cKDTree)`, and `compute_star_annulus_snr(top_k=30, edge_margin=11)`.

## 3. Authoritative Documentation & Source Priority

1. `docs/context/PROJECT_SCOPE.md`, `docs/context/RESEARCH_QUESTIONS.md`, `docs/context/DEVELOPMENT_ROADMAP.md` — Approved Fully Local scope, objectives (`RO1–RO6`), research questions (`RQ1–RQ4`), and phase gates.
2. `docs/context/ARCHITECTURE.md` — Implemented vs. proposed system architecture, schemas, coordinate conventions, and hardware constraints.
3. `docs/context/DECISIONS.md` — Traceable decision register (`ADR-001` through `ADR-017`, historical `ADR-003-HIST` and superseded `ADR-010`, open questions `UD-001`–`UD-008`).
4. `research/INDEX.md` — Verified sources vs. unreviewed papers, catalogues, and dataset leads.
5. `README.md`, `pyproject.toml`, `requirements-local-cpu.txt`, and `docs/ENVIRONMENT.md` — Package setup and local runtime entrypoints (`requirements-colab.txt` and `docs/LOCAL_COLAB_WORKFLOW.md` are **deprecated** under `ADR-017`).
6. **Source Conflict Resolution**: Implemented code takes precedence over historical briefs and notes. Document contradictions explicitly rather than silently rewriting history.

## 4. Technology Stack & Code Quality

- **Core Stack**: Python (`>=3.10`; local `venv/` runs Python `3.13`), NumPy, SciPy, OpenCV, scikit-image, Pandas, and Matplotlib.
- **Optional Deep Learning (`ADR-003`, `ADR-017`)**: If neural networks are explored under `RO5` feasibility benchmarks, use **PyTorch** CPU exclusively (`torch>=2.0`, `torchvision>=0.15`; installed locally in `venv/` as `2.15.0+cpu`). **Do not introduce TensorFlow, Keras, or JAX.** Deep learning is optional, never mandatory.
- **Future Optional Dependencies (Not Yet Installed)**:
  - `scikit-learn`: candidate future optional dependency for lightweight classical ML experiments (`RO5`), installed only when the corresponding approved phase starts.
  - `streamlit`: candidate future optional dependency for the local offline UI (`RO6` / Phase 5), installed only when Phase 5 starts.
- **Minimal Dependencies**: Do not add new third-party dependencies or create virtual environments without explicit user approval.
- **Modular Architecture**: Implement all reusable CV, geometric recognition, catalogue, ML, evaluation, and UI helpers inside `src/constellation_detection/` using `from __future__ import annotations`, explicit type hints, and concise docstrings covering inputs, outputs, units, coordinate conventions, and assumptions.
- **Thin Notebooks**: Keep `notebooks/` strictly for experimentation, visualization, and orchestration calling `constellation_detection`, never for core algorithm definitions.

## 5. Hardware Constraints & Fully Local Execution Policy

- **Target Local PC**: Windows 11 AMD64, Intel Core i3-8130U @ `2.20 GHz` (`2` cores / `4` threads), `8 GB` RAM (`7.91 GiB` physical total), Intel UHD Graphics 620 (**no NVIDIA GPU, no CUDA**), local storage only.
- **100% Local Workflow (`ADR-017`)**: All development, dataset preparation (`data/`), training, inference (`map_location="cpu"`), `pytest` and `ruff` verification, and Phase 5 UI hosting run **exclusively on this local machine**. Never rely on Google Colab, cloud GPU training, cloud storage, hosted inference, or runtime external APIs.
- **Offline Reference Store**: All astronomical catalogues (`data/catalogs/`) and verified datasets (`data/raw/`, `data/annotations/`, `data/splits/`) must reside locally so normal execution works offline.
- **Environment Portability**: Core modules in `src/constellation_detection/` must never import `google.colab` or hardcode `/content`, `/content/drive`, `C:\`, or `D:\` paths. Accept explicit path parameters or resolve via `constellation_detection.config`.

## 6. Scientific Integrity, Baseline Protection & Coordinate Conventions

- **Preserve Phase 1 Baselines**: Do not alter, simplify, or replace existing Phase 1 baseline algorithms, heuristics, default parameters, or mathematical formulations unless explicitly authorized by the user.
- **Ground-Truth Integrity (`ADR-008`)**: Keep detector/model predictions (`outputs/predictions/`, CSV columns `rank,x_px,y_px,flux_score`) strictly separated from verified ground-truth annotations (`data/annotations/`). Never fabricate synthetic star coordinates, bounding boxes, or constellation labels to pass tests or fill gaps, and never report precision, recall, F1, or astrometric error without independently verified ground truth (such as the local `ds01-v1.0` ZTF+Gaia DR3 pilot or newly verified wide-field datasets).
- **Coordinate Conventions (`ADR-011`)**:
  - Image pixels follow OpenCV convention: origin `(0, 0)` at top-left, `+x` rightward (`[0, W-1]`), `+y` downward (`[0, H-1]`), NumPy indexing `image[iy, ix]`, sub-pixel centroids in `float32` (`stars_xyf`) or `float64` (CSV).
  - Phase 1 prediction CSVs are recorded in **working resolution (`max_dim=800`), NOT native image resolution**. Always record and convert coordinate frames explicitly.
  - Phase 3 celestial reference coordinates use J2000/ICRS `(RA, Dec)` in degrees.

## 7. Dataset Integrity & Reproducibility

- **Zero Data Leakage**: Partition splits strictly at the image / sky-field / observing-session level (`manifest.py` + `audit.py`). Never compute statistics, normalizations, or thresholds across validation or test samples.
- **Reproducibility**: Fix explicit random seeds (`random`, NumPy, PyTorch) and log hyperparameters, software versions, dataset split manifests, and Git commit SHAs for every experiment.
- **Licensing & Git Hygiene**: Respect imagery copyrights (do not redistribute copyrighted samples such as Akira Fujii images). Keep raw datasets, catalogues, credentials, model weights, and generated outputs out of Git commits.

## 8. Operating Modes, Specialized Rules & Reusable Skills

All work operates in one of three explicit modes governed by `.agents/rules/workflow.md`: **Research & Planning**, **Implementation & Experimentation**, or **Independent Technical & Scientific Review**.

| Customization | Type | Activation / Purpose |
| :--- | :--- | :--- |
| `.agents/rules/workflow.md` | Rule (`always_on`) | Operating modes, transition locks, approval gates |
| `.agents/rules/scientific-research.md` | Rule (`model_decision`) | Literature review, citations, uncertainty, scientific claims |
| `.agents/rules/computer-vision.md` | Rule (`model_decision`) | Phase 1 CV baseline protection, coordinates, SNR/localization |
| `.agents/rules/deep-learning.md` | Rule (`model_decision`) | Optional PyTorch-only DL, local CPU feasibility, seeding |
| `.agents/rules/dataset-integrity.md` | Rule (`model_decision`) | Annotation provenance, split leakage, valid augmentations |
| `.agents/rules/code-review.md` | Rule (`model_decision`) | Independent severity-ranked review & regression checks |
| `.agents/skills/literature-review/SKILL.md` | Skill | Cited research specifications & source verification |
| `.agents/skills/dataset-audit/SKILL.md` | Skill | Dataset/catalogue provenance, coordinates & leakage audit |
| `.agents/skills/experiment-design/SKILL.md` | Skill | Hypothesis-driven CV/ML/geometric experiment specifications |
| `.agents/skills/experiment-reproduction/SKILL.md` | Skill | Baseline parity & experiment reproduction checks |
| `.agents/skills/scientific-code-review/SKILL.md` | Skill | Read-only scientific, numerical & architecture diff review |

## 9. Approval Requirements & Git Workflow

### Explicit User Approval Gates

Explicit user approval is required before: implementing research proposals, resolving open decisions (`UD-001` through `UD-008`), modifying Phase 1 baseline algorithms/defaults, adding dependencies or creating environments, changing data/annotation/catalogue schemas, starting ML training runs, or merging branches into `main`.

### Routine, Low-Risk Changes

- Work directly on `main` only after confirming a clean working tree and updating local `main` from `origin/main`.
- Run relevant local checks (`pytest` and `ruff` via the existing `venv/`) on the user's PC (no cloud execution or GitHub Actions). After checks pass, commit and push routine changes directly to `main`.

### Larger or Higher-Risk Changes

- Use one dedicated branch for multi-step, cross-cutting, algorithmic, dependency, interface, data-format, or Phase 2+ work across prompts; do not create a new branch per prompt.
- Run local checks and inspect the diff before sharing a GitHub compare link (`https://github.com/MyTNinja/constellation-detection/compare/main...<branch>`). Wait for explicit user approval before updating local `main`, fast-forward merging, and pushing `main`.

### Boundaries

- Do not create pull requests. ChatGPT reviews and advises only when asked; Antigravity performs coding and Git operations.
- Never force-push, rewrite Git history, delete branches, change GitHub settings, modify branch protection, install/enable extensions, or add GitHub Actions or PR templates unless explicitly asked.
- Verify only intended files are staged before any commit.
