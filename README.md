# Fully Local Vision-Based Constellation Detection and Recognition

A **100% local, offline, sensor-free** computer-vision research project and interactive workbench (**Constellation Vision**) for detecting stars in night-sky photographs and recognizing constellation patterns using classical computer vision, geometric pattern matching, an offline Hipparcos/Stellarium reference catalogue, and optional feasibility-gated PyTorch CPU deep learning. All execution runs locally on Windows CPU hardware (verified on Intel Core i3-8130U @ `2.20 GHz`, `8 GB` RAM, zero CUDA) without cloud services, runtime APIs, or device sensors (GPS, compass, gyroscope, clock ephemeris).

## Implementation & Validation Status

| Capability | Status | Verified Summary / Notes |
|---|---|---|
| Phase 1 Traditional CV Baselines (`CV1`, `CV2`, `CV3`), NMS, SNR, CSV Export | **Implemented & Validated (Frozen)** | Preserved baseline (`ADR-005`), verified unchanged vs. `8132271` |
| Improved Classical Star Detector (`CV4_AdaptiveHybridStarDetector`) | **Implemented & Validated** | Sigma-clipped MAD mesh + saturated halo recovery + DoG saddle guard + adaptive NMS (`0.4882` F1, `0.388 px` RMSE on `ds01-v1.0` test split) |
| Hybrid Multi-Detector Fusion (`detection/hybrid.py`) | **Implemented & Validated** | Spatial `cKDTree` matching + consensus ranking + NMS (`0.4906` F1, `0.706 px` RMSE on `ds01-v1.0` test split) |
| Offline Reference Catalogue (10 Initial Target Constellations) | **Implemented & Validated** | Bundled `reference_constellations_v1.json` from Hipparcos `I/239` (J2000.0) + Stellarium `modern` (`SHA-256` verified): `Ori`, `UMa`, `UMi`, `Cas`, `Cyg`, `Lyr`, `Aql`, `Sco`, `Leo`, `Tau` |
| Invariant Geometric Recognition & Poisson NFA Rejection (`recognition/`) | **Implemented & Validated** | Triangle invariants, proper Umeyama (`det(R)=+1`), visible-in-frame partial matching & NFA rejection (`4/5` wide-field Top-1, `0/4` `CV4` unrelated ZTF FPR) |
| CPU Benchmarking, Robustness & Reproducible Logging (`benchmarking.py`) | **Implemented & Validated** | `psutil`, `tracemalloc`, `time.perf_counter`, controlled perturbation suite |
| Local Offline Streamlit Observatory App (`app.py`) | **Implemented & Verified** | Launches via `venv\Scripts\streamlit.exe run app.py` with CSV/JSON/PNG/Markdown exports |
| Optional Lightweight PyTorch CPU (`StarCenterUNetMini`) | **Implemented, Experimentally Pending** | `487,747` params; unit/smoke-verified, full 40-epoch training not yet completed (`dl` mode honestly reports `Unavailable` without a verified checkpoint) |
| Expanded Wide-Field Multi-Camera Dataset & Full DL Training | **Next Milestone (Planned)** | Target future expansion across diverse cameras and completed local CPU training |

> **Scientific Integrity Policy (`ADR-008`):** Unannotated outreach sample images (`data/raw/*.jpg`) are strictly qualitative/recognition diagnostics and are never used as star ground truth. Supervised detection Precision/Recall/F1/RMSE are measured exclusively against independently verified Gaia DR3 astrometry (`ds01-v1.0`).

---

## Project Showcase

### 1. Live Local Streamlit Observatory UI (`app.py`)

**Orion Partial Match & Stick-Figure Connection Overlay (`CV4_AdaptiveHybridStarDetector`):**
![Live Streamlit Orion Constellation Overlay](deliverables/screenshots/02_streamlit_orion_constellation_overlay.png)

**Ursa Minor Recognition Diagnostics (`full_match`, `0.82 px` RMS, `log10(NFA) = -2.83`):**
![Live Streamlit Ursa Minor Recognition Results](deliverables/screenshots/03_streamlit_ursa_minor_recognition.png)

**Honest Model Status (`dl` Mode Without a Trained Checkpoint):**
![Live Streamlit Honest DL Unavailable Status](deliverables/screenshots/04_streamlit_dl_unavailable.png)

### 2. End-to-End Recognition & Benchmark Highlights

**Wide-Field Diagnostic Overlays (`Cas`, `Ori`, `UMa`, `UMi` vs. Honest `no_match` Rejection on `Cyg`):**
![End-to-End Diagnostic Overlays](deliverables/experimental_results/figures/fig4_diagnostic_overlays.png)

**Baseline vs. Upgraded Recognition (`1/5 -> 4/5` Wide-Field Top-1; `3/4 -> 0/4` `CV4` ZTF False-Positive Rate):**
![Recognition Before vs. After](deliverables/experimental_results/figures/fig2_recognition_before_after.png)

**Detector Benchmark on Held-Out `ds01-v1.0` ZTF + Gaia DR3 Test Split (`n = 4` Fields):**
![ZTF Detector Benchmark](deliverables/experimental_results/figures/fig1_detector_ztf_comparison.png)

> *Evaluation note: Only five uncalibrated wide-field sample images (`n=5`) and four held-out narrow-field ZTF test cutouts (`n=4`) were evaluated; see [Limitations](docs/limitations.md) and [Chapter 6 of the Final Report](deliverables/report/CONSTELLATION_VISION_FINAL_REPORT.md) for dataset size, synthetic-vs-real robustness, and PyTorch DL status caveats.*

---

## Repository Layout

```text
app.py                                    # Local offline Streamlit observatory UI
pyproject.toml                            # Package metadata & optional extras ([dev,dl,ml,app,all])
requirements.txt / requirements-local-cpu.txt / requirements-local-cpu.lock.txt
constellation-vision/
  config/                                 # default_config.json, catalog_config.json, samples_manifest.json
  frontend/                               # Modular sidebar, panels, styles, config loader & exports
src/constellation_detection/
  catalog/                                # Bundled 10-constellation Hipparcos+Stellarium catalogue & loader
  datasets/                               # FITS WCS projection, annotation validator & split-leakage audit
  detection/                              # Frozen Phase 1 CV, CV4 hybrid, safe CPU DL wrapper & fusion
  evaluation/                             # Hungarian GT matching, benchmarking & perturbation suite
  image/                                  # Format/bounds validation & configurable preprocessing pipeline
  pipeline/                               # Streamlit-independent run_analysis(...) orchestrator
  recognition/                            # Triangle descriptors, Umeyama similarity & Poisson NFA matcher
  runtime/ & artifacts/                   # Deterministic seeding, CPU probes & SHA-256 artifact manager
  training/                               # PyTorch StarCenterUNetMini Focal+L1 training engine
  visualization/                          # Headless diagnostic & constellation overlays
scripts/                                  # Sample/dataset builders, DL training, ablation & figure scripts
tests/                                    # 291 automated unit, integration & frontend smoke tests
notebooks/                                # Preserved Phase 1 demo & local CPU Phase 2 notebook
docs/                                     # Governance ADRs (context/), audits (research/) & technical docs
deliverables/                             # Final capstone report, 15-slide deck, figures, screenshots & guide
```

Unversioned raw imagery, ZTF FITS cutouts, and generated outputs (`/data/`, `outputs/`) are excluded via `.gitignore`.

---

## Fresh-Clone Local Setup (`venv/`)

Requires Python **3.10+** (verified on Windows 11 with Python `3.13.17`, Intel Core i3-8130U, `8 GB` RAM, zero CUDA):

```powershell
# 1. Create and activate local virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install local CPU PyTorch, core CV stack, scikit-learn, Streamlit & dev tools
python -m pip install --upgrade pip
python -m pip install -r requirements-local-cpu.txt

# 3. Optional: acquire local sample images and build the verified ZTF+Gaia DR3 pilot dataset
venv\Scripts\python.exe scripts\download_phase1_samples.py
venv\Scripts\python.exe scripts\prepare_phase2_pilot_dataset.py
```

*(Note: The bundled 10-constellation offline reference catalogue at [reference_constellations_v1.json](src/constellation_detection/catalog/data/reference_constellations_v1.json) is already tracked in Git so `load_offline_catalog()` works immediately after cloning. You can rebuild it from raw Hipparcos/Stellarium sources anytime via `scripts/build_offline_catalog.py`.)*

---

## Launching the Local Application & Running Verification

```powershell
# Start the local dark-mode Streamlit dashboard (http://localhost:8501)
venv\Scripts\streamlit.exe run app.py

# Run full automated test suite (291 tests) & Ruff lint
venv\Scripts\python.exe -m pytest -q
venv\Scripts\ruff.exe check .

# Run end-to-end generalization & robustness benchmark and regenerate report figures
venv\Scripts\python.exe scripts\benchmark_recognition_generalization.py
venv\Scripts\python.exe scripts\generate_capstone_figures.py

# Optional: run local CPU PyTorch training on ds01-v1.0
venv\Scripts\python.exe scripts\train_dl_detector.py --epochs 40
```

---

## Capstone Deliverables & Documentation

- **Deliverables Index:** [deliverables/README.md](deliverables/README.md)
- **Complete 7-Chapter Academic Report:** [CONSTELLATION_VISION_FINAL_REPORT.md](deliverables/report/CONSTELLATION_VISION_FINAL_REPORT.md)
- **15-Slide Presentation:** [Markdown](deliverables/presentation/CONSTELLATION_VISION_PRESENTATION.md) | [Interactive HTML](deliverables/presentation/constellation_vision_presentation.html)
- **Reproducibility & Demo Guide:** [REPRODUCIBILITY_AND_DEMO_GUIDE.md](deliverables/demonstration/REPRODUCIBILITY_AND_DEMO_GUIDE.md)
- **Technical Docs:** [Architecture](docs/architecture.md) · [Methodology](docs/methodology.md) · [Datasets](docs/datasets.md) · [Experiments](docs/experiments.md) · [Limitations](docs/limitations.md) · [Environment](docs/ENVIRONMENT.md)

## Next Planned Development Phase

Once this baseline release is archived on GitHub, the next planned phase focuses on:
1. Expanding verified wide-field annotated datasets across all 10 target constellations and multiple consumer/DSLR optics.
2. Completing full local CPU/GPU training and held-out benchmark evaluation of `StarCenterUNetMini` (`RO5`) against `CV4`.

## Historical / Deprecated Cloud Notes

Under `ADR-017`, Google Colab, cloud GPU training, Google Drive dependencies, cloud storage, and hosted inference are excluded from active execution. Legacy `requirements-colab.txt` and `docs/LOCAL_COLAB_WORKFLOW.md` remain archived strictly as historical references.
