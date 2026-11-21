# Fully Local Vision-Based Constellation Detection and Recognition

A **100% local, offline, sensor-free** computer-vision research project for detecting stars in night-sky photographs and recognizing constellation patterns using classical computer vision, geometric pattern matching, a local astronomical reference catalogue, and optional feasibility-gated lightweight machine learning. All processing runs locally on Windows CPU hardware without cloud computing, hosted services, or device sensors (GPS, compass, gyroscope, orientation).

## Project status

- **Phase 1 is complete (frozen baseline):** Traditional CV detectors (`global_threshold`, `CV2_AdaptiveTopHat`, `CV3_MultiScaleDoG`), NMS, SNR diagnostics, prediction CSV export, diagnostic plots, and unit tests.
- **Phase 2 infrastructure is ready locally (`main` @ `2fa1e13`):** WCS/annotation/split-audit modules, Hungarian matching evaluation (`matching.py`), compact `StarCenterUNetMini` CPU scaffolding, run artifact packaging, and the local ZTF + Gaia DR3 pilot dataset (`ds01-v1.0`). Next: Core A improved classical CV detection + local CPU feasibility benchmark (`scikit-learn` / PyTorch CPU remain optional and gated by measured results).
- **Phase 3 target scope:** Local offline catalogue + geometric constellation recognition initially targeting **10 constellations** (Orion, Ursa Major, Ursa Minor, Cassiopeia, Cygnus, Lyra, Aquila, Scorpius, Leo, Taurus) via an extensible architecture (all 88 IAU constellations are not yet claimed).
- **Phases 3–5 (Geometric Recognition, Robustness, Local Offline Application):** Planned (see [DEVELOPMENT_ROADMAP.md](docs/context/DEVELOPMENT_ROADMAP.md)).

The downloaded Phase 1 ESA/Hubble sample images do not include verified star-level annotations, so CSV files under `outputs/predictions/` contain unverified predictions only—never ground truth. Supervised Phase 2 benchmarks use verified WCS/Gaia annotations (`ds01-v1.0` stored locally under `data/`).

## Repository layout

```text
docs/
  ENVIRONMENT.md                     # Reproducible local Windows CPU setup (venv/)
  context/                           # Authoritative scope, RQs, roadmap, architecture & ADRs
notebooks/
  phase1_traditional_cv_demo.ipynb   # Runs the frozen Phase 1 detector comparison
  experiments/
    phase2_pytorch_star_detection.ipynb
scripts/
  download_phase1_samples.py         # Optional ESA/Hubble sample downloader
  prepare_phase2_pilot_dataset.py    # Offline local builder for ds01-v1.0 (ZTF + Gaia DR3)
src/constellation_detection/
  config.py                          # Configurable project, data, and output paths
  artifacts/                         # Checksums, CPU parity verification & run packaging
  runtime/                           # Deterministic seeding & CPU/CUDA device probes
  image/                             # Image loading and preprocessing
  datasets/                          # FITS WCS projection, verified annotations, split audit
  detection/                         # Shared NMS, frozen Phase 1 CV, optional PyTorch CPU DL
  training/                          # Optional CPU/GPU training scaffolding & losses
  evaluation/                        # Comparison, diagnostics, CSV export, Hungarian matching
  visualization/                     # Phase 1 and Phase 2 headless diagnostic overlays
tests/                               # Automated offline unit & regression suite
```

Datasets and generated results are local artifacts and are excluded from Git (`data/`, `outputs/`).

## Local CPU setup (`venv/`)

Use Python 3.10 or newer (verified locally on Windows 11 with Python `3.13.17`, Core i3-8130U, `8 GB` RAM):

```bash
python -m venv venv
```

Activate the environment, then install the local CPU dependencies (see [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) and [requirements-local-cpu.txt](requirements-local-cpu.txt)):

```powershell
# Windows PowerShell
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements-local-cpu.txt
```

*(Future optional dependencies—`scikit-learn` for optional classical ML benchmarks and `streamlit` for the Phase 5 local offline UI—are not yet installed and require approval before adding.)*

To prepare the optional Phase 1 sample images or open `notebooks/phase1_traditional_cv_demo.ipynb`:

```bash
python scripts/download_phase1_samples.py
```

If no sample images are present, the Phase 1 demo falls back to a seeded synthetic starfield for demonstration; synthetic images are never used to claim real-image accuracy.

Run the local checks with:

```bash
venv\Scripts\python.exe -m pytest -q
venv\Scripts\ruff.exe check .
```

## Historical / Deprecated Cloud Notes

Under `ADR-017` (`Fully Local Policy`), **Google Colab, cloud GPU training, Google Drive dependencies, cloud storage, and hosted inference are excluded** from the project. Legacy [requirements-colab.txt](requirements-colab.txt) and [docs/LOCAL_COLAB_WORKFLOW.md](docs/LOCAL_COLAB_WORKFLOW.md) are retained strictly as deprecated historical artifacts (`ADR-010` Superseded).

## Research rules

- Operate 100% locally and offline during normal application execution; exclude GPS, compass, gyroscope, and device orientation sensors (`ADR-001`).
- Keep frozen Phase 1 CV baseline behavior unchanged for fair comparison (`ADR-005`).
- Keep detector/model predictions strictly separate from verified ground-truth annotations (`ADR-008`).
- Record experiment settings, random seeds, CPU runtime, and peak RAM; keep train/val/test splits strictly disjoint by sky field/session.
- Treat classical CV + geometric constellation matching as the primary recognition architecture; adopt optional lightweight ML / PyTorch CPU (`ADR-003`) only if justified by verified local feasibility and performance results.
