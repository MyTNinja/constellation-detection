# Reproducibility and Local Demonstration Guide

All commands execute locally on Windows CPU (`venv\Scripts\python.exe`) with zero cloud services, zero internet calls during normal runtime (`ADR-017`), and zero hardware sensor inputs (`ADR-001`).

## 1. Tested Environment Setup

Active workspace virtual environment (`venv/`):
- **OS:** `Windows-11-10.0.26200-SP0`
- **Python:** `3.13.17`
- **Key Versions:** `torch 2.15.0+cpu`, `opencv-python 5.1.0`, `numpy 2.5.4`, `scipy 1.18.1`, `scikit-image 0.26.0`, `pandas 3.1.1`, `matplotlib 3.11.2`, `streamlit 1.68.0`, `scikit-learn 1.10.0`, `pytest 9.2.0`, `ruff 0.17.6`, `psutil 7.2.2`.

If recreating dependencies from scratch in a Python `>=3.10` environment:
```powershell
pip install -r requirements.txt
```

## 2. Automated Verification & Baseline Integrity

```powershell
# Full unit and integration suite (291 tests)
venv\Scripts\python.exe -m pytest -q

# Static lint checks
venv\Scripts\ruff.exe check .

# Phase 1 frozen baseline verification (must produce empty output)
git diff 8132271 -- src/constellation_detection/detection/traditional/threshold.py src/constellation_detection/detection/traditional/tophat.py src/constellation_detection/detection/traditional/dog.py
```

## 3. Catalogue & Benchmark Reproducibility

```powershell
# Verify offline 10-constellation catalogue loads regardless of CWD
venv\Scripts\python.exe -c "from constellation_detection.catalog import load_offline_catalog; c = load_offline_catalog(); print(list(c.constellations.keys()))"

# Re-run full detection, recognition, ZTF FPR, and synthetic robustness benchmark (~5.5 min on Core i3 CPU)
venv\Scripts\python.exe scripts\benchmark_recognition_generalization.py

# Regenerate Matplotlib benchmark figures and diagnostic overlays
venv\Scripts\python.exe scripts\generate_capstone_figures.py
```

## 4. Interactive Streamlit Application Demonstration

Launch from repository root:
```powershell
venv\Scripts\streamlit.exe run app.py
```

Open `http://localhost:8501` in a local browser:
1. **Default Sample Recognition (`CV4_AdaptiveHybridStarDetector`):** Select *Orion* (`orion_opo0205b.jpg`) or *Ursa Minor* (`ursa_minor_heic0401g.jpg`) and click **Run Analysis** to inspect preprocessing intermediates, star centroids, matcher-driven constellation lines, `log10(NFA)`, and CSV/JSON/PNG/Markdown exports.
2. **Honest Unknown Rejection:** Select *Cygnus* (`cygnus_heic0720c.jpg`) to observe honest `"No reliable constellation match found."` reporting when geometric residuals exceed the `5.0 px` similarity gate.
3. **Honest PyTorch DL Status:** Switch Detector to **DL — PyTorch StarCenterUNetMini (CPU)** with no checkpoint path to verify explicit unavailable reporting without fake weights or silent CV fallback.
4. **Custom Image Upload:** Switch Input Source to **Upload Image** to test local `JPG`, `PNG`, or `TIFF` files.
