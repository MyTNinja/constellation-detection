# Experiments and Benchmarking Protocol

## 1. Benchmarking Capabilities (`Implemented & Validated`)

`src/constellation_detection/evaluation/benchmarking.py` provides deterministic, 100% local CPU benchmarking:

- **Latency & Memory (`benchmark_callable`, `benchmark_detector`)**:
  - Measures `latency_ms_mean`, `latency_ms_median`, `latency_ms_min`, `latency_ms_max`, `latency_ms_std` via `time.perf_counter()`.
  - Measures Python allocation peak (`peak_tracemalloc_mb`) via `tracemalloc` and process resident set size (`rss_before_mb`, `rss_after_mb`, `rss_delta_mb`) via `psutil`.
  - Measures on-disk checkpoint size or in-memory PyTorch module parameter/buffer bytes (`measure_model_size_bytes`).
- **Perturbation Robustness (`apply_perturbation`, `evaluate_perturbation_robustness`)**:
  - Evaluates detectors under seeded `gaussian_noise`, `gaussian_blur`, `brightness_contrast`, and exact `rotate_90` / `rotate_180` / `rotate_270` clockwise rotations.
  - Transforms verified ground-truth coordinates analytically (`transform_points_for_rotation`) under 90° rotations so localization error remains exact.
- **Reproducible Experiment Logging (`build_experiment_record`, `save_experiment_json`, `append_experiment_csv`)**:
  - Logs `experiment_name`, `timestamp_utc`, `seed`, `git_sha`, `python_version`, `platform`, `config`, `mode_statuses`, and real measured `metrics`.
  - Explicitly marks unevaluated or unavailable modes (e.g., `pytorch_cpu: "unavailable"`, `gt_evaluation_status: "unavailable"`) rather than fabricating placeholder metrics.

## 2. Current Experiment Status

| Experiment Track | Status | Notes |
|---|---|---|
| Phase 1 CV Baselines (`CV1`, `CV2`, `CV3`) | **Implemented & Validated** | Reproducible via `notebooks/phase1_traditional_cv_demo.ipynb` and unit tests |
| Benchmarking & Perturbation Harness | **Implemented & Validated** | Verified via `tests/test_evaluation_benchmarking.py` |
| `ds01-v1.0` Supervised Star-Detection Benchmark | **Dataset-Dependent** | Requires local `ds01-v1.0` cutouts/annotations under `data/` |
| Optional PyTorch CPU / Classical ML Feasibility Study | **Dataset/Model-Dependent (Gated)** | Requires trained local checkpoint + verified held-out split; marked `unavailable` until executed |
| Wide-Field 10-Constellation Real-Sky Recognition Benchmark | **Planned** | Pending verified wide-field constellation ground-truth dataset |

## 3. Running Benchmarking Tests Locally

```powershell
venv\Scripts\python.exe -m pytest tests/test_evaluation_benchmarking.py -q
venv\Scripts\ruff.exe check src/constellation_detection/evaluation/benchmarking.py tests/test_evaluation_benchmarking.py
```
