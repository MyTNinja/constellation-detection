# Methodology

## 1. Star Detection

### 1.1 Frozen Phase 1 Classical CV Baselines (`Implemented & Validated`)
Preserved unchanged per `ADR-005` for fair comparison:
- **`global_threshold` (`CV1_GlobalThreshold`)**: Global intensity thresholding on resized grayscale images.
- **`CV2_AdaptiveTopHat`**: `19x19` elliptical White Top-Hat morphological background subtraction without CLAHE (`ADR-006`).
- **`CV3_MultiScaleDoG`**: Multi-scale Difference-of-Gaussians blob detection (`skimage.feature.blob_dog`).
- **Shared Post-Processing**: `resize_to_max_dim(max_dim=800, cv2.INTER_AREA)`, `fast_nms_stars(min_dist_px=10.0, max_candidates=250)`, and `compute_star_annulus_snr`.

### 1.2 Improved Classical CV Detection (`Implemented`)
Targets known Phase 1 failure modes on real night-sky photographs:
- Local sky-background modeling to handle light pollution and horizon gradients.
- Sub-pixel centroid refinement and morphology/FWHM-aware filtering to reduce extended-source false positives (nebulae, clouds, hot pixels) while retaining bright saturated guide stars.

### 1.3 Optional Lightweight ML / PyTorch CPU (`Dataset/Model-Dependent`)
Per `ADR-003` and `ADR-017`, machine learning is strictly optional and feasibility-gated:
- Compact PyTorch CPU models (e.g., `StarCenterUNetMini`, `map_location="cpu"`) or lightweight `scikit-learn` post-filters are adopted **only** if held-out verified ground-truth benchmarks demonstrate clear gains within the 8 GB RAM / Core i3 CPU budget.
- TensorFlow, Keras, JAX, and heavy CNN/ViT backbones (`ResNet`, `YOLO`, `ViT`) are excluded.

## 2. Geometric Constellation Recognition (`Implemented`)

Constellation recognition operates purely from detected `(x, y, flux)` star coordinates without device sensors (`ADR-001`):
1. **Local Tangent-Plane Projection**: Offline catalogue stars for the 10 initial target constellations (`Ori`, `UMa`, `UMi`, `Cas`, `Cyg`, `Lyr`, `Aql`, `Sco`, `Leo`, `Tau`) are projected from J2000/ICRS `(RA, Dec)` to local 2D coordinates.
2. **Invariant Geometric Descriptors**: Scale-, rotation-, and translation-invariant geometric invariants (e.g., normalized triangle/quad ratios preserving chirality) are indexed offline.
3. **Candidate Voting & Correspondence Verification**: Detected bright stars generate query descriptors matched against the offline index; candidate constellations are verified via 2D similarity alignment / RANSAC reprojection error.
4. **Confidence & Unknown-Pattern Rejection**: Candidates failing minimum matched-star count, reprojection tolerance, or margin over runner-up are explicitly rejected as `unknown` rather than forcing a false constellation label.

## 3. Evaluation Methodology (`Implemented & Validated`)

- **Detection Accuracy (Verified GT Only)**: Optimal 1-to-1 Hungarian matching (`scipy.optimize.linear_sum_assignment`) within `tolerance_px`, reporting TP, FP, FN, Precision, Recall, F1, RMSE, and Median AE. Borderline `ignore=True` stars are masked from FP counts.
- **CPU Efficiency**: Wall-clock latency (`time.perf_counter`), Python heap peak (`tracemalloc`), process RSS (`psutil`), and model/checkpoint byte size.
- **Perturbation Robustness**: Deterministic evaluation under Gaussian noise, Gaussian blur, brightness/contrast shifts, and exact 90°/180°/270° clockwise rotations with analytical OpenCV `(x, y)` coordinate transformation.
