# Minimal Geometric Constellation Recognition Methodology (Part E)

> **Date:** 2026-11-22  
> **Scope:** Recommended baseline architecture for Phase 3 geometric recognition (`RO3`, `RO4`, `RQ2`), designed around actual verified detector contracts (`CV4_AdaptiveHybridStarDetector` `stars_xyf`), hardware constraints (`Core i3-8130U @ 2.20 GHz`, `8 GB RAM`, CPU-only), and the real astronomical catalogue architecture ([REFERENCE_CATALOGUE_REVIEW.md](./REFERENCE_CATALOGUE_REVIEW.md)).  
> **Constraint Status:** Specification only — **no recognition algorithm or synthetic reference catalogue is implemented yet.**

---

## 1. Literature Grounding & Method Selection

### 1.1 Inspected Primary Literature
1. **D. Lang, D. W. Hogg, K. Mierle, M. Blanton, & S. Roweis (2010)**, *"Astrometry.net: Blind astrometric calibration of arbitrary astronomical images"*, *The Astronomical Journal*, 139(5), 1782–1800. DOI: [`10.1088/0004-6256/139/5/1782`](https://doi.org/10.1088/0004-6256/139/5/1782) | arXiv: [`0910.2233`](https://arxiv.org/abs/0910.2233).
   - **Key Contribution:** Tangent-plane continuous **4-star geometric quad hashing** invariant to translation, rotation, and scale, verified via fast k-d tree spatial lookup and Poisson/Bayesian false-alarm log-odds hypothesis testing.
2. **D. Mortari, M. A. Samaan, C. Bruccoleri, & J. L. Junkins (2004)**, *"The Pyramid Star Identification Technique"*, *Navigation*, 51(3), 171–183. DOI: [`10.1002/j.2161-4296.2004.tb00349.x`](https://doi.org/10.1002/j.2161-4296.2004.tb00349.x).
   - **Key Contribution:** Spacecraft star-tracker algorithm confirming 4-star polygon consistency rather than brittle 3-star triangles when spurious detections (spikes/false stars) are present. Requires calibrated angular focal-length scale (*k-vector* over inter-star angles), which does **not** hold for arbitrary uncalibrated camera uploads (`ADR-001`).
3. **B. B. Spratling IV & D. Mortari (2009)**, *"A Survey on Star Identification Algorithms"*, *Algorithms*, 2(1), 93–107. DOI: [`10.3390/a2010093`](https://doi.org/10.3390/a2010093).
   - **Key Contribution:** Comparative taxonomy separating calibrated Lost-In-Space star trackers from **non-dimensional** (focal-length/scale-free) descriptors needed when focal length is unknown.

### 1.2 Comparative Selection Matrix

| Candidate Method | Scale & Rotation Invariance | False-Star & Crowding Resistance | Fits Unknown-FOV Camera Photos? | Precomputed Memory / CPU Latency | Recommendation |
|---|---|---|---|---|---|
| **Fixed pixel-distance edges** (`constellation-extraction.ipynb`, `ADR-007`) | None | Poor | No | `< 1 ms` | **Rejected (`ADR-007`)** |
| **Raw inter-star angles / Pyramid** (Mortari et al. 2004) | Rotation only (requires known angular focal scale) | High | No (requires calibrated FOV/camera intrinsics) | Low (`< 5 ms`) | Not primary (fails unknown zoom/cropping) |
| **3-Star Triangle Angle/Side Ratios** | Yes (`2-DOF` normalized `(r12/r13, θ)` descriptors) | **Low–Moderate** (2D descriptor space suffers heavy false collisions among `O(N^3)` clutter triangles) | Yes | Low (`~5–15 ms`) | **Secondary Fallback Only** (when `< 4` stars survive) |
| **4-Star Tangent-Plane Quad Hashing + Similarity RANSAC Verification** (Lang et al. 2010 inspired) | **Yes** (`4-DOF` continuous invariant `(x_C, y_C, x_D, y_D)`) | **High** (4D continuous hash reduces random collision volume by orders of magnitude vs 2D triangles) | **Yes** (works across arbitrary image size, crop, rotation, and FOV up to `~35°`) | Very low (`~10–40 ms` via `SciPy cKDTree` over top-`K` bright stars & 10-constellation catalog) | **Recommended Primary Baseline** |

---

## 2. Minimal End-to-End Methodology (10 Initial Target Constellations)

Because normal offline operation prohibits runtime GPS, clock ephemeris, EXIF focal-length shortcuts (`ADR-001`), or network calls (`ADR-017`), the recommended minimal pipeline is a **Local Gnomonic Quad Matcher + Similarity/Projective Verifier**.

### Step 1: Star Coordinate Representation
- **Image Side (`detect_stars_adaptive_hybrid`):** Consume `stars_xyf` `(N, 3)` (`[x_px, y_px, ranking_score]`) cleanly converted to isotropic centered coordinates `(u, v)` around image center `(W/2, H/2)` so translation invariance holds and aspect/numeric conditioning stays near `O(1)`. Strictly obey `ADR-011` OpenCV conventions (`x` right, `y` down, finite check).
- **Catalogue Side (`data/catalogs/`):** For each of the 10 target constellations (starting schema extensible to 88), define overlapping **gnomonic tangent-plane patches** (`~20°–35°` radius centered on constellation anchor centroids, plus smaller `~12°` sub-patches for cropped asterisms like the Big Dipper / Orion's Belt + sword). Project ICRS `(RA, Dec)` (propagated to `J2000.0` / reference epoch) onto standard tangent coordinates $(\xi, \eta)$ around patch center $(\alpha_0, \delta_0)$:
  $$\cos c = \sin\delta_0 \sin\delta + \cos\delta_0 \cos\delta \cos(\alpha - \alpha_0)$$
  $$\xi = \frac{\cos\delta \sin(\alpha - \alpha_0)}{\cos c}, \qquad \eta = \frac{\cos\delta_0 \sin\delta - \sin\delta_0 \cos\delta \cos(\alpha - \alpha_0)}{\cos c}$$
  Notice that standard tangent-plane convention flips East (`+ξ`) leftward while standard camera images have `+x` rightward; **chirality must be modeled explicitly** so un-mirrored camera views match positive-determinant `(+1)` sky parity (right-handed sky projection vs. OpenCV top-left `y`-down) rather than falsely matching mirror-reflected skies!

### Step 2: Scale-, Rotation-, & Translation-Invariant 4-Star Quad Descriptor
Following Astrometry.net (Lang et al. 2010):
1. Select four distinct stars $(P_A, P_B, P_C, P_D)$ where $(A, B)$ is the **most distant pair** in the 4-star set (the quad backbone diameter).
2. Define a local orthonormal similarity basis anchored at $P_A$ with axis $\vec{u} = P_B - P_A$, length $L = \|\vec{u}\|_2 > 0$, and rotated $90^\circ$ perpendicular axis $\vec{v}$ preserving **fixed handedness**.
3. Project $(P_C, P_D)$ into canonical normalized coordinates:
   $$(x_C, y_C) = \left(\frac{(P_C - P_A) \cdot \vec{u}}{L^2},\; \frac{(P_C - P_A) \cdot \vec{v}}{L^2}\right), \qquad (x_D, y_D) = \left(\frac{(P_D - P_A) \cdot \vec{u}}{L^2},\; \frac{(P_D - P_A) \cdot \vec{v}}{L^2}\right)$$
4. Enforce canonical `(A, B)` ordering so `x_C + x_D <= 1.0` (eliminating `180°` swap ambiguity between `A↔B`) and sort `(C, D)` by `x_C <= x_D`. Also discard degenerate near-collinear quads where area/baseline ratio fails minimum conditioning and enforce `(C, D)` containment within the circle centered at `(0.5, 0)` of radius `0.5` (or `[0, 1]` circum-box bounding condition) so the descriptor $(x_C, y_C, x_D, y_D) \in \mathbb{R}^4$ is **strictly invariant to 2D translation, rotation, and uniform scale**.

### Step 3: Offline Index Construction & False-Detection-Resistant Query Formation
- **Offline Reference Index (10 Constellations, Bright Limit `V <= 7.0–7.5`):** For each target constellation tangent patch, construct balanced bright-star quads combining anchor asterism stars (`V <= ~4.5`) and surrounding bright field stars within the IAU boundary + `5°` margin. Indexing `~50–150` bright stars per constellation patch requires **`~2,000–15,000` quads total (`< 2 MB` RAM)**, indexed in `scipy.spatial.cKDTree` in `< 5 ms`.
- **Query Formation Over Noisy CV Detections (`M = 15–35` Top-SNR Stars):** Because CV4 ranks true bright stars cleanly by `ranking_score = aperture_snr * quality_score` (preserving saturated guide stars via Branch A), query quads do **not** run over all `N = 500` faint/background stars (`C(500, 4)` would explode). Instead:
  - Process bright candidates incrementally by score rank (`M_tiers = [12, 20, 32]`), preferring spatially dispersed subsets (simple grid binning or radius spacing) so nebulae/clusters (`M42` in Orion, Milky Way knots in Cygnus) cannot monopolize all top `15` ranks.
  - At `M = 20`, enumerating bounded-diameter quads with heuristic brightness/SNR pruning inspects only `~200–600` well-conditioned query quads, querying `cKDTree.query_ball_point(..., r=0.025–0.04)` in **`< 15 ms` on Core i3-8130U**.

### Step 4: Handling Partial Visibility, Missing Stars & Wide-Field Projective Distortion
- **Missing Anchor Stars & Partial Framing:** Indexing **multiple subsets** of `4` stars from each `5–15`-star constellation (not just one rigid 4-star quad of Orion or the Big Dipper!) guarantees that even if `30–50%` of anchor stars are occluded, cropped off-edge, or dropped by saturation, surviving `4`-star subsets still generate exact hash hits. If a heavily cropped image yields `< 4` constellation stars visible alongside background field stars (or `< 4` total bright detections), optionally fall back to 3-star similarity triangle voting strictly tagged as low-margin unless backed by additional field stars.
- **Wide-Field Distortion (`> 20°` FOV):** Gnomonic tangent-plane projection introduces radial cubic distortion $\propto r^3$ and lens distortion in wide smartphone photos (`~40°–60°`). Handle this cleanly in two stages:
  1. **Hypothesis generation:** Relax quad match radius slightly (`r_hash ≈ 0.035–0.05`) using the similarity basis so distorted quads still retrieve candidates.
  2. **Geometric verification refinement:** Fit an initial **2D Similarity transform `(s, θ, tx, ty)`** (direct closed-form Procrustes/Kabsch from `(P_A, P_B)` + matched `(P_C, P_D)`), project all nearby bright catalogue stars within `1.2×` image radius into image pixels, match one-to-one within adaptive radius `τ_px`, and optionally refine via **4-pair Homography (or linear + radial scale check)** to accommodate off-axis wide-field tilt without overfitting!

### Step 5: Geometric Verification, Match Rejection & Calibrated Confidence
Every candidate similarity/projective hypothesis `(H_constellation, T_img_from_sky)` undergoes strict verification:
1. **Strict Chirality Gate:** Enforce positive orientation determinant consistent with true un-mirrored optical imaging (reject flipped solutions).
2. **One-to-One Inlier Matching:** Project bright reference stars from that constellation region (ordered by magnitude down to an inferred image-compatible depth) into image pixel space `(x_proj, y_proj)` and perform one-to-one bipartite / mutual-NN matching against detected stars within tolerance `τ_match` (scaled consistently with predicted star separation / image diagonal, e.g., `~1.0–2.0%` of image diagonal for initial hypothesis verification, tighter `<= 0.5%` RMSE on inliers).
3. **Poisson / Log-Odds Significance & Rejection Gate (`ADR-008`, `RO4`):**
   - Never use `argmax(score)` across 10 classes! Most real night-sky photographs outside the 10 targets (or noisy failed star extractions / clouds) must output **`"Unknown / Low Confidence"`**.
   - Compute a calibrated **verification statistic** combining:
     - **Verified matched inlier count** `n_inliers` (require **minimum `n_inliers >= 4`** with **`>= 3` primary asterism anchor stars** belonging to the target constellation boundary/asterism, not merely off-target neighbor field stars!).
     - **Log-odds Bayes ratio** (Lang et al. 2010 formulation): comparing probability that `n_inliers` stars land within `r_inlier` tolerance of projected catalogue positions against a uniform spatial Poisson clutter baseline of density $\lambda_{\text{det}} = N_{\text{det}} / A_{\text{img}}$, penalized for false positives on bright missed catalogue anchors (`missed_bright_anchors`).
     - **Margin check:** Reject ambiguous collisions where second-best distinct sky hypothesis achieves comparable log-odds.
   - Calibrate exact acceptance threshold on **`val` only** (zero tuning on held-out `test`), maximizing F1 / minimizing False Positive Rate on non-target distractor sky fields (`ds01-v1.0` + out-of-scope sky images).
4. **Output Contract:** Populate exact schema proposed in [ARCHITECTURE.md §20.3](file:///d:/projects/constellation-detection/docs/context/ARCHITECTURE.md#L389-L406) (`iau_code`, `name`, calibrated `confidence` clearly distinguished from raw heuristic detector score, `matched_star_count`, `mean_reprojection_err_px`, `vertex_matches`, or explicit empty list + `status = "unknown"` rejection reason).

---

## 3. Validation Strategy Using Real Independent Observations

Because the current repo lacks verified wide-field constellation data ([ASTRONOMICAL_DATA_AUDIT.md](./ASTRONOMICAL_DATA_AUDIT.md)), quantitative validation **must wait** until independent real test imagery and the local offline catalogue exist, and then run across two complementary tracks:

1. **Track 1 — Positive Openly Licensed Wide-Field Benchmark (`25–40+` real photos, future acquisition):**
   - Curate `CC0`/`CC-BY`/`NASA-PD` DSLR + smartphone wide-field night-sky photos spanning all **10 target constellations**, partitioned strictly by **sky field / observing session** into `val` and held-out `test` (`seed=42`, `manifest.py` + `dhash` checks).
   - Establish ground truth **independently** of our Phase 3 matcher via offline blind WCS plate-solving (`RA, Dec <-> x_native_px, y_native_px`) verified visually against Hipparcos/Yale BSC5 projections (`<= 2 px` median star alignment).
   - Measure: Constellation Top-1 Accuracy, Macro/Micro F1 over `{10 target classes + Unknown}`, Multi-Constellation Recall/Precision (for frames containing `Cyg+Lyr+Aql` or `UMi+UMa`), Vertex Match Recall/Precision (`HIP` correspondence accuracy), Reprojection RMSE (`px`), CPU latency (`ms`), and Peak RAM (`MiB`).
2. **Track 2 — Real Independent Negative / Distractor Validation (`Zero Hallucination Check`):**
   - Run the Phase 3 recognizer on real non-target sky photos (e.g., Gemini, Perseus, Scorpius-free Milky Way regions, **plus the existing `24` narrow-field ZTF cutouts in `ds01-v1.0`**!) to measure **False Match Rate (FMR)** — verifying that out-of-scope or narrow sub-degree sky fields are cleanly rejected as `"Unknown"` with `<= target FMR` (e.g., `< 5%`).
3. **Track 3 — Controlled Perturbation Stress Tests (Phase 4 Preview):**
   - Given real WCS-verified wide-field `test` images, measure recognition sensitivity under deterministic geometric & photometric stress tests: arbitrary in-plane rotation (`0°–360°`), scale resizes (`0.4×–1.5×`), synthetic border cropping (`25%–50%`), bright-anchor dropout, injected false detections (`+50` to `+200`), and smartphone Gaussian/JPEG perturbations — strictly guarding against chirality sign flips (`horizontal mirror` rejected or flagged).

---

## 4. Concrete Next-Milestone Implementation Plan (Pending User Approval)

Implementing Phase 3 requires explicit approval under `AGENTS.md` §9 (`dataset/catalogue schema`, `UD-003` wide-field data acquisition, and starting a new implementation branch from `main` / after CV4 merge review). Proposed **Milestone Phase 3A** sequence:

1. **Governance & Repo Merge Gate:**
   - Review `feat/phase2a-cv4-detector` (`8132271`), approve fast-forward merge to `main`, and open a clean branch `feat/phase3a-catalog-and-benchmark` (or build on approved base).
2. **Offline Catalogue Ingestion Module (`src/constellation_detection/catalog/` + `scripts/prepare_offline_catalog.py`):**
   - Download & verify static snapshots of **Hipparcos New Reduction (`I/311`, `Hpmag <= 8.5`)**, **Yale Bright Star Catalogue (`V/50`)**, and **IAU Boundaries (`VI/49`)** into gitignored `data/catalogs/`.
   - Author an attributed `HIP`-indexed asterism topology JSON for the **10 approved target constellations** (`Ori, UMa, UMi, Cas, Cyg, Lyr, Aql, Sco, Leo, Tau`) inside an extensible schema.
   - Add deterministic unit tests validating `J1991.25 -> J2000.0` proper-motion math, boundary lookup, and SHA-256 checksums without network dependencies during tests.
3. **Curate & Blind-Calibrate Wide-Field Benchmark (`UD-003` Resolution):**
   - Acquire `25–40` verified `CC0`/`CC-BY`/`NASA-PD` wide-field astrophotography + smartphone night-sky photos (covering all 10 constellations + negative out-of-scope fields; zero copyrighted Akira Fujii redistribution).
   - Independently calibrate WCS headers offline, project verified `HIP`/`V/50` stars + visible constellation labels into `data/annotations/`, and run strict split-disjointness & `dhash` leakage audit (`audit.py`).
4. **Core B & Core C Prototype (`src/constellation_detection/recognition/`):**
   - Implement tangent-plane quad descriptor + `cKDTree` index + similarity/RANSAC verifier + Poisson log-odds `"Unknown"` rejection, tuned strictly on `val` and evaluated once on held-out wide-field `test` + `ds01-v1.0` negative control.
