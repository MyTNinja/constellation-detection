# Limitations and Scope Boundaries

## 1. Hardware & Execution Constraints (`ADR-017`)
- **Target Hardware:** Windows 11, Intel Core i3-8130U (`2` cores / `4` threads @ `2.20 GHz`), `8 GB` RAM, Intel UHD Graphics 620 (**no NVIDIA GPU / no CUDA**).
- **Consequence:** Heavy deep-learning backbones (`ResNet`, `YOLO`, `ViT`) and large batch training are out of scope. All algorithms must run interactively within local CPU latency and RAM budgets.
- **Offline Boundary:** No cloud GPUs, Google Colab, hosted inference, or runtime external astronomical APIs are used.

## 2. Astronomical & Recognition Scope
- **10 Initial Constellations Only:** The offline local catalogue currently targets Orion, Ursa Major, Ursa Minor, Cassiopeia, Cygnus, Lyra, Aquila, Scorpius, Leo, and Taurus. Full 88-IAU constellation recognition is **planned**, not yet claimed.
- **Sensor-Free Ambiguity (`ADR-001`):** Because GPS, compass, gyroscope, and clock metadata are excluded, heavily occluded skies, extreme light pollution, very narrow fields of view with too few visible asterism stars, or uncalibrated lens distortion can cause the matcher to reject the image as `unknown`.
- **Optical & Imaging Hazards:** Severe motion blur, heavy clouds, foreground trees/buildings, hot pixels, diffraction spikes around saturated bright stars, and wide-angle radial distortion degrade star localization and geometric voting.

## 3. Dataset & Ground-Truth Limitations (`ADR-008`)
- **Unannotated Samples:** Phase 1 ESA/Hubble sample images lack star-level ground truth and cannot be used to report precision, recall, or F1.
- **Pilot Dataset Narrow FOV:** The local `ds01-v1.0` ZTF + Gaia DR3 pilot dataset provides verified star-detection ground truth, not wide-field multi-constellation labels. Real-sky constellation recognition accuracy remains **dataset-dependent / planned** until a verified wide-field benchmark is assembled.
- **Optional ML Modes:** Compact PyTorch CPU or `scikit-learn` modes are **model-dependent**; without a locally trained and validated checkpoint, those modes are explicitly reported as `unavailable`.
