# Constellation Vision — Final Capstone Deliverables

This directory organizes all verified final capstone outputs for **Constellation Vision** (`feat/constellation-vision-system` @ `086a926`):

```text
deliverables/
├── README.md                                                # This index
├── report/
│   └── CONSTELLATION_VISION_FINAL_REPORT.md                 # Complete 7-chapter academic report + references + appendices
├── presentation/
│   ├── CONSTELLATION_VISION_PRESENTATION.md                 # 15-slide capstone presentation (Markdown)
│   └── constellation_vision_presentation.html               # Interactive dark-mode HTML slide deck (print-to-PDF ready)
├── experimental_results/
│   ├── reproducibility_audit.json                           # Verified Git, env, SHA-256 catalogue, DL status, and repeatability audit
│   ├── recognition_generalization_v1.json                 # Full measured detector, recognition, ZTF FPR, and synthetic robustness JSON
│   └── figures/
│       ├── fig1_detector_ztf_comparison.png                 # ZTF + Gaia DR3 Precision/Recall/F1 & RMSE comparison
│       ├── fig2_recognition_before_after.png                # Baseline (1/5, 75% FPR) vs Updated (4/5, 0% CV4 FPR)
│       ├── fig3_synthetic_robustness.png                    # Controlled synthetic robustness chart
│       └── fig4_diagnostic_overlays.png                     # Real CV4 + matcher constellation overlays on 4 samples
├── screenshots/
│   ├── README.md                                            # Live CDP UI verification summary
│   ├── 01_streamlit_orion_overview.png                      # Live Streamlit Overview & Image Workspace (Orion)
│   ├── 02_streamlit_orion_constellation_overlay.png         # Live Streamlit Constellation Overlay (Orion, 13 edges)
│   ├── 03_streamlit_ursa_minor_recognition.png              # Live Streamlit Recognition Results (Ursa Minor, UMi)
│   └── 04_streamlit_dl_unavailable.png                      # Live Streamlit Honest DL Unavailable State & JSON Status
└── demonstration/
    └── REPRODUCIBILITY_AND_DEMO_GUIDE.md                    # Exact commands for pytest, ruff, benchmarks, and Streamlit demo
```
