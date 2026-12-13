# Live Streamlit Application Screenshots

All 4 screenshots were captured via Chrome DevTools Protocol (CDP) against the live local Streamlit server (`http://127.0.0.1:8501`, launched via `venv\Scripts\streamlit.exe run app.py`) and visually verified with zero UI exceptions:

1. `01_streamlit_orion_overview.png` — Dark-mode Observatory Dashboard Overview (`PIPELINE STATUS: ok`, `CV4_AdaptiveHybridStarDetector`, `500` stars, `7904.9 ms`, `1598×2000 → 639×800`) + `Image Workspace & Metadata` & `Sample Provenance` on Orion (`orion_opo0205b.jpg`).
2. `02_streamlit_orion_constellation_overlay.png` — `Constellation Connection Visualization` tab showing `Orion (0.79)` and `13` matched stick-figure edges drawn from geometric recognizer output.
3. `03_streamlit_ursa_minor_recognition.png` — `Constellation Recognition Results` tab on Ursa Minor (`ursa_minor_heic0401g.jpg`): `full_match`, `Ursa Minor` (`UMi`, `0.698` confidence, `6/7` stars, `0.82 px` RMS, `log10(NFA)=-2.83`, `5/7` edges) + full `Candidate Rankings` table (`UMi`, `UMa`, `Ori`, `Aql`, `Leo`).
4. `04_streamlit_dl_unavailable.png` — `Model Info` tab with `Detector = dl` and no trained checkpoint: honest `detector_unavailable` banner (`No trained PyTorch checkpoint path provided.`), `0` detected stars, and JSON status (`device: "cpu"`), without silent CV fallback.

Additional live CDP checks confirmed `Preprocessing Lab`, `Star Detection`, `Exports` (`Exports & Reports`), and `Upload Image` (`Drop a night-sky image`) all render cleanly with zero exceptions.
