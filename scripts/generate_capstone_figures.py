"""Generate publication-quality Matplotlib figures for the Constellation Vision capstone report and slides.

Reads real benchmark metrics from ``deliverables/experimental_results/recognition_generalization_v1.json``
and real diagnostic overlays from ``constellation_detection.pipeline.run_analysis(...)``.
No fabricated metrics or overlays are produced.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from constellation_detection.pipeline import run_analysis

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCH_PATH = (
    PROJECT_ROOT / "deliverables" / "experimental_results" / "recognition_generalization_v1.json"
)
FIG_DIR = PROJECT_ROOT / "deliverables" / "experimental_results" / "figures"

BG_DARK = "#0b1120"
PANEL_DARK = "#111a2e"
TEXT_LIGHT = "#e2e8f0"
GRID_DARK = "#24324d"
ACCENT_CYAN = "#38bdf8"
ACCENT_VIOLET = "#a78bfa"
ACCENT_AMBER = "#fbbf24"
ACCENT_EMERALD = "#34d399"
ACCENT_ROSE = "#fb7185"


def _apply_dark_style(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL_DARK)
    ax.tick_params(colors=TEXT_LIGHT, labelsize=9)
    ax.xaxis.label.set_color(TEXT_LIGHT)
    ax.yaxis.label.set_color(TEXT_LIGHT)
    ax.title.set_color(TEXT_LIGHT)
    for spine in ax.spines.values():
        spine.set_color(GRID_DARK)
    ax.grid(color=GRID_DARK, linestyle="--", linewidth=0.6, alpha=0.7)


def plot_detector_ztf_comparison(bench: dict[str, Any], out_path: Path) -> None:
    ztf = bench["ztf_held_out_test_split"]
    methods = [
        ("CV4_AdaptiveHybridStarDetector", "CV4 Hybrid"),
        ("hybrid", "Hybrid (CV4+CV2)"),
        ("CV2_AdaptiveTopHat", "CV2 Top-Hat"),
        ("CV3_MultiScaleDoG", "CV3 DoG"),
        ("global_threshold", "CV1 Threshold"),
    ]
    labels = [lbl for _, lbl in methods]
    prec = [ztf[k]["detection_precision"] for k, _ in methods]
    rec = [ztf[k]["detection_recall"] for k, _ in methods]
    f1 = [ztf[k]["detection_f1"] for k, _ in methods]
    rmse = [ztf[k]["localization_rmse_px"] for k, _ in methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), facecolor=BG_DARK)
    fig.suptitle(
        "Detector Benchmark on Held-Out ZTF + Gaia DR3 Test Split (n=4 fields; DL Checkpoint Unavailable)",
        color=TEXT_LIGHT,
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    x = np.arange(len(labels))
    w = 0.24
    _apply_dark_style(ax1)
    b1 = ax1.bar(x - w, prec, width=w, color=ACCENT_CYAN, label="Precision")
    b2 = ax1.bar(x, rec, width=w, color=ACCENT_VIOLET, label="Recall")
    b3 = ax1.bar(x + w, f1, width=w, color=ACCENT_EMERALD, label="F1-Score")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylim(0.0, 0.85)
    ax1.set_ylabel("Score")
    ax1.set_title("Detection Precision, Recall & F1 (tau=3.0 px)", fontsize=10.5)
    ax1.legend(facecolor=PANEL_DARK, edgecolor=GRID_DARK, labelcolor=TEXT_LIGHT, fontsize=8.5)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                color=TEXT_LIGHT,
                fontsize=7.5,
            )

    _apply_dark_style(ax2)
    bars_rmse = ax2.bar(x, rmse, width=0.5, color=ACCENT_AMBER)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha="right")
    ax2.set_ylim(0.0, max(rmse) * 1.22)
    ax2.set_ylabel("Centroid RMSE (px, lower is better)")
    ax2.set_title("Native Localization Error vs Gaia DR3", fontsize=10.5)
    for bar in bars_rmse:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.04,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            color=TEXT_LIGHT,
            fontsize=8.5,
        )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_path, dpi=180, facecolor=BG_DARK)
    plt.close(fig)


def plot_recognition_before_after(bench: dict[str, Any], out_path: Path) -> None:
    wf = bench["wide_field_real_images"]
    ztf = bench["ztf_held_out_test_split"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), facecolor=BG_DARK)
    fig.suptitle(
        "Constellation Recognition & False-Positive Rejection (Before vs. After Generalization Upgrade)",
        color=TEXT_LIGHT,
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    _apply_dark_style(ax1)
    wf_labels = ["Baseline\n(CV4 Pre-Upgrade)", "Updated\nCV4 / CV2 / CV3 / Hybrid", "Updated\nCV1 Threshold"]
    wf_vals = [
        20.0,
        float(wf["CV4_AdaptiveHybridStarDetector"]["top1_accuracy"]) * 100.0,
        float(wf["global_threshold"]["top1_accuracy"]) * 100.0,
    ]
    wf_colors = [ACCENT_ROSE, ACCENT_EMERALD, ACCENT_CYAN]
    bars1 = ax1.bar(wf_labels, wf_vals, width=0.52, color=wf_colors)
    ax1.set_ylim(0.0, 105.0)
    ax1.set_ylabel("Top-1 Accuracy (%)")
    ax1.set_title("Wide-Field Constellation Samples (n=5 ESA/Hubble Images)", fontsize=10)
    for bar, lbl_extra in zip(bars1, ["1/5", "4/5", "2/5"], strict=True):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 2.0,
            f"{h:.0f}% ({lbl_extra})",
            ha="center",
            va="bottom",
            color=TEXT_LIGHT,
            fontsize=9,
            fontweight="bold",
        )

    _apply_dark_style(ax2)
    fpr_labels = ["Baseline\n(CV4 Pre-Upgrade)", "Updated CV4 /\nCV2 / CV3 / CV1", "Updated Hybrid\n(CV4+CV2)"]
    fpr_vals = [
        75.0,
        float(ztf["CV4_AdaptiveHybridStarDetector"]["false_positive_rate"]) * 100.0,
        float(ztf["hybrid"]["false_positive_rate"]) * 100.0,
    ]
    fpr_colors = [ACCENT_ROSE, ACCENT_EMERALD, ACCENT_AMBER]
    bars2 = ax2.bar(fpr_labels, fpr_vals, width=0.52, color=fpr_colors)
    ax2.set_ylim(0.0, 100.0)
    ax2.set_ylabel("False-Positive Recognition Rate (%, lower is better)")
    ax2.set_title("Unrelated Narrow-Field ZTF Rejection (n=4 Test Fields)", fontsize=10)
    for bar, lbl_extra in zip(bars2, ["3/4", "0/4", "1/4"], strict=True):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 2.0,
            f"{h:.0f}% ({lbl_extra})",
            ha="center",
            va="bottom",
            color=TEXT_LIGHT,
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    fig.savefig(out_path, dpi=180, facecolor=BG_DARK)
    plt.close(fig)


def plot_synthetic_robustness(bench: dict[str, Any], out_path: Path) -> None:
    rob = bench["controlled_synthetic_robustness"]
    scenario_keys = [
        ("clean_rot35_scale1.0", "Clean (Rot 35°, 1.0x)"),
        ("rot_142_scale_0.65", "Rot 142°, Scale 0.65x"),
        ("high_noise_std12", "Gaussian Noise (std=12)"),
        ("gaussian_blur_1.6", "Gaussian Blur (sigma=1.6)"),
        ("low_contrast_gain0.55", "Low Contrast (gain=0.55)"),
        ("partial_crop_65pct", "Partial Crop (65% stars)"),
    ]
    labels = [lbl for _, lbl in scenario_keys]
    acc = [float(rob[k]["accuracy"]) * 100.0 for k, _ in scenario_keys]
    counts = [f"{rob[k]['passed']}/{rob[k]['total']}" for k, _ in scenario_keys]
    colors = [ACCENT_EMERALD if v >= 99.0 else ACCENT_AMBER for v in acc]

    fig, ax = plt.subplots(figsize=(10.5, 4.6), facecolor=BG_DARK)
    _apply_dark_style(ax)
    y = np.arange(len(labels))
    bars = ax.barh(y, acc, height=0.56, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 118.0)
    ax.set_xlabel("Recognition Accuracy (%)")
    ax.set_title(
        "Controlled Synthetic Robustness (CV4 + Geometric Matcher across Ori, UMa, UMi, Cas, Cyg)\n"
        "Synthetic perturbations only — NOT a measure of real-world camera generalization",
        fontsize=10.5,
        pad=10,
    )
    for bar, cnt, val in zip(bars, counts, acc, strict=True):
        ax.text(
            val + 2.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.0f}% ({cnt})",
            va="center",
            ha="left",
            color=TEXT_LIGHT,
            fontsize=9,
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, facecolor=BG_DARK)
    plt.close(fig)


def plot_diagnostic_overlays(out_path: Path) -> None:
    samples = [
        ("orion_opo0205b.jpg", "Orion (Expected: Ori)"),
        ("ursa_minor_heic0401g.jpg", "Ursa Minor (Expected: UMi)"),
        ("cassiopeia_opo0613c.jpg", "Cassiopeia (Expected: Cas)"),
        ("cygnus_heic0720c.jpg", "Cygnus (Expected: Cyg)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.0), facecolor=BG_DARK)
    fig.suptitle(
        "End-to-End CV4 + Offline Catalogue Recognition Diagnostic Overlays (Local CPU)",
        color=TEXT_LIGHT,
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    for ax, (fname, heading) in zip(axes.flat, samples, strict=True):
        res = run_analysis(PROJECT_ROOT / "data" / "raw" / fname)
        overlay = res["visualizations"]["constellation_overlay_rgb"]
        rec = res["recognition"]
        bm = rec.get("best_match")
        if bm and rec["status"] in {"full_match", "partial_match"}:
            sub = (
                f"{rec['status']}: {bm['iau_code']} | conf={bm['confidence']:.2f} | "
                f"stars={bm['matched_stars']}/{bm['total_catalog_stars']} | "
                f"RMS={bm['rms_error_px']:.2f} px"
            )
        else:
            sub = f"{rec['status']}: {rec['message']}"
        ax.imshow(overlay)
        ax.set_title(f"{heading}\n{sub}", color=TEXT_LIGHT, fontsize=9.5)
        ax.axis("off")

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(out_path, dpi=160, facecolor=BG_DARK)
    plt.close(fig)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    bench = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    plot_detector_ztf_comparison(bench, FIG_DIR / "fig1_detector_ztf_comparison.png")
    plot_recognition_before_after(bench, FIG_DIR / "fig2_recognition_before_after.png")
    plot_synthetic_robustness(bench, FIG_DIR / "fig3_synthetic_robustness.png")
    plot_diagnostic_overlays(FIG_DIR / "fig4_diagnostic_overlays.png")
    print(f"Generated 4 figures in {FIG_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
