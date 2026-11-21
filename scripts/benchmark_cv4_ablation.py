"""Controlled A0-A5 validation ablation and locked test benchmark for CV4 (Phase 2A).

Strict methodology (ADR-017 / Prompt CV4 v2):
- Tunes hyperparameters and ablation toggles ONLY on ``ds01-v1.0`` ``val``.
- Evaluates the single frozen CV4 configuration ONCE on held-out ``test`` across
  ``max_candidates in (250, 500, 1000)`` operating points.
- Reports both aggregate micro metrics and per-image macro statistics.
- Profiles per-stage CPU latency and ``psutil`` process memory.
- Evaluates local ESA/Hubble demo images qualitatively only (no GT metrics).
"""

from __future__ import annotations

import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from constellation_detection.config import ProjectPaths
from constellation_detection.datasets import load_annotation_record, load_split_manifest
from constellation_detection.detection.traditional import (
    CV4Config,
    detect_stars_adaptive_hybrid,
)
from constellation_detection.evaluation.matching import (
    compute_average_precision,
    evaluate_phase1_baselines_on_manifest,
    match_detections_to_ground_truth,
)
from constellation_detection.image.io import load_image


def _evaluate_cv4_split(
    samples: list[dict[str, Any]],
    data_dir: Path,
    cfg: CV4Config,
    max_candidates_list: tuple[int, ...],
    tolerance_px: float = 3.0,
    warmup_runs: int = 1,
    timed_runs: int = 3,
) -> dict[int, dict[str, Any]]:
    """Run CV4 once per image at largest cap, then slice deterministic post-NMS caps."""
    max_cap = max(max_candidates_list)
    raw_results: list[dict[str, Any]] = []
    gt_stars_all: list[list[dict[str, Any]]] = []
    warm_latencies_ms: list[float] = []
    stage_timings_acc: dict[str, list[float]] = {}

    for sample in samples:
        img = load_image(data_dir / sample["image_relpath"])
        ann = load_annotation_record(data_dir / sample["annotation_relpath"])
        gt_stars_all.append(ann["stars"])

        for _ in range(warmup_runs):
            _ = detect_stars_adaptive_hybrid(img, max_candidates=max_cap, config=cfg)

        img_times: list[float] = []
        last_res: dict[str, Any] | None = None
        for _ in range(timed_runs):
            res = detect_stars_adaptive_hybrid(img, max_candidates=max_cap, config=cfg)
            img_times.append(float(res["latency_ms"]))
            last_res = res

        assert last_res is not None
        raw_results.append(last_res)
        warm_latencies_ms.append(float(statistics.median(img_times)))
        for k, v in last_res["stage_timings_ms"].items():
            stage_timings_acc.setdefault(k, []).append(float(v))

    reports: dict[int, dict[str, Any]] = {}
    n_imgs = len(samples)
    mean_stage_ms = {
        k: round(float(statistics.mean(vs)), 2) for k, vs in stage_timings_acc.items()
    }

    for cap in max_candidates_list:
        preds_capped = [r["stars_xyf"][:cap] for r in raw_results]
        tp_tot = fp_tot = fn_tot = sat_tot = sat_tp = 0
        all_errs: list[float] = []
        sat_errs: list[float] = []
        per_image_rows: list[dict[str, Any]] = []

        for sample, res, pred, gt in zip(samples, raw_results, preds_capped, gt_stars_all):
            m = match_detections_to_ground_truth(pred, gt, tolerance_px=tolerance_px)
            tp_tot += m["tp"]
            fp_tot += m["fp"]
            fn_tot += m["fn"]
            sat_tot += m["saturated_total"]
            sat_tp += m["saturated_tp"]
            all_errs.extend(m["matched_errors_px"])
            sat_errs.extend(m["saturated_errors_px"])

            sc = res["stage_counts"]
            per_image_rows.append(
                {
                    "image_id": sample["image_id"],
                    "retained": int(pred.shape[0]),
                    "raw_branch_a": sc["raw_branch_a"],
                    "raw_branch_b": sc["raw_branch_b"],
                    "post_nms": sc["post_nms"],
                    "precision": round(float(m["precision"]), 4),
                    "recall": round(float(m["recall"]), 4),
                    "f1": round(float(m["f1"]), 4),
                    "fp": int(m["fp"]),
                    "rmse_px": round(float(m["rmse_px"]), 4) if m["rmse_px"] is not None else None,
                    "saturated_recall": (
                        round(float(m["saturated_recall"]), 4)
                        if m["saturated_recall"] is not None
                        else None
                    ),
                }
            )

        prec = float(tp_tot / (tp_tot + fp_tot)) if (tp_tot + fp_tot) > 0 else 0.0
        rec = float(tp_tot / (tp_tot + fn_tot)) if (tp_tot + fn_tot) > 0 else 0.0
        f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        ap = compute_average_precision(preds_capped, gt_stars_all, tolerance_px=tolerance_px)
        rmse = math.sqrt(sum(e * e for e in all_errs) / len(all_errs)) if all_errs else None
        sat_rmse = (
            math.sqrt(sum(e * e for e in sat_errs) / len(sat_errs)) if sat_errs else None
        )

        macro_f1 = [r["f1"] for r in per_image_rows]
        macro_prec = [r["precision"] for r in per_image_rows]
        macro_rec = [r["recall"] for r in per_image_rows]
        macro_rmse = [r["rmse_px"] for r in per_image_rows if r["rmse_px"] is not None]
        macro_sat = [
            r["saturated_recall"]
            for r in per_image_rows
            if r["saturated_recall"] is not None
        ]

        reports[cap] = {
            "max_candidates": cap,
            "num_images": n_imgs,
            "tolerance_px": tolerance_px,
            "micro": {
                "tp": tp_tot,
                "fp": fp_tot,
                "fn": fn_tot,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "pr_auc": round(ap, 4),
                "fppi": round(fp_tot / float(n_imgs), 2),
                "rmse_px": round(rmse, 4) if rmse is not None else None,
                "saturated_total": sat_tot,
                "saturated_tp": sat_tp,
                "saturated_recall": round(sat_tp / float(sat_tot), 4) if sat_tot > 0 else None,
                "saturated_rmse_px": round(sat_rmse, 4) if sat_rmse is not None else None,
            },
            "macro": {
                "precision_mean": round(float(statistics.mean(macro_prec)), 4),
                "precision_std": round(float(statistics.stdev(macro_prec)), 4) if len(macro_prec) > 1 else 0.0,
                "recall_mean": round(float(statistics.mean(macro_rec)), 4),
                "recall_std": round(float(statistics.stdev(macro_rec)), 4) if len(macro_rec) > 1 else 0.0,
                "f1_mean": round(float(statistics.mean(macro_f1)), 4),
                "f1_std": round(float(statistics.stdev(macro_f1)), 4) if len(macro_f1) > 1 else 0.0,
                "rmse_mean": round(float(statistics.mean(macro_rmse)), 4) if macro_rmse else None,
                "saturated_recall_mean": round(float(statistics.mean(macro_sat)), 4) if macro_sat else None,
            },
            "latency": {
                "warm_median_per_image_ms": round(float(statistics.mean(warm_latencies_ms)), 2),
                "warm_min_ms": round(float(min(warm_latencies_ms)), 2),
                "warm_max_ms": round(float(max(warm_latencies_ms)), 2),
                "mean_stage_timings_ms": mean_stage_ms,
            },
            "funnel_totals": {
                "raw_branch_a": sum(r["stage_counts"]["raw_branch_a"] for r in raw_results),
                "raw_branch_b": sum(r["stage_counts"]["raw_branch_b"] for r in raw_results),
                "rejected_dog_bridge": sum(
                    r["stage_counts"]["rejected_dog_bridge"] for r in raw_results
                ),
                "rejected_hotpixel": sum(r["stage_counts"]["rejected_hotpixel"] for r in raw_results),
                "post_nms": sum(r["stage_counts"]["post_nms"] for r in raw_results),
                "suppressed": sum(r["suppression_diagnostics"]["suppressed_count"] for r in raw_results),
                "preserved_close_pairs": sum(r["suppression_diagnostics"]["preserved_close_pair_count"] for r in raw_results),
            },
            "per_image": per_image_rows,
        }

    return reports


def main() -> None:
    proc = psutil.Process()
    t_script0 = time.perf_counter()
    paths = ProjectPaths.from_paths()
    manifest_path = paths.splits_dir / "dataset_manifest_v1.0.json"
    manifest = load_split_manifest(manifest_path)

    val_samples = [s for s in manifest["samples"] if str(s["split"]) == "val"]
    test_samples = [s for s in manifest["samples"] if str(s["split"]) == "test"]

    # 1. Validation-only A0 baseline
    a0_val = evaluate_phase1_baselines_on_manifest(
        manifest_path, paths.data_dir, split="val", tolerance_px=3.0
    )

    # 2. Validation-only A1-A5 structural ablations (preserving historical (4.0, 3.5) baseline)
    ablation_configs: dict[str, CV4Config] = {
        "A1_BgMesh_DoG_Fixed10": CV4Config(
            snr_threshold=4.0,
            nms_min_radius_px=3.5,
            enable_saturated_branch=False,
            enable_soft_quality_weighting=False,
            enable_strict_hotpixel_gate=False,
            enable_adaptive_nms=False,
            fixed_nms_radius_px=10.0,
        ),
        "A2_A1_plus_SatBranch": CV4Config(
            snr_threshold=4.0,
            nms_min_radius_px=3.5,
            enable_saturated_branch=True,
            enable_soft_quality_weighting=False,
            enable_strict_hotpixel_gate=False,
            enable_adaptive_nms=False,
            fixed_nms_radius_px=10.0,
        ),
        "A3a_A2_plus_SoftQuality": CV4Config(
            snr_threshold=4.0,
            nms_min_radius_px=3.5,
            enable_saturated_branch=True,
            enable_soft_quality_weighting=True,
            enable_strict_hotpixel_gate=False,
            enable_adaptive_nms=False,
            fixed_nms_radius_px=10.0,
        ),
        "A3b_A3a_plus_StrictHotPixelGate": CV4Config(
            snr_threshold=4.0,
            nms_min_radius_px=3.5,
            enable_saturated_branch=True,
            enable_soft_quality_weighting=True,
            enable_strict_hotpixel_gate=True,
            enable_adaptive_nms=False,
            fixed_nms_radius_px=10.0,
        ),
        "A4_A2_plus_AdaptiveNMS": CV4Config(
            snr_threshold=4.0,
            nms_min_radius_px=3.5,
            enable_saturated_branch=True,
            enable_soft_quality_weighting=False,
            enable_strict_hotpixel_gate=False,
            enable_adaptive_nms=True,
        ),
        "A5_NoBridgeGuard": CV4Config(
            snr_threshold=4.0,
            nms_min_radius_px=3.5,
            enable_dog_bridge_guard=False,
        ),
        "A5_Full_CV4_Default": CV4Config(
            snr_threshold=4.0,
            nms_min_radius_px=3.5,
        ),
    }

    val_ablation_reports: dict[str, Any] = {}
    for name, cfg_item in ablation_configs.items():
        val_ablation_reports[name] = _evaluate_cv4_split(
            val_samples,
            paths.data_dir,
            cfg_item,
            max_candidates_list=(250, 500, 1000),
            warmup_runs=1,
            timed_runs=2,
        )

    # Determine on val whether strict hotpixel gate helped A3a -> A3b
    f1_a3a = val_ablation_reports["A3a_A2_plus_SoftQuality"][500]["micro"]["f1"]
    f1_a3b = val_ablation_reports["A3b_A3a_plus_StrictHotPixelGate"][500]["micro"]["f1"]
    use_hotpixel_gate = f1_a3b > f1_a3a

    # 3. Validation-only parameter grid sweep on Full CV4 (snr_threshold, nms_min_radius_px)
    val_sweep: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    best_cfg = CV4Config(enable_strict_hotpixel_gate=use_hotpixel_gate)
    for snr_t in (3.0, 3.5, 4.0, 4.5, 5.0):
        for r_min in (3.0, 3.5, 4.5):
            cand_cfg = CV4Config(
                snr_threshold=snr_t,
                nms_min_radius_px=r_min,
                enable_strict_hotpixel_gate=use_hotpixel_gate,
            )
            rep = _evaluate_cv4_split(
                val_samples,
                paths.data_dir,
                cand_cfg,
                max_candidates_list=(500,),
                warmup_runs=1,
                timed_runs=1,
            )[500]
            score_f1 = float(rep["micro"]["f1"])
            val_sweep.append(
                {
                    "snr_threshold": snr_t,
                    "nms_min_radius_px": r_min,
                    "val_f1_at_500": score_f1,
                    "val_pr_auc_at_500": rep["micro"]["pr_auc"],
                    "val_sat_recall": rep["micro"]["saturated_recall"],
                    "val_fppi": rep["micro"]["fppi"],
                }
            )
            if score_f1 > best_val_f1:
                best_val_f1 = score_f1
                best_cfg = cand_cfg

    # 4. Freeze winning CV4Config and evaluate ONCE on held-out test split + Phase 1 test baseline
    a0_test = evaluate_phase1_baselines_on_manifest(
        manifest_path, paths.data_dir, split="test", tolerance_px=3.0
    )
    mem_before = round(float(proc.memory_info().rss) / (1024.0**2), 2)
    locked_test_cv4 = _evaluate_cv4_split(
        test_samples,
        paths.data_dir,
        best_cfg,
        max_candidates_list=(250, 500, 1000),
        warmup_runs=1,
        timed_runs=5,
    )
    mem_info = proc.memory_info()
    rss_after = round(float(mem_info.rss) / (1024.0**2), 2)
    peak_wset = round(float(getattr(mem_info, "peak_wset", mem_info.rss)) / (1024.0**2), 2)

    # 5. Optional qualitative-only check on local ESA/Hubble demo images (counts/latency only; no GT)
    qualitative_samples: list[dict[str, Any]] = []
    for jpg_name in sorted(paths.raw_data_dir.glob("*.jpg")):
        img = load_image(jpg_name)
        from constellation_detection.evaluation.compare import resize_to_max_dim

        working = resize_to_max_dim(img, max_dim=800)
        q_res = detect_stars_adaptive_hybrid(working, max_candidates=500, config=best_cfg)
        qualitative_samples.append(
            {
                "image_file": jpg_name.name,
                "working_hw": list(working.shape[:2]),
                "detected_stars": len(q_res["stars_xyf"]),
                "saturated_stars_detected": int(np.sum(q_res["is_saturated"])),
                "latency_ms": round(float(q_res["latency_ms"]), 2),
                "top5_xyf": [
                    [round(float(v), 2) for v in row]
                    for row in q_res["stars_xyf"][:5]
                ],
            }
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
    out_dir = paths.output_dir / "benchmarks" / f"cv4_ablation_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "ablation_results.json"

    payload = {
        "benchmark_id": out_dir.name,
        "dataset_version": manifest["dataset_version"],
        "val_phase1_baseline": a0_val,
        "val_ablations_a1_to_a5": val_ablation_reports,
        "val_grid_sweep_at_500": val_sweep,
        "selected_frozen_cv4_config": best_cfg.to_dict(),
        "test_phase1_baseline": a0_test,
        "test_locked_cv4_by_cap": locked_test_cv4,
        "memory_mib": {
            "rss_before_test_mib": mem_before,
            "rss_after_test_mib": rss_after,
            "peak_wset_mib": peak_wset,
        },
        "qualitative_esa_hubble_summary": qualitative_samples,
        "total_script_sec": round(time.perf_counter() - t_script0, 2),
    }
    out_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("ABLATION_SAVED:", out_file)
    print(json.dumps(
        {
            "frozen_cfg": best_cfg.to_dict(),
            "val_a1_a5_at_500": {
                k: v[500]["micro"] for k, v in val_ablation_reports.items()
            },
            "test_phase1_baselines": a0_test,
            "test_cv4_by_cap": {
                cap: {
                    "micro": rep["micro"],
                    "macro": rep["macro"],
                    "latency": rep["latency"],
                    "funnel_totals": rep["funnel_totals"],
                }
                for cap, rep in locked_test_cv4.items()
            },
            "memory_mib": payload["memory_mib"],
            "qualitative_esa_hubble_summary": qualitative_samples,
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
