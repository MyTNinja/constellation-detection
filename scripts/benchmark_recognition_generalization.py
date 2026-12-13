"""Generalization, false-positive, detection, and synthetic robustness benchmark.

Evaluates:
1. Recognition across all 5 uncalibrated wide-field samples (``data/raw/*.jpg``)
   and all available detectors (CV4, CV2, CV3, global_threshold, hybrid, dl).
2. False-positive recognition rate on the 4 held-out narrow-field ``ds01-v1.0``
   ZTF test fields (unrelated to full-constellation wide fields) plus verified
   detection precision/recall/F1/localization RMSE against Gaia DR3 GT.
3. Controlled synthetic robustness transformations (rotation, scale, cropping,
   noise, blur, brightness/contrast) clearly separated from real-camera tests.

Writes a JSON artifact under ``outputs/benchmarks/recognition_generalization_v1.json``.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from constellation_detection.catalog import load_offline_catalog
from constellation_detection.datasets.annotations import load_annotation_record
from constellation_detection.datasets.manifest import load_split_manifest
from constellation_detection.evaluation.matching import match_detections_to_ground_truth
from constellation_detection.pipeline import RecognitionConfig, run_analysis
from constellation_detection.recognition import (
    apply_similarity_transform,
    recognize_constellation,
)

WIDE_FIELD_TRUTH: dict[str, str] = {
    "cassiopeia_opo0613c.jpg": "Cas",
    "cygnus_heic0720c.jpg": "Cyg",
    "orion_opo0205b.jpg": "Ori",
    "ursa_major_opo0706b.jpg": "UMa",
    "ursa_minor_heic0401g.jpg": "UMi",
}

DETECTORS: tuple[str, ...] = (
    "CV4_AdaptiveHybridStarDetector",
    "CV2_AdaptiveTopHat",
    "CV3_MultiScaleDoG",
    "global_threshold",
    "hybrid",
    "dl",
)


def evaluate_wide_field_samples() -> dict[str, Any]:
    raw_dir = PROJECT_ROOT / "data" / "raw"
    results_by_detector: dict[str, Any] = {}

    for method in DETECTORS:
        per_image: list[dict[str, Any]] = []
        top1_correct = 0
        topk_correct = 0
        total_ms: list[float] = []
        available = True
        unavailable_reason = None

        for filename, expected_code in sorted(WIDE_FIELD_TRUTH.items()):
            path = raw_dir / filename
            res = run_analysis(path, detection_method=method)
            det_meta = res["detector_metadata"]
            if not det_meta["available"]:
                available = False
                unavailable_reason = det_meta.get("unavailable_reason")
                per_image.append(
                    {
                        "image": filename,
                        "expected": expected_code,
                        "status": res["status"],
                        "available": False,
                        "unavailable_reason": unavailable_reason,
                    }
                )
                continue

            rec = res["recognition"]
            bm = rec.get("best_match")
            top1_code = bm["iau_code"] if bm else None
            cands = rec.get("candidates") or []
            cand_codes = [c["iau_code"] for c in cands]
            if top1_code == expected_code and rec["status"] in {"full_match", "partial_match"}:
                top1_correct += 1
            if expected_code in cand_codes:
                topk_correct += 1
            total_ms.append(float(res["timings_ms"]["total"]))

            per_image.append(
                {
                    "image": filename,
                    "expected": expected_code,
                    "detected_stars": int(res["detections"]["count"]),
                    "status": rec["status"],
                    "predicted": top1_code,
                    "correct": top1_code == expected_code
                    and rec["status"] in {"full_match", "partial_match"},
                    "in_top_candidates": expected_code in cand_codes,
                    "best_match": bm,
                    "top3": [
                        {
                            "iau_code": c["iau_code"],
                            "confidence": c["confidence"],
                            "matched_stars": c["matched_stars"],
                            "visible_catalog_stars": c.get("visible_catalog_stars"),
                            "log10_nfa": c.get("log10_nfa"),
                            "rms_error_px": c.get("rms_error_px"),
                            "rejection_reason": c.get("rejection_reason"),
                        }
                        for c in cands[:3]
                    ],
                    "latency_ms": res["timings_ms"]["total"],
                }
            )

        n_imgs = len(WIDE_FIELD_TRUTH)
        results_by_detector[method] = {
            "available": available,
            "unavailable_reason": unavailable_reason,
            "n_images": n_imgs,
            "top1_correct": top1_correct if available else None,
            "top1_accuracy": round(top1_correct / n_imgs, 4) if available else None,
            "topk_recall": round(topk_correct / n_imgs, 4) if available else None,
            "median_total_ms": round(float(np.median(total_ms)), 2) if total_ms else None,
            "per_image": per_image,
        }

    return results_by_detector


def evaluate_ztf_test_split() -> dict[str, Any]:
    data_dir = PROJECT_ROOT / "data"
    manifest = load_split_manifest(data_dir / "splits" / "dataset_manifest_v1.0.json")
    test_samples = [s for s in manifest["samples"] if s["split"] == "test"]
    summary: dict[str, Any] = {}

    for method in DETECTORS:
        tp_sum = fp_sum = fn_sum = 0
        sq_err_sum = 0.0
        n_matched_tot = 0
        fp_rec_count = 0
        lat_ms: list[float] = []
        per_sample: list[dict[str, Any]] = []
        available = True
        unavailable_reason = None

        for sample in test_samples:
            img_path = data_dir / sample["image_relpath"]
            ann = load_annotation_record(data_dir / sample["annotation_relpath"])
            res = run_analysis(img_path, detection_method=method)
            if not res["detector_metadata"]["available"]:
                available = False
                unavailable_reason = res["detector_metadata"].get("unavailable_reason")
                continue

            stars_native = res["detections"]["stars_xyf_native"]
            gt = match_detections_to_ground_truth(stars_native, ann["stars"], tolerance_px=3.0)
            tp_sum += gt["tp"]
            fp_sum += gt["fp"]
            fn_sum += gt["fn"]
            rmse_val = gt.get("rmse_px")
            if gt["tp"] > 0 and rmse_val is not None and math.isfinite(float(rmse_val)):
                sq_err_sum += (float(rmse_val) ** 2) * gt["tp"]
                n_matched_tot += gt["tp"]

            rec = res["recognition"]
            accepted_fp = rec["status"] in {"full_match", "partial_match"}
            if accepted_fp:
                fp_rec_count += 1
            lat_ms.append(float(res["timings_ms"]["total"]))

            per_sample.append(
                {
                    "image_id": sample["image_id"],
                    "det_tp": gt["tp"],
                    "det_fp": gt["fp"],
                    "det_fn": gt["fn"],
                    "det_f1": round(gt["f1"], 4),
                    "det_rmse_px": round(float(rmse_val), 3)
                    if rmse_val is not None and math.isfinite(float(rmse_val))
                    else None,
                    "recognition_status": rec["status"],
                    "false_positive_match": accepted_fp,
                    "predicted": rec["best_match"]["iau_code"] if rec["best_match"] else None,
                    "top_candidate": rec["candidates"][0]["iau_code"] if rec["candidates"] else None,
                    "top_rejection_reason": rec["candidates"][0].get("rejection_reason")
                    if rec["candidates"]
                    else rec.get("explanation"),
                }
            )

        if not available:
            summary[method] = {
                "available": False,
                "unavailable_reason": unavailable_reason,
                "n_images": len(test_samples),
            }
            continue

        prec = tp_sum / max(1, tp_sum + fp_sum)
        recall = tp_sum / max(1, tp_sum + fn_sum)
        f1 = (2 * prec * recall / (prec + recall)) if (prec + recall) > 0 else 0.0
        rmse = math.sqrt(sq_err_sum / n_matched_tot) if n_matched_tot > 0 else None
        summary[method] = {
            "available": True,
            "n_images": len(test_samples),
            "detection_precision": round(prec, 4),
            "detection_recall": round(recall, 4),
            "detection_f1": round(f1, 4),
            "localization_rmse_px": round(rmse, 3) if rmse is not None else None,
            "false_positive_recognitions": fp_rec_count,
            "false_positive_rate": round(fp_rec_count / max(1, len(test_samples)), 4),
            "median_total_ms": round(float(np.median(lat_ms)), 2) if lat_ms else None,
            "per_sample": per_sample,
        }

    return summary


def _render_synthetic_sky(
    stars_xy: np.ndarray,
    fluxes: np.ndarray,
    height: int = 600,
    width: int = 800,
    noise_std: float = 2.0,
    blur_sigma: float = 0.0,
    gain: float = 1.0,
    bias: float = 0.0,
    seed: int = 7,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((height, width), 10.0, dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    for (x, y), flx in zip(stars_xy, fluxes, strict=True):
        if not (4.0 <= x < width - 4.0 and 4.0 <= y < height - 4.0):
            continue
        x0, x1 = max(0, int(x) - 8), min(width, int(x) + 9)
        y0, y1 = max(0, int(y) - 8), min(height, int(y) + 9)
        r2 = (xx[y0:y1, x0:x1] - float(x)) ** 2 + (yy[y0:y1, x0:x1] - float(y)) ** 2
        img[y0:y1, x0:x1] += float(flx) * np.exp(-r2 / (2.0 * 1.4 ** 2))
    if blur_sigma > 0.0:
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=blur_sigma)
    img = img * float(gain) + float(bias) + rng.normal(0.0, noise_std, size=img.shape)
    u8 = np.clip(img, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


def evaluate_synthetic_robustness() -> dict[str, Any]:
    """Run controlled synthetic invariance tests across 5 constellations."""
    catalog = load_offline_catalog()
    targets = ("Ori", "UMa", "UMi", "Cas", "Cyg")
    cfg = RecognitionConfig(min_matched_stars=4, min_confidence=0.45)

    scenarios = [
        {"name": "clean_rot35_scale1.0", "angle": 35.0, "scale": 900.0, "crop_frac": 1.0, "noise": 1.5, "blur": 0.0, "gain": 1.0},
        {"name": "rot_142_scale_0.65", "angle": 142.0, "scale": 585.0, "crop_frac": 1.0, "noise": 2.0, "blur": 0.0, "gain": 1.0},
        {"name": "partial_crop_65pct", "angle": -48.0, "scale": 950.0, "crop_frac": 0.65, "noise": 2.0, "blur": 0.0, "gain": 1.0},
        {"name": "high_noise_std12", "angle": 75.0, "scale": 880.0, "crop_frac": 1.0, "noise": 12.0, "blur": 0.0, "gain": 1.0},
        {"name": "gaussian_blur_1.6", "angle": -110.0, "scale": 920.0, "crop_frac": 1.0, "noise": 2.0, "blur": 1.6, "gain": 1.0},
        {"name": "low_contrast_gain0.55", "angle": 20.0, "scale": 880.0, "crop_frac": 1.0, "noise": 2.0, "blur": 0.0, "gain": 0.55},
    ]

    out: dict[str, Any] = {}
    for sc in scenarios:
        passed = 0
        details: list[dict[str, Any]] = []
        for idx, code in enumerate(targets):
            rec = catalog.constellations[code]
            rad = math.radians(sc["angle"])
            c, s = math.cos(rad), math.sin(rad)
            rot = np.array([[c, -s], [s, c]], dtype=np.float64)
            pts = apply_similarity_transform(
                rec.projected_xy,
                float(sc["scale"]),
                rot,
                np.array([400.0, 300.0], dtype=np.float64),
            )
            # Brightness ordering from vmag
            vmags = np.array(
                [st.vmag if st.vmag is not None else 5.0 for st in rec.stars],
                dtype=np.float64,
            )
            fluxes = np.clip(220.0 * np.exp(-0.35 * (vmags - np.min(vmags))), 65.0, 240.0)
            if sc["crop_frac"] < 1.0:
                keep = max(4, round(len(pts) * sc["crop_frac"]))
                order = np.argsort(pts[:, 0])[:keep]
                pts = pts[order]
                fluxes = fluxes[order]

            rng = np.random.default_rng(100 + idx)
            clutter_xy = rng.uniform([25.0, 25.0], [775.0, 575.0], size=(18, 2))
            clutter_flx = rng.uniform(55.0, 140.0, size=(18,))
            all_xy = np.vstack([pts, clutter_xy])
            all_flx = np.concatenate([fluxes, clutter_flx])

            img_bgr = _render_synthetic_sky(
                all_xy,
                all_flx,
                noise_std=float(sc["noise"]),
                blur_sigma=float(sc["blur"]),
                gain=float(sc["gain"]),
                seed=200 + idx,
            )
            res = run_analysis(img_bgr, detection_method="CV4_AdaptiveHybridStarDetector", recognition_config=cfg)
            r = res["recognition"]
            bm = r["best_match"]
            ok = bm is not None and bm["iau_code"] == code and r["status"] in {"full_match", "partial_match"}
            if ok:
                passed += 1
            details.append(
                {
                    "expected": code,
                    "predicted": bm["iau_code"] if bm else None,
                    "status": r["status"],
                    "correct": ok,
                }
            )
        out[sc["name"]] = {
            "passed": passed,
            "total": len(targets),
            "accuracy": round(passed / len(targets), 4),
            "details": details,
        }

    # Verify coordinate-only invariance against exact catalog (25 random stars, random seed)
    rng = np.random.default_rng(999)
    random_stars = np.column_stack(
        [rng.uniform([20.0, 20.0], [780.0, 580.0], size=(25, 2)), np.linspace(100.0, 10.0, 25)]
    ).astype(np.float32)
    rand_rec = recognize_constellation(random_stars, (600, 800), cfg, catalog)
    out["synthetic_random_25_stars_rejected"] = {
        "status": rand_rec["status"],
        "rejected": rand_rec["status"] in {"no_match", "weak_candidate"},
    }
    return out


def main() -> int:
    t0 = time.perf_counter()
    payload = {
        "benchmark": "recognition_generalization_v1",
        "wide_field_real_images": evaluate_wide_field_samples(),
        "ztf_held_out_test_split": evaluate_ztf_test_split(),
        "controlled_synthetic_robustness": evaluate_synthetic_robustness(),
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = PROJECT_ROOT / "outputs" / "benchmarks" / "recognition_generalization_v1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {payload['total_runtime_sec']}s")
    print("\nWide-field summary:")
    for m, d in payload["wide_field_real_images"].items():
        print(f"  {m:32s}: avail={d['available']} top1={d['top1_correct']}/{d['n_images']} ({d['top1_accuracy']}) med_ms={d['median_total_ms']}")
    print("\nZTF test split (detection GT + false-positive recognition rate):")
    for m, d in payload["ztf_held_out_test_split"].items():
        if not d["available"]:
            print(f"  {m:32s}: unavailable ({d.get('unavailable_reason')})")
        else:
            print(
                f"  {m:32s}: P={d['detection_precision']} R={d['detection_recall']} F1={d['detection_f1']} "
                f"RMSE={d['localization_rmse_px']}px FPR={d['false_positive_recognitions']}/{d['n_images']} ({d['false_positive_rate']})"
            )
    print("\nControlled synthetic robustness:")
    for name, d in payload["controlled_synthetic_robustness"].items():
        if "accuracy" in d:
            print(f"  {name:32s}: {d['passed']}/{d['total']} ({d['accuracy']})")
        else:
            print(f"  {name:32s}: {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
