"""Local CPU training of the optional StarCenterUNetMini detector on ``ds01-v1.0``.

Fully local (ADR-017): CPU only, ``num_workers=0``, fixed seeds, train split for
optimisation, validation split for early stopping / checkpoint selection only.
The held-out test split is never touched by this script.

Usage (from repository root)::

    venv\\Scripts\\python.exe scripts\\train_dl_detector.py --epochs 40

Outputs are written to a new run directory under ``outputs/runs/<run_id>/`` and are
never overwritten (a timestamped run id is generated unless ``--run-id`` is given).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import torch
from torch.utils.data import DataLoader, Dataset

from constellation_detection.artifacts.manager import RunArtifactManager
from constellation_detection.datasets.manifest import (
    load_split_manifest,
    verify_split_disjointness,
)
from constellation_detection.datasets.star_dataset import StarHeatmapDataset
from constellation_detection.detection.dl.registry import build_model
from constellation_detection.runtime.device import resolve_device
from constellation_detection.runtime.reproducibility import (
    collect_env_snapshot,
    seed_everything,
)
from constellation_detection.training.config import TrainingConfig
from constellation_detection.training.engine import run_training


class _RepeatedCrops(Dataset):
    """Repeat a random-crop training dataset ``repeats`` times per epoch."""

    def __init__(self, base: StarHeatmapDataset, repeats: int) -> None:
        self.base = base
        self.repeats = int(repeats)

    def __len__(self) -> int:
        return len(self.base) * self.repeats

    def __getitem__(self, idx: int):
        return self.base[idx % len(self.base)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--crop-size", type=int, default=192)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args()

    torch.set_num_threads(max(1, int(args.threads)))
    data_dir = PROJECT_ROOT / "data"
    manifest_path = data_dir / "splits" / "dataset_manifest_v1.0.json"
    if not manifest_path.is_file():
        print(f"ERROR: manifest not found at {manifest_path}", file=sys.stderr)
        return 2
    manifest = load_split_manifest(manifest_path)
    verify_split_disjointness(manifest)

    run_id = args.run_id or time.strftime("dl_cpu_unetmini_ds01_s42_%Y%m%dT%H%M%S")
    cfg = replace(
        TrainingConfig(),
        experiment_id=run_id,
        base_channels=int(args.base_channels),
        crop_size=int(args.crop_size),
        batch_size=int(args.batch_size),
        epochs=int(args.epochs),
        early_stopping_patience=int(args.patience),
        warmup_epochs=2,
        seed=int(args.seed),
        num_workers=0,
    )
    seed_everything(cfg.seed, deterministic=cfg.deterministic)
    _, device_info = resolve_device("cpu")

    train_ds = StarHeatmapDataset(
        manifest_path, data_dir, split="train", crop_size=cfg.crop_size,
        augment=True, sigma_px=cfg.sigma_px, in_channels=cfg.in_channels, seed=cfg.seed,
    )
    val_ds = StarHeatmapDataset(
        manifest_path, data_dir, split="val", crop_size=None,
        augment=False, sigma_px=cfg.sigma_px, in_channels=cfg.in_channels, seed=cfg.seed,
    )
    gen = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(
        _RepeatedCrops(train_ds, args.repeats), batch_size=cfg.batch_size,
        shuffle=True, num_workers=0, pin_memory=False, generator=gen,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    model = build_model(
        cfg.model_name,
        {"in_channels": cfg.in_channels, "base_channels": cfg.base_channels},
    )
    runs_dir = PROJECT_ROOT / "outputs" / "runs"
    am = RunArtifactManager(runs_dir, run_id, create=True)
    am.write_json_atomic(
        "run_context.json",
        {
            "script": "scripts/train_dl_detector.py",
            "args": vars(args),
            "dataset_version": cfg.dataset_version,
            "train_ids": [s["image_id"] for s in train_ds.samples],
            "val_ids": [s["image_id"] for s in val_ds.samples],
            "test_split_used": False,
            "env": collect_env_snapshot(PROJECT_ROOT),
        },
    )
    print(f"run_id={run_id} train={len(train_ds)}x{args.repeats} val={len(val_ds)}", flush=True)
    t0 = time.perf_counter()
    result = run_training(model, train_loader, val_loader, cfg, am, device_info)
    elapsed = time.perf_counter() - t0
    summary = {k: v for k, v in result.items() if k != "history"}
    summary["wall_time_sec"] = round(elapsed, 1)
    am.write_json_atomic("metrics/training_summary.json", summary)
    am.write_checksums(include_trainstate=False)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
