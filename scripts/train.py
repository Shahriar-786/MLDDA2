"""CLI script to train NILM models (Seq2Point 1D-CNN, CNN-BiGRU, Transformer) on REFIT data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nilm.config import DEFAULT_APPLIANCES, load_config
from nilm.data.dataset import NILMWindowDataset
from nilm.data.preprocessing import prepare_appliance_splits
from nilm.models import MODEL_NAMES, build_model, count_parameters
from nilm.training.trainer import seed_everything, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PyTorch NILM models on REFIT dataset.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-dir", type=str, default=None, help="Override data.data_dir.")
    parser.add_argument(
        "--appliances",
        type=str,
        nargs="+",
        default=None,
        help=f"Subset of appliances to train. Default: {DEFAULT_APPLIANCES}",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=None,
        choices=MODEL_NAMES,
        help=f"Subset of models to train. Default: {MODEL_NAMES}",
    )
    parser.add_argument("--split-mode", type=str, choices=["cross_house", "chronological"], default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--train-stride", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.data_dir is not None:
        cfg.data.data_dir = args.data_dir
    if args.split_mode is not None:
        cfg.data.split_mode = args.split_mode
    if args.epochs is not None:
        cfg.training.epochs = args.epochs
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.train_stride is not None:
        cfg.data.train_stride = args.train_stride
    if args.output_dir is not None:
        cfg.artifacts_dir = args.output_dir

    appliances = args.appliances or list(cfg.appliances.keys())
    models_to_train = args.models or MODEL_NAMES
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device} | split_mode: {cfg.data.split_mode} | data_dir: {cfg.data.data_dir}")

    for app_name in appliances:
        if app_name not in cfg.appliances:
            raise ValueError(f"Appliance '{app_name}' not configured in {args.config}.")

        print(f"\n=== Preparing splits for appliance: {app_name} ===")
        splits = prepare_appliance_splits(app_name, cfg.appliances[app_name], cfg.data)

        train_ds = NILMWindowDataset(
            splits.train_segments, window_size=cfg.data.window_size, stride=cfg.data.train_stride
        )
        val_ds = NILMWindowDataset(
            splits.val_segments, window_size=cfg.data.window_size, stride=max(cfg.data.train_stride, 5)
        )
        print(
            f"  Windows -> train: {len(train_ds):,}, val: {len(val_ds):,} "
            f"(agg_mean={splits.stats.agg_mean:.1f}W, agg_std={splits.stats.agg_std:.1f}W)"
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.training.batch_size,
            shuffle=True,
            num_workers=cfg.training.num_workers,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.training.batch_size * 2,
            shuffle=False,
            num_workers=cfg.training.num_workers,
            pin_memory=(device.type == "cuda"),
        )

        for model_name in models_to_train:
            seed_everything(cfg.seed)
            model = build_model(
                model_name=model_name,
                window_size=cfg.data.window_size,
                model_kwargs=cfg.models.get(model_name, {}),
            )
            print(f"\n--- Training {model_name} ({count_parameters(model):,} params) on {app_name} ---")
            result = train_model(
                model=model,
                model_name=model_name,
                train_loader=train_loader,
                val_loader=val_loader,
                stats=splits.stats,
                train_cfg=cfg.training,
                output_dir=cfg.artifacts_dir,
                device=device,
            )
            print(
                f"  Saved best checkpoint -> {result.checkpoint_path} "
                f"(best val MAE: {result.best_val_mae_watts:.2f}W, {result.elapsed_sec:.1f}s)"
            )


if __name__ == "__main__":
    main()
