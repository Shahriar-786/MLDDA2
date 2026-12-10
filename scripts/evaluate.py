"""CLI script to evaluate trained NILM checkpoints on test data and generate all Step 5 report plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nilm.config import load_config
from nilm.data.preprocessing import NormalizationStats, prepare_appliance_splits
from nilm.evaluation.inference import extract_on_off_events, predict_segments
from nilm.evaluation.metrics import NILMMetrics, compute_nilm_metrics
from nilm.models import MODEL_DISPLAY_NAMES, MODEL_NAMES, build_model
from nilm.visualization.plots import (
    plot_daily_energy_breakdown,
    plot_disaggregation_overlay,
    plot_model_comparison_bars,
    plot_training_curves,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained NILM models and generate report figures.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--artifacts-dir", type=str, default=None)
    parser.add_argument("--appliances", type=str, nargs="+", default=None)
    parser.add_argument("--models", type=str, nargs="+", default=None, choices=MODEL_NAMES)
    parser.add_argument("--split-mode", type=str, choices=["cross_house", "chronological"], default=None)
    parser.add_argument("--overlay-hours", type=float, default=24.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.data_dir is not None:
        cfg.data.data_dir = args.data_dir
    if args.artifacts_dir is not None:
        cfg.artifacts_dir = args.artifacts_dir
    if args.split_mode is not None:
        cfg.data.split_mode = args.split_mode

    appliances = args.appliances or list(cfg.appliances.keys())
    models_to_eval = args.models or MODEL_NAMES
    artifacts_root = Path(cfg.artifacts_dir)
    figures_dir = artifacts_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_metrics: List[NILMMetrics] = []
    # Store predicted timelines per model so we can generate a clean multi-appliance overlay
    timelines_by_model: Dict[str, Dict[str, Dict[str, object]]] = {m: {} for m in models_to_eval}
    shared_ts = None
    shared_agg = None

    for app_name in appliances:
        splits = prepare_appliance_splits(app_name, cfg.appliances[app_name], cfg.data)
        histories_for_app: Dict[str, Dict] = {}

        for model_name in models_to_eval:
            run_dir = artifacts_root / app_name / model_name
            ckpt_path = run_dir / "best.pt"
            stats_path = run_dir / "norm_stats.json"
            hist_path = run_dir / "history.json"

            if not ckpt_path.exists():
                print(f"[WARN] Missing checkpoint {ckpt_path}, skipping.")
                continue

            if hist_path.exists():
                with hist_path.open("r", encoding="utf-8") as f:
                    histories_for_app[model_name] = json.load(f)

            stats = NormalizationStats.load(stats_path) if stats_path.exists() else splits.stats
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

            model = build_model(
                model_name=model_name,
                window_size=cfg.data.window_size,
                model_kwargs=cfg.models.get(model_name, {}),
            )
            model.load_state_dict(ckpt["model_state_dict"])

            timeline = predict_segments(
                model=model,
                segments=splits.test_segments,
                stats=stats,
                window_size=cfg.data.window_size,
                seq2seq_stride=cfg.data.seq2seq_eval_stride,
                batch_size=max(64, cfg.training.batch_size),
                loss_type=ckpt.get("loss_type", cfg.training.loss_type),
                use_gate=ckpt.get("use_gate", cfg.training.use_gate),
                device=device,
            )

            metrics = compute_nilm_metrics(
                y_true_watts=timeline.actual_watts,
                y_pred_watts=timeline.predicted_watts,
                on_threshold=cfg.appliances[app_name].on_threshold,
                sample_period_sec=cfg.data.sample_period_sec,
                appliance=app_name,
                model_name=model_name,
            )
            all_metrics.append(metrics)

            events = extract_on_off_events(
                timestamps=timeline.timestamps,
                power_watts=timeline.predicted_watts,
                appliance=app_name,
                on_threshold=cfg.appliances[app_name].on_threshold,
                sample_period_sec=cfg.data.sample_period_sec,
                min_duration_sec=cfg.appliances[app_name].min_on_duration_sec,
            )

            print(
                f"[{app_name:15s} | {model_name:13s}] "
                f"MAE: {metrics.mae_watts:6.2f}W | RMSE: {metrics.rmse_watts:6.2f}W | "
                f"SAE: {metrics.sae:5.3f} | F1: {metrics.f1_score:5.3f} | "
                f"kWh: {metrics.predicted_kwh:.2f}/{metrics.actual_kwh:.2f} | "
                f"Events: {len(events)}"
            )

            if shared_ts is None or len(timeline.timestamps) < len(shared_ts):
                shared_ts = timeline.timestamps
                shared_agg = timeline.aggregate_watts

            timelines_by_model[model_name][app_name] = {
                "actual": timeline.actual_watts,
                "predicted": timeline.predicted_watts,
            }

        # Plot 1: Training & Validation Loss Curves per appliance comparing all 3 models
        if histories_for_app:
            fig = plot_training_curves(
                histories_by_model=histories_for_app,
                appliance=app_name,
                save_path=figures_dir / f"loss_curves_{app_name}.png",
            )
            plt.close(fig)

    if not all_metrics:
        print("No checkpoints were evaluated. Run scripts/train.py first.")
        return

    # Save metrics summary CSV & JSON
    metrics_df = pd.DataFrame([m.to_dict() for m in all_metrics])
    metrics_csv = artifacts_root / "metrics_summary.csv"
    metrics_df.to_csv(metrics_csv, index=False)
    print(f"\nSaved metrics table -> {metrics_csv}")

    # Plot 3: Model Comparison Bar Chart (MAE & ON/OFF F1 across all models & appliances)
    fig_bars = plot_model_comparison_bars(
        metrics_list=all_metrics,
        save_path=figures_dir / "model_comparison_mae_f1.png",
    )
    plt.close(fig_bars)

    # Identify overall best model by lowest average MAE across appliances
    avg_mae_by_model = metrics_df.groupby("model_name")["mae_watts"].mean()
    best_model = str(avg_mae_by_model.idxmin())
    best_label = MODEL_DISPLAY_NAMES.get(best_model, best_model)

    # Plot 2: Disaggregation Overlay Plot (6h/24h timeline) for each evaluated model
    if shared_ts is not None and shared_agg is not None:
        for model_name in models_to_eval:
            if not timelines_by_model[model_name]:
                continue
            aligned_apps = {
                app: {
                    "actual": data["actual"][: len(shared_ts)],
                    "predicted": data["predicted"][: len(shared_ts)],
                }
                for app, data in timelines_by_model[model_name].items()
            }
            fig_overlay = plot_disaggregation_overlay(
                timestamps=shared_ts,
                aggregate_watts=shared_agg,
                appliance_timelines=aligned_apps,
                model_label=MODEL_DISPLAY_NAMES.get(model_name, model_name),
                hours=args.overlay_hours,
                sample_period_sec=cfg.data.sample_period_sec,
                save_path=figures_dir / f"disaggregation_overlay_{model_name}.png",
            )
            plt.close(fig_overlay)

    # Plot 4: Daily Energy Breakdown Chart for best model
    best_metrics = [m for m in all_metrics if m.model_name == best_model]
    if best_metrics:
        fig_energy = plot_daily_energy_breakdown(
            metrics_for_model=best_metrics,
            model_label=best_label,
            save_path=figures_dir / f"energy_breakdown_{best_model}.png",
        )
        plt.close(fig_energy)

    print(f"Saved all Step 5 report figures -> {figures_dir}")
    print(f"Best overall model by mean MAE: {best_label} ({avg_mae_by_model[best_model]:.2f}W)")


if __name__ == "__main__":
    main()
