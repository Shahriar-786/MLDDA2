"""Step 5: Publication-ready visualizations for NILM model comparison and disaggregation reports.

Implements all four core plots:
1. Training & Validation Loss Curves (comparing Seq2Point 1D-CNN, CNN-BiGRU, Transformer)
2. Disaggregation Overlay Plot (6h/24h timeline: gray Aggregate on top + Actual vs Predicted per appliance)
3. Model Comparison Bar Chart (MAE and ON/OFF F1-Score per appliance across all 3 models)
4. Daily Energy Breakdown Chart (Actual vs Predicted kWh share per appliance)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Sequence

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nilm.evaluation.metrics import NILMMetrics

MODEL_COLORS: Dict[str, str] = {
    "seq2point_cnn": "#2563EB",
    "cnn_bigru": "#D97706",
    "transformer": "#059669",
}

MODEL_LABELS: Dict[str, str] = {
    "seq2point_cnn": "Seq2Point 1D-CNN",
    "cnn_bigru": "CNN-BiGRU",
    "transformer": "Transformer (BERT4NILM)",
}

APPLIANCE_COLORS: Dict[str, str] = {
    "kettle": "#EF4444",
    "microwave": "#F59E0B",
    "fridge": "#3B82F6",
    "washing_machine": "#8B5CF6",
    "dishwasher": "#10B981",
}


def _save_or_return(fig: plt.Figure, save_path: str | Path | None) -> plt.Figure:
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_training_curves(
    histories_by_model: Mapping[str, Mapping[str, Sequence[float]]],
    appliance: str,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot Training/Validation Loss and Validation MAE (W) curves across all 3 architectures."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax_loss, ax_mae = axes

    for model_name, hist in histories_by_model.items():
        epochs = hist["epoch"]
        color = MODEL_COLORS.get(model_name, "#374151")
        label = MODEL_LABELS.get(model_name, model_name)

        ax_loss.plot(epochs, hist["train_loss"], color=color, linestyle="-", linewidth=1.8, label=f"{label} (Train)")
        ax_loss.plot(epochs, hist["val_loss"], color=color, linestyle="--", linewidth=1.8, label=f"{label} (Val)")
        ax_mae.plot(epochs, hist["val_mae_watts"], color=color, marker="o", markersize=3.5, linewidth=2.0, label=label)

    ax_loss.set_title(f"{appliance.replace('_', ' ').title()} — Train vs. Validation Loss", fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(fontsize=8.5, ncol=2)

    ax_mae.set_title(f"{appliance.replace('_', ' ').title()} — Validation MAE (Watts)", fontweight="bold")
    ax_mae.set_xlabel("Epoch")
    ax_mae.set_ylabel("MAE (W)")
    ax_mae.grid(True, alpha=0.3)
    ax_mae.legend(fontsize=9)

    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_disaggregation_overlay(
    timestamps: np.ndarray,
    aggregate_watts: np.ndarray,
    appliance_timelines: Mapping[str, Mapping[str, np.ndarray]],
    model_label: str = "Best Model",
    hours: float = 24.0,
    start_index: int = 0,
    sample_period_sec: int = 8,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot a 6h/24h disaggregation overlay: gray Aggregate on top, Actual (solid) vs Predicted (dashed) below.

    Args:
        timestamps: 1D array of datetime64 timestamps.
        aggregate_watts: 1D array of main-meter aggregate power (Watts).
        appliance_timelines: Mapping appliance_name -> {"actual": ndarray, "predicted": ndarray}.
        model_label: Title suffix indicating which architecture produced the predictions.
        hours: Duration window in hours (e.g., 6.0 or 24.0).
        start_index: Starting sample index inside the timeline.
        sample_period_sec: Sampling period in seconds (8s for REFIT).
        save_path: Optional output image path.
    """
    n_steps = int(hours * 3600 / sample_period_sec)
    end_index = min(len(timestamps), start_index + n_steps)
    sl = slice(start_index, end_index)

    ts = pd.to_datetime(timestamps[sl])
    agg = aggregate_watts[sl]
    appliances = list(appliance_timelines.keys())

    n_rows = 1 + len(appliances)
    fig, axes = plt.subplots(n_rows, 1, figsize=(14, 2.35 * n_rows), sharex=True)
    if n_rows == 1:
        axes = [axes]

    # Top subplot: Aggregate main-meter power in gray
    axes[0].fill_between(ts, 0, agg, color="#9CA3AF", alpha=0.35)
    axes[0].plot(ts, agg, color="#4B5563", linewidth=1.1, label="Aggregate Main Meter")
    axes[0].set_ylabel("Watts")
    axes[0].set_title(
        f"{int(hours)}-Hour Energy Disaggregation Overlay — {model_label}",
        fontsize=12.5,
        fontweight="bold",
    )
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(True, alpha=0.25)

    # Appliance subplots: Actual (solid) vs Predicted (dashed)
    for ax, app_name in zip(axes[1:], appliances):
        actual = appliance_timelines[app_name]["actual"][sl]
        predicted = appliance_timelines[app_name]["predicted"][sl]
        color = APPLIANCE_COLORS.get(app_name, "#2563EB")
        pretty = app_name.replace("_", " ").title()

        ax.plot(ts, actual, color=color, linewidth=1.6, linestyle="-", label=f"{pretty} Actual")
        ax.plot(
            ts,
            predicted,
            color="#111827",
            linewidth=1.4,
            linestyle="--",
            alpha=0.9,
            label=f"{pretty} Predicted",
        )
        ax.set_ylabel("Watts")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Time")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_model_comparison_bars(
    metrics_list: Sequence[NILMMetrics],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot grouped bar charts of MAE (W) and ON/OFF F1-Score per appliance across all 3 models."""
    df = pd.DataFrame([m.to_dict() for m in metrics_list])
    appliances = list(dict.fromkeys(df["appliance"].tolist()))
    models = list(dict.fromkeys(df["model_name"].tolist()))

    x = np.arange(len(appliances))
    width = 0.78 / max(1, len(models))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    ax_mae, ax_f1 = axes

    for i, model_name in enumerate(models):
        offset = (i - (len(models) - 1) / 2.0) * width
        sub = df[df["model_name"] == model_name].set_index("appliance")
        mae_vals = [float(sub.loc[a, "mae_watts"]) if a in sub.index else 0.0 for a in appliances]
        f1_vals = [float(sub.loc[a, "f1_score"]) if a in sub.index else 0.0 for a in appliances]

        color = MODEL_COLORS.get(model_name, "#374151")
        label = MODEL_LABELS.get(model_name, model_name)

        bars_mae = ax_mae.bar(x + offset, mae_vals, width=width, color=color, label=label, edgecolor="white")
        bars_f1 = ax_f1.bar(x + offset, f1_vals, width=width, color=color, label=label, edgecolor="white")

        for bar in bars_mae:
            h = bar.get_height()
            ax_mae.text(
                bar.get_x() + bar.get_width() / 2,
                h + max(mae_vals, default=1.0) * 0.015,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        for bar in bars_f1:
            h = bar.get_height()
            ax_f1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    pretty_apps = [a.replace("_", "\n").title() for a in appliances]

    ax_mae.set_title("Test MAE per Appliance (Lower is Better)", fontweight="bold")
    ax_mae.set_xticks(x)
    ax_mae.set_xticklabels(pretty_apps)
    ax_mae.set_ylabel("MAE (Watts)")
    ax_mae.grid(True, axis="y", alpha=0.3)
    ax_mae.legend(fontsize=9)

    ax_f1.set_title("Test ON/OFF F1-Score per Appliance (Higher is Better)", fontweight="bold")
    ax_f1.set_xticks(x)
    ax_f1.set_xticklabels(pretty_apps)
    ax_f1.set_ylabel("F1-Score")
    ax_f1.set_ylim(0.0, 1.12)
    ax_f1.grid(True, axis="y", alpha=0.3)
    ax_f1.legend(fontsize=9)

    fig.tight_layout()
    return _save_or_return(fig, save_path)


def plot_daily_energy_breakdown(
    metrics_for_model: Sequence[NILMMetrics],
    model_label: str = "Best Model",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot Actual vs Predicted energy breakdown (stacked % share + total kWh comparison)."""
    appliances = [m.appliance for m in metrics_for_model]
    actual_kwh = np.array([m.actual_kwh for m in metrics_for_model], dtype=np.float64)
    pred_kwh = np.array([m.predicted_kwh for m in metrics_for_model], dtype=np.float64)

    actual_pct = 100.0 * actual_kwh / max(np.sum(actual_kwh), 1e-9)
    pred_pct = 100.0 * pred_kwh / max(np.sum(pred_kwh), 1e-9)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    ax_stack, ax_kwh = axes

    # Panel 1: 100% Stacked Percentage Share (Actual vs Predicted)
    categories = ["Actual", f"Predicted\n({model_label})"]
    bottom_act = 0.0
    bottom_pred = 0.0
    for idx, app in enumerate(appliances):
        color = APPLIANCE_COLORS.get(app, "#6B7280")
        pretty = app.replace("_", " ").title()
        ax_stack.bar(0, actual_pct[idx], bottom=bottom_act, width=0.45, color=color, edgecolor="white", label=pretty)
        ax_stack.bar(1, pred_pct[idx], bottom=bottom_pred, width=0.45, color=color, edgecolor="white")
        if actual_pct[idx] >= 6.0:
            ax_stack.text(0, bottom_act + actual_pct[idx] / 2, f"{actual_pct[idx]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        if pred_pct[idx] >= 6.0:
            ax_stack.text(1, bottom_pred + pred_pct[idx] / 2, f"{pred_pct[idx]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        bottom_act += actual_pct[idx]
        bottom_pred += pred_pct[idx]

    ax_stack.set_xticks([0, 1])
    ax_stack.set_xticklabels(categories)
    ax_stack.set_ylabel("Energy Share (%)")
    ax_stack.set_ylim(0, 105)
    ax_stack.set_title("Disaggregated Energy Share (%)", fontweight="bold")
    ax_stack.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8.5)

    # Panel 2: Direct Actual vs Predicted kWh per appliance
    x = np.arange(len(appliances))
    w = 0.36
    ax_kwh.bar(x - w / 2, actual_kwh, width=w, color="#1F2937", label="Actual kWh")
    ax_kwh.bar(x + w / 2, pred_kwh, width=w, color="#059669", label="Predicted kWh")
    ax_kwh.set_xticks(x)
    ax_kwh.set_xticklabels([a.replace("_", "\n").title() for a in appliances])
    ax_kwh.set_ylabel("Energy (kWh)")
    ax_kwh.set_title(f"Actual vs. Predicted Energy (kWh) — {model_label}", fontweight="bold")
    ax_kwh.grid(True, axis="y", alpha=0.3)
    ax_kwh.legend(fontsize=9)

    fig.tight_layout()
    return _save_or_return(fig, save_path)
