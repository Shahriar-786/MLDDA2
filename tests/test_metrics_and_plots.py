"""Tests for NILM evaluation metrics (MAE, RMSE, SAE, ON/OFF F1) and Step 5 report plots."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nilm.evaluation.fault_detection import analyze_appliance_health, inject_demo_fault
from nilm.evaluation.metrics import compute_nilm_metrics
from nilm.visualization.plots import (
    plot_daily_energy_breakdown,
    plot_disaggregation_overlay,
    plot_model_comparison_bars,
    plot_training_curves,
)


def test_compute_nilm_metrics_perfect_and_imperfect() -> None:
    y_true = np.array([0.0, 0.0, 2000.0, 2000.0, 0.0, 0.0], dtype=np.float32)
    perfect = compute_nilm_metrics(y_true, y_true, on_threshold=500.0, sample_period_sec=8)
    assert perfect.mae_watts == 0.0
    assert perfect.rmse_watts == 0.0
    assert perfect.sae == 0.0
    assert perfect.f1_score == 1.0
    assert np.isclose(perfect.actual_kwh, 4000.0 * 8.0 / 3_600_000.0)

    # Missed one ON sample and predicted 1800W on the other
    y_pred = np.array([0.0, 0.0, 1800.0, 0.0, 0.0, 0.0], dtype=np.float32)
    imperfect = compute_nilm_metrics(
        y_true, y_pred, on_threshold=500.0, sample_period_sec=8, appliance="kettle", model_name="seq2point_cnn"
    )
    assert np.isclose(imperfect.mae_watts, (200.0 + 2000.0) / 6.0)
    assert np.isclose(imperfect.precision, 1.0)
    assert np.isclose(imperfect.recall, 0.5)
    assert np.isclose(imperfect.f1_score, 2.0 / 3.0)
    assert np.isclose(imperfect.sae, abs(1800.0 - 4000.0) / 4000.0)


def test_all_four_report_plots_render_and_save(tmp_path: Path) -> None:
    # 1. Training curves
    histories = {
        "seq2point_cnn": {"epoch": [1, 2, 3], "train_loss": [0.5, 0.3, 0.2], "val_loss": [0.55, 0.35, 0.25], "val_mae_watts": [45.0, 30.0, 22.0]},
        "cnn_bigru": {"epoch": [1, 2, 3], "train_loss": [0.48, 0.28, 0.18], "val_loss": [0.50, 0.31, 0.21], "val_mae_watts": [40.0, 25.0, 18.0]},
        "transformer": {"epoch": [1, 2, 3], "train_loss": [0.46, 0.25, 0.16], "val_loss": [0.49, 0.29, 0.19], "val_mae_watts": [38.0, 24.0, 16.0]},
    }
    p1 = tmp_path / "loss.png"
    fig1 = plot_training_curves(histories, appliance="kettle", save_path=p1)
    plt.close(fig1)
    assert p1.exists() and p1.stat().st_size > 1000

    # 2. Disaggregation overlay
    n = 600
    ts = pd.date_range("2014-03-01", periods=n, freq="8s").to_numpy(dtype="datetime64[s]")
    agg = np.full(n, 300.0, dtype=np.float32)
    kettle_act = np.zeros(n, dtype=np.float32)
    kettle_act[100:125] = 2100.0
    kettle_pred = np.zeros(n, dtype=np.float32)
    kettle_pred[101:124] = 1980.0
    agg += kettle_act

    p2 = tmp_path / "overlay.png"
    fig2 = plot_disaggregation_overlay(
        timestamps=ts,
        aggregate_watts=agg,
        appliance_timelines={"kettle": {"actual": kettle_act, "predicted": kettle_pred}},
        model_label="Transformer",
        hours=1.0,
        save_path=p2,
    )
    plt.close(fig2)
    assert p2.exists() and p2.stat().st_size > 1000

    # 3. Model comparison bars + 4. Daily energy breakdown
    metrics = []
    for m_name, mae_scale in [("seq2point_cnn", 1.0), ("cnn_bigru", 0.85), ("transformer", 0.78)]:
        for app in ["kettle", "fridge"]:
            metrics.append(
                compute_nilm_metrics(
                    kettle_act,
                    kettle_pred * (1.0 - 0.05 * mae_scale),
                    on_threshold=500.0,
                    appliance=app,
                    model_name=m_name,
                )
            )
    p3 = tmp_path / "bars.png"
    fig3 = plot_model_comparison_bars(metrics, save_path=p3)
    plt.close(fig3)
    assert p3.exists() and p3.stat().st_size > 1000

    p4 = tmp_path / "energy.png"
    fig4 = plot_daily_energy_breakdown(
        [m for m in metrics if m.model_name == "transformer"],
        model_label="Transformer",
        save_path=p4,
    )
    plt.close(fig4)
    assert p4.exists() and p4.stat().st_size > 1000


def test_fault_detection_healthy_and_injected_faults() -> None:
    n = 10800  # 24 hours at 8s
    fridge = np.zeros(n, dtype=np.float32)
    # Normal 120W fridge cycles (15 min ON every 45 min)
    for start in range(0, n, 337):
        fridge[start : min(n, start + 112)] = 120.0

    kettle = np.zeros(n, dtype=np.float32)
    # Two normal 3-min boils (~2100W)
    kettle[1000:1022] = 2100.0
    kettle[5000:5022] = 2100.0

    healthy_preds = {"fridge": fridge, "kettle": kettle}
    alerts_healthy = {a.appliance: a for a in analyze_appliance_health(healthy_preds, sample_period_sec=8)}
    assert alerts_healthy["fridge"].status == "Healthy"
    assert alerts_healthy["kettle"].status == "Healthy"

    # Faulty fridge scenario
    faulty_fridge_preds = inject_demo_fault(
        healthy_preds,
        "Faulty Fridge (Broken Door Seal — 95 min Continuous + 255W)",
        sample_period_sec=8,
    )
    alerts_fridge = {a.appliance: a for a in analyze_appliance_health(faulty_fridge_preds, sample_period_sec=8)}
    assert alerts_fridge["fridge"].status == "Fault Detected"
    assert alerts_fridge["fridge"].extra_daily_kwh > 0.0

    # Faulty kettle scenario
    faulty_kettle_preds = inject_demo_fault(
        healthy_preds,
        "Faulty Kettle (Stuck Thermostat — 11 min Boil)",
        sample_period_sec=8,
    )
    alerts_kettle = {a.appliance: a for a in analyze_appliance_health(faulty_kettle_preds, sample_period_sec=8)}
    assert alerts_kettle["kettle"].status == "Fault Detected"
