"""Step 4: Core NILM evaluation metrics — MAE, RMSE, SAE (Energy), and ON/OFF F1-Score."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

import numpy as np


@dataclass
class NILMMetrics:
    """Wattage accuracy, energy aggregation accuracy, and ON/OFF event detection metrics."""

    appliance: str
    model_name: str
    mae_watts: float
    rmse_watts: float
    sae: float
    f1_score: float
    precision: float
    recall: float
    actual_kwh: float
    predicted_kwh: float
    num_samples: int

    def to_dict(self) -> Dict[str, float | int | str]:
        return asdict(self)


def compute_nilm_metrics(
    y_true_watts: np.ndarray,
    y_pred_watts: np.ndarray,
    on_threshold: float,
    sample_period_sec: int = 8,
    appliance: str = "",
    model_name: str = "",
) -> NILMMetrics:
    """Compute MAE (W), RMSE (W), SAE, ON/OFF F1/Precision/Recall, and kWh energy totals.

    Args:
        y_true_watts: Ground-truth appliance power series in Watts.
        y_pred_watts: Predicted appliance power series in Watts.
        on_threshold: Wattage threshold defining binary ON state.
        sample_period_sec: Sampling interval in seconds (8s for REFIT).
        appliance: Appliance name for metadata.
        model_name: Model name for metadata.
    """
    y_true = np.asarray(y_true_watts, dtype=np.float64).ravel()
    y_pred = np.clip(np.asarray(y_pred_watts, dtype=np.float64).ravel(), 0.0, None)

    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError(
            f"y_true ({y_true.shape}) and y_pred ({y_pred.shape}) must be non-empty and match."
        )

    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))

    # Energy in kWh: sum(Watts * dt_sec) / 3,600,000
    sec_to_kwh = sample_period_sec / 3_600_000.0
    actual_kwh = float(np.sum(y_true) * sec_to_kwh)
    predicted_kwh = float(np.sum(y_pred) * sec_to_kwh)

    # Signal Aggregate Error: |E_hat - E| / E
    if actual_kwh > 1e-9:
        sae = float(abs(predicted_kwh - actual_kwh) / actual_kwh)
    else:
        sae = 0.0 if predicted_kwh <= 1e-9 else float("inf")

    # Binary ON/OFF classification metrics
    true_on = y_true >= on_threshold
    pred_on = y_pred >= on_threshold

    tp = int(np.sum(true_on & pred_on))
    fp = int(np.sum(~true_on & pred_on))
    fn = int(np.sum(true_on & ~pred_on))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    return NILMMetrics(
        appliance=appliance,
        model_name=model_name,
        mae_watts=mae,
        rmse_watts=rmse,
        sae=sae,
        f1_score=f1,
        precision=precision,
        recall=recall,
        actual_kwh=actual_kwh,
        predicted_kwh=predicted_kwh,
        num_samples=int(y_true.size),
    )
