"""Full-timeline sliding-window inference for Seq2Point and Seq2Seq NILM models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nilm.data.preprocessing import HouseSegment, NormalizationStats


@dataclass
class TimelinePrediction:
    """Reconstructed continuous timeline for evaluation and visualization."""

    timestamps: np.ndarray
    aggregate_watts: np.ndarray
    actual_watts: np.ndarray
    predicted_watts: np.ndarray


@dataclass
class ApplianceEvent:
    """Detected ON/OFF appliance run extracted from disaggregated power."""

    appliance: str
    start_time: str
    end_time: str
    duration_min: float
    peak_watts: float
    energy_wh: float


def _apply_gate(
    power_pred: torch.Tensor, on_logits: torch.Tensor, loss_type: str, use_gate: bool
) -> torch.Tensor:
    if loss_type == "dual" and use_gate:
        return F.relu(power_pred) * torch.sigmoid(on_logits)
    return power_pred


@torch.no_grad()
def predict_segment(
    model: nn.Module,
    segment: HouseSegment,
    stats: NormalizationStats,
    window_size: int = 299,
    seq2seq_stride: int = 32,
    batch_size: int = 256,
    loss_type: str = "dual",
    use_gate: bool = True,
    device: torch.device | None = None,
) -> np.ndarray:
    """Run sliding-window inference over a contiguous HouseSegment and return Watts array.

    - Seq2Point models pad both edges by W // 2 so every timestep is predicted at a midpoint.
    - Seq2Seq models use overlapping windows (stride = seq2seq_stride) and average overlapping
      predictions for smooth, artifact-free timelines.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    model.eval()
    output_mode = getattr(model, "output_mode", "seq2seq")

    x_norm = (
        segment.aggregate_norm
        if segment.aggregate_norm is not None
        else stats.normalize_aggregate(segment.aggregate_watts)
    )
    n = len(x_norm)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    if output_mode == "seq2point":
        pad_left = window_size // 2
        pad_right = window_size - 1 - pad_left
        padded = np.pad(x_norm, (pad_left, pad_right), mode="edge")
        preds_norm = np.zeros(n, dtype=np.float32)

        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            batch_windows = np.stack(
                [padded[i : i + window_size] for i in range(start, end)], axis=0
            )
            x_tensor = torch.from_numpy(batch_windows).unsqueeze(1).to(device)
            power_pred, on_logits = model(x_tensor)
            out = _apply_gate(power_pred, on_logits, loss_type, use_gate)
            preds_norm[start:end] = out.float().cpu().numpy()

        return stats.denormalize_target(preds_norm)

    # Seq2Seq overlap-averaging reconstruction
    if n < window_size:
        padded = np.pad(x_norm, (0, window_size - n), mode="edge")
        x_tensor = torch.from_numpy(padded).unsqueeze(0).unsqueeze(0).to(device)
        power_pred, on_logits = model(x_tensor)
        out = _apply_gate(power_pred, on_logits, loss_type, use_gate).squeeze(0).float().cpu().numpy()
        return stats.denormalize_target(out[:n])

    starts = list(range(0, n - window_size + 1, max(1, seq2seq_stride)))
    if starts[-1] != n - window_size:
        starts.append(n - window_size)

    acc_sum = np.zeros(n, dtype=np.float64)
    acc_cnt = np.zeros(n, dtype=np.float64)

    for b in range(0, len(starts), batch_size):
        batch_starts = starts[b : b + batch_size]
        batch_windows = np.stack(
            [x_norm[s : s + window_size] for s in batch_starts], axis=0
        )
        x_tensor = torch.from_numpy(batch_windows).unsqueeze(1).to(device)
        power_pred, on_logits = model(x_tensor)
        out = _apply_gate(power_pred, on_logits, loss_type, use_gate).float().cpu().numpy()
        for s, seq_pred in zip(batch_starts, out):
            acc_sum[s : s + window_size] += seq_pred
            acc_cnt[s : s + window_size] += 1.0

    preds_norm = (acc_sum / np.maximum(acc_cnt, 1.0)).astype(np.float32)
    return stats.denormalize_target(preds_norm)


def predict_segments(
    model: nn.Module,
    segments: Sequence[HouseSegment],
    stats: NormalizationStats,
    window_size: int = 299,
    seq2seq_stride: int = 32,
    batch_size: int = 256,
    loss_type: str = "dual",
    use_gate: bool = True,
    device: torch.device | None = None,
) -> TimelinePrediction:
    """Run inference over multiple segments and concatenate into one aligned evaluation timeline."""
    ts_list: List[np.ndarray] = []
    agg_list: List[np.ndarray] = []
    act_list: List[np.ndarray] = []
    pred_list: List[np.ndarray] = []

    for seg in segments:
        pred_w = predict_segment(
            model=model,
            segment=seg,
            stats=stats,
            window_size=window_size,
            seq2seq_stride=seq2seq_stride,
            batch_size=batch_size,
            loss_type=loss_type,
            use_gate=use_gate,
            device=device,
        )
        ts_list.append(seg.timestamps)
        agg_list.append(seg.aggregate_watts)
        act_list.append(seg.target_watts)
        pred_list.append(pred_w)

    return TimelinePrediction(
        timestamps=np.concatenate(ts_list),
        aggregate_watts=np.concatenate(agg_list),
        actual_watts=np.concatenate(act_list),
        predicted_watts=np.concatenate(pred_list),
    )


def extract_on_off_events(
    timestamps: np.ndarray,
    power_watts: np.ndarray,
    appliance: str,
    on_threshold: float,
    sample_period_sec: int = 8,
    min_duration_sec: int = 16,
) -> List[ApplianceEvent]:
    """Extract contiguous ON/OFF appliance events from a predicted power timeline."""
    is_on = np.asarray(power_watts) >= on_threshold
    if not is_on.any():
        return []

    padded = np.concatenate(([False], is_on, [False]))
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])

    events: List[ApplianceEvent] = []
    for s, e in zip(starts, ends):
        dur_sec = (e - s) * sample_period_sec
        if dur_sec < min_duration_sec:
            continue
        seg_power = power_watts[s:e]
        energy_wh = float(np.sum(seg_power) * sample_period_sec / 3600.0)
        events.append(
            ApplianceEvent(
                appliance=appliance,
                start_time=str(timestamps[s]),
                end_time=str(timestamps[e - 1]),
                duration_min=round(dur_sec / 60.0, 2),
                peak_watts=round(float(np.max(seg_power)), 1),
                energy_wh=round(energy_wh, 2),
            )
        )
    return events
