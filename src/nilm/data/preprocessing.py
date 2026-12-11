"""Step 1 & 2: REFIT loading, uniform resampling, dropout/glitch cleaning, splitting, and normalization."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

from nilm.config import ApplianceSpec, DataConfig, REFIT_HOUSE_APPLIANCES


@dataclass
class NormalizationStats:
    """Train-only normalization parameters saved with checkpoints to prevent data leakage."""

    appliance: str
    agg_mean: float
    agg_std: float
    target_norm: str
    target_max_watts: float
    target_mean: float
    target_std: float
    on_threshold: float

    def normalize_aggregate(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.agg_mean) / max(self.agg_std, 1e-6)).astype(np.float32)

    def normalize_target(self, y: np.ndarray) -> np.ndarray:
        if self.target_norm == "max_scale":
            return (y / max(self.target_max_watts, 1e-6)).astype(np.float32)
        if self.target_norm == "zscore":
            return ((y - self.target_mean) / max(self.target_std, 1e-6)).astype(np.float32)
        raise ValueError(f"Unsupported target_norm: {self.target_norm}")

    def denormalize_target(self, y_norm: np.ndarray) -> np.ndarray:
        if self.target_norm == "max_scale":
            watts = y_norm * self.target_max_watts
        elif self.target_norm == "zscore":
            watts = y_norm * self.target_std + self.target_mean
        else:
            raise ValueError(f"Unsupported target_norm: {self.target_norm}")
        return np.clip(watts, 0.0, self.target_max_watts).astype(np.float32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "NormalizationStats":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls(**json.load(f))


@dataclass
class HouseSegment:
    """Contiguous cleaned time-series segment with no long missing gaps."""

    house_id: int
    timestamps: np.ndarray  # datetime64[s]
    aggregate_watts: np.ndarray  # raw clipped Watts (float32)
    target_watts: np.ndarray  # raw clipped Watts (float32)
    aggregate_norm: np.ndarray | None = None
    target_norm: np.ndarray | None = None
    on_state: np.ndarray | None = None


@dataclass
class PreparedSplits:
    """Train / validation / test segments + train-only normalization statistics."""

    appliance: str
    train_segments: List[HouseSegment]
    val_segments: List[HouseSegment]
    test_segments: List[HouseSegment]
    stats: NormalizationStats


def find_house_csv(data_dir: str | Path, house_id: int) -> Path:
    """Locate a REFIT house CSV file across common Kaggle / Strathclyde naming conventions."""
    root = Path(data_dir)
    candidates = [
        root / f"CLEAN_House{house_id}.csv",
        root / f"House_{house_id}.csv",
        root / f"house_{house_id}.csv",
        root / f"House{house_id}.csv",
        root / f"CLEAN_HOUSE{house_id}.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find REFIT CSV for House {house_id} in '{root}'. "
        f"Checked: {[p.name for p in candidates]}"
    )


def load_refit_house(
    data_dir: str | Path,
    house_id: int,
    appliance: str,
) -> pd.DataFrame:
    """Load raw REFIT house CSV and select timestamp, Aggregate, and target appliance column."""
    if house_id not in REFIT_HOUSE_APPLIANCES:
        raise ValueError(f"House {house_id} has no registered REFIT appliance mapping.")
    house_map = REFIT_HOUSE_APPLIANCES[house_id]
    if appliance not in house_map:
        raise ValueError(
            f"Appliance '{appliance}' is not monitored in REFIT House {house_id}. "
            f"Available: {list(house_map.keys())}"
        )

    csv_path = find_house_csv(data_dir, house_id)
    app_col = house_map[appliance]

    # Peek header so we only read required columns (critical for multi-GB real REFIT files!)
    header_cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
    usecols = ["Aggregate", app_col]
    if "Unix" in header_cols:
        usecols.append("Unix")
    elif "Time" in header_cols:
        usecols.append("Time")
    else:
        raise ValueError(f"CSV {csv_path} missing both 'Unix' and 'Time' timestamp columns.")
    if "Issues" in header_cols:
        usecols.append("Issues")

    df = pd.read_csv(csv_path, usecols=usecols)

    if "Unix" in df.columns:
        dt_index = pd.to_datetime(df["Unix"], unit="s", utc=True)
    else:
        dt_index = pd.to_datetime(df["Time"], utc=True)

    out = pd.DataFrame(
        {
            "aggregate": pd.to_numeric(df["Aggregate"], errors="coerce").to_numpy(dtype=np.float64),
            "target": pd.to_numeric(df[app_col], errors="coerce").to_numpy(dtype=np.float64),
        },
        index=dt_index,
    )

    # In CLEAN_REFIT, Issues == 1 marks known aggregate/submeter anomalies
    if "Issues" in df.columns:
        issues_mask = (pd.to_numeric(df["Issues"], errors="coerce").fillna(0) != 0).to_numpy()
        out.loc[issues_mask, ["aggregate", "target"]] = np.nan

    out = out[~out.index.duplicated(keep="first")].sort_index()
    return out


def clean_and_resample_house(
    raw_df: pd.DataFrame,
    house_id: int,
    appliance_spec: ApplianceSpec,
    data_cfg: DataConfig,
) -> List[HouseSegment]:
    """Resample to a uniform grid, forward-fill short dropouts (<3 min), drop long gaps, clip glitches.

    Returns a list of contiguous HouseSegment objects, each guaranteed to have
    length >= data_cfg.window_size so sliding windows never cross missing-data gaps.
    """
    freq = f"{data_cfg.sample_period_sec}s"
    max_ffill_steps = max(0, int(data_cfg.max_ffill_gap_sec // data_cfg.sample_period_sec))

    # Resample onto uniform grid using nearest/mean within each 8s bin
    resampled = raw_df.resample(freq).mean()

    # Forward-fill short dropouts strictly up to max_ffill_steps (< 3 min)
    if max_ffill_steps > 0:
        resampled = resampled.ffill(limit=max_ffill_steps)

    # Clip impossible sensor spikes before segmenting
    resampled["aggregate"] = resampled["aggregate"].clip(
        lower=0.0, upper=data_cfg.aggregate_max_watts
    )
    resampled["target"] = resampled["target"].clip(
        lower=0.0, upper=appliance_spec.max_watts
    )

    # Identify contiguous valid blocks (dropping long missing gaps)
    valid = resampled["aggregate"].notna() & resampled["target"].notna()
    valid_arr = valid.to_numpy()
    if not valid_arr.any():
        return []

    # Find run boundaries where valid == True
    padded = np.concatenate(([False], valid_arr, [False]))
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])

    ts_all = resampled.index.tz_convert(None).to_numpy(dtype="datetime64[s]")
    agg_all = resampled["aggregate"].to_numpy(dtype=np.float32)
    tgt_all = resampled["target"].to_numpy(dtype=np.float32)

    segments: List[HouseSegment] = []
    for s, e in zip(starts, ends):
        if (e - s) >= data_cfg.window_size:
            segments.append(
                HouseSegment(
                    house_id=house_id,
                    timestamps=ts_all[s:e].copy(),
                    aggregate_watts=agg_all[s:e].copy(),
                    target_watts=tgt_all[s:e].copy(),
                )
            )
    return segments


def _split_segments_chronologically(
    segments: Sequence[HouseSegment],
    train_ratio: float,
    val_ratio: float,
    window_size: int,
) -> Tuple[List[HouseSegment], List[HouseSegment], List[HouseSegment]]:
    """Chronologically partition segments into train / val / test without shuffling."""
    total_len = sum(len(seg.aggregate_watts) for seg in segments)
    train_cut = int(total_len * train_ratio)
    val_cut = int(total_len * (train_ratio + val_ratio))

    train_segs: List[HouseSegment] = []
    val_segs: List[HouseSegment] = []
    test_segs: List[HouseSegment] = []

    cursor = 0
    for seg in segments:
        seg_len = len(seg.aggregate_watts)
        seg_start = cursor
        seg_end = cursor + seg_len
        cursor = seg_end

        def _slice_into(target_list: List[HouseSegment], lo: int, hi: int) -> None:
            rel_lo = max(0, lo - seg_start)
            rel_hi = min(seg_len, hi - seg_start)
            if (rel_hi - rel_lo) >= window_size:
                target_list.append(
                    HouseSegment(
                        house_id=seg.house_id,
                        timestamps=seg.timestamps[rel_lo:rel_hi].copy(),
                        aggregate_watts=seg.aggregate_watts[rel_lo:rel_hi].copy(),
                        target_watts=seg.target_watts[rel_lo:rel_hi].copy(),
                    )
                )

        _slice_into(train_segs, 0, train_cut)
        _slice_into(val_segs, train_cut, val_cut)
        _slice_into(test_segs, val_cut, total_len)

    return train_segs, val_segs, test_segs


def _compute_train_stats(
    appliance: str,
    train_segments: Sequence[HouseSegment],
    appliance_spec: ApplianceSpec,
    target_norm: str,
) -> NormalizationStats:
    """Compute aggregate and target mean/std strictly on training segments."""
    if not train_segments:
        raise ValueError(f"No valid training segments available for appliance '{appliance}'.")
    all_agg = np.concatenate([s.aggregate_watts for s in train_segments])
    all_tgt = np.concatenate([s.target_watts for s in train_segments])
    return NormalizationStats(
        appliance=appliance,
        agg_mean=float(np.mean(all_agg)),
        agg_std=float(np.std(all_agg) + 1e-6),
        target_norm=target_norm,
        target_max_watts=float(appliance_spec.max_watts),
        target_mean=float(np.mean(all_tgt)),
        target_std=float(np.std(all_tgt) + 1e-6),
        on_threshold=float(appliance_spec.on_threshold),
    )


def _apply_normalization(segments: List[HouseSegment], stats: NormalizationStats) -> None:
    for seg in segments:
        seg.aggregate_norm = stats.normalize_aggregate(seg.aggregate_watts)
        seg.target_norm = stats.normalize_target(seg.target_watts)
        seg.on_state = (seg.target_watts >= stats.on_threshold).astype(np.float32)


def prepare_appliance_splits(
    appliance: str,
    appliance_spec: ApplianceSpec,
    data_cfg: DataConfig,
) -> PreparedSplits:
    """End-to-end Step 1 & Step 2 pipeline for a single appliance.

    Supports both:
    - Cross-house generalization split (train/val/test on distinct houses)
    - Chronological single-house split (first 70% train, next 15% val, last 15% test)
    """
    if data_cfg.split_mode == "cross_house":
        train_segs: List[HouseSegment] = []
        val_segs: List[HouseSegment] = []
        test_segs: List[HouseSegment] = []

        for hid in data_cfg.train_houses:
            raw = load_refit_house(data_cfg.data_dir, hid, appliance)
            train_segs.extend(clean_and_resample_house(raw, hid, appliance_spec, data_cfg))

        for hid in data_cfg.val_houses:
            raw = load_refit_house(data_cfg.data_dir, hid, appliance)
            val_segs.extend(clean_and_resample_house(raw, hid, appliance_spec, data_cfg))

        for hid in data_cfg.test_houses:
            raw = load_refit_house(data_cfg.data_dir, hid, appliance)
            test_segs.extend(clean_and_resample_house(raw, hid, appliance_spec, data_cfg))

    elif data_cfg.split_mode == "chronological":
        hid = data_cfg.chronological_house
        raw = load_refit_house(data_cfg.data_dir, hid, appliance)
        segs = clean_and_resample_house(raw, hid, appliance_spec, data_cfg)
        train_segs, val_segs, test_segs = _split_segments_chronologically(
            segs, data_cfg.train_ratio, data_cfg.val_ratio, data_cfg.window_size
        )
    else:
        raise ValueError(
            f"Unknown split_mode '{data_cfg.split_mode}'. Expected 'cross_house' or 'chronological'."
        )

    stats = _compute_train_stats(appliance, train_segs, appliance_spec, data_cfg.target_norm)
    _apply_normalization(train_segs, stats)
    _apply_normalization(val_segs, stats)
    _apply_normalization(test_segs, stats)

    return PreparedSplits(
        appliance=appliance,
        train_segments=train_segs,
        val_segments=val_segs,
        test_segments=test_segs,
        stats=stats,
    )
