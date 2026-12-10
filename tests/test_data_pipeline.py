"""Tests for synthetic REFIT generator, resampling, dropout/glitch cleaning, and leak-free splits."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nilm.config import ApplianceSpec, DataConfig, load_config
from nilm.data.preprocessing import (
    NormalizationStats,
    clean_and_resample_house,
    load_refit_house,
    prepare_appliance_splits,
)
from nilm.data.synthetic import generate_synthetic_refit_dataset


def test_config_loads_cleanly() -> None:
    cfg = load_config(ROOT / "configs" / "default.yaml")
    assert cfg.data.window_size == 299
    assert cfg.data.sample_period_sec == 8
    assert {"kettle", "microwave", "fridge", "washing_machine", "dishwasher"} <= set(
        cfg.appliances.keys()
    )


def test_synthetic_generation_and_preprocessing_cleaning(tmp_path: Path) -> None:
    written = generate_synthetic_refit_dataset(
        output_dir=tmp_path,
        houses=[2, 3],
        days=2,
        sample_period_sec=8,
        seed=123,
        inject_artifacts=True,
    )
    assert set(written.keys()) == {2, 3}
    assert (tmp_path / "CLEAN_House2.csv").exists()

    spec = ApplianceSpec(max_watts=3100.0, on_threshold=500.0)
    data_cfg = DataConfig(
        data_dir=str(tmp_path),
        sample_period_sec=8,
        max_ffill_gap_sec=180,
        aggregate_max_watts=12000.0,
        window_size=100,
    )

    raw_df = load_refit_house(tmp_path, house_id=2, appliance="kettle")
    segments = clean_and_resample_house(raw_df, house_id=2, appliance_spec=spec, data_cfg=data_cfg)

    # One long gap (> 3 min) splits the timeline into 2 contiguous segments
    assert len(segments) >= 2
    for seg in segments:
        assert len(seg.aggregate_watts) >= data_cfg.window_size
        # No NaNs, negatives, or impossible spikes remain
        assert not np.isnan(seg.aggregate_watts).any()
        assert not np.isnan(seg.target_watts).any()
        assert float(seg.aggregate_watts.min()) >= 0.0
        assert float(seg.aggregate_watts.max()) <= data_cfg.aggregate_max_watts
        assert float(seg.target_watts.min()) >= 0.0
        assert float(seg.target_watts.max()) <= spec.max_watts


def test_cross_house_and_chronological_splits_no_leakage(tmp_path: Path) -> None:
    generate_synthetic_refit_dataset(
        output_dir=tmp_path,
        houses=[2, 3, 5, 9],
        days=2,
        sample_period_sec=8,
        seed=7,
        inject_artifacts=True,
    )
    spec = ApplianceSpec(max_watts=400.0, on_threshold=40.0)

    # Cross-house split
    cross_cfg = DataConfig(
        data_dir=str(tmp_path),
        split_mode="cross_house",
        train_houses=[2, 5],
        val_houses=[9],
        test_houses=[3],
        window_size=99,
    )
    splits = prepare_appliance_splits("fridge", spec, cross_cfg)
    assert all(s.house_id in {2, 5} for s in splits.train_segments)
    assert all(s.house_id == 9 for s in splits.val_segments)
    assert all(s.house_id == 3 for s in splits.test_segments)

    # Verify stats match training aggregate exactly (zero leakage from val/test)
    train_agg = np.concatenate([s.aggregate_watts for s in splits.train_segments])
    assert np.isclose(splits.stats.agg_mean, float(np.mean(train_agg)), atol=1e-3)

    # Verify stats JSON round-trip
    stats_path = tmp_path / "stats.json"
    splits.stats.save(stats_path)
    loaded = NormalizationStats.load(stats_path)
    assert loaded == splits.stats

    # Chronological split: test timestamps strictly after val timestamps strictly after train
    chrono_cfg = DataConfig(
        data_dir=str(tmp_path),
        split_mode="chronological",
        chronological_house=2,
        window_size=99,
    )
    c_splits = prepare_appliance_splits("fridge", spec, chrono_cfg)
    assert len(c_splits.train_segments) > 0
    assert len(c_splits.val_segments) > 0
    assert len(c_splits.test_segments) > 0
    assert c_splits.train_segments[-1].timestamps[-1] < c_splits.val_segments[0].timestamps[0]
    assert c_splits.val_segments[-1].timestamps[-1] < c_splits.test_segments[0].timestamps[0]
