"""Realistic synthetic REFIT-format smart-meter data generator.

Generates CSV files matching the official CLEAN_REFIT schema:
    Time,Unix,Aggregate,Appliance1,...,Appliance9,Issues

Each house uses its authentic REFIT appliance channel mapping (Houses 2, 3, 5, 9)
with realistic appliance signatures, cross-house domain shift, unmetered background
noise (lights, laptops, chargers, confounding toaster spikes), short sensor dropouts,
long gaps, and occasional sensor glitches to thoroughly exercise preprocessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd

from nilm.config import REFIT_HOUSE_APPLIANCES


@dataclass
class _HouseProfile:
    base_load_w: float
    kettle_w: float
    microwave_w: float
    fridge_w: float
    fridge_period_min: float
    fridge_duty: float
    wm_heat_w: float
    dw_heat_w: float


def _sample_house_profile(house_id: int, rng: np.random.Generator) -> _HouseProfile:
    """Create house-specific electrical parameters to simulate cross-house domain shift."""
    # Slight deterministic shift per house so unseen test houses genuinely differ
    scale = 1.0 + ((house_id % 5) - 2) * 0.05
    return _HouseProfile(
        base_load_w=float(rng.uniform(110.0, 210.0) * scale),
        kettle_w=float(rng.uniform(1950.0, 2450.0) * scale),
        microwave_w=float(rng.uniform(1000.0, 1450.0) * scale),
        fridge_w=float(rng.uniform(90.0, 145.0) * scale),
        fridge_period_min=float(rng.uniform(32.0, 48.0)),
        fridge_duty=float(rng.uniform(0.32, 0.44)),
        wm_heat_w=float(rng.uniform(1850.0, 2250.0) * scale),
        dw_heat_w=float(rng.uniform(1800.0, 2150.0) * scale),
    )


def _generate_fridge(n: int, dt: int, profile: _HouseProfile, rng: np.random.Generator) -> np.ndarray:
    """Periodic compressor cycles (~80-150W) every 30-50 minutes with startup inrush."""
    signal = np.zeros(n, dtype=np.float32)
    period_steps = max(20, int(profile.fridge_period_min * 60 / dt))
    idx = int(rng.integers(0, period_steps))
    while idx < n:
        dur = max(10, int(period_steps * profile.fridge_duty * rng.uniform(0.85, 1.15)))
        end = min(n, idx + dur)
        # Mild compressor decay from initial startup to steady run
        length = end - idx
        t = np.linspace(0.0, 1.0, length, dtype=np.float32)
        cycle = profile.fridge_w * (1.05 - 0.10 * t) + rng.normal(0.0, 2.5, size=length)
        if length >= 2:
            cycle[0] += profile.fridge_w * 0.9  # brief compressor startup spike
        signal[idx:end] = np.clip(cycle, 0.0, None)
        idx += int(period_steps * rng.uniform(0.90, 1.12))
    return signal


def _generate_kettle(n: int, dt: int, profile: _HouseProfile, rng: np.random.Generator) -> np.ndarray:
    """Sharp flat rectangular spikes (~2000W) lasting 2-4 minutes, 4-8 times/day."""
    signal = np.zeros(n, dtype=np.float32)
    steps_per_day = int(86400 / dt)
    num_days = max(1, int(np.ceil(n / steps_per_day)))
    for day in range(num_days):
        day_start = day * steps_per_day
        n_events = int(rng.integers(4, 9))
        # Concentrate events between 06:30 and 23:00
        offsets = np.sort(rng.integers(int(6.5 * 3600 / dt), int(23 * 3600 / dt), size=n_events))
        for off in offsets:
            start = day_start + int(off)
            dur = int(rng.integers(int(110 / dt), int(245 / dt)))
            end = min(n, start + dur)
            if start < n and end > start:
                level = profile.kettle_w * rng.uniform(0.97, 1.03)
                signal[start:end] = level + rng.normal(0.0, 12.0, size=end - start)
    return np.clip(signal, 0.0, None)


def _generate_microwave(n: int, dt: int, profile: _HouseProfile, rng: np.random.Generator) -> np.ndarray:
    """Short medium-high pulses (~1000-1450W) lasting 1-5 minutes, occasionally duty-cycled."""
    signal = np.zeros(n, dtype=np.float32)
    steps_per_day = int(86400 / dt)
    num_days = max(1, int(np.ceil(n / steps_per_day)))
    for day in range(num_days):
        day_start = day * steps_per_day
        n_events = int(rng.integers(2, 6))
        offsets = np.sort(rng.integers(int(7 * 3600 / dt), int(22.5 * 3600 / dt), size=n_events))
        for off in offsets:
            start = day_start + int(off)
            dur = int(rng.integers(int(56 / dt), int(280 / dt)))
            end = min(n, start + dur)
            if start >= n or end <= start:
                continue
            length = end - start
            # 35% of uses are defrost/medium power (pulsed magnetron)
            if rng.random() < 0.35 and length > 8:
                pulse = np.zeros(length, dtype=np.float32)
                for p in range(0, length, 6):
                    pulse[p : min(length, p + 4)] = profile.microwave_w
                    pulse[min(length, p + 4) : min(length, p + 6)] = 45.0
                signal[start:end] = pulse + rng.normal(0.0, 10.0, size=length)
            else:
                signal[start:end] = profile.microwave_w + rng.normal(0.0, 10.0, size=length)
    return np.clip(signal, 0.0, None)


def _generate_washing_machine(
    n: int, dt: int, profile: _HouseProfile, rng: np.random.Generator
) -> np.ndarray:
    """Multi-stage cycle: tumbling -> water heating plateau -> rinse -> rapid spin spikes."""
    signal = np.zeros(n, dtype=np.float32)
    steps_per_day = int(86400 / dt)
    num_days = max(1, int(np.ceil(n / steps_per_day)))
    for day in range(num_days):
        if rng.random() > 0.78:
            continue
        day_start = day * steps_per_day
        start = day_start + int(rng.integers(int(8 * 3600 / dt), int(20 * 3600 / dt)))
        if start >= n:
            continue

        cursor = start
        # Stage 1: Initial fill & slow tumbling (~8-12 min)
        s1 = int(rng.integers(int(480 / dt), int(720 / dt)))
        end = min(n, cursor + s1)
        if end > cursor:
            t = np.arange(end - cursor)
            signal[cursor:end] = 75.0 + 70.0 * (np.sin(t * 0.7) > 0).astype(np.float32)
        cursor = end

        # Stage 2: High-power water heating (~12-18 min)
        s2 = int(rng.integers(int(720 / dt), int(1080 / dt)))
        end = min(n, cursor + s2)
        if end > cursor:
            signal[cursor:end] = profile.wm_heat_w + rng.normal(0.0, 18.0, size=end - cursor)
        cursor = end

        # Stage 3: Wash & rinse tumbling (~15-22 min)
        s3 = int(rng.integers(int(900 / dt), int(1320 / dt)))
        end = min(n, cursor + s3)
        if end > cursor:
            t = np.arange(end - cursor)
            signal[cursor:end] = 60.0 + 110.0 * ((t % 5) < 3).astype(np.float32)
        cursor = end

        # Stage 4: Rapid spin spikes (~8-12 min)
        s4 = int(rng.integers(int(480 / dt), int(720 / dt)))
        end = min(n, cursor + s4)
        if end > cursor:
            length = end - cursor
            ramp = np.linspace(260.0, 720.0, length, dtype=np.float32)
            modulation = 1.0 + 0.25 * np.sin(np.linspace(0, 6 * np.pi, length))
            signal[cursor:end] = ramp * modulation + rng.normal(0.0, 15.0, size=length)

    return np.clip(signal, 0.0, None)


def _generate_dishwasher(
    n: int, dt: int, profile: _HouseProfile, rng: np.random.Generator
) -> np.ndarray:
    """Multi-stage cycle: pre-wash pump -> main heating -> cool rinse -> drying heating."""
    signal = np.zeros(n, dtype=np.float32)
    steps_per_day = int(86400 / dt)
    num_days = max(1, int(np.ceil(n / steps_per_day)))
    for day in range(num_days):
        if rng.random() > 0.72:
            continue
        day_start = day * steps_per_day
        start = day_start + int(rng.integers(int(12 * 3600 / dt), int(21.5 * 3600 / dt)))
        if start >= n:
            continue

        cursor = start
        # Stage 1: Pre-wash pump (~8-12 min)
        s1 = int(rng.integers(int(480 / dt), int(720 / dt)))
        end = min(n, cursor + s1)
        if end > cursor:
            signal[cursor:end] = 110.0 + rng.normal(0.0, 8.0, size=end - cursor)
        cursor = end

        # Stage 2: Main heating plateau (~14-20 min)
        s2 = int(rng.integers(int(840 / dt), int(1200 / dt)))
        end = min(n, cursor + s2)
        if end > cursor:
            signal[cursor:end] = profile.dw_heat_w + rng.normal(0.0, 15.0, size=end - cursor)
        cursor = end

        # Stage 3: Rinse circulation (~15-20 min)
        s3 = int(rng.integers(int(900 / dt), int(1200 / dt)))
        end = min(n, cursor + s3)
        if end > cursor:
            signal[cursor:end] = 95.0 + rng.normal(0.0, 6.0, size=end - cursor)
        cursor = end

        # Stage 4: Hot drying plateau (~10-15 min)
        s4 = int(rng.integers(int(600 / dt), int(900 / dt)))
        end = min(n, cursor + s4)
        if end > cursor:
            signal[cursor:end] = (profile.dw_heat_w * 0.92) + rng.normal(
                0.0, 14.0, size=end - cursor
            )

    return np.clip(signal, 0.0, None)


def _generate_background_noise(
    n: int, dt: int, profile: _HouseProfile, rng: np.random.Generator
) -> np.ndarray:
    """Unmetered house loads: base load + circadian lighting/TV + random short unknown loads."""
    steps_per_day = int(86400 / dt)
    t = np.arange(n, dtype=np.float32)
    hour_of_day = ((t % steps_per_day) / steps_per_day) * 24.0

    # Evening peak (TV + lights + laptops between 18:00 and 23:00)
    evening_bump = 160.0 * np.exp(-0.5 * ((hour_of_day - 20.5) / 2.2) ** 2)
    morning_bump = 75.0 * np.exp(-0.5 * ((hour_of_day - 8.0) / 1.5) ** 2)

    # Smooth random walk for gradual load shifts
    walk = np.cumsum(rng.normal(0.0, 0.4, size=n)).astype(np.float32)
    walk = np.clip(walk - np.mean(walk), -60.0, 80.0)

    noise = profile.base_load_w + evening_bump + morning_bump + walk + rng.normal(0.0, 8.0, size=n)

    # Occasional unknown confounding appliances (e.g. toaster ~1200W, iron/hairdryer ~1600W)
    num_days = max(1, int(np.ceil(n / steps_per_day)))
    for day in range(num_days):
        day_start = day * steps_per_day
        for _ in range(int(rng.integers(1, 4))):
            start = day_start + int(rng.integers(int(7 * 3600 / dt), int(22 * 3600 / dt)))
            dur = int(rng.integers(int(60 / dt), int(200 / dt)))
            end = min(n, start + dur)
            if start < n and end > start:
                noise[start:end] += float(rng.uniform(700.0, 1750.0))

    return np.clip(noise, 30.0, None)


def generate_synthetic_refit_dataset(
    output_dir: str | Path,
    houses: Iterable[int] = (2, 3, 5, 9),
    days: int = 10,
    sample_period_sec: int = 8,
    seed: int = 42,
    inject_artifacts: bool = True,
) -> Dict[int, Path]:
    """Generate realistic synthetic CLEAN_House{id}.csv files matching REFIT format.

    Args:
        output_dir: Directory where CSV files will be written.
        houses: REFIT house IDs to synthesize (must exist in REFIT_HOUSE_APPLIANCES).
        days: Number of days per house.
        sample_period_sec: Sampling interval in seconds (REFIT = 8s).
        seed: Random seed for reproducibility.
        inject_artifacts: If True, inject realistic short dropouts (<3 min),
            one long outage (>6 min), and a few negative/extreme glitches.

    Returns:
        Mapping of house_id -> generated CSV path.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    steps_per_day = int(86400 / sample_period_sec)
    n_samples = days * steps_per_day
    start_ts = pd.Timestamp("2014-03-01 00:00:00", tz="UTC")
    timestamps = pd.date_range(start=start_ts, periods=n_samples, freq=f"{sample_period_sec}s")
    unix_ts = (timestamps.astype("int64") // 10**9).astype(np.int64)
    time_strs = timestamps.strftime("%Y-%m-%d %H:%M:%S")

    written: Dict[int, Path] = {}

    for house_id in houses:
        if house_id not in REFIT_HOUSE_APPLIANCES:
            raise ValueError(f"House {house_id} not in REFIT_HOUSE_APPLIANCES metadata.")

        profile = _sample_house_profile(house_id, rng)
        channel_map = REFIT_HOUSE_APPLIANCES[house_id]

        appliances_data = {
            "fridge": _generate_fridge(n_samples, sample_period_sec, profile, rng),
            "kettle": _generate_kettle(n_samples, sample_period_sec, profile, rng),
            "microwave": _generate_microwave(n_samples, sample_period_sec, profile, rng),
            "washing_machine": _generate_washing_machine(
                n_samples, sample_period_sec, profile, rng
            ),
            "dishwasher": _generate_dishwasher(n_samples, sample_period_sec, profile, rng),
        }

        columns: Dict[str, np.ndarray] = {
            f"Appliance{i}": np.zeros(n_samples, dtype=np.float32) for i in range(1, 10)
        }
        for app_name, col_name in channel_map.items():
            if app_name in appliances_data:
                columns[col_name] = appliances_data[app_name]

        background = _generate_background_noise(n_samples, sample_period_sec, profile, rng)
        aggregate = background + sum(columns.values())

        df = pd.DataFrame(
            {
                "Time": time_strs,
                "Unix": unix_ts,
                "Aggregate": np.round(aggregate, 2),
                **{k: np.round(v, 2) for k, v in columns.items()},
                "Issues": np.zeros(n_samples, dtype=np.int8),
            }
        )

        if inject_artifacts and n_samples > 1000:
            # 1) Inject a few negative / extreme sensor glitch values
            glitch_idx = rng.integers(100, n_samples - 100, size=4)
            df.loc[glitch_idx[0], "Aggregate"] = -50.0
            df.loc[glitch_idx[1], "Aggregate"] = 25000.0
            kettle_col = channel_map.get("kettle", "Appliance8")
            df.loc[glitch_idx[2], kettle_col] = -15.0
            df.loc[glitch_idx[3], kettle_col] = 9999.0

            # 2) Drop rows to simulate short dropouts (< 3 min) and one long dropout (> 6 min)
            drop_mask = np.zeros(n_samples, dtype=bool)
            # Two short dropouts of 6 samples (48s)
            short_1 = int(n_samples * 0.25)
            short_2 = int(n_samples * 0.65)
            drop_mask[short_1 : short_1 + 6] = True
            drop_mask[short_2 : short_2 + 8] = True
            # One long dropout of 60 samples (8 minutes > 3 min threshold)
            long_gap = int(n_samples * 0.45)
            drop_mask[long_gap : long_gap + 60] = True
            df = df.loc[~drop_mask].reset_index(drop=True)

        csv_path = out_path / f"CLEAN_House{house_id}.csv"
        df.to_csv(csv_path, index=False)
        written[house_id] = csv_path

    return written
