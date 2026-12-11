"""Rule-based Faulty / Abnormal Appliance Detection built on top of NILM disaggregation outputs.

Detects three real-world electrical fault patterns from disaggregated appliance timelines:
1. Abnormal Peak / Sustained Power (e.g., failing compressor or heating element drawing excess Watts)
2. Stuck-ON / Excessive Continuous Run (e.g., fridge door left open or thermostat stuck ON)
3. Excessive Daily Energy Consumption (daily kWh exceeding healthy baseline by > 30%)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

import numpy as np


@dataclass(frozen=True)
class HealthyApplianceBaseline:
    max_normal_watts: float
    max_continuous_on_min: float
    normal_daily_kwh: float
    on_threshold_watts: float


# Evidence-based residential UK/REFIT healthy operating envelopes
HEALTHY_BASELINES: Dict[str, HealthyApplianceBaseline] = {
    "kettle": HealthyApplianceBaseline(
        max_normal_watts=2700.0,
        max_continuous_on_min=7.0,
        normal_daily_kwh=0.70,
        on_threshold_watts=500.0,
    ),
    "microwave": HealthyApplianceBaseline(
        max_normal_watts=1700.0,
        max_continuous_on_min=15.0,
        normal_daily_kwh=0.45,
        on_threshold_watts=200.0,
    ),
    "fridge": HealthyApplianceBaseline(
        max_normal_watts=210.0,
        max_continuous_on_min=55.0,
        normal_daily_kwh=1.60,
        on_threshold_watts=40.0,
    ),
    "washing_machine": HealthyApplianceBaseline(
        max_normal_watts=2450.0,
        max_continuous_on_min=110.0,
        normal_daily_kwh=1.50,
        on_threshold_watts=20.0,
    ),
    "dishwasher": HealthyApplianceBaseline(
        max_normal_watts=2400.0,
        max_continuous_on_min=120.0,
        normal_daily_kwh=1.60,
        on_threshold_watts=20.0,
    ),
}


@dataclass
class FaultAlert:
    appliance: str
    status: str  # "Healthy", "Warning", "Fault Detected"
    issue: str
    observed_value: str
    normal_range: str
    possible_cause: str
    extra_daily_kwh: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _longest_continuous_on_min(
    power_watts: np.ndarray, on_threshold: float, sample_period_sec: int
) -> float:
    is_on = power_watts >= on_threshold
    if not is_on.any():
        return 0.0
    padded = np.concatenate(([False], is_on, [False]))
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    max_steps = int(np.max(ends - starts)) if len(starts) > 0 else 0
    return (max_steps * sample_period_sec) / 60.0


def analyze_appliance_health(
    predictions: Dict[str, np.ndarray],
    sample_period_sec: int = 8,
) -> List[FaultAlert]:
    """Inspect disaggregated appliance power timelines and return health/fault alerts."""
    alerts: List[FaultAlert] = []
    sec_to_kwh = sample_period_sec / 3_600_000.0

    for app, power_arr in predictions.items():
        baseline = HEALTHY_BASELINES.get(app)
        if baseline is None:
            continue

        power = np.asarray(power_arr, dtype=np.float64)
        daily_kwh = float(np.sum(power) * sec_to_kwh)
        on_samples = power[power >= baseline.on_threshold_watts]
        # Use 95th percentile of ON power so 1-tick startup inrush doesn't false-alarm
        sustained_watts = float(np.percentile(on_samples, 95)) if on_samples.size > 0 else 0.0
        longest_on_min = _longest_continuous_on_min(
            power, baseline.on_threshold_watts, sample_period_sec
        )

        issues: List[str] = []
        causes: List[str] = []
        severity = "Healthy"

        if sustained_watts > baseline.max_normal_watts:
            severity = "Fault Detected"
            issues.append(f"High sustained draw ({sustained_watts:.0f}W)")
            causes.append("Worn motor/compressor winding or degraded heating element")

        if longest_on_min > baseline.max_continuous_on_min:
            severity = "Fault Detected"
            issues.append(f"Continuous ON for {longest_on_min:.0f} min")
            if app == "fridge":
                causes.append("Damaged door seal, dirty condenser coils, or failing thermostat")
            else:
                causes.append("Stuck relay/thermostat or prolonged cycle anomaly")

        if daily_kwh > baseline.normal_daily_kwh * 1.30:
            if severity == "Healthy":
                severity = "Warning"
            issues.append(f"Daily energy {daily_kwh:.2f} kWh (>30% above normal)")
            causes.append("Excessive usage frequency or declining efficiency")

        extra_kwh = max(0.0, daily_kwh - baseline.normal_daily_kwh)

        if severity == "Healthy":
            alerts.append(
                FaultAlert(
                    appliance=app,
                    status="Healthy",
                    issue="Normal operating pattern",
                    observed_value=f"{daily_kwh:.2f} kWh | max run {longest_on_min:.0f} min",
                    normal_range=f"<= {baseline.normal_daily_kwh:.2f} kWh/day, <= {baseline.max_continuous_on_min:.0f} min",
                    possible_cause="No fault detected",
                    extra_daily_kwh=0.0,
                )
            )
        else:
            alerts.append(
                FaultAlert(
                    appliance=app,
                    status=severity,
                    issue="; ".join(issues),
                    observed_value=f"{sustained_watts:.0f}W | {longest_on_min:.0f} min | {daily_kwh:.2f} kWh",
                    normal_range=f"<= {baseline.max_normal_watts:.0f}W, <= {baseline.max_continuous_on_min:.0f} min",
                    possible_cause="; ".join(dict.fromkeys(causes)),
                    extra_daily_kwh=round(extra_kwh, 3),
                )
            )

    return alerts


def inject_demo_fault(
    predictions: Dict[str, np.ndarray],
    fault_scenario: str,
    sample_period_sec: int = 8,
) -> Dict[str, np.ndarray]:
    """Inject a realistic appliance fault into a copy of predictions for live team demos."""
    out = {k: v.copy() for k, v in predictions.items()}
    if fault_scenario == "None (Healthy Home)":
        return out

    if fault_scenario == "Faulty Fridge (Broken Door Seal — 95 min Continuous + 255W)" and "fridge" in out:
        arr = out["fridge"]
        n = len(arr)
        start = int(n * 0.35)
        dur = min(n - start, int(95 * 60 / sample_period_sec))
        arr[start : start + dur] = 255.0
        arr[arr >= 40.0] = np.maximum(arr[arr >= 40.0], 235.0)
        out["fridge"] = arr

    elif fault_scenario == "Faulty Kettle (Stuck Thermostat — 11 min Boil)" and "kettle" in out:
        arr = out["kettle"]
        n = len(arr)
        start = int(n * 0.42)
        dur = min(n - start, int(11 * 60 / sample_period_sec))
        arr[start : start + dur] = 2850.0
        out["kettle"] = arr

    return out
