"""Configuration dataclasses, YAML loader, and REFIT house-channel metadata."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - fallback when PyYAML is not installed
    yaml = None

# Official REFIT Electrical Load Measurements channel-to-appliance mapping
# Reference: Murray et al. (2017), "An electrical load measurements dataset of United Kingdom
# households from a two-year longitudinal study", Scientific Data 4, 160122.
REFIT_HOUSE_APPLIANCES: Dict[int, Dict[str, str]] = {
    1: {
        "fridge": "Appliance1",
        "washing_machine": "Appliance5",
        "dishwasher": "Appliance6",
    },
    2: {
        "fridge": "Appliance1",
        "washing_machine": "Appliance2",
        "dishwasher": "Appliance3",
        "microwave": "Appliance5",
        "kettle": "Appliance8",
    },
    3: {
        "fridge": "Appliance2",
        "dishwasher": "Appliance5",
        "washing_machine": "Appliance6",
        "microwave": "Appliance8",
        "kettle": "Appliance9",
    },
    5: {
        "fridge": "Appliance1",
        "washing_machine": "Appliance3",
        "dishwasher": "Appliance4",
        "microwave": "Appliance7",
        "kettle": "Appliance8",
    },
    6: {
        "washing_machine": "Appliance2",
        "dishwasher": "Appliance3",
        "microwave": "Appliance6",
        "kettle": "Appliance7",
    },
    7: {
        "fridge": "Appliance1",
        "washing_machine": "Appliance5",
        "dishwasher": "Appliance6",
        "kettle": "Appliance9",
    },
    8: {
        "fridge": "Appliance1",
        "washing_machine": "Appliance4",
        "microwave": "Appliance8",
        "kettle": "Appliance9",
    },
    9: {
        "fridge": "Appliance1",
        "washing_machine": "Appliance3",
        "dishwasher": "Appliance4",
        "microwave": "Appliance6",
        "kettle": "Appliance7",
    },
    15: {
        "fridge": "Appliance1",
        "washing_machine": "Appliance3",
        "dishwasher": "Appliance4",
        "microwave": "Appliance7",
    },
    20: {
        "fridge": "Appliance1",
        "washing_machine": "Appliance4",
        "dishwasher": "Appliance5",
        "microwave": "Appliance8",
        "kettle": "Appliance9",
    },
}

DEFAULT_APPLIANCES: List[str] = [
    "kettle",
    "microwave",
    "fridge",
    "washing_machine",
    "dishwasher",
]


@dataclass
class ApplianceSpec:
    max_watts: float
    on_threshold: float
    min_on_duration_sec: int = 16


@dataclass
class DataConfig:
    data_dir: str = "data/synthetic"
    sample_period_sec: int = 8
    max_ffill_gap_sec: int = 180
    aggregate_max_watts: float = 12000.0
    window_size: int = 299
    train_stride: int = 5
    eval_stride: int = 1
    seq2seq_eval_stride: int = 32
    split_mode: str = "cross_house"
    train_houses: List[int] = field(default_factory=lambda: [2, 5])
    val_houses: List[int] = field(default_factory=lambda: [9])
    test_houses: List[int] = field(default_factory=lambda: [3])
    chronological_house: int = 2
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    target_norm: str = "max_scale"


@dataclass
class TrainingConfig:
    batch_size: int = 128
    epochs: int = 25
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    scheduler: str = "cosine"
    early_stopping_patience: int = 6
    loss_type: str = "dual"
    regression_loss: str = "mse"
    bce_weight: float = 0.3
    use_gate: bool = True
    grad_clip_norm: float = 1.0
    num_workers: int = 0
    amp: bool = True


@dataclass
class ExperimentConfig:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    appliances: Dict[str, ApplianceSpec] = field(default_factory=dict)
    models: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    artifacts_dir: str = "outputs"


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Minimal pure-Python YAML subset parser used only if PyYAML is not installed."""
    root: Dict[str, Any] = {}
    stack: List[tuple[int, Dict[str, Any]]] = [(-1, root)]

    for raw_line in text.splitlines():
        # Strip inline comments outside quotes
        in_quote = False
        quote_char = ""
        cleaned_chars: List[str] = []
        for ch in raw_line:
            if ch in {'"', "'"} and not in_quote:
                in_quote = True
                quote_char = ch
            elif in_quote and ch == quote_char:
                in_quote = False
            elif ch == "#" and not in_quote:
                break
            cleaned_chars.append(ch)
        line = "".join(cleaned_chars).rstrip()
        if not line.strip():
            continue

        indent = len(line) - len(line.lstrip(" "))
        key, _, val_str = line.strip().partition(":")
        key = key.strip()
        val_str = val_str.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if not val_str:
            child: Dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            low = val_str.lower()
            if low == "true":
                val: Any = True
            elif low == "false":
                val = False
            elif low in {"null", "none", "~"}:
                val = None
            else:
                try:
                    val = ast.literal_eval(val_str)
                except (ValueError, SyntaxError):
                    val = val_str.strip("\"'")
            parent[key] = val

    return root


def load_config(config_path: str | Path = "configs/default.yaml") -> ExperimentConfig:
    """Load YAML configuration into strongly typed dataclasses."""
    path = Path(config_path)
    text = path.read_text(encoding="utf-8")
    raw = (yaml.safe_load(text) if yaml is not None else _parse_simple_yaml(text)) or {}

    data_cfg = DataConfig(**raw.get("data", {}))
    training_cfg = TrainingConfig(**raw.get("training", {}))
    appliances = {
        name: ApplianceSpec(**spec) for name, spec in raw.get("appliances", {}).items()
    }
    models = raw.get("models", {})
    artifacts_dir = raw.get("output", {}).get("artifacts_dir", "outputs")

    return ExperimentConfig(
        seed=int(raw.get("seed", 42)),
        data=data_cfg,
        appliances=appliances,
        models=models,
        training=training_cfg,
        artifacts_dir=artifacts_dir,
    )
