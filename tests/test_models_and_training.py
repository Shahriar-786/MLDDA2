"""End-to-end PyTorch tests for all 3 models, dual-objective loss, training loop, and timeline inference."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="PyTorch not installed in local environment")
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nilm.config import ApplianceSpec, DataConfig, TrainingConfig
from nilm.data.dataset import NILMWindowDataset
from nilm.data.preprocessing import prepare_appliance_splits
from nilm.data.synthetic import generate_synthetic_refit_dataset
from nilm.evaluation.inference import extract_on_off_events, predict_segments
from nilm.evaluation.metrics import compute_nilm_metrics
from nilm.models import MODEL_NAMES, build_model
from nilm.training.losses import NILMDualLoss
from nilm.training.trainer import seed_everything, train_model


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@pytest.mark.parametrize("window_size", [99, 100, 299])
def test_model_forward_shapes_and_backward(model_name: str, window_size: int) -> None:
    model = build_model(model_name, window_size=window_size)
    x = torch.randn(4, 1, window_size)
    power_pred, on_logits = model(x)

    if model.output_mode == "seq2point":
        assert power_pred.shape == (4,)
        assert on_logits.shape == (4,)
        y = torch.rand(4)
        s = (y > 0.5).float()
    else:
        assert power_pred.shape == (4, window_size)
        assert on_logits.shape == (4, window_size)
        y = torch.rand(4, window_size)
        s = (y > 0.5).float()

    criterion = NILMDualLoss(loss_type="dual", regression_loss="mse", bce_weight=0.3, use_gate=True)
    loss, reg_loss, bce_loss = criterion(power_pred, on_logits, y, s)
    assert torch.isfinite(loss)
    assert torch.isfinite(reg_loss)
    assert torch.isfinite(bce_loss)
    loss.backward()


def test_end_to_end_train_and_evaluate_smoke(tmp_path: Path) -> None:
    seed_everything(42)
    data_dir = tmp_path / "synthetic"
    generate_synthetic_refit_dataset(
        output_dir=data_dir,
        houses=[2, 3, 5, 9],
        days=1,
        sample_period_sec=8,
        seed=42,
        inject_artifacts=False,
    )

    spec = ApplianceSpec(max_watts=3100.0, on_threshold=500.0)
    data_cfg = DataConfig(
        data_dir=str(data_dir),
        window_size=99,
        train_stride=60,
        seq2seq_eval_stride=32,
        split_mode="cross_house",
        train_houses=[2],
        val_houses=[9],
        test_houses=[3],
    )
    splits = prepare_appliance_splits("kettle", spec, data_cfg)
    train_ds = NILMWindowDataset(splits.train_segments, window_size=99, stride=60)
    val_ds = NILMWindowDataset(splits.val_segments, window_size=99, stride=60)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    train_cfg = TrainingConfig(batch_size=32, epochs=2, learning_rate=1e-3, amp=False)

    for model_name in MODEL_NAMES:
        model = build_model(model_name, window_size=99)
        res = train_model(
            model=model,
            model_name=model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            stats=splits.stats,
            train_cfg=train_cfg,
            output_dir=tmp_path / "outputs",
            device=torch.device("cpu"),
            verbose=False,
        )
        assert res.checkpoint_path.exists()
        assert res.history_path.exists()
        assert len(res.history["val_mae_watts"]) >= 1

        timeline = predict_segments(
            model=model,
            segments=splits.test_segments,
            stats=splits.stats,
            window_size=99,
            seq2seq_stride=32,
            batch_size=64,
            device=torch.device("cpu"),
        )
        assert timeline.predicted_watts.shape == timeline.actual_watts.shape
        metrics = compute_nilm_metrics(
            timeline.actual_watts,
            timeline.predicted_watts,
            on_threshold=spec.on_threshold,
            appliance="kettle",
            model_name=model_name,
        )
        assert metrics.mae_watts >= 0.0
        extract_on_off_events(
            timeline.timestamps,
            timeline.predicted_watts,
            appliance="kettle",
            on_threshold=spec.on_threshold,
        )
