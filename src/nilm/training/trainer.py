"""PyTorch training loop with AdamW, Cosine/Plateau scheduling, AMP, and Early Stopping on Val MAE."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from nilm.config import TrainingConfig
from nilm.data.preprocessing import NormalizationStats
from nilm.training.losses import NILMDualLoss


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainResult:
    model_name: str
    appliance: str
    best_epoch: int
    best_val_mae_watts: float
    checkpoint_path: Path
    history_path: Path
    history: Dict[str, List[float]]
    elapsed_sec: float


def _denormalize_tensor(y_norm: torch.Tensor, stats: NormalizationStats) -> torch.Tensor:
    if stats.target_norm == "max_scale":
        watts = y_norm * stats.target_max_watts
    else:
        watts = y_norm * stats.target_std + stats.target_mean
    return torch.clamp(watts, min=0.0, max=stats.target_max_watts)


def _select_targets(
    batch: Dict[str, torch.Tensor], output_mode: str, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = batch["x"].to(device, non_blocking=True)
    if output_mode == "seq2point":
        y = batch["y_mid"].to(device, non_blocking=True)
        s = batch["s_mid"].to(device, non_blocking=True)
    else:
        y = batch["y_seq"].to(device, non_blocking=True)
        s = batch["s_seq"].to(device, non_blocking=True)
    return x, y, s


def train_model(
    model: nn.Module,
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    stats: NormalizationStats,
    train_cfg: TrainingConfig,
    output_dir: str | Path,
    device: torch.device | None = None,
    verbose: bool = True,
) -> TrainResult:
    """Train a NILM PyTorch model and save best checkpoint + training curves."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(output_dir) / stats.appliance / model_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best.pt"
    history_path = run_dir / "history.json"
    stats.save(run_dir / "norm_stats.json")

    model = model.to(device)
    output_mode = getattr(model, "output_mode", "seq2seq")

    criterion = NILMDualLoss(
        loss_type=train_cfg.loss_type,
        regression_loss=train_cfg.regression_loss,
        bce_weight=train_cfg.bce_weight,
        use_gate=train_cfg.use_gate,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
    )

    if train_cfg.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, train_cfg.epochs), eta_min=train_cfg.learning_rate * 0.01
        )
    elif train_cfg.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=max(1, train_cfg.early_stopping_patience // 2)
        )
    else:
        raise ValueError(
            f"Unsupported scheduler '{train_cfg.scheduler}'. Expected 'cosine' or 'plateau'."
        )

    use_amp = bool(train_cfg.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: Dict[str, List[float]] = {
        "epoch": [],
        "train_loss": [],
        "train_reg_loss": [],
        "train_bce_loss": [],
        "val_loss": [],
        "val_mae_watts": [],
        "lr": [],
    }

    best_val_mae = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    start_time = time.perf_counter()

    for epoch in range(1, train_cfg.epochs + 1):
        # --- Training Phase ---
        model.train()
        train_loss_sum = 0.0
        train_reg_sum = 0.0
        train_bce_sum = 0.0
        train_batches = 0

        for batch in train_loader:
            x, y, s = _select_targets(batch, output_mode, device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                power_pred, on_logits = model(x)
                loss, reg_loss, bce_loss = criterion(power_pred, on_logits, y, s)

            scaler.scale(loss).backward()
            if train_cfg.grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            train_loss_sum += float(loss.item())
            train_reg_sum += float(reg_loss.item())
            train_bce_sum += float(bce_loss.item())
            train_batches += 1

        # --- Validation Phase ---
        model.eval()
        val_loss_sum = 0.0
        val_abs_err_sum = 0.0
        val_elem_count = 0
        val_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                x, y, s = _select_targets(batch, output_mode, device)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    power_pred, on_logits = model(x)
                    loss, _, _ = criterion(power_pred, on_logits, y, s)
                    pred_norm = criterion.apply_output_head(power_pred, on_logits)

                pred_w = _denormalize_tensor(pred_norm.float(), stats)
                true_w = _denormalize_tensor(y.float(), stats)

                val_loss_sum += float(loss.item())
                val_abs_err_sum += float(torch.abs(pred_w - true_w).sum().item())
                val_elem_count += int(true_w.numel())
                val_batches += 1

        avg_train_loss = train_loss_sum / max(1, train_batches)
        avg_train_reg = train_reg_sum / max(1, train_batches)
        avg_train_bce = train_bce_sum / max(1, train_batches)
        avg_val_loss = val_loss_sum / max(1, val_batches)
        val_mae_watts = val_abs_err_sum / max(1, val_elem_count)
        current_lr = float(optimizer.param_groups[0]["lr"])

        history["epoch"].append(epoch)
        history["train_loss"].append(avg_train_loss)
        history["train_reg_loss"].append(avg_train_reg)
        history["train_bce_loss"].append(avg_train_bce)
        history["val_loss"].append(avg_val_loss)
        history["val_mae_watts"].append(val_mae_watts)
        history["lr"].append(current_lr)

        if train_cfg.scheduler == "plateau":
            scheduler.step(val_mae_watts)
        else:
            scheduler.step()

        improved = val_mae_watts < best_val_mae
        if improved:
            best_val_mae = val_mae_watts
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "model_name": model_name,
                    "appliance": stats.appliance,
                    "output_mode": output_mode,
                    "epoch": epoch,
                    "best_val_mae_watts": best_val_mae,
                    "model_state_dict": model.state_dict(),
                    "loss_type": train_cfg.loss_type,
                    "use_gate": train_cfg.use_gate,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1

        if verbose:
            marker = "*" if improved else ""
            print(
                f"[{stats.appliance} | {model_name}] Epoch {epoch:02d}/{train_cfg.epochs:02d} "
                f"- train_loss: {avg_train_loss:.4f}, val_loss: {avg_val_loss:.4f}, "
                f"val_MAE: {val_mae_watts:.2f}W, lr: {current_lr:.2e} {marker}"
            )

        if epochs_no_improve >= train_cfg.early_stopping_patience:
            if verbose:
                print(
                    f"[{stats.appliance} | {model_name}] Early stopping at epoch {epoch} "
                    f"(best val MAE: {best_val_mae:.2f}W at epoch {best_epoch})."
                )
            break

    elapsed_sec = time.perf_counter() - start_time
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return TrainResult(
        model_name=model_name,
        appliance=stats.appliance,
        best_epoch=best_epoch,
        best_val_mae_watts=best_val_mae,
        checkpoint_path=ckpt_path,
        history_path=history_path,
        history=history,
        elapsed_sec=elapsed_sec,
    )
