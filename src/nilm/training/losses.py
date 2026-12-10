"""Step 3: Standard (L1/MSE) and Dual-Objective (Regression + ON/OFF BCE) NILM loss functions."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class NILMDualLoss(nn.Module):
    """Combines continuous power regression loss with binary ON/OFF classification loss.

    Because household appliances are OFF most of the day, pure MSE often collapses
    predictions toward zero. Predicting both continuous power y_hat and an ON/OFF
    logit s_hat (trained with BCEWithLogitsLoss) encourages sharp event detection
    while keeping standby noise near zero when soft-gated.
    """

    def __init__(
        self,
        loss_type: str = "dual",
        regression_loss: str = "mse",
        bce_weight: float = 0.3,
        use_gate: bool = True,
    ) -> None:
        super().__init__()
        if loss_type not in {"dual", "mse", "l1"}:
            raise ValueError(f"Unsupported loss_type '{loss_type}'. Expected 'dual', 'mse', or 'l1'.")
        if regression_loss not in {"mse", "l1"}:
            raise ValueError(
                f"Unsupported regression_loss '{regression_loss}'. Expected 'mse' or 'l1'."
            )
        self.loss_type = loss_type
        self.regression_loss = regression_loss
        self.bce_weight = float(bce_weight)
        self.use_gate = bool(use_gate)
        self.bce = nn.BCEWithLogitsLoss()

    def apply_output_head(
        self, power_pred: torch.Tensor, on_logits: torch.Tensor
    ) -> torch.Tensor:
        """Convert raw model outputs to predicted normalized power."""
        if self.loss_type == "dual" and self.use_gate:
            return F.relu(power_pred) * torch.sigmoid(on_logits)
        return power_pred

    def forward(
        self,
        power_pred: torch.Tensor,
        on_logits: torch.Tensor,
        y_true: torch.Tensor,
        s_true: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute total loss, regression loss, and ON/OFF BCE loss."""
        effective_power = self.apply_output_head(power_pred, on_logits)

        if self.loss_type == "l1":
            reg_loss = F.l1_loss(effective_power, y_true)
            zero = torch.zeros((), device=power_pred.device, dtype=power_pred.dtype)
            return reg_loss, reg_loss, zero

        if self.loss_type == "mse":
            reg_loss = F.mse_loss(effective_power, y_true)
            zero = torch.zeros((), device=power_pred.device, dtype=power_pred.dtype)
            return reg_loss, reg_loss, zero

        # Dual-objective loss: regression + BCE on ON/OFF probability
        if self.regression_loss == "l1":
            reg_loss = F.l1_loss(effective_power, y_true)
        else:
            reg_loss = F.mse_loss(effective_power, y_true)

        bce_loss = self.bce(on_logits, s_true)
        total_loss = reg_loss + self.bce_weight * bce_loss
        return total_loss, reg_loss, bce_loss
