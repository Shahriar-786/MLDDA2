"""Model A: Seq2Point 1D-CNN (Fast Baseline).

Architecture follows Zhang et al. (AAAI 2018) enhanced with a dual-objective head:
5 Conv1D layers (kernels 10, 8, 6, 5, 5) with ReLU -> Flatten -> Dense(1024)
-> continuous wattage prediction & binary ON/OFF logit at window midpoint.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class Seq2PointCNN(nn.Module):
    """Seq2Point 1D-CNN predicting appliance power and ON/OFF state at window midpoint."""

    output_mode: str = "seq2point"

    def __init__(
        self,
        window_size: int = 299,
        dense_units: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.window_size = window_size

        self.conv_layers = nn.Sequential(
            nn.Conv1d(1, 30, kernel_size=10, padding="same"),
            nn.ReLU(inplace=True),
            nn.Conv1d(30, 30, kernel_size=8, padding="same"),
            nn.ReLU(inplace=True),
            nn.Conv1d(30, 40, kernel_size=6, padding="same"),
            nn.ReLU(inplace=True),
            nn.Conv1d(40, 50, kernel_size=5, padding="same"),
            nn.ReLU(inplace=True),
            nn.Conv1d(50, 50, kernel_size=5, padding="same"),
            nn.ReLU(inplace=True),
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(50 * window_size, dense_units),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.power_head = nn.Linear(dense_units, 1)
        self.on_head = nn.Linear(dense_units, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Normalized aggregate input of shape (batch, 1, window_size).

        Returns:
            power_pred: Predicted normalized wattage at midpoint, shape (batch,).
            on_logits: Unnormalized ON/OFF logits at midpoint, shape (batch,).
        """
        features = self.conv_layers(x)
        hidden = self.fc(features)
        power_pred = self.power_head(hidden).squeeze(-1)
        on_logits = self.on_head(hidden).squeeze(-1)
        return power_pred, on_logits
