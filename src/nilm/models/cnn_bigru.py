"""Model B: Hybrid 1D-CNN + Bidirectional GRU (Seq2Seq Baseline).

Two lightweight Conv1D layers first denoise the aggregate signal and extract sharp
turn-on/turn-off edges, followed by a multi-layer Bidirectional GRU that models
past and future temporal context across long multi-stage appliance cycles.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class CNNBiGRU(nn.Module):
    """Hybrid 1D-CNN + BiGRU predicting full-window power and ON/OFF logits."""

    output_mode: str = "seq2seq"

    def __init__(
        self,
        conv_channels: int = 64,
        gru_hidden: int = 128,
        gru_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.conv_stem = nn.Sequential(
            nn.Conv1d(1, conv_channels // 2, kernel_size=7, padding="same"),
            nn.ReLU(inplace=True),
            nn.Conv1d(conv_channels // 2, conv_channels, kernel_size=5, padding="same"),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.bigru = nn.GRU(
            input_size=conv_channels,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )

        self.norm = nn.LayerNorm(gru_hidden * 2)
        self.head_proj = nn.Sequential(
            nn.Linear(gru_hidden * 2, gru_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.power_head = nn.Linear(gru_hidden, 1)
        self.on_head = nn.Linear(gru_hidden, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Normalized aggregate input of shape (batch, 1, window_size).

        Returns:
            power_pred: Predicted normalized wattage sequence, shape (batch, window_size).
            on_logits: Unnormalized ON/OFF logits sequence, shape (batch, window_size).
        """
        feat = self.conv_stem(x)  # (B, C, W)
        seq = feat.transpose(1, 2)  # (B, W, C)
        gru_out, _ = self.bigru(seq)  # (B, W, 2*H)
        hidden = self.head_proj(self.norm(gru_out))  # (B, W, H)
        power_pred = self.power_head(hidden).squeeze(-1)  # (B, W)
        on_logits = self.on_head(hidden).squeeze(-1)  # (B, W)
        return power_pred, on_logits
