"""Model C: Transformer Encoder (BERT4NILM-style Seq2Seq).

A Conv1D embedding stem converts the raw aggregate power window into compact temporal
tokens, adds sinusoidal positional encodings, applies Multi-Head Self-Attention
Transformer encoder layers to capture long-range dependencies across multi-stage
cycles, and decodes the disaggregated power + ON/OFF sequence via a deconvolution head.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Parameter-free sinusoidal positional encoding supporting arbitrary sequence lengths."""

    def __init__(self, d_model: int, max_len: int = 4096, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class NILMTransformer(nn.Module):
    """BERT4NILM-style Transformer Encoder with Conv1D stem and ConvTranspose1D head."""

    output_mode: str = "seq2seq"

    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        # Conv1D embedding stem (2x temporal downsampling for efficient self-attention)
        self.embedding_stem = nn.Sequential(
            nn.Conv1d(1, d_model // 2, kernel_size=5, stride=1, padding=2),
            nn.GELU(),
            nn.Conv1d(d_model // 2, d_model, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
        )

        self.pos_encoder = SinusoidalPositionalEncoding(d_model=d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

        # Deconvolution + refinement head back to full temporal resolution W
        self.deconv_head = nn.Sequential(
            nn.ConvTranspose1d(d_model, d_model // 2, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model // 2, d_model // 2, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.power_head = nn.Conv1d(d_model // 2, 1, kernel_size=1)
        self.on_head = nn.Conv1d(d_model // 2, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Normalized aggregate input of shape (batch, 1, window_size).

        Returns:
            power_pred: Predicted normalized wattage sequence, shape (batch, window_size).
            on_logits: Unnormalized ON/OFF logits sequence, shape (batch, window_size).
        """
        target_len = x.size(-1)
        tokens = self.embedding_stem(x)  # (B, d_model, ceil(W/2))
        tokens = tokens.transpose(1, 2)  # (B, L, d_model)
        tokens = self.pos_encoder(tokens)
        encoded = self.transformer(tokens)  # (B, L, d_model)

        decoded = self.deconv_head(encoded.transpose(1, 2))  # (B, d_model//2, 2*L)
        # Match exact input window length W (handles both odd W=299 and even W=300)
        if decoded.size(-1) > target_len:
            decoded = decoded[..., :target_len]
        elif decoded.size(-1) < target_len:
            pad_amount = target_len - decoded.size(-1)
            decoded = nn.functional.pad(decoded, (0, pad_amount), mode="replicate")

        power_pred = self.power_head(decoded).squeeze(1)  # (B, W)
        on_logits = self.on_head(decoded).squeeze(1)  # (B, W)
        return power_pred, on_logits
