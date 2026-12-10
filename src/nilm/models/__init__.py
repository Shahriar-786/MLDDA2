"""Model registry and factory for comparing all three NILM deep learning architectures."""

from __future__ import annotations

from typing import Any, Dict, List

import torch.nn as nn

from .cnn_bigru import CNNBiGRU
from .seq2point_cnn import Seq2PointCNN
from .transformer import NILMTransformer

MODEL_NAMES: List[str] = ["seq2point_cnn", "cnn_bigru", "transformer"]

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "seq2point_cnn": "Seq2Point 1D-CNN",
    "cnn_bigru": "Hybrid 1D-CNN + BiGRU",
    "transformer": "Transformer (BERT4NILM)",
}


def build_model(
    model_name: str,
    window_size: int = 299,
    model_kwargs: Dict[str, Any] | None = None,
) -> nn.Module:
    """Instantiate one of the three NILM architectures by name."""
    kwargs = dict(model_kwargs or {})
    if model_name == "seq2point_cnn":
        return Seq2PointCNN(window_size=window_size, **kwargs)
    if model_name == "cnn_bigru":
        return CNNBiGRU(**kwargs)
    if model_name == "transformer":
        return NILMTransformer(**kwargs)
    raise ValueError(f"Unknown model_name '{model_name}'. Expected one of {MODEL_NAMES}.")


def count_parameters(model: nn.Module) -> int:
    """Return number of trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = [
    "CNNBiGRU",
    "MODEL_DISPLAY_NAMES",
    "MODEL_NAMES",
    "NILMTransformer",
    "Seq2PointCNN",
    "build_model",
    "count_parameters",
]
