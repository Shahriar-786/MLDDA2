"""PyTorch sliding-window Dataset shared identically across Seq2Point and Seq2Seq models."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from nilm.data.preprocessing import HouseSegment


class NILMWindowDataset(Dataset):
    """Memory-efficient sliding-window Dataset over contiguous HouseSegments.

    All three model architectures (Seq2Point 1D-CNN, CNN-BiGRU, Transformer) consume
    the exact same preprocessed windows. Each sample provides both full-window targets
    (for Seq2Seq models) and midpoint targets (for Seq2Point models).
    """

    def __init__(
        self,
        segments: Sequence[HouseSegment],
        window_size: int = 299,
        stride: int = 1,
    ) -> None:
        if window_size < 3:
            raise ValueError("window_size must be >= 3.")
        if stride < 1:
            raise ValueError("stride must be >= 1.")

        self.segments = list(segments)
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.midpoint = self.window_size // 2

        # Precompute (segment_idx, start_offset) pairs without duplicating arrays in RAM
        self.index: List[Tuple[int, int]] = []
        for seg_idx, seg in enumerate(self.segments):
            if seg.aggregate_norm is None or seg.target_norm is None or seg.on_state is None:
                raise ValueError("HouseSegment must be normalized before creating NILMWindowDataset.")
            seg_len = len(seg.aggregate_norm)
            if seg_len < self.window_size:
                continue
            for start in range(0, seg_len - self.window_size + 1, self.stride):
                self.index.append((seg_idx, start))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        seg_idx, start = self.index[idx]
        end = start + self.window_size
        mid = start + self.midpoint
        seg = self.segments[seg_idx]

        # Copy slice to ensure contiguous positive-stride arrays
        x = np.ascontiguousarray(seg.aggregate_norm[start:end], dtype=np.float32)
        y_seq = np.ascontiguousarray(seg.target_norm[start:end], dtype=np.float32)
        s_seq = np.ascontiguousarray(seg.on_state[start:end], dtype=np.float32)

        return {
            "x": torch.from_numpy(x).unsqueeze(0),  # (1, W)
            "y_seq": torch.from_numpy(y_seq),  # (W,)
            "s_seq": torch.from_numpy(s_seq),  # (W,)
            "y_mid": torch.tensor(float(seg.target_norm[mid]), dtype=torch.float32),
            "s_mid": torch.tensor(float(seg.on_state[mid]), dtype=torch.float32),
        }
