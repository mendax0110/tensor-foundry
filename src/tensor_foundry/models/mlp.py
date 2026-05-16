from __future__ import annotations

from typing import cast

import torch
from torch import nn

from .base import TensorModelStrategy


class MlpTensorRegressor(TensorModelStrategy):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.net(coords))
