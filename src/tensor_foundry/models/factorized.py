from __future__ import annotations

from typing import cast

import torch
from torch import nn

from .base import TensorModelStrategy


class FactorizedTensorRegressor(TensorModelStrategy):
    def __init__(self, size: int, rank: int) -> None:
        super().__init__()
        self.size = size
        self.rank = rank
        self.a = nn.Embedding(size, rank)
        self.b = nn.Embedding(size, rank)
        self.c = nn.Embedding(size, rank)
        nn.init.normal_(self.a.weight, std=0.1)
        nn.init.normal_(self.b.weight, std=0.1)
        nn.init.normal_(self.c.weight, std=0.1)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        idx = torch.clamp((coords * (self.size - 1)).round().long(), min=0, max=self.size - 1)
        x = self.a(idx[:, 0]) * self.b(idx[:, 1]) * self.c(idx[:, 2])
        return cast(torch.Tensor, x.sum(dim=-1, keepdim=True))
