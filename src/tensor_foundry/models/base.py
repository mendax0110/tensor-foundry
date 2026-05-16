from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn


class TensorModelStrategy(nn.Module, ABC):
    @abstractmethod
    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Predict scalar values from normalized tensor coordinates."""
