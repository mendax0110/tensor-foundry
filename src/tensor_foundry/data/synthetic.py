from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import Dataset


@dataclass(slots=True)
class TensorRegressionDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    coordinates: torch.Tensor
    targets: torch.Tensor

    def __len__(self) -> int:
        return int(self.coordinates.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.coordinates[idx], self.targets[idx]


def generate_low_rank_tensor(
    size: int,
    rank: int,
    noise_std: float,
    seed: int,
) -> npt.NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, 1.0, size=(size, rank))
    b = rng.normal(0.0, 1.0, size=(size, rank))
    c = rng.normal(0.0, 1.0, size=(size, rank))
    base = np.einsum("ir,jr,kr->ijk", a, b, c)
    noise = rng.normal(0.0, noise_std, size=base.shape)
    result: npt.NDArray[np.float32] = (base + noise).astype(np.float32)
    return result


def tensor_to_samples(tensor: npt.NDArray[np.float32]) -> tuple[torch.Tensor, torch.Tensor]:
    size = tensor.shape[0]
    grid = np.stack(
        np.meshgrid(np.arange(size), np.arange(size), np.arange(size), indexing="ij"), axis=-1
    )
    coords = grid.reshape(-1, 3).astype(np.float32)
    coords /= float(size - 1)
    targets = tensor.reshape(-1, 1)
    return torch.from_numpy(coords), torch.from_numpy(targets)
