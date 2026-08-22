from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass(slots=True)
class EpochMetrics:
    epoch: int
    train_loss: float
    val_loss: float


@dataclass(slots=True)
class TrainingResult:
    history: list[EpochMetrics]
    best_val_loss: float
    best_state_dict: dict[str, torch.Tensor]


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
        val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
        learning_rate: float,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.device = device

    def fit(self, epochs: int) -> TrainingResult:
        history: list[EpochMetrics] = []
        best_val_loss = float("inf")
        best_state_dict: dict[str, torch.Tensor] = {}

        for epoch in range(1, epochs + 1):
            train_loss = self._train_epoch()
            val_loss = self._validate_epoch()

            metrics = EpochMetrics(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
            )
            history.append(metrics)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state_dict = deepcopy(self.model.state_dict())

        return TrainingResult(
            history=history,
            best_val_loss=best_val_loss,
            best_state_dict=best_state_dict,
        )

    def _train_epoch(self) -> float:
        self.model.train()
        total = 0.0
        batches = 0

        for coords, targets in self.train_loader:
            coords = coords.to(self.device)
            targets = targets.to(self.device)

            preds = self.model(coords)
            loss = self.criterion(preds, targets)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total += float(loss.detach().cpu().item())
            batches += 1

        return total / max(1, batches)

    @torch.no_grad()
    def _validate_epoch(self) -> float:
        self.model.eval()
        total = 0.0
        batches = 0

        for coords, targets in self.val_loader:
            coords = coords.to(self.device)
            targets = targets.to(self.device)

            preds = self.model(coords)
            loss = self.criterion(preds, targets)

            total += float(loss.detach().cpu().item())
            batches += 1

        return total / max(1, batches)
