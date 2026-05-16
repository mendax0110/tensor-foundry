from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch


@dataclass(slots=True)
class TrainSummary:
    best_val_loss: float
    final_train_loss: float
    epochs: int


class LocalExperimentRepository:
    def __init__(self, root: Path = Path("runs")) -> None:
        self.root = root

    def create_run_dir(self, prefix: str) -> Path:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        run_dir = self.root / f"{prefix}-{stamp}"
        run_dir.mkdir(parents=True, exist_ok=False)
        return run_dir

    def save_model(self, run_dir: Path, model: torch.nn.Module) -> None:
        torch.save(model.state_dict(), run_dir / "model.pt")

    def save_summary(self, run_dir: Path, summary: TrainSummary) -> None:
        (run_dir / "summary.json").write_text(json.dumps(asdict(summary), indent=2))
