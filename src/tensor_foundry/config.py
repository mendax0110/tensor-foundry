from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass(slots=True)
class DataConfig:
    size: int = 24
    rank: int = 4
    noise_std: float = 0.02
    train_ratio: float = 0.8


@dataclass(slots=True)
class TrainConfig:
    epochs: int = 60
    batch_size: int = 256
    learning_rate: float = 1e-3
    seed: int = 7


@dataclass(slots=True)
class ModelConfig:
    name: str = "factorized"
    hidden_dim: int = 64
    rank: int = 8


@dataclass(slots=True)
class ProjectConfig:
    data: DataConfig
    train: TrainConfig
    model: ModelConfig


DEFAULT_CONFIG = ProjectConfig(data=DataConfig(), train=TrainConfig(), model=ModelConfig())


def load_config(path: Path) -> ProjectConfig:
    raw = yaml.safe_load(path.read_text())
    return ProjectConfig(
        data=DataConfig(**raw.get("data", {})),
        train=TrainConfig(**raw.get("train", {})),
        model=ModelConfig(**raw.get("model", {})),
    )


def write_default_config(path: Path) -> None:
    payload = {
        "data": asdict(DEFAULT_CONFIG.data),
        "train": asdict(DEFAULT_CONFIG.train),
        "model": asdict(DEFAULT_CONFIG.model),
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
