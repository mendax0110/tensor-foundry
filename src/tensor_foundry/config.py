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

    def __post_init__(self) -> None:
        if self.size < 2:
            raise ValueError("data.size must be >= 2")
        if self.rank < 1:
            raise ValueError("data.rank must be >= 1")
        if self.noise_std < 0:
            raise ValueError("data.noise_std must be >= 0")
        if not 0 < self.train_ratio < 1:
            raise ValueError("data.train_ratio must be between 0 and 1")


@dataclass(slots=True)
class TrainConfig:
    epochs: int = 60
    batch_size: int = 256
    learning_rate: float = 1e-3
    seed: int = 7

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("train.epochs must be >= 1")
        if self.batch_size < 1:
            raise ValueError("train.batch_size must be >= 1")
        if self.learning_rate <= 0:
            raise ValueError("train.learning_rate must be > 0")


@dataclass(slots=True)
class ModelConfig:
    name: str = "factorized"
    hidden_dim: int = 64
    rank: int = 8

    def __post_init__(self) -> None:
        if self.name not in {"mlp", "factorized"}:
            raise ValueError(f"Unsupported model: {self.name}")
        if self.hidden_dim < 1:
            raise ValueError("model.hidden_dim must be >= 1")
        if self.rank < 1:
            raise ValueError("model.rank must be >= 1")


@dataclass(slots=True)
class ProjectConfig:
    data: DataConfig
    train: TrainConfig
    model: ModelConfig


DEFAULT_CONFIG = ProjectConfig(
    data=DataConfig(),
    train=TrainConfig(),
    model=ModelConfig(),
)


def load_config(path: Path) -> ProjectConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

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

    path.write_text(
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )
