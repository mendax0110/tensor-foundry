from __future__ import annotations

from tensor_foundry.config import ModelConfig

from .base import TensorModelStrategy
from .factorized import FactorizedTensorRegressor
from .mlp import MlpTensorRegressor


class ModelFactory:
    @staticmethod
    def build(config: ModelConfig, tensor_size: int) -> TensorModelStrategy:
        if config.name == "mlp":
            return MlpTensorRegressor(hidden_dim=config.hidden_dim)
        if config.name == "factorized":
            return FactorizedTensorRegressor(size=tensor_size, rank=config.rank)
        raise ValueError(f"Unsupported model: {config.name}")


def build_model(config: ModelConfig, tensor_size: int) -> TensorModelStrategy:
    return ModelFactory.build(config, tensor_size)
