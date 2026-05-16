from tensor_foundry.config import ModelConfig
from tensor_foundry.models.factory import build_model


def test_build_factorized_model() -> None:
    model = build_model(ModelConfig(name="factorized", rank=4), tensor_size=16)
    assert model is not None


def test_build_mlp_model() -> None:
    model = build_model(ModelConfig(name="mlp", hidden_dim=32), tensor_size=16)
    assert model is not None
