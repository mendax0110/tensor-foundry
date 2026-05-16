from pathlib import Path

from tensor_foundry.config import DataConfig, ModelConfig, ProjectConfig, TrainConfig
from tensor_foundry.pipeline import run_training


def test_training_smoke(tmp_path: Path) -> None:
    cfg = ProjectConfig(
        data=DataConfig(size=8, rank=3, noise_std=0.01, train_ratio=0.75),
        train=TrainConfig(epochs=2, batch_size=64, learning_rate=1e-2, seed=1),
        model=ModelConfig(name="factorized", rank=4),
    )

    run_dir = run_training(cfg, tmp_path)
    assert (run_dir / "model.pt").exists()
    assert (run_dir / "summary.json").exists()
