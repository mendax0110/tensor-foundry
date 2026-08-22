from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from rich.console import Console
from torch.utils.data import DataLoader, random_split

from tensor_foundry.config import ProjectConfig
from tensor_foundry.data.synthetic import (
    TensorRegressionDataset,
    generate_low_rank_tensor,
    tensor_to_samples,
)
from tensor_foundry.experiments import LocalExperimentRepository, TrainSummary
from tensor_foundry.models.factory import build_model
from tensor_foundry.training import Trainer


console = Console()


def get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.cuda.get_device_properties(0)
        if device.major >= 7:
            return torch.device("cuda")

        console.print(
            f"[yellow]CUDA GPU {device.name} (compute capability "
            f"{device.major}.{device.minor}) is not supported by this "
            "PyTorch build; falling back to CPU.[/yellow]"
        )

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


device = get_device()
console.print(f"Using device: [bold]{device}[/bold]")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_training(config: ProjectConfig, output_dir: Path) -> Path:
    set_seed(config.train.seed)

    device = get_device()
    console.print(f"Using device: [bold]{device}[/bold]")

    tensor = generate_low_rank_tensor(
        size=config.data.size,
        rank=config.data.rank,
        noise_std=config.data.noise_std,
        seed=config.train.seed,
    )

    coords, targets = tensor_to_samples(tensor)
    dataset = TensorRegressionDataset(coords, targets)

    train_size = int(len(dataset) * config.data.train_ratio)
    val_size = len(dataset) - train_size

    train_set, val_set = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(config.train.seed),
    )

    loader_generator = torch.Generator().manual_seed(config.train.seed)

    train_loader = DataLoader(
        train_set,
        batch_size=config.train.batch_size,
        shuffle=True,
        generator=loader_generator,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=config.train.batch_size,
        shuffle=False,
    )

    model = build_model(
        config.model,
        tensor_size=config.data.size,
    )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=config.train.learning_rate,
        device=device,
    )

    result = trainer.fit(config.train.epochs)

    # Restore the best validation checkpoint before saving.
    model.load_state_dict(result.best_state_dict)

    repo = LocalExperimentRepository(root=output_dir)
    run_dir = repo.create_run_dir(prefix=config.model.name)

    repo.save_model(run_dir, model)
    repo.save_config(run_dir, config)
    repo.save_history(run_dir, result.history)

    repo.save_summary(
        run_dir,
        TrainSummary(
            best_val_loss=result.best_val_loss,
            final_train_loss=result.history[-1].train_loss,
            epochs=config.train.epochs,
        ),
    )

    console.print(f"Saved run to [bold]{run_dir}[/bold]")
    console.print(
        f"Final train loss={result.history[-1].train_loss:.6f}, "
        f"best val loss={result.best_val_loss:.6f}",
    )

    return run_dir
