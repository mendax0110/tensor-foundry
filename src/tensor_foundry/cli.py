from __future__ import annotations

from pathlib import Path

import typer

from tensor_foundry.config import load_config, write_default_config
from tensor_foundry.pipeline import run_training

app = typer.Typer(help="Tensor Foundry: low-rank tensor regression playground")


@app.command()
def init_config(path: Path = Path("config.yaml")) -> None:
    """Write a starter config file."""
    write_default_config(path)
    typer.echo(f"Wrote {path}")


@app.command()
def train(
    config: Path = Path("config.yaml"),
    output: Path = Path("runs"),
) -> None:
    """Train a tensor regressor from config."""
    cfg = load_config(config)
    run_training(cfg, output)


def main() -> None:
    app()
