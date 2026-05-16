# tensor-foundry

AI project for experimenting with **3D low-rank tensor regression** using:

- **NumPy** for synthetic tensor generation
- **PyTorch** for model training
- **Typer** for CLI workflows
- **Sphinx** for documentation
- **uv** for Python dependency and environment management

## Project structure

```text
tensor-foundry/
├── docs/                     # Sphinx docs
├── src/tensor_foundry/
│   ├── cli.py                # CLI entrypoints
│   ├── config.py             # Typed config model + YAML loading
│   ├── data/                 # Synthetic tensor data generation
│   ├── models/               # Strategy implementations + factory
│   ├── training.py           # Trainer abstraction
│   ├── experiments.py        # Local run repository
│   └── pipeline.py           # End-to-end orchestration
├── tests/
└── pyproject.toml
```

## Design

- **Strategy pattern**: interchangeable model strategies (`MlpTensorRegressor`, `FactorizedTensorRegressor`)
- **Factory pattern**: model construction via `ModelFactory`
- **Repository pattern**: persisted artifacts via `LocalExperimentRepository`

## Quickstart

```bash
uv sync
cp config.example.yaml config.yaml
uv run tensor-foundry train --config config.yaml --output runs
```

# Quickstart (C++)
```
cd tensor-foundry-cpp
mkdir build
cmake ..
cmake --build . --config Release
./build/tensor_foundry_app
./build/tensor_foundry_visualize_mlp (this generates a .dotfile that can be visualized with Graphviz)
dot -Tpng artifacts/mlp.dot -o artifacts/mlp.png
```

## Docs

```bash
uv run sphinx-build -b html docs/source docs/build
```

Open `docs/build/index.html`.
