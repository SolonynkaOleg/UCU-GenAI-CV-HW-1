"""Training, checkpoint selection, evaluation, and independent latent-size sweeps."""

import csv
import json
import math
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import DATASET_NAMES, DataLoaders, load_mnist_data, synthetic_loaders
from .model import Autoencoder
from .plotting import plot_history, plot_latent_comparison, plot_reconstructions


@dataclass(frozen=True)
class TrainConfig:
    latent_dim: int = 16
    base_channels: int = 32
    epochs: int = 30
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    seed: int = 42
    validation_size: int = 5000
    num_workers: int = 0
    limit_train: int | None = None
    limit_validation: int | None = None
    limit_test: int | None = None

    def __post_init__(self):
        for name in ("latent_dim", "base_channels", "epochs", "batch_size", "validation_size"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative.")
        if self.num_workers < 0:
            raise ValueError("num_workers must be nonnegative.")
        for name in ("limit_train", "limit_validation", "limit_test"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or value < 1):
                raise ValueError(f"{name} must be a positive integer or None.")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def _images(batch):
    return batch[0] if isinstance(batch, (list, tuple)) else batch


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: str | torch.device | None = None) -> dict:
    """Sum squared error over ALL pixels, then divide by their total count.

    This handles a smaller final batch correctly. ``mse`` is per pixel;
    ``squared_error_per_image`` is the average sum over an image's 784 pixels.
    """
    device = torch.device(device) if device is not None else next(model.parameters()).device
    was_training = model.training
    model.eval()
    squared_error, pixels, images = 0.0, 0, 0
    try:
        for batch in loader:
            inputs = _images(batch).to(device)
            error = (model(inputs) - inputs).square().sum().item()
            if not math.isfinite(error):
                raise FloatingPointError("Non-finite reconstruction error during evaluation.")
            squared_error += error
            pixels += inputs.numel()
            images += len(inputs)
    finally:
        model.train(was_training)
    if not images:
        raise ValueError("Cannot evaluate an empty dataset.")
    return {"mse": squared_error / pixels, "squared_error_per_image": squared_error / images,
            "images": images, "pixels": pixels}


def _save_json(value, path: Path):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[Autoencoder, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = TrainConfig(**checkpoint["config"])
    model = Autoencoder(config.latent_dim, config.base_channels).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def run_experiment(
    config: TrainConfig,
    loaders: DataLoaders,
    output_dir: str | Path,
    *,
    dataset_name: str,
    device: str | torch.device | None = None,
    verbose: bool = True,
) -> dict:
    """Train one bottleneck, restore the best validation epoch, then evaluate test."""
    if dataset_name not in (*DATASET_NAMES, "synthetic"):
        raise ValueError("Use mnist, fashion_mnist, or synthetic as dataset_name.")
    seed_everything(config.seed)
    # Reset shuffle order so every latent size sees the same ordering of examples.
    if loaders.train.generator is not None:
        loaders.train.generator.manual_seed(config.seed)
    device = resolve_device(device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_json({**asdict(config), "dataset": dataset_name, "device": str(device),
                "data_sizes": {"train": len(loaders.train.dataset),
                               "validation": len(loaders.validation.dataset),
                               "test": len(loaders.test.dataset)}}, output_dir / "config.json")
    model = Autoencoder(config.latent_dim, config.base_channels).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    initial_validation = evaluate(model, loaders.validation, device)
    best_validation = math.inf
    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        squared_error, pixels = 0.0, 0
        for batch in loaders.train:
            inputs = _images(batch).to(device)
            optimizer.zero_grad(set_to_none=True)
            residual = (model(inputs) - inputs).square()
            loss = residual.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss.")
            loss.backward()
            optimizer.step()
            squared_error += residual.detach().sum().item()
            pixels += inputs.numel()
        if not pixels:
            raise ValueError("Cannot train on an empty dataset.")
        validation = evaluate(model, loaders.validation, device)
        row = {"epoch": epoch, "train_mse": squared_error / pixels,
               "validation_mse": validation["mse"]}
        history.append(row)
        if validation["mse"] < best_validation:
            best_validation = validation["mse"]
            torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                        "config": asdict(config), "epoch": epoch, "dataset": dataset_name,
                        "validation_mse": best_validation}, output_dir / "best.pt")
        _save_json(history, output_dir / "history.json")
        if verbose:
            print(f"{dataset_name} latent={config.latent_dim} epoch={epoch}/{config.epochs} "
                  f"train MSE={row['train_mse']:.6f} validation MSE={row['validation_mse']:.6f}")

    model, checkpoint = load_checkpoint(output_dir / "best.pt", device)
    test_metrics = evaluate(model, loaders.test, device)
    results = {"dataset": dataset_name, "latent_dim": config.latent_dim,
               "input_dimensions": 784, "dimension_reduction_ratio": 784 / config.latent_dim,
               "parameters": sum(parameter.numel() for parameter in model.parameters()),
               "initial_validation_mse": initial_validation["mse"],
               "validation_mse": best_validation, "best_epoch": checkpoint["epoch"],
               "test_mse": test_metrics["mse"],
               "test_squared_error_per_image": test_metrics["squared_error_per_image"],
               "test_images": test_metrics["images"], "run_dir": str(output_dir)}
    _save_json(results, output_dir / "results.json")
    plot_history(history, output_dir / "loss.png")
    originals = _images(next(iter(loaders.test)))[:10].to(device)
    with torch.no_grad():
        reconstructions = model(originals)
    plot_reconstructions(originals, reconstructions, output_dir / "reconstructions.png")
    return results


def run_latent_sweep(
    *,
    datasets=("mnist", "fashion_mnist"),
    latent_sizes=(2, 8, 16, 32, 64),
    config: TrainConfig | None = None,
    data_root: str | Path = "data",
    output_dir: str | Path = "hw02_autoencoder/outputs/latent_sweep",
    device: str | torch.device | None = None,
    download: bool = True,
    verbose: bool = True,
) -> list[dict]:
    """Run comparable models; choose ``datasets=('synthetic',)`` for an offline smoke run."""
    config = config or TrainConfig()
    datasets, latent_sizes = tuple(datasets), tuple(latent_sizes)
    if not datasets or len(set(datasets)) != len(datasets):
        raise ValueError("Provide a nonempty, unique sequence of datasets.")
    if any(name not in (*DATASET_NAMES, "synthetic") for name in datasets):
        raise ValueError("Supported datasets: mnist, fashion_mnist, synthetic.")
    if not latent_sizes or len(set(latent_sizes)) != len(latent_sizes):
        raise ValueError("Provide a nonempty, unique sequence of latent sizes.")
    for size in latent_sizes:
        replace(config, latent_dim=size)  # Validate every model before starting expensive work.
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _save_json({"datasets": datasets, "latent_sizes": latent_sizes, "config": asdict(config)},
               output_dir / "sweep_config.json")
    results = []
    for dataset in datasets:
        options = dict(batch_size=config.batch_size, seed=config.seed, num_workers=config.num_workers,
                       limit_train=config.limit_train, limit_validation=config.limit_validation,
                       limit_test=config.limit_test)
        loaders = (synthetic_loaders(**options) if dataset == "synthetic" else
                   load_mnist_data(dataset, data_root, download=download,
                                   validation_size=config.validation_size, **options))
        for size in latent_sizes:
            results.append(run_experiment(
                replace(config, latent_dim=size), loaders, output_dir / dataset / f"latent_{size}",
                dataset_name=dataset, device=device, verbose=verbose,
            ))
    _save_json(results, output_dir / "comparison.json")
    with (output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    plot_latent_comparison(results, output_dir / "latent_size_vs_error.png")
    return results
