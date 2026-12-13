"""Reproducible VAE experiments: validation selection, held-out test and artefacts.

Run ``python -m hw03_vae.train --help`` or use the root 03_vae notebook.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import math
from pathlib import Path
import platform
import time

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from .data import DataLoaders, make_loaders, seed_everything, synthetic_loaders
from .models import ELBOTerms, ModelConfig, VAE, elbo_terms
from .plotting import plot_history, save_image_grid


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str = "mnist"
    model: ModelConfig = field(default_factory=ModelConfig)
    epochs: int = 30
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    beta: float = 1.0
    seed: int = 42
    split_seed: int = 42
    validation_size: int = 5000
    num_workers: int = 0
    device: str = "auto"
    evaluation_samples: int = 5
    evaluation_seed: int = 2026
    gradient_clip: float = 10.0
    train_limit: int | None = None
    validation_limit: int | None = None
    test_limit: int | None = None
    run_name: str | None = None

    def __post_init__(self) -> None:
        if self.dataset not in {"mnist", "fashion_mnist", "synthetic"}:
            raise ValueError("dataset must be mnist, fashion_mnist or synthetic.")
        if min(self.epochs, self.batch_size, self.evaluation_samples, self.validation_size) < 1:
            raise ValueError("Epochs, batch size, evaluation samples and validation size must be positive.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative.")
        if not math.isfinite(self.beta) or self.beta < 0:
            raise ValueError("beta must be finite and nonnegative.")
        if not math.isfinite(self.gradient_clip) or self.gradient_clip <= 0:
            raise ValueError("gradient_clip must be finite and positive.")
        if self.num_workers < 0:
            raise ValueError("num_workers must be nonnegative.")
        for limit in (self.train_limit, self.validation_limit, self.test_limit):
            if limit is not None and limit < 1:
                raise ValueError("Dataset limits must be positive or None.")
        if self.run_name and (
            Path(self.run_name).name != self.run_name or self.run_name in {".", ".."}
            or "/" in self.run_name or "\\" in self.run_name
        ):
            raise ValueError("run_name must be a single folder name.")


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _images(batch) -> Tensor:
    return batch[0] if isinstance(batch, (tuple, list)) else batch


def _empty_metrics() -> dict[str, float]:
    return {
        "objective_nats": 0.0,
        "negative_elbo_nats": 0.0,
        "reconstruction_nll_nats": 0.0,
        "kl_nats": 0.0,
    }


def _add_metrics(total: dict[str, float], terms: ELBOTerms, scale: float = 1.0) -> None:
    for key, vector in (
        ("objective_nats", terms.objective),
        ("negative_elbo_nats", terms.negative_elbo),
        ("reconstruction_nll_nats", terms.reconstruction_nll),
        ("kl_nats", terms.kl),
    ):
        total[key] += float(vector.detach().sum()) * scale


def _finish_metrics(total: dict[str, float], examples: int) -> dict[str, float]:
    if examples < 1:
        raise ValueError("Cannot evaluate or train on an empty loader.")
    metrics = {key: value / examples for key, value in total.items()}
    metrics["elbo_nats"] = -metrics["negative_elbo_nats"]
    metrics["negative_elbo_bits_per_pixel"] = metrics["negative_elbo_nats"] / (784 * math.log(2))
    metrics["examples"] = examples
    if not all(math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError("Non-finite VAE metric encountered.")
    return metrics


def train_epoch(
    model: VAE, loader: DataLoader, optimizer: torch.optim.Optimizer,
    beta: float = 1.0, gradient_clip: float = 10.0,
) -> dict[str, float]:
    model.train()
    device = next(model.parameters()).device
    total, examples = _empty_metrics(), 0
    for batch in loader:
        images = _images(batch).to(device)
        if not bool(((images == 0) | (images == 1)).all()):
            raise ValueError("This Bernoulli experiment expects binarized input images.")
        optimizer.zero_grad(set_to_none=True)
        terms = elbo_terms(images, model(images), beta=beta)
        if not bool(torch.isfinite(terms.loss)):
            raise FloatingPointError("Non-finite VAE objective encountered.")
        terms.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip, error_if_nonfinite=True)
        optimizer.step()
        _add_metrics(total, terms)
        examples += len(images)
    return _finish_metrics(total, examples)


@torch.no_grad()
def evaluate(
    model: VAE, loader: DataLoader, beta: float = 1.0,
    samples: int = 5, seed: int = 2026,
) -> dict[str, float]:
    """An MC estimate of the ELBO, *not* exact data likelihood or an IWAE bound.

    Reconstruction is averaged across samples; no-flow KL is analytic. A local
    latent RNG gives repeatable posterior samples without reseeding training.
    """
    if samples < 1:
        raise ValueError("samples must be positive.")
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    total, examples = _empty_metrics(), 0
    try:
        for batch in loader:
            images = _images(batch).to(device)
            if not bool(((images == 0) | (images == 1)).all()):
                raise ValueError("This Bernoulli experiment expects binarized input images.")
            for _ in range(samples):
                terms = elbo_terms(images, model(images, generator=generator), beta=beta)
                _add_metrics(total, terms, scale=1 / samples)
            examples += len(images)
    finally:
        model.train(was_training)
    return _finish_metrics(total, examples)


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _checkpoint(model: VAE, optimizer, epoch: int, best_epoch: int, best_value: float, config) -> dict:
    return {
        "model_config": asdict(model.config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_epoch": best_epoch,
        "best_validation_negative_elbo": best_value,
        "experiment_config": asdict(config),
    }


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[VAE, dict]:
    """Load this homework's tensor/basic-type checkpoint without pickle objects."""
    checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
    model = VAE(ModelConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


@dataclass
class RunResult:
    model: VAE
    config: ExperimentConfig
    history: list[dict]
    test_metrics: dict[str, float]
    run_dir: Path
    best_epoch: int


def run_experiment(
    config: ExperimentConfig, data_root: str | Path = "data",
    output_root: str | Path = "hw03_vae/outputs", loaders: DataLoaders | None = None,
    download: bool = True, verbose: bool = True,
) -> RunResult:
    """Fit on train, select on validation, test the best checkpoint once, save plots.

    `loaders` permits completely offline integration tests. Full MNIST/Fashion
    experiments are explicit; they are never downloaded by a synthetic run.
    Every invocation creates a new directory; an existing named run is refused.
    """
    seed_everything(config.seed)
    device = resolve_device(config.device)
    if loaders is None:
        if config.dataset == "synthetic":
            loaders = synthetic_loaders(config.batch_size, config.seed)
        else:
            loaders = make_loaders(
                config.dataset, data_root, config.batch_size, config.validation_size,
                config.seed, config.split_seed, config.num_workers, download,
                config.train_limit, config.validation_limit, config.test_limit,
            )
    if loaders.dataset != config.dataset:
        raise ValueError("Loader dataset and experiment dataset must agree.")
    variant = "flow_vae" if config.model.flow_steps else "vae"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    name = config.run_name or f"{config.dataset}_{variant}_z{config.model.latent_dim}_beta{config.beta:g}_{stamp}"
    run_dir = Path(output_root).expanduser().resolve() / name
    run_dir.mkdir(parents=True, exist_ok=False)
    model = VAE(config.model).to(device)
    _write_json(run_dir / "config.json", {
        **asdict(config), "resolved_device": str(device),
        "data_root": str(Path(data_root).expanduser().resolve()),
        "sizes": loaders.sizes(), "observation_protocol": loaders.observation,
        "selection_metric": "minimum validation negative_elbo_nats (unweighted, including beta runs)",
        "units": "nats/image; dimensions summed, examples averaged",
        "evaluation": "MC ELBO; analytic KL without flow; sampled KL with flow",
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "environment": {"python": platform.python_version(), "torch": torch.__version__},
    })
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    history, best_value, best_epoch = [], math.inf, 0
    for epoch in range(1, config.epochs + 1):
        start = time.perf_counter()
        train_metrics = train_epoch(model, loaders.train, optimizer, config.beta, config.gradient_clip)
        validation_metrics = evaluate(
            model, loaders.validation, config.beta,
            config.evaluation_samples, config.evaluation_seed,
        )
        row = {
            "epoch": epoch, "seconds": time.perf_counter() - start,
            "train": train_metrics, "validation": validation_metrics,
        }
        history.append(row)
        improved = validation_metrics["negative_elbo_nats"] < best_value
        if improved:
            best_value, best_epoch = validation_metrics["negative_elbo_nats"], epoch
        checkpoint = _checkpoint(model, optimizer, epoch, best_epoch, best_value, config)
        if improved:
            torch.save(checkpoint, run_dir / "best.pt")
        torch.save(checkpoint, run_dir / "last.pt")
        _write_json(run_dir / "history.json", history)
        if verbose:
            print(
                f"{config.dataset} {variant} beta={config.beta:g} | "
                f"epoch {epoch:03d}/{config.epochs} | "
                f"train -ELBO {train_metrics['negative_elbo_nats']:.2f} | "
                f"val -ELBO {validation_metrics['negative_elbo_nats']:.2f} nats/image"
            )
    model, _ = load_checkpoint(run_dir / "best.pt", device)
    test_metrics = evaluate(
        model, loaders.test, config.beta,
        config.evaluation_samples, config.evaluation_seed + 1,
    )
    _write_json(run_dir / "test_metrics.json", {
        **test_metrics, "best_epoch": best_epoch,
        "warning": "ELBO estimate, not exact log-likelihood; synthetic is pipeline testing only",
    })
    plot_history(history, run_dir / "curves.png")
    fixed_images = _images(next(iter(loaders.validation)))[:8].to(device)
    reconstructions = model.reconstruct(fixed_images)
    count = len(fixed_images)
    save_image_grid(
        torch.cat((fixed_images, reconstructions)), run_dir / "reconstructions.png", columns=count,
        title="Fixed validation images and deterministic reconstructions (Bernoulli means)",
        row_labels=["Binary input", "Reconstruction"],
    )
    save_image_grid(
        model.sample(64, seed=config.evaluation_seed), run_dir / "samples.png",
        title=f"{config.dataset} {variant}: standard-normal prior samples, Bernoulli means",
    )
    save_image_grid(
        model.sample(64, seed=config.evaluation_seed, binary=True), run_dir / "samples_binary.png",
        title=f"{config.dataset} {variant}: sampled binary observations",
    )
    traversal = model.latent_traversal()
    save_image_grid(
        traversal.flatten(0, 1), run_dir / "traversals.png", columns=traversal.shape[1],
        title="Prior latent traversal: -3 to +3 about z=0; rows vary one coordinate",
        row_labels=[f"z[{index}]" for index in range(len(traversal))],
    )
    return RunResult(model, config, history, test_metrics, run_dir, best_epoch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("mnist", "fashion_mnist", "synthetic"), default="synthetic")
    parser.add_argument("--variant", choices=("vae", "flow"), default="vae")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("hw03_vae/outputs"))
    args = parser.parse_args()
    synthetic = args.dataset == "synthetic"
    if synthetic:
        torch.set_num_threads(1)
    model_config = ModelConfig(
        latent_dim=args.latent_dim, flow_steps=4 if args.variant == "flow" else 0,
        base_channels=4 if synthetic else 32,
        hidden_dim=32 if synthetic else 256, flow_hidden_dim=32 if synthetic else 128,
    )
    config = ExperimentConfig(
        dataset=args.dataset, model=model_config, epochs=args.epochs, beta=args.beta,
        batch_size=args.batch_size, seed=args.seed, device=args.device,
    )
    result = run_experiment(config, args.data_root, args.output_root)
    print(f"Best epoch: {result.best_epoch}; outputs: {result.run_dir}")
    print(json.dumps(result.test_metrics, indent=2))


if __name__ == "__main__":
    main()
