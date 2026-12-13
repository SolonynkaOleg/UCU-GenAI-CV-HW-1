"""Training, deterministic held-out evaluation, checkpoints and CLI experiments."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import make_loaders, synthetic_loaders
from .model import RealNVP, RealNVPConfig
from .plotting import save_curves, save_grid


@dataclass(frozen=True)
class TrainConfig:
    dataset: str = "mnist"
    epochs: int = 40
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-6
    gradient_clip: float = 5.0
    validation_size: int = 5000
    seed: int = 42
    num_workers: int = 0
    sample_every: int = 5
    sample_count: int = 64
    eval_dequantization_samples: int = 1

    def __post_init__(self):
        if min(self.epochs, self.batch_size, self.sample_every, self.sample_count,
               self.eval_dequantization_samples) < 1:
            raise ValueError("Training, batch, sampling and evaluation counts must be positive.")
        if self.learning_rate <= 0 or self.gradient_clip <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid optimizer parameters.")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(seed)


def _metrics(nll_sum: float, examples: int, dimensions: int) -> dict:
    if examples == 0:
        raise ValueError("The data loader produced no examples.")
    nll = nll_sum / examples
    return {"nll_nats": nll, "bpd": nll / (dimensions * math.log(2.0)), "examples": examples}


@torch.no_grad()
def evaluate(model: RealNVP, loader, device: str | torch.device = "cpu", seed: int = 43,
             dequantization_samples: int = 1) -> dict:
    """Average log densities (the dequantization bound) over every held-out image.

    A fresh seeded generator gives the same noise for repeated evaluations on
    the same loader. Additional draws reduce Monte Carlo noise; this computes
    E[log p], not log E[p]. No samples or partial batches are dropped.
    """
    if dequantization_samples < 1:
        raise ValueError("dequantization_samples must be positive.")
    device = torch.device(device)
    model.eval()
    generator = make_generator(device, seed)
    total, examples = 0.0, 0
    for batch in loader:
        images = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(device)
        log_prob = sum(model.log_prob(images, generator) for _ in range(dequantization_samples)) / dequantization_samples
        if not bool(torch.isfinite(log_prob).all()):
            raise FloatingPointError("Non-finite held-out log likelihood.")
        total += float(-log_prob.double().sum())
        examples += len(images)
    result = _metrics(total, examples, model.dimensions)
    result["dequantization_samples"] = dequantization_samples
    return result


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[RealNVP, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = dict(checkpoint["model_config"])
    config["image_shape"] = tuple(config["image_shape"])
    model = RealNVP(RealNVPConfig(**config)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def fit(model: RealNVP, loaders: dict, config: TrainConfig, output_dir: str | Path,
        device: str | torch.device = "cpu", synthetic: bool = False) -> dict:
    """Fit on train, select by validation BPD, and leave test evaluation explicit."""
    output_dir = Path(output_dir)
    if (output_dir / "config.json").exists():
        raise FileExistsError(f"Run directory already contains an experiment: {output_dir}. Choose a new name.")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    model.to(device)
    seed_everything(config.seed)
    manifest = {"model": model.config_dict(), "training": asdict(config),
                "synthetic": synthetic, "torch_version": str(torch.__version__), "device": str(device),
                "metric": "uniform-dequantization NLL upper bound in nats/image and bits/dimension",
                "split_counts": {name: len(loader.dataset) for name, loader in loaders.items()}}
    (output_dir / "config.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs,
                                                          eta_min=config.learning_rate * 0.05)
    noise = make_generator(device, config.seed + 7)
    history, best_bpd, best_epoch = [], math.inf, 0
    start = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        nll_sum, examples = 0.0, 0
        for batch in loaders["train"]:
            images = (batch[0] if isinstance(batch, (list, tuple)) else batch).to(device)
            optimizer.zero_grad(set_to_none=True)
            nll = -model.log_prob(images, noise)
            loss = nll.mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Non-finite training loss.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            nll_sum += float(nll.detach().double().sum())
            examples += len(images)
        train_metrics = _metrics(nll_sum, examples, model.dimensions)
        val_metrics = evaluate(model, loaders["validation"], device, config.seed + 1,
                               config.eval_dequantization_samples)
        row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
               "train": train_metrics, "validation": val_metrics,
               "elapsed_seconds": time.perf_counter() - start}
        history.append(row)
        scheduler.step()
        checkpoint = {"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                      "scheduler_state": scheduler.state_dict(), "model_config": model.config_dict(),
                      "train_config": asdict(config), "epoch": epoch, "validation": val_metrics,
                      "synthetic": synthetic}
        torch.save(checkpoint, output_dir / "last.pt")
        if val_metrics["bpd"] < best_bpd:
            best_bpd, best_epoch = val_metrics["bpd"], epoch
            torch.save(checkpoint, output_dir / "best.pt")
        (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if epoch == 1 or epoch == config.epochs or epoch % config.sample_every == 0:
            model.eval()
            samples = model.sample(config.sample_count, generator=make_generator(device, config.seed + 99))
            prefix = "Synthetic smoke" if synthetic else config.dataset
            save_grid(samples, output_dir / f"samples_epoch_{epoch:03d}.png",
                      title=f"{prefix}: epoch {epoch}, temperature 1.0")
        print(f"Epoch {epoch:03d}/{config.epochs}: train {train_metrics['bpd']:.4f}, val {val_metrics['bpd']:.4f} BPD")
    selected, _ = load_checkpoint(output_dir / "best.pt", device)
    model.load_state_dict(selected.state_dict())
    model.eval()
    save_curves(history, output_dir / "curves.png")
    save_grid(model.sample(config.sample_count, generator=make_generator(device, config.seed + 99)),
              output_dir / "samples_best.png", title=f"{'Synthetic smoke' if synthetic else config.dataset}: selected checkpoint")
    summary = {"dataset": config.dataset, "synthetic": synthetic, "best_epoch": best_epoch,
               "best_validation_bpd": best_bpd, "epochs": config.epochs,
               "test": None, "checkpoint": "best.pt", "elapsed_seconds": time.perf_counter() - start}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def evaluate_selected_run(output_dir: str | Path, test_loader,
                          device: str | torch.device = "cpu", dequantization_samples: int = 4) -> dict:
    """Call once for the validation-selected configuration for each dataset."""
    output_dir = Path(output_dir)
    model, checkpoint = load_checkpoint(output_dir / "best.pt", device)
    metrics = evaluate(model, test_loader, device, checkpoint["train_config"]["seed"] + 2,
                       dequantization_samples)
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    summary["test"] = metrics
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return metrics


def experiment_configs(dataset: str) -> dict[str, tuple[RealNVPConfig, TrainConfig]]:
    """Change one architectural variable at a time; identical training budgets."""
    training = TrainConfig(dataset=dataset)
    baseline = RealNVPConfig()
    return {"baseline": (baseline, training),
            "wider": (replace(baseline, hidden_channels=96), training),
            "deeper": (replace(baseline, couplings_per_stage=4), training)}


def run_smoke(output_dir: str | Path, seed: int = 42, device: str | torch.device = "cpu") -> dict:
    """Offline, two-epoch exercise of the complete pipeline, including held-out test."""
    seed_everything(seed)
    model = RealNVP(RealNVPConfig(hidden_channels=8, couplings_per_stage=2, residual_blocks=0))
    config = TrainConfig(dataset="synthetic", epochs=2, batch_size=4, sample_count=16, seed=seed)
    loaders = synthetic_loaders(config.batch_size, seed)
    summary = fit(model, loaders, config, output_dir, device, synthetic=True)
    summary["test"] = evaluate_selected_run(output_dir, loaders["test"], device, dequantization_samples=1)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Offline synthetic pipeline check.")
    parser.add_argument("--dataset", choices=("mnist", "fashion_mnist"), default="mnist")
    parser.add_argument("--experiment", choices=("baseline", "wider", "deeper"), default="baseline")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--evaluate-test", action="store_true", help="Use only after selecting the configuration by validation.")
    args = parser.parse_args()
    if args.smoke:
        print(json.dumps(run_smoke(args.output_dir, device=args.device), indent=2))
        return
    model_config, train_config = experiment_configs(args.dataset)[args.experiment]
    if args.epochs is not None:
        train_config = replace(train_config, epochs=args.epochs)
    seed_everything(train_config.seed)
    loaders = make_loaders(args.dataset, args.data_dir, train_config.batch_size,
                           train_config.validation_size, train_config.seed, train_config.num_workers)
    result = fit(RealNVP(model_config), loaders, train_config, args.output_dir, args.device)
    if args.evaluate_test:
        result["test"] = evaluate_selected_run(args.output_dir, loaders["test"], args.device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
