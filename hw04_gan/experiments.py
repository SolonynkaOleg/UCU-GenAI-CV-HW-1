"""Controlled dataset/architecture ablations without imports from other homework."""

from __future__ import annotations

import csv
from dataclasses import asdict, replace
from pathlib import Path

from .data import DataConfig, make_loaders
from .training import GANConfig, evaluate_gan, train_gan, write_json


VARIANTS = {
    "vanilla": {"conditional": False, "patch": False, "feature_matching_weight": 0.0},
    "conditional": {"conditional": True, "patch": False, "feature_matching_weight": 0.0},
    "conditional_patch": {"conditional": True, "patch": True, "feature_matching_weight": 0.0},
    "conditional_fm": {"conditional": True, "patch": False, "feature_matching_weight": 10.0},
    "conditional_patch_fm": {"conditional": True, "patch": True, "feature_matching_weight": 10.0},
}


def profile_configs(profile: str, dataset: str, variant: str, seed: int = 42):
    """smoke: synthetic CPU; quick: truncated real data; full: all real data."""
    if profile not in {"smoke", "quick", "full"}:
        raise ValueError("profile must be 'smoke', 'quick', or 'full'.")
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    model = GANConfig(seed=seed, **VARIANTS[variant])
    data = DataConfig(dataset=dataset, seed=seed)
    if profile == "smoke":
        data.synthetic = True
        data.batch_size = 8
        data.synthetic_train_size = 24
        data.synthetic_eval_size = 16
        model.latent_dim = 16
        model.hidden_channels = 8
        model.epochs = 1
        model.max_steps_per_epoch = 2
        model.evaluation_max_batches = 2
        model.evaluation_samples = 16
        model.sample_every = 1
    elif profile == "quick":
        data.batch_size = 64
        data.train_limit = 4096
        data.test_limit = 512
        model.epochs = 3
        model.hidden_channels = 32
        model.evaluation_max_batches = 8
        model.sample_every = 1
    return data, model


def run_experiments(output_root: str | Path, data_root: str | Path = "data",
                    profile: str = "smoke", device: str = "cpu", seed: int = 42,
                    datasets=("mnist", "fashion_mnist"), variants=None,
                    training_overrides: dict | None = None) -> list[dict]:
    """Fit each model using train/validation only, then evaluate final weights on test."""
    variants = tuple(VARIANTS) if variants is None else tuple(variants)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset in datasets:
        for variant in variants:
            data_config, model_config = profile_configs(profile, dataset, variant, seed)
            if training_overrides:
                model_config = replace(model_config, **training_overrides)
            loaders = make_loaders(data_config, data_root)
            run_dir = output_root / profile / dataset / variant
            write_json(run_dir / "experiment.json", {
                "profile": profile, "dataset": dataset, "variant": variant,
                "data": asdict(data_config), "training": asdict(model_config),
                "quality_status": "Synthetic plumbing check only" if data_config.synthetic else
                                  "Inspect generated grids; diagnostics are not perceptual quality scores",
            })
            result = train_gan(loaders["train"], loaders["validation"], model_config, run_dir, device)
            test_metrics = evaluate_gan(result.generator, result.discriminator, loaders["test"], device,
                                        seed + 3000, model_config.evaluation_samples,
                                        model_config.evaluation_max_batches)
            write_json(run_dir / "test_metrics.json", test_metrics)
            row = {"dataset": dataset, "variant": variant, "profile": profile,
                   "synthetic": data_config.synthetic, "epochs": model_config.epochs,
                   "g_loss": result.history[-1]["g_loss"], "d_loss": result.history[-1]["d_loss"],
                   "g_adversarial_loss": result.history[-1]["g_adversarial_loss"],
                   "feature_matching_loss": result.history[-1]["feature_matching_loss"],
                   **{f"test_{key}": value for key, value in test_metrics.items()},
                   "run_dir": str(run_dir.resolve())}
            rows.append(row)
            print(f"{dataset:14s} {variant:23s} | G={row['g_loss']:.4f}, D={row['d_loss']:.4f}")
    write_json(output_root / profile / "comparison.json", rows)
    if rows:
        with (output_root / profile / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows
