"""Progressive CIFAR-10 bonus runner, independent of the ten MNIST GAN runs."""

from dataclasses import asdict
from pathlib import Path

import torch

from .progressive_data import CIFARDataConfig, make_cifar10_datasets
from .progressive_training import ProgressiveConfig, evaluate_progressive, train_progressive
from .training import write_json


def progressive_profile_configs(profile="smoke", seed=42):
    if profile not in {"smoke", "quick", "full"}:
        raise ValueError("profile must be smoke, quick, or full.")
    data = CIFARDataConfig(seed=seed)
    model = ProgressiveConfig(seed=seed)
    if profile == "smoke":
        data.synthetic = True
        model = ProgressiveConfig(
            seed=seed, latent_dim=16, channels=(8, 8, 4, 4), batch_sizes=(4, 4, 4, 4),
            fade_steps=(0, 2, 2, 2), stabilization_steps=(1, 1, 1, 1),
            fixed_sample_count=8, evaluation_samples=8, evaluation_max_batches=2, checkpoint_every=1,
        )
    elif profile == "quick":
        data.train_limit, data.validation_limit, data.test_limit = 1024, 128, 128
        model = ProgressiveConfig(
            seed=seed, latent_dim=32, channels=(32, 32, 16, 8), batch_sizes=(16, 16, 16, 16),
            fade_steps=(0, 10, 10, 10), stabilization_steps=(20, 20, 20, 20),
            fixed_sample_count=16, evaluation_samples=32, evaluation_max_batches=4,
        )
    return data, model


def run_progressive_experiment(output_dir, data_root="data", profile="smoke", device="cpu", seed=42,
                               data_config=None, training_config=None, resume_from=None, max_updates=None):
    default_data, default_training = progressive_profile_configs(profile, seed)
    data_config = default_data if data_config is None else data_config
    training_config = default_training if training_config is None else training_config
    training_config.validate()
    output_dir = Path(output_dir)
    splits = make_cifar10_datasets(data_config, data_root)
    write_json(output_dir / "experiment.json", {
        "dataset": "synthetic_rgb" if data_config.synthetic else "cifar10", "profile": profile,
        "data": asdict(data_config), "training": asdict(training_config),
        "split_sizes": {name: len(dataset) for name, dataset in splits.items()},
        "quality_status": "Offline synthetic verification only" if data_config.synthetic else
                          "Inspect generations; completion of schedule alone does not establish convergence",
    })
    result = train_progressive(splits["train"], splits["validation"], training_config,
                               output_dir, device, resume_from, max_updates)
    summary = {"synthetic": data_config.synthetic, "profile": profile, **result.progress,
               "checkpoint_path": str(result.checkpoint_path.resolve())}
    if result.progress["completed"]:
        test_metrics = evaluate_progressive(
            result.generator, result.discriminator, splits["test"], stage=3, alpha=1.0,
            device=device, batch_size=training_config.batch_sizes[-1],
            sample_count=training_config.evaluation_samples,
            max_batches=training_config.evaluation_max_batches, seed=seed + 3000,
        )
        summary["test_metrics"] = test_metrics
        write_json(output_dir / "test_metrics.json", test_metrics)
    write_json(output_dir / "summary.json", summary)
    print(f"Progressive {'synthetic smoke' if data_config.synthetic else 'CIFAR-10'}: "
          f"{result.progress['next_index']}/{result.progress['total_updates']} updates, "
          f"last stage {result.progress['last_point']['resolution']} px")
    return result, summary


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Progressive growing WGAN-GP on RGB CIFAR-10")
    parser.add_argument("--profile", choices=("smoke", "quick", "full"), default="smoke")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/hw04_gan/progressive_cifar10"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    args = parser.parse_args()
    if args.profile == "smoke":
        torch.set_num_threads(1)
    device = args.device or ("cuda" if torch.cuda.is_available() and args.profile != "smoke" else "cpu")
    run_progressive_experiment(args.output_dir / args.profile, args.data_root,
                               args.profile, device, resume_from=args.resume_from)


if __name__ == "__main__":
    main()
