"""Example: python -m hw04_gan --profile full --device cuda --epochs 50."""

import argparse
from pathlib import Path

import torch

from .experiments import run_experiments


def main():
    parser = argparse.ArgumentParser(description="Independent GAN/cGAN/PatchGAN/feature matching experiments")
    parser.add_argument("--profile", choices=("smoke", "quick", "full"), default="smoke")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/hw04_gan"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    arguments = parser.parse_args()
    if arguments.profile == "smoke":
        torch.set_num_threads(1)
    device = arguments.device or ("cuda" if torch.cuda.is_available() and arguments.profile != "smoke" else "cpu")
    overrides = {"epochs": arguments.epochs} if arguments.epochs is not None else None
    run_experiments(arguments.output_root, arguments.data_root, arguments.profile,
                    device, arguments.seed, training_overrides=overrides)


if __name__ == "__main__":
    main()
