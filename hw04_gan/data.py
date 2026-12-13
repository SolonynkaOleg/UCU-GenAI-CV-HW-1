"""Independent GAN data pipeline. Real datasets are imported only when requested."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset, Subset, random_split


@dataclass
class DataConfig:
    dataset: str = "mnist"
    batch_size: int = 128
    seed: int = 42
    synthetic: bool = False
    validation_size: int = 5000
    train_limit: int | None = None
    test_limit: int | None = None
    synthetic_train_size: int = 64
    synthetic_eval_size: int = 32
    num_workers: int = 0
    download: bool = True


def synthetic_dataset(size: int, seed: int = 42, dataset: str = "mnist") -> TensorDataset:
    """Create independent class-dependent toy images; never describe these as MNIST."""
    if size < 1:
        raise ValueError("Synthetic dataset size must be positive.")
    rng = torch.Generator().manual_seed(seed)
    labels = torch.arange(size) % 10
    axis = torch.linspace(-1, 1, 28)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    images = []
    for label in labels.tolist():
        offset = 0.18 * torch.randn(2, generator=rng)
        radius = ((xx - offset[0]) ** 2 + (yy - offset[1]) ** 2).sqrt()
        if dataset == "fashion_mnist":
            shape = ((xx - offset[0]).abs() < (0.18 + 0.025 * label)) & (yy.abs() < 0.6)
            intensity = shape.float()
        else:
            intensity = torch.exp(-((radius - (0.15 + 0.035 * label)) / 0.09) ** 2)
        intensity = (intensity + 0.025 * torch.rand(28, 28, generator=rng)).clamp(0, 1)
        images.append(intensity.unsqueeze(0) * 2 - 1)
    return TensorDataset(torch.stack(images), labels.long())


def make_loaders(config: DataConfig, data_root: str | Path = "data") -> dict[str, DataLoader]:
    """Use seeded train/validation split and the official untouched test split."""
    if config.dataset not in {"mnist", "fashion_mnist"}:
        raise ValueError("dataset must be 'mnist' or 'fashion_mnist'.")
    if config.batch_size < 1 or config.num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers nonnegative.")
    if config.synthetic:
        datasets = {
            "train": synthetic_dataset(config.synthetic_train_size, config.seed, config.dataset),
            "validation": synthetic_dataset(config.synthetic_eval_size, config.seed + 1, config.dataset),
            "test": synthetic_dataset(config.synthetic_eval_size, config.seed + 2, config.dataset),
        }
    else:
        from torchvision import datasets as tv_datasets, transforms

        dataset_cls = tv_datasets.MNIST if config.dataset == "mnist" else tv_datasets.FashionMNIST
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
        all_train = dataset_cls(str(data_root), train=True, download=config.download, transform=transform)
        if not 0 < config.validation_size < len(all_train):
            raise ValueError("validation_size must leave nonempty train and validation splits.")
        train, validation = random_split(
            all_train, [len(all_train) - config.validation_size, config.validation_size],
            generator=torch.Generator().manual_seed(config.seed),
        )
        test = dataset_cls(str(data_root), train=False, download=config.download, transform=transform)
        datasets = {"train": train, "validation": validation, "test": test}
    for split, limit in (("train", config.train_limit), ("test", config.test_limit)):
        if limit is not None:
            if limit < 1:
                raise ValueError("Dataset limits must be positive.")
            datasets[split] = Subset(datasets[split], range(min(limit, len(datasets[split]))))
    return {
        name: DataLoader(dataset, batch_size=config.batch_size, shuffle=name == "train",
                         generator=torch.Generator().manual_seed(config.seed),
                         num_workers=config.num_workers, drop_last=False)
        for name, dataset in datasets.items()
    }
