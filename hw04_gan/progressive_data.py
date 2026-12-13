"""Seeded CIFAR-10 splits and an offline RGB smoke dataset for progressive GANs."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Subset, TensorDataset, random_split


@dataclass
class CIFARDataConfig:
    seed: int = 42
    synthetic: bool = False
    validation_size: int = 5000
    train_limit: int | None = None
    validation_limit: int | None = None
    test_limit: int | None = None
    synthetic_train_size: int = 32
    synthetic_eval_size: int = 16
    download: bool = True
    archive_url: str | None = None


def synthetic_rgb_dataset(size: int, seed: int):
    if size < 1:
        raise ValueError("size must be positive.")
    rng = torch.Generator().manual_seed(seed)
    # Colored low-frequency shapes plus weak texture; explicitly not CIFAR-10.
    colors = torch.rand(size, 3, 4, 4, generator=rng)
    smooth = torch.nn.functional.interpolate(colors, size=32, mode="bilinear", align_corners=False)
    images = (smooth + 0.04 * torch.rand(size, 3, 32, 32, generator=rng)).clamp(0, 1) * 2 - 1
    return TensorDataset(images, torch.arange(size) % 10)


def make_cifar10_datasets(config: CIFARDataConfig, data_root: str | Path = "data"):
    if config.synthetic:
        result = {
            "train": synthetic_rgb_dataset(config.synthetic_train_size, config.seed),
            "validation": synthetic_rgb_dataset(config.synthetic_eval_size, config.seed + 1),
            "test": synthetic_rgb_dataset(config.synthetic_eval_size, config.seed + 2),
        }
    else:
        from torchvision import datasets, transforms

        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
        if config.archive_url and config.download:
            try:
                train = datasets.CIFAR10(str(data_root), train=True, transform=transform, download=False)
            except RuntimeError:
                from torchvision.datasets.utils import download_and_extract_archive

                # Explicit mirror override, verified against torchvision's official checksum.
                download_and_extract_archive(config.archive_url, str(data_root),
                                             filename=datasets.CIFAR10.filename,
                                             md5=datasets.CIFAR10.tgz_md5)
                train = datasets.CIFAR10(str(data_root), train=True, transform=transform, download=False)
        else:
            train = datasets.CIFAR10(str(data_root), train=True, transform=transform, download=config.download)
        if not 0 < config.validation_size < len(train):
            raise ValueError("validation_size must leave nonempty training and validation splits.")
        training, validation = random_split(
            train, [len(train) - config.validation_size, config.validation_size],
            generator=torch.Generator().manual_seed(config.seed),
        )
        result = {"train": training, "validation": validation,
                  "test": datasets.CIFAR10(str(data_root), train=False, transform=transform, download=False)}
    for split, limit in (("train", config.train_limit), ("validation", config.validation_limit),
                         ("test", config.test_limit)):
        if limit is not None:
            if limit < 1:
                raise ValueError("Dataset limits must be positive.")
            result[split] = Subset(result[split], range(min(limit, len(result[split]))))
    return result
