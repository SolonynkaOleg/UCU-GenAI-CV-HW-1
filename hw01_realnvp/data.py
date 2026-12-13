"""Independent MNIST loaders and offline synthetic data for this homework."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset, random_split


def make_loaders(dataset: str, data_dir: str | Path, batch_size: int = 128,
                 validation_size: int = 5000, seed: int = 42, num_workers: int = 0,
                 download: bool = True) -> dict[str, DataLoader]:
    """Split official training data; keep the entire official test set held out."""
    if dataset not in {"mnist", "fashion_mnist"}:
        raise ValueError("dataset must be 'mnist' or 'fashion_mnist'.")
    if not 1 <= validation_size < 60000:
        raise ValueError("validation_size must be between 1 and 59999.")
    # Import lazily: unit tests and synthetic smoke runs need no torchvision.
    try:
        from torchvision import datasets, transforms
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("MNIST loading requires a working torchvision installation.") from exc
    dataset_class = datasets.MNIST if dataset == "mnist" else datasets.FashionMNIST
    train_full = dataset_class(str(data_dir), train=True, download=download, transform=transforms.ToTensor())
    test = dataset_class(str(data_dir), train=False, download=download, transform=transforms.ToTensor())
    train, validation = random_split(train_full, [len(train_full) - validation_size, validation_size],
                                     generator=torch.Generator().manual_seed(seed))
    generator = torch.Generator().manual_seed(seed)
    options = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return {
        "train": DataLoader(train, shuffle=True, generator=generator, **options),
        "validation": DataLoader(validation, shuffle=False, **options),
        "test": DataLoader(test, shuffle=False, **options),
    }


def synthetic_loaders(batch_size: int = 4, seed: int = 42,
                      counts: tuple[int, int, int] = (16, 8, 8)) -> dict[str, DataLoader]:
    """Disjoint random uint8 images; an execution check, not a generation benchmark."""
    generator = torch.Generator().manual_seed(seed)
    loaders = {}
    for split, count in zip(("train", "validation", "test"), counts):
        if count < 1:
            raise ValueError("Every synthetic split must contain at least one image.")
        images = torch.randint(0, 256, (count, 1, 28, 28), generator=generator).float() / 255.0
        dataset = TensorDataset(images, torch.zeros(count, dtype=torch.long))
        loaders[split] = DataLoader(dataset, batch_size=batch_size, shuffle=split == "train",
                                    generator=generator)
    return loaders
