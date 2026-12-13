"""Reproducible data splits; torchvision is imported only for actual MNIST data."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset

DATASET_NAMES = ("mnist", "fashion_mnist")


@dataclass
class DataLoaders:
    train: DataLoader
    validation: DataLoader
    test: DataLoader


def split_indices(size: int, validation_size: int, seed: int = 42):
    if not 0 < validation_size < size:
        raise ValueError("validation_size must leave at least one training image.")
    indices = torch.randperm(size, generator=torch.Generator().manual_seed(seed)).tolist()
    return indices[validation_size:], indices[:validation_size]


def make_loaders(
    training_data: Dataset,
    test_data: Dataset,
    *,
    validation_size: int,
    batch_size: int = 128,
    seed: int = 42,
    num_workers: int = 0,
    limit_train: int | None = None,
    limit_validation: int | None = None,
    limit_test: int | None = None,
) -> DataLoaders:
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers nonnegative.")
    train_indices, validation_indices = split_indices(len(training_data), validation_size, seed)
    for value in (limit_train, limit_validation, limit_test):
        if value is not None and value < 1:
            raise ValueError("Dataset limits must be positive or None.")
    train = Subset(training_data, train_indices[:limit_train])
    validation = Subset(training_data, validation_indices[:limit_validation])
    test = Subset(test_data, list(range(len(test_data)))[:limit_test])
    if not len(test):
        raise ValueError("Test dataset cannot be empty.")
    options = dict(batch_size=batch_size, num_workers=num_workers)
    return DataLoaders(
        DataLoader(train, shuffle=True, generator=torch.Generator().manual_seed(seed), **options),
        DataLoader(validation, shuffle=False, **options),
        DataLoader(test, shuffle=False, **options),
    )


def load_mnist_data(
    dataset_name: str,
    root: str | Path,
    *,
    download: bool = True,
    validation_size: int = 5000,
    **loader_options,
) -> DataLoaders:
    if dataset_name not in DATASET_NAMES:
        raise ValueError(f"dataset_name must be one of {DATASET_NAMES}.")
    try:
        from torchvision import datasets, transforms
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError("Install a torchvision version compatible with PyTorch to load MNIST.") from exc
    dataset_type = datasets.MNIST if dataset_name == "mnist" else datasets.FashionMNIST
    transform = transforms.ToTensor()  # [0, 1], without dequantization or binarization.
    training_data = dataset_type(str(root), train=True, download=download, transform=transform)
    test_data = dataset_type(str(root), train=False, download=download, transform=transform)
    return make_loaders(
        training_data, test_data, validation_size=validation_size, **loader_options
    )


def synthetic_loaders(seed: int = 42, batch_size: int = 16, **loader_options) -> DataLoaders:
    """Small offline fixture, deliberately distinct from real MNIST/Fashion-MNIST."""
    generator = torch.Generator().manual_seed(seed)
    images = torch.zeros(160, 1, 28, 28)
    for index in range(len(images)):
        top, left = torch.randint(5, 14, (2,), generator=generator).tolist()
        images[index, :, top : top + 8, left : left + 8] = 0.75
    images += 0.05 * torch.rand(images.shape, generator=generator)
    labels = torch.zeros(len(images), dtype=torch.long)
    return make_loaders(
        TensorDataset(images[:128], labels[:128]),
        TensorDataset(images[128:], labels[128:]),
        validation_size=32,
        batch_size=batch_size,
        seed=seed,
        **loader_options,
    )
