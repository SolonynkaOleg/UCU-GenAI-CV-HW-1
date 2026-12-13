"""Local data helpers. torchvision is deliberately imported only for real data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


class BinarizedImages(Dataset):
    """Dynamic train binarization; deterministic val/test binarization by index.

    All likelihood values therefore refer to binary images. This avoids treating
    fractional grayscale values as Bernoulli observations. Validation/test images
    and their random binarizations never change between epochs or variants.
    """

    def __init__(self, dataset: Dataset, dynamic: bool, seed: int = 42) -> None:
        self.dataset, self.dynamic, self.seed = dataset, dynamic, seed

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, label = self.dataset[index]
        generator = None if self.dynamic else torch.Generator().manual_seed(self.seed + int(index))
        binary = (torch.rand(image.shape, generator=generator) < image).to(image.dtype)
        return binary, label


@dataclass
class DataLoaders:
    train: DataLoader
    validation: DataLoader
    test: DataLoader
    dataset: str
    observation: str = "Bernoulli; dynamic train and fixed validation/test binarization"

    def sizes(self) -> dict[str, int]:
        return {name: len(getattr(self, name).dataset) for name in ("train", "validation", "test")}


def make_loaders(
    dataset: str, data_root: str | Path = "data", batch_size: int = 128,
    validation_size: int = 5000, seed: int = 42, split_seed: int = 42,
    num_workers: int = 0, download: bool = True,
    train_limit: int | None = None, validation_limit: int | None = None,
    test_limit: int | None = None,
) -> DataLoaders:
    """Reserve validation from the official training set; never split the test set."""
    if dataset not in {"mnist", "fashion_mnist"}:
        raise ValueError("dataset must be 'mnist' or 'fashion_mnist'.")
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers nonnegative.")
    for limit in (train_limit, validation_limit, test_limit):
        if limit is not None and limit < 1:
            raise ValueError("Dataset limits must be positive or None.")
    try:
        from torchvision import datasets, transforms
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(
            "Real MNIST data requires torchvision compatible with the installed PyTorch. "
            "Install this project's dependencies; synthetic smoke tests do not require torchvision."
        ) from exc
    dataset_type = datasets.MNIST if dataset == "mnist" else datasets.FashionMNIST
    raw_train = dataset_type(str(data_root), train=True, transform=transforms.ToTensor(), download=download)
    raw_test = dataset_type(str(data_root), train=False, transform=transforms.ToTensor(), download=download)
    if not 0 < validation_size < len(raw_train):
        raise ValueError("validation_size must leave nonempty training and validation splits.")
    indices = torch.randperm(len(raw_train), generator=torch.Generator().manual_seed(split_seed)).tolist()
    validation_indices = indices[:validation_size]
    train_indices = indices[validation_size:]
    if train_limit is not None:
        train_indices = train_indices[:train_limit]
    if validation_limit is not None:
        validation_indices = validation_indices[:validation_limit]
    test_indices = torch.randperm(len(raw_test), generator=torch.Generator().manual_seed(split_seed + 1)).tolist()
    if test_limit is not None:
        test_indices = test_indices[:test_limit]
    train = Subset(BinarizedImages(raw_train, dynamic=True), train_indices)
    validation = Subset(BinarizedImages(raw_train, dynamic=False, seed=split_seed + 100_000), validation_indices)
    test = Subset(BinarizedImages(raw_test, dynamic=False, seed=split_seed + 200_000), test_indices)
    options = dict(batch_size=batch_size, num_workers=num_workers, worker_init_fn=_seed_worker)
    train_loader = DataLoader(train, shuffle=True, generator=torch.Generator().manual_seed(seed), **options)
    return DataLoaders(
        train_loader, DataLoader(validation, shuffle=False, **options),
        DataLoader(test, shuffle=False, **options), dataset,
    )


def synthetic_loaders(batch_size: int = 8, seed: int = 42, examples: int = 64) -> DataLoaders:
    """Offline binary stripes/boxes for pipeline tests, never generation benchmarks."""
    if examples < 8 or batch_size < 1:
        raise ValueError("Use at least 8 synthetic examples and a positive batch size.")
    generator = torch.Generator().manual_seed(seed)
    images = torch.zeros(examples, 1, 28, 28)
    labels = torch.arange(examples) % 4
    for index in range(examples):
        shift = int(torch.randint(0, 3, (1,), generator=generator))
        kind = int(labels[index])
        if kind == 0:
            images[index, 0, 5 + shift:23 + shift, 12:16] = 1
        elif kind == 1:
            images[index, 0, 12:16, 5 + shift:23 + shift] = 1
        elif kind == 2:
            images[index, 0, 6:22, 6:22] = 1
            images[index, 0, 10:18, 10:18] = 0
        else:
            images[index, 0, 5:10, 5:10] = 1
            images[index, 0, 18:23, 18:23] = 1
    # Allocate disjoint examples to every split, even though pattern types repeat.
    permutation = torch.randperm(examples, generator=generator)
    n_validation = max(1, examples // 8)
    n_test = max(1, examples // 8)
    parts = (
        permutation[n_validation + n_test:],
        permutation[:n_validation],
        permutation[n_validation:n_validation + n_test],
    )
    datasets = [TensorDataset(images[indices], labels[indices]) for indices in parts]
    return DataLoaders(
        DataLoader(datasets[0], batch_size=batch_size, shuffle=True, generator=generator),
        DataLoader(datasets[1], batch_size=batch_size, shuffle=False),
        DataLoader(datasets[2], batch_size=batch_size, shuffle=False),
        dataset="synthetic", observation="Synthetic binary stripes/boxes; pipeline smoke test only",
    )
