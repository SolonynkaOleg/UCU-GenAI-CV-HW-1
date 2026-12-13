"""Matplotlib artefacts with no torchvision or shared homework dependencies."""

from __future__ import annotations

from pathlib import Path
import math

import torch
from torch import Tensor


def _figure(*, figsize):
    # Explicit Agg canvases work in scripts, headless tests and notebooks without
    # changing the notebook's global matplotlib backend or requiring Tk.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=figsize)
    FigureCanvasAgg(figure)
    return figure


def save_image_grid(
    images: Tensor, destination: str | Path, columns: int = 8,
    title: str = "", row_labels: list[str] | None = None,
) -> Path:
    images = images.detach().cpu()
    if images.ndim != 4 or tuple(images.shape[1:]) != (1, 28, 28) or len(images) < 1 or columns < 1:
        raise ValueError("Expected a nonempty (N, 1, 28, 28) batch and positive columns.")
    rows = math.ceil(len(images) / columns)
    figure = _figure(figsize=(columns * 1.25, rows * 1.35))
    axes = figure.subplots(rows, columns, squeeze=False)
    for index, axis in enumerate(axes.flat):
        if index < len(images):
            axis.imshow(images[index, 0].numpy(), cmap="gray", vmin=0, vmax=1)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
    if row_labels:
        if len(row_labels) != rows:
            figure.clear()
            raise ValueError("row_labels must contain one entry per row.")
        for row, label in enumerate(row_labels):
            axes[row, 0].set_ylabel(label, fontsize=9)
    figure.suptitle(title, fontsize=11)
    figure.tight_layout()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150, bbox_inches="tight")
    figure.clear()
    return destination


def plot_history(history: list[dict], destination: str | Path) -> Path:
    if not history:
        raise ValueError("Cannot plot an empty training history.")
    figure = _figure(figsize=(14, 3.5))
    axes = figure.subplots(1, 3)
    metrics = (
        ("negative_elbo_nats", "Negative ELBO (nats/image)"),
        ("reconstruction_nll_nats", "Reconstruction NLL (nats/image)"),
        ("kl_nats", "KL (nats/image; flow uses MC)"),
    )
    epochs = [row["epoch"] for row in history]
    for axis, (metric, title) in zip(axes, metrics):
        for split, label in (("train", "Train"), ("validation", "Validation")):
            axis.plot(epochs, [row[split][metric] for row in history], label=label)
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150, bbox_inches="tight")
    figure.clear()
    return destination


def plot_comparison(results: list, destination: str | Path) -> Path:
    """Compare final test bounds and KL; synthetic results are marked as such."""
    if not results:
        raise ValueError("No experiment results were supplied.")
    labels = [
        f"{run.config.dataset}\n{'flow-VAE' if run.config.model.flow_steps else 'VAE'}, beta={run.config.beta:g}"
        for run in results
    ]
    figure = _figure(figsize=(max(9, 1.7 * len(results)), 4.5))
    axes = figure.subplots(1, 2)
    for axis, (metric, title) in zip(axes, (
        ("negative_elbo_nats", "Test negative ELBO (nats/image; lower is better)"),
        ("reconstruction_nll_nats", "Test reconstruction NLL (nats/image)"),
    )):
        axis.bar(range(len(results)), [run.test_metrics[metric] for run in results])
        axis.set_xticks(range(len(results)), labels, rotation=20, ha="right")
        axis.set_title(title, fontsize=10)
        axis.grid(axis="y", alpha=0.25)
    if any(run.config.dataset == "synthetic" for run in results):
        figure.suptitle("Synthetic pipeline smoke test; no MNIST quality claims")
    figure.tight_layout()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150, bbox_inches="tight")
    figure.clear()
    return destination
