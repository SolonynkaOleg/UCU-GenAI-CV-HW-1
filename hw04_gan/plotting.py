"""Headless-safe plots: create Figures directly instead of importing pyplot."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def save_image_grid(images: torch.Tensor, path: str | Path, ncols: int = 8,
                    title: str = "Generated samples", labels=None) -> Path:
    if images.ndim != 4 or images.shape[0] < 1 or images.shape[1] not in (1, 3):
        raise ValueError("Expected nonempty grayscale/RGB images with shape (N, 1 or 3, H, W).")
    if ncols < 1:
        raise ValueError("ncols must be positive.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = ((images.detach().cpu() + 1) / 2).clamp(0, 1)
    nrows = math.ceil(len(images) / ncols)
    fig = Figure(figsize=(ncols * 1.15, nrows * 1.15 + 0.5), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(nrows, ncols, squeeze=False)
    for idx, ax in enumerate(axes.flat):
        ax.axis("off")
        if idx < len(images):
            if images.shape[1] == 1:
                ax.imshow(images[idx, 0].numpy(), cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(images[idx].permute(1, 2, 0).numpy(), vmin=0, vmax=1)
            if labels is not None:
                ax.set_title(str(int(labels[idx])), fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=120)
    fig.clear()
    return path


def save_loss_curves(history: list[dict], path: str | Path) -> Path:
    if not history:
        raise ValueError("Cannot plot empty history.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(10, 3.5), constrained_layout=True)
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2)
    epochs = [row["epoch"] for row in history]
    for key, label in (("d_loss", "D BCE"), ("g_adversarial_loss", "G adversarial BCE"),
                       ("g_loss", "G total")):
        left.plot(epochs, [row[key] for row in history], marker=".", label=label)
    left.set(xlabel="Epoch", ylabel="Loss", title="Training losses")
    left.legend(fontsize=8)
    for key, label in (("validation_real_score", "Real"), ("validation_fake_score", "Generated")):
        right.plot(epochs, [row[key] for row in history], marker=".", label=label)
    right.set(xlabel="Epoch", ylabel="Mean sigmoid(D)", title="Validation discriminator scores", ylim=(0, 1))
    right.legend(fontsize=8)
    fig.savefig(path, dpi=140)
    fig.clear()
    return path
