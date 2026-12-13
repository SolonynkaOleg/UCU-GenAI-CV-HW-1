"""Saved figures without a torchvision dependency."""

from __future__ import annotations

import math
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import torch


def save_grid(images: torch.Tensor, path: str | Path, title: str = "Generated samples",
              columns: int = 8) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = len(images)
    rows = math.ceil(count / columns)
    fig = Figure(figsize=(columns, rows))
    FigureCanvasAgg(fig)
    axes = fig.subplots(rows, columns, squeeze=False)
    for index, ax in enumerate(axes.flat):
        ax.axis("off")
        if index < count:
            ax.imshow(images[index, 0].detach().cpu().numpy(), cmap="gray", vmin=0, vmax=1)
    fig.suptitle(title)
    fig.tight_layout(pad=0.15)
    fig.savefig(path, dpi=150)
    return path


def save_curves(history: list[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(6, 4))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    epochs = [row["epoch"] for row in history]
    ax.plot(epochs, [row["train"]["bpd"] for row in history], label="Train")
    ax.plot(epochs, [row["validation"]["bpd"] for row in history], label="Validation")
    ax.set(xlabel="Epoch", ylabel="Bits per dimension (lower is better)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return path
