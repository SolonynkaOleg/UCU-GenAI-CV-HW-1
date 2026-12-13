"""Save the report figures without depending on torchvision's grid utilities."""

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def _figure(*, figsize):
    # File-only figures work in notebooks and headless shells without a GUI backend.
    figure = Figure(figsize=figsize)
    FigureCanvasAgg(figure)
    return figure


def plot_history(history: list[dict], path: str | Path):
    figure = _figure(figsize=(6, 4))
    axis = figure.subplots()
    for field, label in (("train_mse", "Train"), ("validation_mse", "Validation")):
        axis.plot([row["epoch"] for row in history], [row[field] for row in history], label=label)
    axis.set(xlabel="Epoch", ylabel="Mean squared error per pixel", title="Reconstruction loss")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    figure.clear()


def plot_reconstructions(originals, reconstructions, path: str | Path, count: int = 10):
    count = min(count, len(originals))
    if count < 1:
        raise ValueError("At least one image is required.")
    figure = _figure(figsize=(1.25 * count, 3))
    axes = figure.subplots(2, count, squeeze=False)
    for index in range(count):
        for row, images in enumerate((originals, reconstructions)):
            axes[row, index].imshow(images[index, 0].detach().cpu().numpy(), cmap="gray", vmin=0, vmax=1)
            axes[row, index].set_xticks([])
            axes[row, index].set_yticks([])
    axes[0, 0].set_ylabel("Original")
    axes[1, 0].set_ylabel("Reconstruction")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    figure.clear()


def plot_latent_comparison(results: list[dict], path: str | Path):
    figure = _figure(figsize=(7, 4))
    axis = figure.subplots()
    for dataset in sorted({row["dataset"] for row in results}):
        rows = sorted((row for row in results if row["dataset"] == dataset), key=lambda row: row["latent_dim"])
        axis.plot([r["latent_dim"] for r in rows], [r["test_mse"] for r in rows], "o-", label=dataset)
    axis.set(xlabel="Latent dimensions", ylabel="Test MSE per pixel", title="Compression and reconstruction")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    figure.clear()
