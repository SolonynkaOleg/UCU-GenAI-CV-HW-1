"""Small convolutional GANs for 28 x 28 grayscale images.

The conditional model concatenates an embedding with the generator noise and a
learned label image with the discriminator input. PatchGAN changes only the
discriminator output head; its logits have shape (batch, 1, 7, 7).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def validate_labels(labels: Tensor | None, batch_size: int, num_classes: int, device) -> Tensor:
    """Reject missing, noninteger, incorrectly shaped, or out-of-range labels."""
    if labels is None:
        raise ValueError("Class labels are required by a conditional model.")
    if labels.ndim != 1 or labels.shape[0] != batch_size:
        raise ValueError("Labels must have shape (batch_size,).")
    if labels.dtype != torch.long:
        raise TypeError("Labels must use torch.long dtype.")
    if labels.device != torch.device(device):
        raise ValueError("Labels and inputs must be on the same device.")
    if labels.numel() and (labels.min().item() < 0 or labels.max().item() >= num_classes):
        raise ValueError(f"Labels must be in [0, {num_classes - 1}].")
    return labels


class Generator(nn.Module):
    """Noise -> 7 x 7 features -> 14 x 14 -> 28 x 28 tanh image."""

    def __init__(self, latent_dim: int = 100, hidden_channels: int = 64,
                 conditional: bool = False, num_classes: int = 10):
        super().__init__()
        if latent_dim < 1 or hidden_channels < 1 or num_classes < 2:
            raise ValueError("latent_dim/hidden_channels must be positive; num_classes >= 2.")
        self.latent_dim = latent_dim
        self.conditional = conditional
        self.num_classes = num_classes
        self.hidden_channels = hidden_channels
        embedding_dim = min(50, latent_dim)
        self.label_embedding = nn.Embedding(num_classes, embedding_dim) if conditional else None
        input_dim = latent_dim + (embedding_dim if conditional else 0)
        self.project = nn.Sequential(
            nn.Linear(input_dim, 2 * hidden_channels * 7 * 7),
            nn.ReLU(inplace=True),
        )
        self.decode = nn.Sequential(
            nn.ConvTranspose2d(2 * hidden_channels, hidden_channels, 4, 2, 1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(hidden_channels, 1, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, noise: Tensor, labels: Tensor | None = None) -> Tensor:
        if noise.ndim != 2 or noise.shape[1] != self.latent_dim:
            raise ValueError(f"Noise must have shape (batch, {self.latent_dim}).")
        if self.conditional:
            labels = validate_labels(labels, noise.shape[0], self.num_classes, noise.device)
            noise = torch.cat((noise, self.label_embedding(labels)), dim=1)
        features = self.project(noise).reshape(-1, 2 * self.hidden_channels, 7, 7)
        return self.decode(features)


class Discriminator(nn.Module):
    """Return raw logits (no sigmoid), optionally with intermediate features."""

    def __init__(self, hidden_channels: int = 64, conditional: bool = False,
                 num_classes: int = 10, patch: bool = False):
        super().__init__()
        if hidden_channels < 1 or num_classes < 2:
            raise ValueError("hidden_channels must be positive and num_classes >= 2.")
        self.conditional = conditional
        self.num_classes = num_classes
        self.patch = patch
        self.label_embedding = nn.Embedding(num_classes, 28 * 28) if conditional else None
        self.features = nn.Sequential(
            nn.Conv2d(2 if conditional else 1, hidden_channels, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Conv2d(hidden_channels, 2 * hidden_channels, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=False),
        )
        # Every patch sees a local receptive field; no fully connected head.
        self.head = (nn.Conv2d(2 * hidden_channels, 1, 1) if patch else
                     nn.Sequential(nn.Flatten(), nn.Linear(2 * hidden_channels * 7 * 7, 1)))

    def forward(self, images: Tensor, labels: Tensor | None = None,
                return_features: bool = False):
        if images.ndim != 4 or tuple(images.shape[1:]) != (1, 28, 28):
            raise ValueError("Images must have shape (batch, 1, 28, 28).")
        if self.conditional:
            labels = validate_labels(labels, images.shape[0], self.num_classes, images.device)
            label_map = self.label_embedding(labels).reshape(-1, 1, 28, 28)
            images = torch.cat((images, label_map), dim=1)
        features = self.features(images)
        logits = self.head(features)
        if return_features:
            # Keep spatial information for feature matching, then average over batch.
            return logits, features.flatten(start_dim=1)
        return logits


def initialize_weights(module: nn.Module) -> None:
    """DCGAN-style initialization; apply once before training."""
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)
