"""A small convolutional autoencoder for 28 x 28 grayscale images."""

import torch
from torch import nn


class Autoencoder(nn.Module):
    """Compress 784 input values into a configurable real-valued latent vector."""

    def __init__(self, latent_dim: int = 16, base_channels: int = 32):
        super().__init__()
        if latent_dim < 1 or base_channels < 1:
            raise ValueError("latent_dim and base_channels must be positive.")
        self.latent_dim = latent_dim
        self.base_channels = base_channels
        features = 2 * base_channels * 7 * 7
        self.encoder = nn.Sequential(
            nn.Conv2d(1, base_channels, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(base_channels, 2 * base_channels, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(features, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, features),
            nn.ReLU(),
            nn.Unflatten(1, (2 * base_channels, 7, 7)),
            nn.ConvTranspose2d(2 * base_channels, base_channels, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(base_channels, 1, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or tuple(images.shape[1:]) != (1, 28, 28):
            raise ValueError("Expected images of shape (batch, 1, 28, 28).")
        return self.encoder(images)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 2 or latent.shape[1] != self.latent_dim:
            raise ValueError(f"Expected latent shape (batch, {self.latent_dim}).")
        return self.decoder(latent)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(images))
