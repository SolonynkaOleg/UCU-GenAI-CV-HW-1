"""Revised fast GAN: batch-independent G and a diversity-aware spectral D."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import spectral_norm
from .models import validate_labels


def class_stddev(features, labels=None, num_classes=10):
    """One within-class minibatch deviation per example; singleton groups get zero.

    Between-class differences must not hide a generator ignoring its noise.
    """
    groups = torch.zeros(len(features), dtype=torch.long, device=features.device) if labels is None else labels
    count = features.new_zeros(num_classes).index_add(0, groups, features.new_ones(len(features)))
    flat = features.flatten(1)
    means = features.new_zeros(num_classes, flat.shape[1]).index_add(0, groups, flat)
    means = means / count.clamp_min(1)[:, None]
    centered = flat - means[groups]
    variance = features.new_zeros(num_classes, flat.shape[1]).index_add(0, groups, centered.square())
    variance = variance / count.clamp_min(1)[:, None]
    deviation = (variance + 1e-8).sqrt().mean(1)
    deviation = torch.where(count > 1, deviation, torch.zeros_like(deviation))
    return deviation[groups, None, None, None].expand(-1, 1, features.shape[2], features.shape[3])


class Generator(nn.Module):
    def __init__(self, latent_dim=96, hidden_channels=48, conditional=False, num_classes=10):
        super().__init__()
        self.latent_dim, self.hidden_channels = latent_dim, hidden_channels
        self.conditional, self.num_classes = conditional, num_classes
        self.label_embedding = nn.Embedding(num_classes, latent_dim) if conditional else None
        self.project = nn.Linear(latent_dim * (2 if conditional else 1), 2 * hidden_channels * 7 * 7)
        # GroupNorm has identical train/eval behavior; D sees the same G as inference.
        self.decode = nn.Sequential(
            nn.GroupNorm(1, 2 * hidden_channels), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(2 * hidden_channels, hidden_channels, 3, padding=1),
            nn.GroupNorm(1, hidden_channels), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(hidden_channels, 1, 3, padding=1), nn.Tanh())

    def forward(self, noise, labels=None):
        if noise.ndim != 2 or noise.shape[1] != self.latent_dim:
            raise ValueError("Noise shape must match latent_dim.")
        if self.conditional:
            labels = validate_labels(labels, len(noise), self.num_classes, noise.device)
            noise = torch.cat((noise, self.label_embedding(labels)), 1)
        return self.decode(self.project(noise).reshape(-1, 2 * self.hidden_channels, 7, 7))


class Discriminator(nn.Module):
    def __init__(self, hidden_channels=48, conditional=False, num_classes=10, patch=False):
        super().__init__()
        self.conditional, self.num_classes, self.patch = conditional, num_classes, patch
        width = 2 * hidden_channels
        self.features = nn.Sequential(
            spectral_norm(nn.Conv2d(1, hidden_channels, 4, 2, 1)), nn.LeakyReLU(.2),
            spectral_norm(nn.Conv2d(hidden_channels, width, 4, 2, 1)), nn.LeakyReLU(.2))
        self.label_embedding = nn.Embedding(num_classes, width) if conditional else None
        self.head = (spectral_norm(nn.Conv2d(width + 1, 1, 1)) if patch else
                     nn.Sequential(nn.Flatten(), spectral_norm(nn.Linear((width + 1) * 7 * 7, 1))))

    def forward(self, images, labels=None, return_features=False):
        if self.conditional:
            labels = validate_labels(labels, len(images), self.num_classes, images.device)
        features = self.features(images)
        deviation = class_stddev(features, labels if self.conditional else None, self.num_classes)
        logits = self.head(torch.cat((features, deviation), 1))
        if self.conditional:
            embedding = self.label_embedding(labels)
            projection = (features * embedding[:, :, None, None]).sum(1, keepdim=True) / features.shape[1]**.5
            logits = logits + (projection if self.patch else projection.mean((2, 3)))
        return (logits, features.flatten(1)) if return_features else logits


def initialize_weights(module):
    if isinstance(module, (nn.Conv2d, nn.Linear, nn.Embedding)):
        nn.init.normal_(getattr(module, "weight_orig", module.weight), 0, .02)
        if getattr(module, "bias", None) is not None:
            nn.init.zeros_(module.bias)
