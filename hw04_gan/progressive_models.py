"""Compact ProGAN: shared RGB networks grow from 4 to 32 pixels.

Equalized learning rates, generator pixel normalization, local grouped minibatch
standard deviation, and symmetric fade-in follow the ProGAN design. RGB outputs
are linear, as in the paper; plots clamp them to the display range [-1, 1].
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class EqualizedConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 padding: int = 0, gain: float = math.sqrt(2)):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.scale = gain / math.sqrt(in_channels * kernel_size * kernel_size)
        self.padding = padding

    def forward(self, x: Tensor) -> Tensor:
        return F.conv2d(x, self.weight * self.scale, self.bias, padding=self.padding)


class EqualizedLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, gain: float = math.sqrt(2)):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.scale = gain / math.sqrt(in_features)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight * self.scale, self.bias)


class PixelNorm(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.square().mean(dim=1, keepdim=True) + 1e-8)


def minibatch_group_size(batch_size: int, maximum: int = 4) -> int:
    """Use contiguous independent groups, choosing a divisor for odd batch sizes."""
    return next(size for size in range(min(batch_size, maximum), 0, -1) if batch_size % size == 0)


class MinibatchStdDev(nn.Module):
    def __init__(self, group_size: int = 4):
        super().__init__()
        if group_size < 1:
            raise ValueError("group_size must be positive.")
        self.group_size = group_size

    def forward(self, x: Tensor) -> Tensor:
        n, channels, height, width = x.shape
        group = minibatch_group_size(n, self.group_size)
        grouped = x.reshape(n // group, group, channels, height, width)
        statistic = (grouped.var(dim=1, unbiased=False) + 1e-8).sqrt().mean(dim=(1, 2, 3))
        channel = statistic.repeat_interleave(group).reshape(n, 1, 1, 1).expand(n, 1, height, width)
        return torch.cat((x, channel), dim=1)


def _validate_stage(stage: int, alpha: float, count: int):
    if not isinstance(stage, int) or not 0 <= stage < count:
        raise ValueError(f"stage must be an integer in [0, {count - 1}].")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1].")


def _generator_block(in_channels, out_channels):
    return nn.Sequential(
        EqualizedConv2d(in_channels, out_channels, 3, padding=1), nn.LeakyReLU(0.2), PixelNorm(),
        EqualizedConv2d(out_channels, out_channels, 3, padding=1), nn.LeakyReLU(0.2), PixelNorm(),
    )


class ProgressiveGenerator(nn.Module):
    def __init__(self, latent_dim: int = 128, channels=(128, 128, 64, 32)):
        super().__init__()
        if latent_dim < 1 or len(channels) != 4 or any(width < 1 for width in channels):
            raise ValueError("A positive latent_dim and four positive channel widths are required.")
        self.latent_dim = latent_dim
        self.channels = tuple(channels)
        self.project = EqualizedLinear(latent_dim, channels[0] * 4 * 4)
        self.pixel_norm = PixelNorm()
        self.initial = nn.Sequential(EqualizedConv2d(channels[0], channels[0], 3, padding=1),
                                     nn.LeakyReLU(0.2), PixelNorm())
        self.blocks = nn.ModuleList([_generator_block(channels[i - 1], channels[i]) for i in range(1, 4)])
        self.to_rgb = nn.ModuleList([EqualizedConv2d(width, 3, 1, gain=1.0) for width in channels])

    def forward(self, noise: Tensor, stage: int = 3, alpha: float = 1.0) -> Tensor:
        _validate_stage(stage, alpha, len(self.channels))
        if noise.ndim != 2 or noise.shape[1] != self.latent_dim:
            raise ValueError(f"Noise must have shape (N, {self.latent_dim}).")
        x = self.project(self.pixel_norm(noise)).reshape(-1, self.channels[0], 4, 4)
        x = self.initial(self.pixel_norm(F.leaky_relu(x, 0.2)))
        if stage == 0:
            return self.to_rgb[0](x)
        for current in range(1, stage + 1):
            upsampled = F.interpolate(x, scale_factor=2, mode="nearest")
            if current == stage:
                previous_rgb = self.to_rgb[current - 1](upsampled)
            x = self.blocks[current - 1](upsampled)
        current_rgb = self.to_rgb[stage](x)
        return (1.0 - alpha) * previous_rgb + alpha * current_rgb


class ProgressiveDiscriminator(nn.Module):
    """An unbounded WGAN critic with symmetric high/low-resolution fade paths."""

    def __init__(self, channels=(128, 128, 64, 32), minibatch_std_group: int = 4):
        super().__init__()
        if len(channels) != 4 or any(width < 1 for width in channels):
            raise ValueError("Four positive channel widths are required.")
        self.channels = tuple(channels)
        self.minibatch_std_group = minibatch_std_group
        self.from_rgb = nn.ModuleList([EqualizedConv2d(3, width, 1) for width in channels])
        self.blocks = nn.ModuleList([
            nn.Sequential(EqualizedConv2d(channels[i], channels[i], 3, padding=1), nn.LeakyReLU(0.2),
                          EqualizedConv2d(channels[i], channels[i - 1], 3, padding=1), nn.LeakyReLU(0.2))
            for i in range(1, 4)
        ])
        self.minibatch_std = MinibatchStdDev(minibatch_std_group)
        self.final = nn.Sequential(
            EqualizedConv2d(channels[0] + 1, channels[0], 3, padding=1), nn.LeakyReLU(0.2),
            EqualizedConv2d(channels[0], channels[0], 4), nn.LeakyReLU(0.2), nn.Flatten(),
            EqualizedLinear(channels[0], 1, gain=1.0),
        )

    def forward(self, images: Tensor, stage: int = 3, alpha: float = 1.0) -> Tensor:
        _validate_stage(stage, alpha, len(self.channels))
        resolution = 4 * 2 ** stage
        if images.ndim != 4 or tuple(images.shape[1:]) != (3, resolution, resolution):
            raise ValueError(f"Images must have shape (N, 3, {resolution}, {resolution}).")
        x = F.leaky_relu(self.from_rgb[stage](images), 0.2)
        if stage > 0:
            newer = F.avg_pool2d(self.blocks[stage - 1](x), 2)
            older = F.leaky_relu(self.from_rgb[stage - 1](F.avg_pool2d(images, 2)), 0.2)
            x = alpha * newer + (1.0 - alpha) * older
            for current in range(stage - 1, 0, -1):
                x = F.avg_pool2d(self.blocks[current - 1](x), 2)
        return self.final(self.minibatch_std(x)).flatten()


def resize_real_images(images: Tensor, stage: int, alpha: float = 1.0) -> Tensor:
    """Match real images to both the active resolution and its fade-in bandwidth."""
    _validate_stage(stage, alpha, 4)
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("Expected RGB input images.")
    high = F.interpolate(images, size=(4 * 2 ** stage,) * 2, mode="area")
    if stage == 0:
        return high
    low = F.interpolate(F.avg_pool2d(high, 2), scale_factor=2, mode="nearest")
    return alpha * high + (1.0 - alpha) * low
