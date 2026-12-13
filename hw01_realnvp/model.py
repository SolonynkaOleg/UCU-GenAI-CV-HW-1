"""Convolutional RealNVP with explicit continuous/discrete likelihood accounting."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn


def sum_event(x: Tensor) -> Tensor:
    return x.flatten(1).sum(1)


def uniform_dequantize(images: Tensor, generator: torch.Generator | None = None) -> Tensor:
    """Convert torchvision's k/255 images into (k+U[0,1))/256."""
    if not images.is_floating_point():
        raise TypeError("Expected floating point images in [0, 1], representing uint8 / 255.")
    if not bool(torch.isfinite(images).all()) or bool(((images < 0) | (images > 1)).any()):
        raise ValueError("Images must be finite and in [0, 1].")
    levels = torch.round(images * 255.0)
    noise = torch.rand(images.shape, dtype=images.dtype, device=images.device, generator=generator)
    return (levels + noise) / 256.0


class LogitTransform(nn.Module):
    """Contract the unit interval, then apply logit; return the full Jacobian."""

    def __init__(self, alpha: float = 1e-5):
        super().__init__()
        if not 0 < alpha < 0.5:
            raise ValueError("alpha must be in (0, 0.5).")
        self.alpha = alpha

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        v = self.alpha + (1.0 - 2.0 * self.alpha) * x
        if bool(((v <= 0) | (v >= 1)).any()):
            raise ValueError("Logit input must lie inside the contracted unit interval.")
        y = torch.log(v) - torch.log1p(-v)
        logdet = math.log1p(-2.0 * self.alpha) - torch.log(v) - torch.log1p(-v)
        return y, sum_event(logdet)

    def inverse(self, y: Tensor) -> tuple[Tensor, Tensor]:
        v = torch.sigmoid(y)
        x = (v - self.alpha) / (1.0 - 2.0 * self.alpha)
        # softplus remains finite even for extreme generated latent values.
        logdet = -math.log1p(-2.0 * self.alpha) - nn.functional.softplus(-y) - nn.functional.softplus(y)
        return x, sum_event(logdet)


class Squeeze(nn.Module):
    """Move each 2x2 spatial block into four channels (unit absolute determinant)."""

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        if h % 2 or w % 2:
            raise ValueError("Squeeze requires even spatial dimensions.")
        return x.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, 4 * c, h // 2, w // 2)

    def inverse(self, z: Tensor) -> Tensor:
        b, c, h, w = z.shape
        if c % 4:
            raise ValueError("Inverse squeeze requires a channel count divisible by four.")
        return z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)


class ResidualBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(nn.ReLU(), nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, width, 1))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)


class AffineCoupling(nn.Module):
    """Masked affine coupling; the conditioning subset is unchanged."""

    def __init__(self, channels: int, height: int, width: int, hidden_channels: int = 64,
                 mask_type: str = "checkerboard", reverse_mask: bool = False,
                 residual_blocks: int = 2, scale_limit: float = 2.0):
        super().__init__()
        if scale_limit <= 0:
            raise ValueError("scale_limit must be positive.")
        if mask_type == "checkerboard":
            yy, xx = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
            mask = ((xx + yy) % 2).float()[None, None]
        elif mask_type == "channel":
            if channels < 2:
                raise ValueError("Channel masks need at least two channels.")
            mask = (torch.arange(channels) < channels // 2).float()[None, :, None, None]
        else:
            raise ValueError("mask_type must be 'checkerboard' or 'channel'.")
        self.register_buffer("mask", 1.0 - mask if reverse_mask else mask)
        self.scale_limit = scale_limit
        self.conditioner = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 3, padding=1),
            *[ResidualBlock(hidden_channels) for _ in range(residual_blocks)],
            nn.ReLU(), nn.Conv2d(hidden_channels, 2 * channels, 3, padding=1),
        )
        # Identity initialization makes the initially deep composition stable.
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

    def _parameters_for(self, x: Tensor) -> tuple[Tensor, Tensor]:
        raw_scale, shift = self.conditioner(x * self.mask).chunk(2, dim=1)
        scale = self.scale_limit * torch.tanh(raw_scale / self.scale_limit)
        complement = 1.0 - self.mask
        return scale * complement, shift * complement

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        scale, shift = self._parameters_for(x)
        return x * torch.exp(scale) + shift, sum_event(scale)

    def inverse(self, y: Tensor) -> tuple[Tensor, Tensor]:
        scale, shift = self._parameters_for(y)
        return (y - shift) * torch.exp(-scale), -sum_event(scale)


class FlowStage(nn.Module):
    def __init__(self, channels: int, height: int, width: int, config: "RealNVPConfig"):
        super().__init__()
        def blocks(c: int, h: int, w: int, mask_type: str) -> nn.ModuleList:
            return nn.ModuleList([
                AffineCoupling(c, h, w, config.hidden_channels, mask_type, bool(i % 2),
                               config.residual_blocks, config.scale_limit)
                for i in range(config.couplings_per_stage)
            ])
        self.spatial = blocks(channels, height, width, "checkerboard")
        self.squeeze = Squeeze()
        self.channel = blocks(channels * 4, height // 2, width // 2, "channel")

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        logdet = x.new_zeros(x.shape[0])
        for layer in self.spatial:
            x, ld = layer(x)
            logdet = logdet + ld
        x = self.squeeze(x)
        for layer in self.channel:
            x, ld = layer(x)
            logdet = logdet + ld
        return x, logdet

    def inverse(self, z: Tensor) -> tuple[Tensor, Tensor]:
        logdet = z.new_zeros(z.shape[0])
        for layer in reversed(self.channel):
            z, ld = layer.inverse(z)
            logdet = logdet + ld
        z = self.squeeze.inverse(z)
        for layer in reversed(self.spatial):
            z, ld = layer.inverse(z)
            logdet = logdet + ld
        return z, logdet


@dataclass(frozen=True)
class RealNVPConfig:
    image_shape: tuple[int, int, int] = (1, 28, 28)
    levels: int = 2
    hidden_channels: int = 64
    couplings_per_stage: int = 3
    residual_blocks: int = 2
    scale_limit: float = 2.0
    logit_alpha: float = 1e-5

    def __post_init__(self):
        c, h, w = self.image_shape
        if min(c, h, w, self.levels, self.hidden_channels, self.couplings_per_stage) < 1:
            raise ValueError("Image dimensions and architecture counts must be positive.")
        if self.residual_blocks < 0 or h % (2 ** self.levels) or w % (2 ** self.levels):
            raise ValueError("Image dimensions must support all squeeze levels; residual_blocks >= 0.")


class RealNVP(nn.Module):
    def __init__(self, config: RealNVPConfig | None = None):
        super().__init__()
        self.config = config or RealNVPConfig()
        self.preprocess = LogitTransform(self.config.logit_alpha)
        c, h, w = self.config.image_shape
        self.dimensions = c * h * w
        stages, shapes = [], []
        for level in range(self.config.levels):
            stages.append(FlowStage(c, h, w, self.config))
            c, h, w = c * 4, h // 2, w // 2
            if level < self.config.levels - 1:
                c //= 2
            shapes.append((c, h, w))
        self.stages = nn.ModuleList(stages)
        self.latent_shapes = tuple(shapes)

    def forward(self, x: Tensor) -> tuple[tuple[Tensor, ...], Tensor]:
        """Encode continuous unit-interval images; no noise or bin correction here."""
        if x.ndim != 4 or tuple(x.shape[1:]) != tuple(self.config.image_shape):
            raise ValueError(f"Expected NCHW images with shape {self.config.image_shape}.")
        x, logdet = self.preprocess(x)
        latents = []
        for index, stage in enumerate(self.stages):
            x, ld = stage(x)
            logdet = logdet + ld
            if index < len(self.stages) - 1:
                x, factored = x.chunk(2, dim=1)
                latents.append(factored)
            else:
                latents.append(x)
        return tuple(latents), logdet

    def inverse(self, latents: tuple[Tensor, ...] | list[Tensor]) -> tuple[Tensor, Tensor]:
        if len(latents) != len(self.latent_shapes):
            raise ValueError("Incorrect number of latent scales.")
        batch_size = latents[-1].shape[0]
        if any(tuple(z.shape) != (batch_size, *shape) for z, shape in zip(latents, self.latent_shapes)):
            raise ValueError("Incorrect latent shapes.")
        x = latents[-1]
        logdet = x.new_zeros(batch_size)
        for index in reversed(range(len(self.stages))):
            if index < len(self.stages) - 1:
                x = torch.cat((x, latents[index]), dim=1)
            x, ld = self.stages[index].inverse(x)
            logdet = logdet + ld
        x, ld = self.preprocess.inverse(x)
        return x, logdet + ld

    def log_prob_continuous(self, x: Tensor) -> Tensor:
        latents, logdet = self(x)
        log_prior = sum(-0.5 * sum_event(z.square() + math.log(2.0 * math.pi)) for z in latents)
        return log_prior + logdet

    def log_prob(self, images: Tensor, generator: torch.Generator | None = None) -> Tensor:
        """One uniform-dequantization estimate of the discrete log-likelihood lower bound.

        The expectation of this value is a lower bound, not an exact integrated
        discrete probability. Both the logit Jacobian and D*log(256) are included.
        """
        x = uniform_dequantize(images, generator)
        return self.log_prob_continuous(x) - self.dimensions * math.log(256.0)

    @torch.no_grad()
    def sample(self, count: int, temperature: float = 1.0,
               generator: torch.Generator | None = None) -> Tensor:
        if count < 1 or temperature <= 0:
            raise ValueError("count and temperature must be positive.")
        parameter = next(self.parameters())
        latents = tuple(torch.randn((count, *shape), device=parameter.device, dtype=parameter.dtype,
                                    generator=generator) * temperature for shape in self.latent_shapes)
        images, _ = self.inverse(latents)
        # The contracted logit inverse can extend alpha/(1-2*alpha) past [0,1].
        # Clipping is for displayed/generated samples only, never likelihoods.
        return images.clamp(0.0, 1.0)

    def config_dict(self) -> dict:
        return asdict(self.config)
