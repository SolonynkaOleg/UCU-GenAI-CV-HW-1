"""Convolutional VAEs with an optional conditional RealNVP posterior.

The flow transforms the *approximate posterior*. The prior stays N(0, I),
so generation samples that prior and passes it directly to the decoder.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    latent_dim: int = 16
    hidden_dim: int = 256
    base_channels: int = 32
    flow_steps: int = 0
    flow_hidden_dim: int = 128
    flow_scale_bound: float = 2.0

    def __post_init__(self) -> None:
        if min(self.latent_dim, self.hidden_dim, self.base_channels, self.flow_hidden_dim) < 1:
            raise ValueError("All model dimensions must be positive.")
        if self.flow_steps < 0 or (self.flow_steps > 0 and self.latent_dim < 2):
            raise ValueError("flow_steps must be nonnegative; a flow needs latent_dim >= 2.")
        if not math.isfinite(self.flow_scale_bound) or self.flow_scale_bound <= 0:
            raise ValueError("flow_scale_bound must be finite and positive.")


def diagonal_gaussian_log_prob(z: Tensor, mu: Tensor, logvar: Tensor) -> Tensor:
    """Log N(z; mu, diag(exp(logvar))), summed over latent dimensions."""
    return -0.5 * (math.log(2 * math.pi) + logvar + (z - mu).square() * (-logvar).exp()).sum(-1)


def standard_normal_log_prob(z: Tensor) -> Tensor:
    return -0.5 * (math.log(2 * math.pi) + z.square()).sum(-1)


def diagonal_gaussian_kl(mu: Tensor, logvar: Tensor) -> Tensor:
    """Analytic KL[N(mu, diag(exp(logvar))) || N(0, I)], per example."""
    return 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(-1)


class AffineCoupling(nn.Module):
    """A masked, encoder-conditioned affine RealNVP coupling transform.

    With x held fixed, context is constant and the Jacobian in z is triangular.
    Log scales are bounded to keep inverse transforms numerically manageable.
    """

    def __init__(
        self, latent_dim: int, hidden_dim: int, mask: Tensor,
        context_dim: int = 0, scale_bound: float = 2.0,
    ) -> None:
        super().__init__()
        if latent_dim < 2 or hidden_dim < 1 or context_dim < 0:
            raise ValueError("Invalid coupling dimensions.")
        if mask.shape != (latent_dim,) or not bool(((mask == 0) | (mask == 1)).all()):
            raise ValueError("mask must be a binary vector with latent_dim entries.")
        if not 0 < int(mask.sum()) < latent_dim:
            raise ValueError("mask must contain both unchanged and transformed dimensions.")
        if not math.isfinite(scale_bound) or scale_bound <= 0:
            raise ValueError("scale_bound must be finite and positive.")
        self.register_buffer("mask", mask.float())
        self.context_dim = context_dim
        self.scale_bound = scale_bound
        self.conditioner = nn.Sequential(
            nn.Linear(latent_dim + context_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 2 * latent_dim),
        )
        # An identity start gives an initially ordinary Gaussian posterior.
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

    def _parameters_for(self, z: Tensor, context: Tensor | None) -> tuple[Tensor, Tensor]:
        masked = z * self.mask
        if self.context_dim:
            if context is None or context.shape != (z.shape[0], self.context_dim):
                raise ValueError("A correctly sized encoder context is required.")
            masked = torch.cat((masked, context), dim=-1)
        elif context is not None:
            raise ValueError("This flow was constructed without encoder context.")
        raw_scale, shift = self.conditioner(masked).chunk(2, dim=-1)
        log_scale = self.scale_bound * torch.tanh(raw_scale / self.scale_bound)
        return log_scale * (1 - self.mask), shift * (1 - self.mask)

    def forward(self, z: Tensor, context: Tensor | None = None) -> tuple[Tensor, Tensor]:
        log_scale, shift = self._parameters_for(z, context)
        transformed = z * log_scale.exp() + shift
        return transformed, log_scale.sum(-1)

    def inverse(self, z: Tensor, context: Tensor | None = None) -> tuple[Tensor, Tensor]:
        # Masked coordinates are unchanged and therefore also condition the inverse.
        log_scale, shift = self._parameters_for(z, context)
        restored = (z - shift) * (-log_scale).exp()
        return restored, -log_scale.sum(-1)


class LatentRealNVP(nn.Module):
    def __init__(
        self, latent_dim: int, steps: int, hidden_dim: int = 128,
        context_dim: int = 0, scale_bound: float = 2.0,
    ) -> None:
        super().__init__()
        if steps < 0:
            raise ValueError("steps must be nonnegative.")
        self.layers = nn.ModuleList([
            AffineCoupling(
                latent_dim, hidden_dim, ((torch.arange(latent_dim) + i) % 2).float(),
                context_dim, scale_bound,
            )
            for i in range(steps)
        ])

    def forward(self, z: Tensor, context: Tensor | None = None) -> tuple[Tensor, Tensor]:
        log_det = z.new_zeros(z.shape[0])
        for layer in self.layers:
            z, contribution = layer(z, context)
            log_det = log_det + contribution
        return z, log_det

    def inverse(self, z: Tensor, context: Tensor | None = None) -> tuple[Tensor, Tensor]:
        log_det = z.new_zeros(z.shape[0])
        for layer in reversed(self.layers):
            z, contribution = layer.inverse(z, context)
            log_det = log_det + contribution
        return z, log_det


@dataclass
class VAEOutput:
    logits: Tensor
    mu: Tensor
    logvar: Tensor
    z0: Tensor
    z: Tensor
    log_q0: Tensor
    log_q: Tensor
    log_p: Tensor
    log_det: Tensor
    has_flow: bool


@dataclass
class ELBOTerms:
    """All vectors contain sums over dimensions; loss averages over examples."""

    loss: Tensor
    reconstruction_nll: Tensor
    kl: Tensor
    negative_elbo: Tensor
    objective: Tensor


def elbo_terms(images: Tensor, output: VAEOutput, beta: float = 1.0) -> ELBOTerms:
    """Bernoulli negative ELBO (or beta objective) for binary observations.

    A Gaussian posterior uses an analytic KL. A flow uses the unbiased single
    sample estimate log q_K(z_K|x) - log p(z_K). A sampled KL can be negative;
    clipping it would bias the objective. beta != 1 is not the ordinary ELBO.
    """
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative.")
    if images.shape != output.logits.shape:
        raise ValueError("Images and decoder logits must have the same shape.")
    reconstruction = F.binary_cross_entropy_with_logits(output.logits, images, reduction="none")
    reconstruction = reconstruction.flatten(1).sum(-1)
    kl = output.log_q - output.log_p if output.has_flow else diagonal_gaussian_kl(output.mu, output.logvar)
    negative_elbo = reconstruction + kl
    objective = reconstruction + beta * kl
    return ELBOTerms(objective.mean(), reconstruction, kl, negative_elbo, objective)


class VAE(nn.Module):
    """A 28x28 grayscale VAE; flow_steps > 0 adds a richer posterior."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        cfg = self.config
        channels = cfg.base_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(1, channels, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(channels, 2 * channels, 4, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(2 * channels * 7 * 7, cfg.hidden_dim), nn.SiLU(),
        )
        self.mu_head = nn.Linear(cfg.hidden_dim, cfg.latent_dim)
        self.logvar_head = nn.Linear(cfg.hidden_dim, cfg.latent_dim)
        self.posterior_flow = LatentRealNVP(
            cfg.latent_dim, cfg.flow_steps, cfg.flow_hidden_dim,
            context_dim=cfg.hidden_dim, scale_bound=cfg.flow_scale_bound,
        )
        self.decoder = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.hidden_dim), nn.SiLU(),
            nn.Linear(cfg.hidden_dim, 2 * channels * 7 * 7), nn.SiLU(),
            nn.Unflatten(1, (2 * channels, 7, 7)),
            nn.ConvTranspose2d(2 * channels, channels, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(channels, 1, 4, 2, 1),
        )

    def encode(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if images.ndim != 4 or tuple(images.shape[1:]) != (1, 28, 28):
            raise ValueError("Expected images with shape (batch, 1, 28, 28).")
        context = self.encoder(images)
        return self.mu_head(context), self.logvar_head(context).clamp(-12, 12), context

    def decode(self, latent: Tensor) -> Tensor:
        """Return Bernoulli logits, not probabilities."""
        return self.decoder(latent)

    def forward(
        self, images: Tensor, deterministic: bool = False, generator: torch.Generator | None = None,
    ) -> VAEOutput:
        mu, logvar, context = self.encode(images)
        if deterministic:
            z0 = mu
        else:
            noise = torch.randn(mu.shape, device=mu.device, dtype=mu.dtype, generator=generator)
            z0 = mu + (0.5 * logvar).exp() * noise
        z, log_det = self.posterior_flow(z0, context)
        log_q0 = diagonal_gaussian_log_prob(z0, mu, logvar)
        return VAEOutput(
            logits=self.decode(z), mu=mu, logvar=logvar, z0=z0, z=z,
            log_q0=log_q0, log_q=log_q0 - log_det,
            log_p=standard_normal_log_prob(z), log_det=log_det,
            has_flow=self.config.flow_steps > 0,
        )

    @torch.no_grad()
    def reconstruct(self, images: Tensor, deterministic: bool = True) -> Tensor:
        """Decode the base posterior mean (after flow); this is not E[p(x|z)]."""
        return self(images, deterministic=deterministic).logits.sigmoid()

    @torch.no_grad()
    def sample(self, count: int, seed: int | None = None, binary: bool = False) -> Tensor:
        """Generate Bernoulli probabilities (or binary observations) from N(0,I)."""
        if count < 1:
            raise ValueError("count must be positive.")
        reference = next(self.parameters())
        generator = None
        if seed is not None:
            generator = torch.Generator(device=reference.device).manual_seed(seed)
        latent = torch.randn(
            count, self.config.latent_dim, device=reference.device,
            dtype=reference.dtype, generator=generator,
        )
        probabilities = self.decode(latent).sigmoid()
        return torch.bernoulli(probabilities, generator=generator) if binary else probabilities

    @torch.no_grad()
    def latent_traversal(
        self, dimensions: list[int] | None = None, steps: int = 9, extent: float = 3.0,
    ) -> Tensor:
        """Vary each requested prior coordinate about z=0; rows are dimensions."""
        dimensions = list(range(min(8, self.config.latent_dim))) if dimensions is None else dimensions
        if not dimensions or steps < 2 or not math.isfinite(extent) or extent <= 0:
            raise ValueError("Use nonempty dimensions, steps >= 2 and finite positive extent.")
        if any(dim < 0 or dim >= self.config.latent_dim for dim in dimensions):
            raise ValueError("Traversal dimension is out of range.")
        reference = next(self.parameters())
        latent = reference.new_zeros(len(dimensions), steps, self.config.latent_dim)
        values = torch.linspace(-extent, extent, steps, device=reference.device, dtype=reference.dtype)
        for row, dimension in enumerate(dimensions):
            latent[row, :, dimension] = values
        return self.decode(latent.flatten(0, 1)).sigmoid().reshape(len(dimensions), steps, 1, 28, 28)
