"""Independent revised-fast GAN training; original homework path stays unchanged."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import Tensor, nn

from .fast_models import Discriminator, Generator, initialize_weights
from .plotting import save_image_grid, save_loss_curves


@dataclass
class GANConfig:
    latent_dim: int = 100
    hidden_channels: int = 64
    conditional: bool = False
    patch: bool = False
    feature_matching_weight: float = 0.0
    epochs: int = 30
    learning_rate: float = 0.0002
    beta1: float = 0.5
    beta2: float = 0.999
    seed: int = 42
    num_classes: int = 10
    max_steps_per_epoch: int | None = None
    evaluation_max_batches: int | None = None
    evaluation_samples: int = 64
    fixed_sample_count: int = 40
    sample_every: int = 5
    checkpoint_every: int = 10

    def validate(self):
        for name in ("latent_dim", "hidden_channels", "epochs", "evaluation_samples",
                     "fixed_sample_count", "sample_every", "checkpoint_every"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive.")
        if self.num_classes < 2 or self.learning_rate <= 0 or self.feature_matching_weight < 0:
            raise ValueError("Invalid class count, learning rate, or feature matching weight.")
        if self.evaluation_samples < 2:
            raise ValueError("evaluation_samples must be at least two for diversity diagnostics.")
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ValueError("Adam beta values must be in [0, 1).")
        for name in ("max_steps_per_epoch", "evaluation_max_batches"):
            if getattr(self, name) is not None and getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive or None.")


@dataclass
class TrainingResult:
    generator: Generator
    discriminator: Discriminator
    history: list[dict]
    output_dir: Path
    checkpoint_path: Path


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def adversarial_loss(logits: Tensor, real: bool) -> Tensor:
    """Average BCE over examples and all spatial patch locations."""
    target = torch.ones_like(logits) if real else torch.zeros_like(logits)
    return nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="mean")


def feature_matching_loss(real_features: Tensor, fake_features: Tensor, labels: Tensor | None = None) -> Tensor:
    """Match batch mean features. Gradients flow only through generated features."""
    if real_features.ndim < 2 or real_features.shape[1:] != fake_features.shape[1:]:
        raise ValueError("Feature shapes must match apart from the batch dimension.")
    if labels is None:
        return (real_features.detach().mean(dim=0) - fake_features.mean(dim=0)).square().mean()
    # Match each class separately; opposite errors in different classes cannot cancel.
    present, labels = torch.unique(labels, return_inverse=True)
    groups = len(present)
    counts = fake_features.new_zeros(groups).index_add(0, labels, fake_features.new_ones(len(labels)))
    real_mean = torch.zeros_like(fake_features[:1]).expand(groups, -1).clone().index_add(0, labels, real_features.detach())
    fake_mean = torch.zeros_like(real_mean).index_add(0, labels, fake_features)
    error = ((real_mean - fake_mean) / counts.clamp_min(1)[:, None]).square().mean(1)
    return (error * (counts > 0)).sum() / (counts > 0).sum().clamp_min(1)


@contextmanager
def frozen(module: nn.Module):
    """Temporarily freeze weights and stateful training behavior, preserving input gradients."""
    flags = [param.requires_grad for param in module.parameters()]
    was_training = module.training
    try:
        module.requires_grad_(False)
        module.eval()
        yield module
    finally:
        for param, flag in zip(module.parameters(), flags):
            param.requires_grad_(flag)
        module.train(was_training)


def discriminator_step(generator: Generator, discriminator: Discriminator,
                       optimizer: torch.optim.Optimizer, real_images: Tensor,
                       labels: Tensor, noise: Tensor) -> dict[str, float]:
    """Update only D. Fake images are detached and G's BatchNorm state is frozen."""
    optimizer.zero_grad(set_to_none=True)
    generator.zero_grad(set_to_none=True)
    was_training = generator.training
    generator.eval()
    try:
        with torch.no_grad():
            fake_images = generator(noise, labels)
    finally:
        generator.train(was_training)
    real_logits = discriminator(real_images, labels)
    fake_logits = discriminator(fake_images.detach(), labels)
    loss = 0.5 * (adversarial_loss(real_logits, True) + adversarial_loss(fake_logits, False))
    if not torch.isfinite(loss):
        raise FloatingPointError("Discriminator loss is not finite.")
    loss.backward()
    optimizer.step()
    return {"d_loss": float(loss.detach()), "train_real_score": float(real_logits.detach().sigmoid().mean()),
            "train_fake_score": float(fake_logits.detach().sigmoid().mean())}


def generator_step(generator: Generator, discriminator: Discriminator,
                   optimizer: torch.optim.Optimizer, real_images: Tensor,
                   labels: Tensor, noise: Tensor, feature_matching_weight: float = 0.0) -> dict[str, float]:
    """Update G through frozen D using nonsaturating BCE plus optional feature matching."""
    if feature_matching_weight < 0:
        raise ValueError("feature_matching_weight must be nonnegative.")
    optimizer.zero_grad(set_to_none=True)
    discriminator.zero_grad(set_to_none=True)
    with frozen(discriminator):
        generated = generator(noise, labels)
        fake_logits, fake_features = discriminator(generated, labels, return_features=True)
        adversarial = adversarial_loss(fake_logits, True)
        if feature_matching_weight > 0:
            with torch.no_grad():
                _, real_features = discriminator(real_images, labels, return_features=True)
            matching = feature_matching_loss(real_features, fake_features, labels if generator.conditional else None)
        else:
            matching = adversarial.new_zeros(())
        loss = adversarial + feature_matching_weight * matching
        if not torch.isfinite(loss):
            raise FloatingPointError("Generator loss is not finite.")
        loss.backward()
    optimizer.step()
    return {"g_loss": float(loss.detach()), "g_adversarial_loss": float(adversarial.detach()),
            "feature_matching_loss": float(matching.detach())}


def sample_generator(generator: Generator, count: int = 64, seed: int = 123,
                     labels: Tensor | None = None, noise: Tensor | None = None) -> Tensor:
    """Return images in [-1, 1] without changing model mode or training RNG state."""
    if count < 1:
        raise ValueError("count must be positive.")
    device = next(generator.parameters()).device
    if noise is None:
        noise = torch.randn(count, generator.latent_dim, generator=torch.Generator().manual_seed(seed))
    if noise.shape != (count, generator.latent_dim):
        raise ValueError("noise and count do not match the generator latent size.")
    if generator.conditional and labels is None:
        labels = torch.arange(count, dtype=torch.long) % generator.num_classes
    if labels is not None:
        labels = labels.to(device)
    was_training = generator.training
    generator.eval()
    try:
        with torch.no_grad():
            return generator(noise.to(device), labels).detach().cpu()
    finally:
        generator.train(was_training)


def evaluate_gan(generator: Generator, discriminator: Discriminator, loader,
                 device: str | torch.device = "cpu", seed: int = 123,
                 sample_count: int = 64, max_batches: int | None = None) -> dict[str, float | int]:
    """Diagnostic scores and pixel statistics; these are NOT likelihood, FID, or class coverage.

    D scores use every selected held-out example. Diversity and nearest-reference
    distances use at most sample_count generated images and held-out references,
    normalized to [0, 1]. A noisy generator can also score high on diversity.
    """
    if sample_count < 2 or (max_batches is not None and max_batches < 1):
        raise ValueError("sample_count >= 2 and positive max_batches are required.")
    device = torch.device(device)
    previous_g, previous_d = generator.training, discriminator.training
    generator.eval()
    discriminator.eval()
    rng = torch.Generator().manual_seed(seed)
    total = 0
    real_score = fake_score = real_loss = fake_loss = 0.0
    references, generated_references = [], []
    captured = 0
    try:
        with torch.no_grad():
            for batch_idx, (real, labels) in enumerate(loader):
                if max_batches is not None and batch_idx >= max_batches:
                    break
                real, labels = real.to(device), labels.to(device)
                noise = torch.randn(len(real), generator.latent_dim, generator=rng).to(device)
                fake = generator(noise, labels)
                real_logits, fake_logits = discriminator(real, labels), discriminator(fake, labels)
                count = len(real)
                total += count
                real_score += float(real_logits.sigmoid().mean()) * count
                fake_score += float(fake_logits.sigmoid().mean()) * count
                real_loss += float(adversarial_loss(real_logits, True)) * count
                fake_loss += float(adversarial_loss(fake_logits, False)) * count
                take = min(count, sample_count - captured)
                if take > 0:
                    references.append(real[:take].detach().cpu())
                    generated_references.append(fake[:take].detach().cpu())
                    captured += take
    finally:
        generator.train(previous_g)
        discriminator.train(previous_d)
    if total < 1:
        raise ValueError("Cannot evaluate an empty data loader.")
    real = ((torch.cat(references) + 1) / 2).flatten(start_dim=1)
    fake = ((torch.cat(generated_references) + 1) / 2).flatten(start_dim=1)
    # pdist excludes the zero diagonal; the tiny reference set keeps this inexpensive.
    pairwise = torch.pdist(fake, p=1) / fake.shape[1]
    nearest = torch.cdist(fake, real, p=1).min(dim=1).values / fake.shape[1]
    return {
        "examples": total, "reference_examples": len(real),
        "real_score": real_score / total, "fake_score": fake_score / total,
        "d_loss": 0.5 * (real_loss + fake_loss) / total,
        "generated_pixel_mean": float(fake.mean()), "generated_pixel_std": float(fake.std(unbiased=False)),
        "pairwise_l1": float(pairwise.mean()) if pairwise.numel() else 0.0,
        "nearest_reference_l1": float(nearest.mean()),
    }


def _make_models(config: GANConfig, device):
    generator = Generator(config.latent_dim, config.hidden_channels, config.conditional, config.num_classes)
    discriminator = Discriminator(config.hidden_channels, config.conditional, config.num_classes, config.patch)
    generator.apply(initialize_weights)
    discriminator.apply(initialize_weights)
    return generator.to(device), discriminator.to(device)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    """Restore model weights from a checkpoint produced by this homework."""
    checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
    config = GANConfig(**checkpoint["config"])
    config.validate()
    generator, discriminator = _make_models(config, device)
    generator.load_state_dict(checkpoint["generator"])
    discriminator.load_state_dict(checkpoint["discriminator"])
    return generator, discriminator, checkpoint


def train_gan(train_loader, validation_loader, config: GANConfig,
              output_dir: str | Path, device: str | torch.device = "cpu",
              resume_from: str | Path | None = None) -> TrainingResult:
    """Train a run and save fixed samples, config, history, loss curves, and checkpoints."""
    config.validate()
    device = torch.device(device)
    seed_everything(config.seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint_latest.pt"
    generator, discriminator = _make_models(config, device)
    g_optimizer = torch.optim.Adam(generator.parameters(), lr=config.learning_rate, betas=(config.beta1, config.beta2))
    d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=config.learning_rate, betas=(config.beta1, config.beta2))
    fixed_noise = torch.randn(config.fixed_sample_count, config.latent_dim,
                              generator=torch.Generator().manual_seed(config.seed + 1000))
    fixed_labels = (torch.arange(config.fixed_sample_count) //
                    max(1, config.fixed_sample_count // config.num_classes)) % config.num_classes
    history, first_epoch = [], 1
    if resume_from is not None:
        generator, discriminator, checkpoint = load_checkpoint(resume_from, device)
        old = dict(checkpoint["config"])
        new = asdict(config)
        for allowed in ("epochs",):
            old.pop(allowed)
            new.pop(allowed)
        if old != new:
            raise ValueError("Resume configuration must match except for the number of epochs.")
        g_optimizer = torch.optim.Adam(generator.parameters(), lr=config.learning_rate, betas=(config.beta1, config.beta2))
        d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=config.learning_rate, betas=(config.beta1, config.beta2))
        g_optimizer.load_state_dict(checkpoint["g_optimizer"])
        d_optimizer.load_state_dict(checkpoint["d_optimizer"])
        history = checkpoint["history"]
        first_epoch = checkpoint["epoch"] + 1
        if first_epoch > config.epochs:
            raise ValueError("epochs must exceed the completed checkpoint epoch when resuming.")
        fixed_noise, fixed_labels = checkpoint["fixed_noise"].cpu(), checkpoint["fixed_labels"].cpu()
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if device.type == "cuda" and "cuda_rng_state" in checkpoint:
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng_state"]])
        if train_loader.generator is not None and checkpoint.get("loader_rng_state") is not None:
            train_loader.generator.set_state(checkpoint["loader_rng_state"].cpu())
    write_json(output_dir / "config.json", asdict(config))
    if not history:
        images = sample_generator(generator, config.fixed_sample_count, labels=fixed_labels, noise=fixed_noise)
        save_image_grid(images, output_dir / "samples_epoch_000.png", 4 if config.conditional else 8,
                        "Before training", fixed_labels if config.conditional else None)
    for epoch in range(first_epoch, config.epochs + 1):
        generator.train()
        discriminator.train()
        accumulated, examples, steps = {}, 0, 0
        for batch_idx, (images, labels) in enumerate(train_loader):
            if config.max_steps_per_epoch is not None and batch_idx >= config.max_steps_per_epoch:
                break
            images, labels = images.to(device), labels.to(device)
            noise_d = torch.randn(len(images), config.latent_dim, device=device)
            d_metrics = discriminator_step(generator, discriminator, d_optimizer, images, labels, noise_d)
            noise_g = torch.randn(len(images), config.latent_dim, device=device)
            g_metrics = generator_step(generator, discriminator, g_optimizer, images, labels, noise_g,
                                       config.feature_matching_weight)
            for name, value in {**d_metrics, **g_metrics}.items():
                accumulated[name] = accumulated.get(name, 0.0) + value * len(images)
            examples += len(images)
            steps += 1
        if not examples:
            raise ValueError("Cannot train on an empty data loader.")
        validation = evaluate_gan(generator, discriminator, validation_loader, device,
                                  config.seed + 2000, config.evaluation_samples,
                                  config.evaluation_max_batches)
        row = {"epoch": epoch, "steps": steps, "train_examples": examples,
               **{key: value / examples for key, value in accumulated.items()},
               **{f"validation_{key}": value for key, value in validation.items()}}
        history.append(row)
        print(f"Epoch {epoch:03d}/{config.epochs}: G={row['g_loss']:.4f}, D={row['d_loss']:.4f}", flush=True)
        write_json(output_dir / "history.json", history)
        if epoch % config.sample_every == 0 or epoch == config.epochs:
            images = sample_generator(generator, config.fixed_sample_count, labels=fixed_labels, noise=fixed_noise)
            save_image_grid(images, output_dir / f"samples_epoch_{epoch:03d}.png",
                            4 if config.conditional else 8, f"Epoch {epoch}; fixed latent inputs",
                            fixed_labels if config.conditional else None)
        checkpoint = {
            "architecture": "fast_v2", "config": asdict(config), "epoch": epoch, "history": history,
            "generator": generator.state_dict(), "discriminator": discriminator.state_dict(),
            "g_optimizer": g_optimizer.state_dict(), "d_optimizer": d_optimizer.state_dict(),
            "fixed_noise": fixed_noise, "fixed_labels": fixed_labels,
            "torch_rng_state": torch.get_rng_state(),
            "loader_rng_state": train_loader.generator.get_state() if train_loader.generator is not None else None,
        }
        if device.type == "cuda":
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        torch.save(checkpoint, checkpoint_path)
        if epoch % config.checkpoint_every == 0:
            torch.save(checkpoint, output_dir / f"checkpoint_epoch_{epoch:03d}.pt")
    save_loss_curves(history, output_dir / "loss_curves.png")
    return TrainingResult(generator, discriminator, history, output_dir, checkpoint_path)
