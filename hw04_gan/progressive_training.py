"""Progressive WGAN-GP training with deterministic stage-aware resume.

The critic's minibatch statistic couples examples within small independent groups.
Gradient penalty therefore extracts each score's OWN-input derivative rather than
incorrectly treating grad(sum(scores), batch) as independent per-image gradients.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, default_collate
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .plotting import save_image_grid
from .progressive_models import (ProgressiveDiscriminator, ProgressiveGenerator,
                                 minibatch_group_size, resize_real_images)
from .training import frozen, seed_everything, write_json


@dataclass
class ProgressiveConfig:
    latent_dim: int = 128
    channels: tuple = (128, 128, 64, 32)
    batch_sizes: tuple = (64, 64, 32, 32)
    fade_steps: tuple = (0, 1000, 1000, 1000)
    stabilization_steps: tuple = (2000, 2000, 2000, 4000)
    learning_rate: float = 0.001
    beta1: float = 0.0
    beta2: float = 0.99
    gradient_penalty_weight: float = 10.0
    drift_weight: float = 0.001
    critic_steps: int = 1
    minibatch_std_group: int = 4
    seed: int = 42
    fixed_sample_count: int = 16
    evaluation_samples: int = 64
    evaluation_max_batches: int | None = None
    checkpoint_every: int = 100

    def __post_init__(self):
        for name in ("channels", "batch_sizes", "fade_steps", "stabilization_steps"):
            setattr(self, name, tuple(getattr(self, name)))

    def validate(self):
        for name in ("channels", "batch_sizes", "fade_steps", "stabilization_steps"):
            values = getattr(self, name)
            if len(values) != 4 or any(not isinstance(value, int) for value in values):
                raise ValueError(f"{name} must contain four integer stage values.")
        for name in ("channels", "batch_sizes", "stabilization_steps"):
            if min(getattr(self, name)) < 1:
                raise ValueError(f"{name} values must be positive.")
        if self.fade_steps[0] != 0 or any(step not in (0,) and step < 2 for step in self.fade_steps[1:]):
            raise ValueError("Stage 0 has no fade; later fades must contain zero or at least two updates.")
        for name in ("latent_dim", "critic_steps", "minibatch_std_group", "fixed_sample_count", "checkpoint_every"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.evaluation_samples < 2:
            raise ValueError("evaluation_samples must be >= 2.")
        if self.evaluation_max_batches is not None and self.evaluation_max_batches < 1:
            raise ValueError("evaluation_max_batches must be positive or None.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ValueError("Adam beta values must be in [0, 1).")
        for name in ("gradient_penalty_weight", "drift_weight"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")


@dataclass(frozen=True)
class SchedulePoint:
    update: int
    stage: int
    resolution: int
    phase: str
    phase_step: int
    stage_update: int
    alpha: float


def build_progressive_schedule(config: ProgressiveConfig) -> list[SchedulePoint]:
    config.validate()
    schedule = []
    for stage in range(4):
        stage_update = 0
        for phase, count in (("fade", config.fade_steps[stage]),
                             ("stabilize", config.stabilization_steps[stage])):
            for phase_step in range(1, count + 1):
                alpha = (phase_step - 1) / (count - 1) if phase == "fade" else 1.0
                schedule.append(SchedulePoint(len(schedule) + 1, stage, 4 * 2 ** stage,
                                              phase, phase_step, stage_update, alpha))
                stage_update += 1
    return schedule


def gradient_penalty(critic, real: Tensor, fake: Tensor, stage: int, alpha: float,
                     interpolation: Tensor | None = None) -> Tensor:
    """Exact own-example gradient norms, including a grouped minibatch-std critic.

    With independent examples one backward call suffices. With groups of size g,
    g backward calls isolate each diagonal Jacobian block, preserving the actual
    minibatch statistic and its derivative. create_graph retains critic gradients.
    """
    if real.shape != fake.shape or real.ndim != 4 or not len(real):
        raise ValueError("Real and generated image batches must have the same nonempty shape.")
    if interpolation is None:
        interpolation = torch.rand(len(real), 1, 1, 1, device=real.device, dtype=real.dtype)
    interpolated = (interpolation * real.detach() + (1 - interpolation) * fake.detach()).requires_grad_(True)
    scores = critic(interpolated, stage, alpha)
    group = minibatch_group_size(len(real), getattr(critic, "minibatch_std_group", 1))
    norms = []
    for offset in range(group):
        gradients = torch.autograd.grad(scores[offset::group].sum(), interpolated,
                                        create_graph=True, retain_graph=True)[0]
        diagonal = gradients[offset::group].flatten(start_dim=1)
        norms.append((diagonal.square().sum(dim=1) + 1e-12).sqrt())
    return (torch.cat(norms) - 1).square().mean()


def progressive_discriminator_step(generator, critic, optimizer, real_images: Tensor,
                                   noise: Tensor, stage: int, alpha: float,
                                   gp_weight: float = 10.0, drift_weight: float = 0.001):
    optimizer.zero_grad(set_to_none=True)
    generator.zero_grad(set_to_none=True)
    with torch.no_grad():
        fake = generator(noise, stage, alpha)
    real_scores, fake_scores = critic(real_images, stage, alpha), critic(fake.detach(), stage, alpha)
    penalty = gradient_penalty(critic, real_images, fake, stage, alpha) if gp_weight else real_images.new_zeros(())
    drift = real_scores.square().mean()
    wasserstein = fake_scores.mean() - real_scores.mean()
    loss = wasserstein + gp_weight * penalty + drift_weight * drift
    if not torch.isfinite(loss):
        raise FloatingPointError("Progressive critic loss is not finite.")
    loss.backward()
    optimizer.step()
    return {"d_loss": float(loss.detach()), "d_wasserstein": float(wasserstein.detach()),
            "gradient_penalty": float(penalty.detach()), "drift": float(drift.detach())}


def progressive_generator_step(generator, critic, optimizer, noise: Tensor, stage: int, alpha: float):
    optimizer.zero_grad(set_to_none=True)
    critic.zero_grad(set_to_none=True)
    with frozen(critic):
        fake = generator(noise, stage, alpha)
        loss = -critic(fake, stage, alpha).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Progressive generator loss is not finite.")
        loss.backward()
    optimizer.step()
    return {"g_loss": float(loss.detach())}


def sample_progressive(generator, count: int = 16, stage: int = 3, alpha: float = 1.0,
                       seed: int = 2026, noise: Tensor | None = None):
    if count < 1:
        raise ValueError("count must be positive.")
    if noise is None:
        noise = torch.randn(count, generator.latent_dim, generator=torch.Generator().manual_seed(seed))
    if tuple(noise.shape) != (count, generator.latent_dim):
        raise ValueError("Fixed noise has the wrong shape.")
    previous_mode = generator.training
    generator.eval()
    try:
        with torch.no_grad():
            return generator(noise.to(next(generator.parameters()).device), stage, alpha).detach().cpu()
    finally:
        generator.train(previous_mode)


def evaluate_progressive(generator, critic, dataset, stage: int = 3, alpha: float = 1.0,
                         device="cpu", batch_size: int = 32, sample_count: int = 64,
                         max_batches: int | None = None, seed: int = 2026):
    """Held-out critic/pixel diagnostics; not likelihood, FID or semantic coverage."""
    if not len(dataset) or sample_count < 2:
        raise ValueError("A nonempty dataset and sample_count >= 2 are required.")
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be positive or None.")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        generator=torch.Generator().manual_seed(seed))
    rng = torch.Generator().manual_seed(seed)
    g_mode, d_mode = generator.training, critic.training
    generator.eval()
    critic.eval()
    real_sum = fake_sum = 0.0
    total, captured = 0, 0
    references, samples = [], []
    try:
        with torch.no_grad():
            for idx, batch in enumerate(loader):
                if max_batches is not None and idx >= max_batches:
                    break
                real = resize_real_images(batch[0].to(device), stage, alpha)
                noise = torch.randn(len(real), generator.latent_dim, generator=rng).to(device)
                fake = generator(noise, stage, alpha)
                real_sum += float(critic(real, stage, alpha).sum())
                fake_sum += float(critic(fake, stage, alpha).sum())
                total += len(real)
                take = min(len(real), sample_count - captured)
                if take:
                    references.append(real[:take].cpu())
                    samples.append(fake[:take].cpu())
                    captured += take
    finally:
        generator.train(g_mode)
        critic.train(d_mode)
    raw = torch.cat(samples)
    real = ((torch.cat(references) + 1) / 2).flatten(1)
    fake = ((raw.clamp(-1, 1) + 1) / 2).flatten(1)
    pairwise = torch.pdist(fake, p=1) / fake.shape[1]
    return {"examples": total, "reference_examples": captured,
            "real_score": real_sum / total, "fake_score": fake_sum / total,
            "critic_gap": (real_sum - fake_sum) / total,
            "raw_generated_mean": float(raw.mean()), "raw_generated_std": float(raw.std(unbiased=False)),
            "out_of_range_fraction": float((raw.abs() > 1).float().mean()),
            "pairwise_l1": float(pairwise.mean()) if pairwise.numel() else 0.0,
            "nearest_reference_l1": float((torch.cdist(fake, real, p=1).min(1).values / fake.shape[1]).mean())}


def _training_batch(dataset, config, point, permutation_cache):
    batch_size = config.batch_sizes[point.stage]
    batches_per_epoch = math.ceil(len(dataset) / batch_size)
    epoch, batch_index = divmod(point.stage_update, batches_per_epoch)
    key = (point.stage, epoch)
    if key not in permutation_cache:
        permutation_cache.clear()
        rng = torch.Generator().manual_seed(config.seed + 100003 * point.stage + epoch)
        permutation_cache[key] = torch.randperm(len(dataset), generator=rng)
    indices = permutation_cache[key][batch_index * batch_size:(batch_index + 1) * batch_size]
    return default_collate([dataset[int(index)] for index in indices])[0]


def _make_progressive_models(config, device):
    return (ProgressiveGenerator(config.latent_dim, config.channels).to(device),
            ProgressiveDiscriminator(config.channels, config.minibatch_std_group).to(device))


def load_progressive_checkpoint(path: str | Path, device="cpu"):
    checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
    config = ProgressiveConfig(**checkpoint["config"])
    config.validate()
    generator, critic = _make_progressive_models(config, device)
    generator.load_state_dict(checkpoint["generator"])
    critic.load_state_dict(checkpoint["discriminator"])
    return generator, critic, checkpoint


def _save_progressive_curves(history, path):
    fig = Figure(figsize=(11, 3.5), constrained_layout=True)
    FigureCanvasAgg(fig)
    losses, schedule = fig.subplots(1, 2)
    updates = [row["update"] for row in history]
    for key, label in (("g_loss", "G Wasserstein loss"), ("d_loss", "D total"),
                       ("gradient_penalty", "Gradient penalty (unweighted)")):
        losses.plot(updates, [row[key] for row in history], label=label)
    losses.set(xlabel="G update", ylabel="Loss", title="Progressive WGAN-GP")
    losses.legend(fontsize=7)
    schedule.plot(updates, [row["alpha"] for row in history], label="Fade alpha")
    schedule.set(xlabel="G update", ylabel="Alpha", ylim=(-0.05, 1.05), title="Resolution growth and fade-in")
    resolution_axis = schedule.twinx()
    resolution_axis.step(updates, [row["resolution"] for row in history], where="post", color="tab:orange")
    resolution_axis.set(ylabel="Resolution", yticks=(4, 8, 16, 32))
    fig.savefig(path, dpi=140)
    fig.clear()


def _save_evolution(stages, output_dir):
    # Same fixed latent inputs are displayed at the same viewing size across stages.
    stage_order = sorted(stages)
    count = min(8, len(stages[stage_order[0]]))
    fig = Figure(figsize=(count * 1.05, len(stage_order) * 1.25), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(stage_order), count, squeeze=False)
    for row, resolution in enumerate(stage_order):
        images = ((stages[resolution][:count].clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1)
        for col in range(count):
            axes[row, col].imshow(images[col].numpy(), interpolation="nearest")
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if col == 0:
                axes[row, col].set_ylabel(f"{resolution} x {resolution}")
    fig.suptitle("Progressive growth: same latent inputs after each stabilization", fontsize=10)
    fig.savefig(output_dir / "resolution_evolution.png", dpi=130)
    fig.clear()


@dataclass
class ProgressiveResult:
    generator: ProgressiveGenerator
    discriminator: ProgressiveDiscriminator
    history: list
    progress: dict
    checkpoint_path: Path
    output_dir: Path


def train_progressive(train_dataset, validation_dataset, config: ProgressiveConfig,
                      output_dir: str | Path, device="cpu", resume_from: str | Path | None = None,
                      max_updates: int | None = None) -> ProgressiveResult:
    """Train one shared GAN through the schedule; max_updates limits this invocation.

    Minibatches use stage/epoch-seeded permutations and schedule positions, so a
    mid-phase resume reconstructs the next batch without serializing iterators.
    Training data transforms must be deterministic (the supplied loader is).
    """
    config.validate()
    if not len(train_dataset) or not len(validation_dataset):
        raise ValueError("Training and validation datasets must be nonempty.")
    if max_updates is not None and max_updates < 1:
        raise ValueError("max_updates must be positive or None.")
    device = torch.device(device)
    seed_everything(config.seed)
    schedule = build_progressive_schedule(config)
    generator, critic = _make_progressive_models(config, device)
    g_optimizer = torch.optim.Adam(generator.parameters(), lr=config.learning_rate, betas=(config.beta1, config.beta2))
    d_optimizer = torch.optim.Adam(critic.parameters(), lr=config.learning_rate, betas=(config.beta1, config.beta2))
    fixed_noise = torch.randn(config.fixed_sample_count, config.latent_dim,
                              generator=torch.Generator().manual_seed(config.seed + 1000))
    history, stage_samples, start_index = [], {}, 0
    if resume_from is not None:
        checkpoint = torch.load(Path(resume_from), map_location=device, weights_only=True)
        if ProgressiveConfig(**checkpoint["config"]) != config:
            raise ValueError("Progressive resume requires the same architecture and complete schedule.")
        if checkpoint["train_size"] != len(train_dataset):
            raise ValueError("Resume dataset length differs from the saved training split.")
        generator.load_state_dict(checkpoint["generator"])
        critic.load_state_dict(checkpoint["discriminator"])
        g_optimizer.load_state_dict(checkpoint["g_optimizer"])
        d_optimizer.load_state_dict(checkpoint["d_optimizer"])
        fixed_noise = checkpoint["fixed_noise"].cpu()
        history = checkpoint["history"]
        stage_samples = {int(key): value.cpu() for key, value in checkpoint["stage_samples"].items()}
        start_index = checkpoint["progress"]["next_index"]
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if device.type == "cuda" and "cuda_rng_state" in checkpoint:
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng_state"]])
        if start_index >= len(schedule):
            raise ValueError("This checkpoint has already completed its configured schedule.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # A resume into a new output directory still has the previous evolution grids.
    # Actual stabilized tensors are in the checkpoint; no old files need copying.
    for resolution, samples in stage_samples.items():
        save_image_grid(samples, output_dir / f"stage_{resolution:02d}_stabilize_end.png", ncols=4,
                        title=f"{resolution} x {resolution}, stabilized samples restored from checkpoint")
    if stage_samples:
        _save_evolution(stage_samples, output_dir)
    write_json(output_dir / "config.json", asdict(config))
    write_json(output_dir / "schedule.json", [asdict(point) for point in schedule])
    checkpoint_path = output_dir / "checkpoint_latest.pt"
    stop_index = len(schedule) if max_updates is None else min(len(schedule), start_index + max_updates)
    permutation_cache = {}
    for index in range(start_index, stop_index):
        point = schedule[index]
        generator.train()
        critic.train()
        if point.phase_step == 1:
            initial = sample_progressive(generator, config.fixed_sample_count, point.stage, point.alpha, noise=fixed_noise)
            save_image_grid(initial, output_dir / f"stage_{point.resolution:02d}_{point.phase}_start.png", ncols=4,
                            title=f"{point.resolution} x {point.resolution}, {point.phase}, alpha={point.alpha:.2f}")
        raw = _training_batch(train_dataset, config, point, permutation_cache).to(device)
        real = resize_real_images(raw, point.stage, point.alpha)
        accumulated = {}
        for _ in range(config.critic_steps):
            noise = torch.randn(len(real), config.latent_dim, device=device)
            metrics = progressive_discriminator_step(generator, critic, d_optimizer, real, noise,
                                                     point.stage, point.alpha,
                                                     config.gradient_penalty_weight, config.drift_weight)
            for key, value in metrics.items():
                accumulated[key] = accumulated.get(key, 0.0) + value / config.critic_steps
        noise = torch.randn(len(real), config.latent_dim, device=device)
        g_metrics = progressive_generator_step(generator, critic, g_optimizer, noise, point.stage, point.alpha)
        row = {**asdict(point), "batch_size": len(real), **accumulated, **g_metrics}
        phase_end = index + 1 == len(schedule) or (schedule[index + 1].stage, schedule[index + 1].phase) != (point.stage, point.phase)
        if phase_end:
            validation = evaluate_progressive(generator, critic, validation_dataset, point.stage, point.alpha,
                                               device, config.batch_sizes[point.stage], config.evaluation_samples,
                                               config.evaluation_max_batches, config.seed + 2000)
            row.update({f"validation_{key}": value for key, value in validation.items()})
            samples = sample_progressive(generator, config.fixed_sample_count, point.stage, point.alpha, noise=fixed_noise)
            save_image_grid(samples, output_dir / f"stage_{point.resolution:02d}_{point.phase}_end.png", ncols=4,
                            title=f"{point.resolution} x {point.resolution}, {point.phase} complete, alpha={point.alpha:.2f}")
            if point.phase == "stabilize":
                stage_samples[point.resolution] = samples
                _save_evolution(stage_samples, output_dir)
        history.append(row)
        progress = {"next_index": index + 1, "total_updates": len(schedule),
                    "completed": index + 1 == len(schedule), "last_point": asdict(point),
                    "next_point": asdict(schedule[index + 1]) if index + 1 < len(schedule) else None}
        if phase_end or (index + 1) % config.checkpoint_every == 0 or index + 1 == stop_index:
            checkpoint = {"config": asdict(config), "generator": generator.state_dict(),
                          "discriminator": critic.state_dict(), "g_optimizer": g_optimizer.state_dict(),
                          "d_optimizer": d_optimizer.state_dict(), "fixed_noise": fixed_noise,
                          "history": history, "stage_samples": stage_samples, "progress": progress,
                          "train_size": len(train_dataset), "torch_rng_state": torch.get_rng_state()}
            if device.type == "cuda":
                checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
            torch.save(checkpoint, checkpoint_path)
            if phase_end:
                torch.save(checkpoint, output_dir / f"checkpoint_stage_{point.resolution:02d}_{point.phase}.pt")
            write_json(output_dir / "history.json", history)
            write_json(output_dir / "progress.json", progress)
    _save_progressive_curves(history, output_dir / "loss_curves.png")
    return ProgressiveResult(generator, critic, history, progress, checkpoint_path, output_dir)
