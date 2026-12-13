"""Progressive growth, exact fades, WGAN-GP derivatives, all-stage resume and RGB artefacts."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from hw04_gan.plotting import save_image_grid
from hw04_gan.progressive_data import CIFARDataConfig, make_cifar10_datasets
from hw04_gan.progressive_experiments import progressive_profile_configs, run_progressive_experiment
from hw04_gan.progressive_models import (
    EqualizedConv2d, EqualizedLinear, MinibatchStdDev, PixelNorm,
    ProgressiveDiscriminator, ProgressiveGenerator, resize_real_images,
)
from hw04_gan.progressive_training import (
    ProgressiveConfig, build_progressive_schedule, evaluate_progressive, gradient_penalty,
    load_progressive_checkpoint, progressive_discriminator_step, progressive_generator_step,
    sample_progressive, train_progressive,
)


class ProgressiveGANTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(51)
        self.channels = (8, 8, 4, 4)
        self.generator = ProgressiveGenerator(8, self.channels)
        self.critic = ProgressiveDiscriminator(self.channels)
        self.noise = torch.randn(4, 8)

    def test_shapes_and_finite_gradients_at_all_rgb_resolutions(self):
        for stage, resolution in enumerate((4, 8, 16, 32)):
            self.generator.zero_grad(set_to_none=True)
            images = self.generator(self.noise, stage, alpha=0.5)
            scores = self.critic(images, stage, alpha=0.5)
            self.assertEqual(tuple(images.shape), (4, 3, resolution, resolution))
            self.assertEqual(tuple(scores.shape), (4,))
            self.assertGreater(float(images.detach().std()), 0.01)
            scores.mean().backward()
            self.assertTrue(torch.isfinite(images).all() and torch.isfinite(scores).all())
            self.assertTrue(torch.isfinite(self.generator.project.weight.grad).all())
            self.assertGreater(float(self.generator.project.weight.grad.abs().sum()), 0)

    def test_generator_exact_nontrivial_fade_endpoints_and_linear_middle(self):
        for stage in (1, 2, 3):
            previous = F.interpolate(self.generator(self.noise, stage - 1, 1.0), scale_factor=2, mode="nearest")
            at_zero = self.generator(self.noise, stage, 0.0)
            full = self.generator(self.noise, stage, 1.0)
            middle = self.generator(self.noise, stage, 0.3)
            self.assertTrue(torch.allclose(at_zero, previous, atol=1e-6, rtol=1e-6))
            self.assertFalse(torch.allclose(full, previous, atol=1e-3))
            self.assertTrue(torch.allclose(middle, 0.7 * previous + 0.3 * full, atol=2e-6))

    def test_discriminator_exact_fade_endpoints_with_nonzero_weights(self):
        for stage in (1, 2, 3):
            size = 4 * 2 ** stage
            images = torch.randn(4, 3, size, size)
            old_scores = self.critic(F.avg_pool2d(images, 2), stage - 1, 1.0)
            zero = self.critic(images, stage, 0.0)
            self.assertTrue(torch.allclose(zero, old_scores, atol=1e-6, rtol=1e-5))
            # Independently execute the complete new high-resolution path.
            x = F.leaky_relu(self.critic.from_rgb[stage](images), 0.2)
            for current in range(stage, 0, -1):
                x = F.avg_pool2d(self.critic.blocks[current - 1](x), 2)
            expected = self.critic.final(self.critic.minibatch_std(x)).flatten()
            new_scores = self.critic(images, stage, 1.0)
            self.assertTrue(torch.allclose(new_scores, expected, atol=1e-6))
            self.assertFalse(torch.allclose(new_scores, old_scores, atol=1e-3))

    def test_schedule_monotonic_fade_and_stabilization(self):
        config = ProgressiveConfig(channels=self.channels, fade_steps=(0, 5, 3, 2),
                                   stabilization_steps=(2, 2, 2, 2))
        schedule = build_progressive_schedule(config)
        self.assertEqual(len(schedule), 18)
        self.assertEqual([point.update for point in schedule], list(range(1, 19)))
        for stage in range(4):
            fade = [point.alpha for point in schedule if point.stage == stage and point.phase == "fade"]
            if stage:
                self.assertEqual(fade[0], 0)
                self.assertEqual(fade[-1], 1)
                self.assertEqual(fade, sorted(fade))
            stabilized = [point for point in schedule if point.stage == stage and point.phase == "stabilize"]
            self.assertEqual(len(stabilized), 2)
            self.assertTrue(all(point.alpha == 1 for point in stabilized))

    def test_real_image_downsampling_and_bandwidth_fade(self):
        real = torch.rand(4, 3, 32, 32) * 2 - 1
        for stage in range(4):
            high = resize_real_images(real, stage, 1)
            self.assertEqual(tuple(high.shape[2:]), (4 * 2 ** stage,) * 2)
            if stage:
                old = F.interpolate(F.avg_pool2d(high, 2), scale_factor=2, mode="nearest")
                self.assertTrue(torch.equal(resize_real_images(real, stage, 0), old))
                self.assertTrue(torch.allclose(resize_real_images(real, stage, 0.4), 0.4 * high + 0.6 * old))

    def test_pixel_norm_equalized_layers_and_minibatch_statistic(self):
        normalized = PixelNorm()(torch.randn(4, 8, 4, 4))
        self.assertTrue(torch.allclose(normalized.square().mean(1), torch.ones(4, 4, 4), atol=1e-5))
        conv = EqualizedConv2d(3, 4, 3, 1)
        x = torch.randn(2, 3, 4, 4)
        self.assertTrue(torch.equal(conv(x), F.conv2d(x, conv.weight * conv.scale, conv.bias, padding=1)))
        linear = EqualizedLinear(8, 4)
        self.assertTrue(torch.equal(linear(self.noise), F.linear(self.noise, linear.weight * linear.scale, linear.bias)))
        values = torch.cat((torch.zeros(1, 2, 4, 4), torch.ones(1, 2, 4, 4) * 2))
        statistics = MinibatchStdDev()(values)
        self.assertEqual(tuple(statistics.shape), (2, 3, 4, 4))
        self.assertTrue(torch.allclose(statistics[:, -1], torch.ones(2, 4, 4)))
        self.assertTrue(torch.isfinite(MinibatchStdDev()(values[:1])).all())

    def test_gradient_penalty_analytic_norm_and_critic_gradient(self):
        class LinearCritic(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(2 / (3 * 4 * 4) ** 0.5))
            def forward(self, images, stage, alpha):
                return self.weight * images.flatten(1).sum(1)
        critic = LinearCritic()
        real, fake = torch.randn(4, 3, 4, 4), torch.randn(4, 3, 4, 4)
        penalty = gradient_penalty(critic, real, fake, 0, 1)
        self.assertAlmostEqual(float(penalty.detach()), 1.0, places=5)
        penalty.backward()
        self.assertGreater(float(critic.weight.grad), 0)

    def test_grouped_gradient_penalty_matches_diagonal_jacobian_reference(self):
        real, fake = torch.randn(4, 3, 4, 4), torch.randn(4, 3, 4, 4)
        interpolation = torch.full((4, 1, 1, 1), 0.4)
        actual = gradient_penalty(self.critic, real, fake, 0, 1, interpolation)
        x = (interpolation * real + (1 - interpolation) * fake).requires_grad_(True)
        scores = self.critic(x, 0, 1)
        norms = []
        for index in range(4):
            own = torch.autograd.grad(scores[index], x, retain_graph=True, create_graph=True)[0][index]
            norms.append((own.square().sum() + 1e-12).sqrt())
        expected = (torch.stack(norms) - 1).square().mean()
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))
        actual.backward()
        self.assertTrue(any(param.grad is not None and torch.isfinite(param.grad).all() and
                            param.grad.abs().sum() > 0 for param in self.critic.parameters()))

    def test_progressive_updates_keep_opposite_model_unchanged(self):
        real = torch.randn(4, 3, 8, 8)
        before_g = {name: value.clone() for name, value in self.generator.state_dict().items()}
        before_d = {name: value.clone() for name, value in self.critic.state_dict().items()}
        d_opt = torch.optim.Adam(self.critic.parameters(), lr=0.001)
        metrics = progressive_discriminator_step(self.generator, self.critic, d_opt, real, self.noise, 1, 0.5)
        self.assertTrue(all(torch.equal(value, self.generator.state_dict()[name]) for name, value in before_g.items()))
        self.assertTrue(any(not torch.equal(value, self.critic.state_dict()[name]) for name, value in before_d.items()))
        self.assertGreaterEqual(metrics["gradient_penalty"], 0)
        before_d = {name: value.clone() for name, value in self.critic.state_dict().items()}
        g_opt = torch.optim.Adam(self.generator.parameters(), lr=0.001)
        progressive_generator_step(self.generator, self.critic, g_opt, self.noise, 1, 0.5)
        self.assertTrue(all(torch.equal(value, self.critic.state_dict()[name]) for name, value in before_d.items()))
        self.assertTrue(any(not torch.equal(value, self.generator.state_dict()[name]) for name, value in before_g.items()))
        self.assertTrue(all(param.grad is None for param in self.critic.parameters()))

    def test_rgb_grid_preserves_color(self):
        with tempfile.TemporaryDirectory() as temporary:
            image = torch.zeros(1, 3, 8, 8)
            image[:, 0] = 1
            image[:, 1:] = -1
            path = save_image_grid(image, Path(temporary) / "rgb.png", ncols=1)
            from matplotlib.image import imread
            pixels = imread(path)
            self.assertTrue(((pixels[:, :, 0] > 0.95) & (pixels[:, :, 1] < 0.1)).any())

    def test_all_stage_smoke_checkpoint_midfade_resume_exactness(self):
        data_config, config = progressive_profile_configs("smoke", seed=19)
        config = replace(config, fixed_sample_count=4, evaluation_samples=4, evaluation_max_batches=1)
        splits = make_cifar10_datasets(data_config)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Stop after the first 8px fade step, so checkpoint contains alpha=0 and next alpha=1.
            partial = train_progressive(splits["train"], splits["validation"], config,
                                         root / "partial", max_updates=2)
            self.assertEqual(partial.progress["last_point"]["phase"], "fade")
            self.assertEqual(partial.progress["last_point"]["alpha"], 0)
            self.assertEqual(partial.progress["next_point"]["alpha"], 1)
            loaded_g, _, checkpoint = load_progressive_checkpoint(partial.checkpoint_path)
            self.assertEqual(checkpoint["progress"], partial.progress)
            self.assertTrue(torch.equal(sample_progressive(partial.generator, 4, 1, 0),
                                        sample_progressive(loaded_g, 4, 1, 0)))
            resumed = train_progressive(splits["train"], splits["validation"], config,
                                         root / "resumed", resume_from=partial.checkpoint_path)
            uninterrupted = train_progressive(splits["train"], splits["validation"], config, root / "full")
            self.assertTrue(resumed.progress["completed"])
            self.assertEqual(len(resumed.history), 10)
            for name, value in resumed.generator.state_dict().items():
                self.assertTrue(torch.equal(value, uninterrupted.generator.state_dict()[name]), name)
            for name, value in resumed.discriminator.state_dict().items():
                self.assertTrue(torch.equal(value, uninterrupted.discriminator.state_dict()[name]), name)
            self.assertEqual(resumed.history, uninterrupted.history)
            for resolution in (4, 8, 16, 32):
                self.assertTrue((resumed.output_dir / f"stage_{resolution:02d}_stabilize_end.png").is_file())
            for filename in ("config.json", "schedule.json", "history.json", "progress.json",
                             "checkpoint_latest.pt", "loss_curves.png", "resolution_evolution.png"):
                self.assertTrue((resumed.output_dir / filename).is_file(), filename)
            metrics = evaluate_progressive(resumed.generator, resumed.discriminator, splits["test"],
                                           batch_size=4, sample_count=4, max_batches=1)
            self.assertTrue(all(torch.isfinite(torch.tensor(float(value))) for value in metrics.values()))
            self.assertEqual(metrics["examples"], 4)

    def test_progressive_runner_records_synthetic_and_final_test(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, summary = run_progressive_experiment(temporary, profile="smoke")
            self.assertTrue(summary["synthetic"] and summary["completed"])
            self.assertIn("test_metrics", summary)
            config = json.loads((Path(temporary) / "experiment.json").read_text())
            self.assertEqual(config["dataset"], "synthetic_rgb")

    def test_validation_rejects_invalid_stage_alpha_and_schedules(self):
        for stage, alpha in ((4, 1), (-1, 1), (1, -0.1), (1, 1.1)):
            with self.assertRaises(ValueError):
                self.generator(self.noise, stage, alpha)
        with self.assertRaises(ValueError):
            build_progressive_schedule(ProgressiveConfig(fade_steps=(0, 1, 2, 2)))
        with self.assertRaises(ValueError):
            ProgressiveConfig(stabilization_steps=(0, 1, 1, 1)).validate()


if __name__ == "__main__":
    unittest.main()
