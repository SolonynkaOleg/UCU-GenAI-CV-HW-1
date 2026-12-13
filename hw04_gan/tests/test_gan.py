"""Meaningful GAN invariants using tiny synthetic CPU data; no downloads."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import torch

from hw04_gan.data import DataConfig, make_loaders
from hw04_gan.experiments import profile_configs, run_experiments
from hw04_gan.models import Discriminator, Generator, initialize_weights
from hw04_gan.training import (
    GANConfig, adversarial_loss, discriminator_step, evaluate_gan,
    feature_matching_loss, frozen, generator_step, load_checkpoint,
    sample_generator, seed_everything, train_gan,
)


def state(module):
    return {name: tensor.detach().clone() for name, tensor in module.state_dict().items()}


class GANCorrectnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        seed_everything(17)
        self.generator = Generator(8, 4, conditional=True)
        self.discriminator = Discriminator(4, conditional=True)
        self.generator.apply(initialize_weights)
        self.discriminator.apply(initialize_weights)
        self.real = torch.rand(4, 1, 28, 28) * 2 - 1
        self.labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        self.noise = torch.randn(4, 8)

    def test_unconditional_and_conditional_shapes_ranges(self):
        for conditional in (False, True):
            generator = Generator(8, 4, conditional)
            output = generator(self.noise, self.labels)
            self.assertEqual(tuple(output.shape), (4, 1, 28, 28))
            self.assertTrue(torch.isfinite(output).all())
            self.assertGreaterEqual(float(output.detach().min()), -1)
            self.assertLessEqual(float(output.detach().max()), 1)

    def test_labels_change_generator_and_discriminator(self):
        self.generator.eval()
        z = self.noise[:1].repeat(4, 1)
        output = self.generator(z, self.labels)
        self.assertFalse(torch.equal(output[0], output[1]))
        logits = self.discriminator(self.real[:1].repeat(4, 1, 1, 1), self.labels)
        self.assertFalse(torch.equal(logits[0], logits[1]))
        output.mean().backward()
        self.assertIsNotNone(self.generator.label_embedding.weight.grad)
        self.assertGreater(float(self.generator.label_embedding.weight.grad.abs().sum()), 0)

    def test_missing_malformed_and_out_of_range_labels_rejected(self):
        for model, inputs in ((self.generator, self.noise), (self.discriminator, self.real)):
            for labels, exception in ((None, ValueError), (self.labels.float(), TypeError),
                                      (self.labels[:, None], ValueError), (self.labels[:2], ValueError),
                                      (torch.tensor([-1, 1, 2, 3]), ValueError),
                                      (torch.tensor([10, 1, 2, 3]), ValueError)):
                with self.subTest(model=type(model).__name__, labels=labels):
                    with self.assertRaises(exception):
                        model(inputs, labels)

    def test_input_dimensions_rejected(self):
        with self.assertRaises(ValueError):
            self.generator(torch.randn(4, 7), self.labels)
        with self.assertRaises(ValueError):
            self.discriminator(torch.randn(4, 1, 32, 32), self.labels)

    def test_scalar_and_patch_discriminator_shapes(self):
        for patch, expected in ((False, (4, 1)), (True, (4, 1, 7, 7))):
            discriminator = Discriminator(4, True, patch=patch)
            logits, features = discriminator(self.real, self.labels, return_features=True)
            self.assertEqual(tuple(logits.shape), expected)
            self.assertEqual(tuple(features.shape), (4, 8 * 7 * 7))

    def test_patch_bce_averages_all_logits_with_stable_extremes(self):
        logits = torch.tensor([-1000.0, -1.0, 0.0, 2.0, 1000.0]).reshape(1, 1, 1, 5)
        real = adversarial_loss(logits, True)
        fake = adversarial_loss(logits, False)
        self.assertTrue(torch.isfinite(real) and torch.isfinite(fake))
        self.assertTrue(torch.allclose(real, torch.nn.functional.softplus(-logits).mean()))
        self.assertTrue(torch.allclose(fake, torch.nn.functional.softplus(logits).mean()))

    def test_discriminator_step_updates_only_discriminator_including_buffers(self):
        before_g, before_d = state(self.generator), state(self.discriminator)
        optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=0.01)
        metrics = discriminator_step(self.generator, self.discriminator, optimizer,
                                     self.real, self.labels, self.noise)
        for name, value in state(self.generator).items():
            self.assertTrue(torch.equal(before_g[name], value), name)
        self.assertTrue(any(not torch.equal(before_d[name], value)
                            for name, value in state(self.discriminator).items()))
        self.assertTrue(all(param.grad is None for param in self.generator.parameters()))
        self.assertTrue(self.generator.training)
        self.assertGreater(metrics["d_loss"], 0)

    def test_generator_step_updates_only_generator_and_freezes_discriminator(self):
        before_g, before_d = state(self.generator), state(self.discriminator)
        optimizer = torch.optim.Adam(self.generator.parameters(), lr=0.01)
        metrics = generator_step(self.generator, self.discriminator, optimizer,
                                 self.real, self.labels, self.noise, feature_matching_weight=10)
        self.assertTrue(any(not torch.equal(before_g[name], value)
                            for name, value in state(self.generator).items()))
        for name, value in state(self.discriminator).items():
            self.assertTrue(torch.equal(before_d[name], value), name)
        self.assertTrue(all(param.grad is None for param in self.discriminator.parameters()))
        self.assertTrue(all(param.requires_grad for param in self.discriminator.parameters()))
        self.assertAlmostEqual(metrics["g_loss"], metrics["g_adversarial_loss"] +
                               10 * metrics["feature_matching_loss"], places=6)

    def test_freezing_restores_flags_and_mode_even_after_exception(self):
        first = next(self.discriminator.parameters())
        first.requires_grad_(False)
        self.discriminator.eval()
        with self.assertRaises(RuntimeError):
            with frozen(self.discriminator):
                self.assertFalse(any(p.requires_grad for p in self.discriminator.parameters()))
                raise RuntimeError("deliberate test exception")
        self.assertFalse(first.requires_grad)
        self.assertFalse(self.discriminator.training)
        self.assertTrue(list(self.discriminator.parameters())[1].requires_grad)

    def test_feature_matching_exact_arithmetic_and_gradient_ownership(self):
        real = torch.tensor([[1.0, 3.0], [3.0, 5.0]], requires_grad=True)
        fake = torch.tensor([[1.0, 1.0], [1.0, 3.0]], requires_grad=True)
        loss = feature_matching_loss(real, fake)
        # Mean real=(2,4), mean fake=(1,2), squared mean=(1+4)/2=2.5.
        self.assertAlmostEqual(float(loss.detach()), 2.5)
        loss.backward()
        self.assertIsNone(real.grad)
        self.assertTrue(torch.allclose(fake.grad, torch.tensor([[-0.5, -1.0], [-0.5, -1.0]])))

    def test_sampling_is_reproducible_and_preserves_rng_and_model(self):
        before_model, before_rng = state(self.generator), torch.get_rng_state().clone()
        first = sample_generator(self.generator, 8, seed=19)
        second = sample_generator(self.generator, 8, seed=19)
        different = sample_generator(self.generator, 8, seed=20)
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first, different))
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
        self.assertTrue(self.generator.training)
        self.assertTrue(all(torch.equal(value, state(self.generator)[key]) for key, value in before_model.items()))

    def test_synthetic_loaders_are_reproducible_and_splits_differ(self):
        config = DataConfig(synthetic=True, batch_size=4, synthetic_train_size=12,
                            synthetic_eval_size=8, seed=77)
        first, second = make_loaders(config), make_loaders(config)
        x, y = next(iter(first["train"]))
        x2, y2 = next(iter(second["train"]))
        self.assertTrue(torch.equal(x, x2) and torch.equal(y, y2))
        self.assertFalse(torch.equal(first["validation"].dataset.tensors[0], first["test"].dataset.tensors[0]))
        self.assertGreaterEqual(float(x.min()), -1)
        self.assertLessEqual(float(x.max()), 1)

    def test_short_training_checkpoint_resume_metrics_and_plots(self):
        data_config = DataConfig(synthetic=True, batch_size=4, synthetic_train_size=8,
                                 synthetic_eval_size=8, seed=9)
        config = GANConfig(latent_dim=8, hidden_channels=4, conditional=True, patch=True,
                           feature_matching_weight=10.0, epochs=1, max_steps_per_epoch=1,
                           evaluation_max_batches=1, evaluation_samples=4, fixed_sample_count=4,
                           sample_every=1, seed=9)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            loaders = make_loaders(data_config)
            result = train_gan(loaders["train"], loaders["validation"], config, directory / "run")
            for name in ("checkpoint_latest.pt", "config.json", "history.json", "loss_curves.png",
                         "samples_epoch_000.png", "samples_epoch_001.png"):
                self.assertTrue((result.output_dir / name).is_file(), name)
            self.assertTrue((result.output_dir / "loss_curves.png").read_bytes().startswith(b"\x89PNG"))
            metrics = evaluate_gan(result.generator, result.discriminator, loaders["test"],
                                   sample_count=4, max_batches=1)
            self.assertEqual(metrics["examples"], 4)
            self.assertTrue(all(torch.isfinite(torch.tensor(float(value))) for value in metrics.values()))
            restored_g, _, checkpoint = load_checkpoint(result.checkpoint_path)
            self.assertEqual(checkpoint["epoch"], 1)
            self.assertTrue(torch.equal(sample_generator(result.generator, 4, seed=123),
                                        sample_generator(restored_g, 4, seed=123)))
            self.assertEqual(json.loads((result.output_dir / "history.json").read_text())[0]["steps"], 1)
            # Resume and an uninterrupted run must reach exactly the same weights on CPU.
            config2 = replace(config, epochs=2)
            fresh_loaders = make_loaders(data_config)
            resumed = train_gan(fresh_loaders["train"], fresh_loaders["validation"], config2,
                                directory / "resumed", resume_from=result.checkpoint_path)
            uninterrupted_loaders = make_loaders(data_config)
            uninterrupted = train_gan(uninterrupted_loaders["train"], uninterrupted_loaders["validation"],
                                      config2, directory / "uninterrupted")
            self.assertEqual([row["epoch"] for row in resumed.history], [1, 2])
            for key, value in state(resumed.generator).items():
                self.assertTrue(torch.equal(value, state(uninterrupted.generator)[key]), key)
            for key, value in state(resumed.discriminator).items():
                self.assertTrue(torch.equal(value, state(uninterrupted.discriminator)[key]), key)

    def test_experiment_runner_saves_comparison_and_marks_synthetic(self):
        with tempfile.TemporaryDirectory() as temporary:
            rows = run_experiments(temporary, profile="smoke", datasets=("mnist",),
                                   variants=("vanilla", "conditional_patch_fm"))
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row["synthetic"] for row in rows))
            self.assertTrue((Path(temporary) / "smoke" / "comparison.csv").is_file())
            self.assertTrue((Path(temporary) / "smoke" / "comparison.json").is_file())
            for row in rows:
                self.assertTrue((Path(row["run_dir"]) / "test_metrics.json").is_file())

    def test_evaluation_preserves_model_modes(self):
        self.generator.train()
        self.discriminator.eval()
        loaders = make_loaders(DataConfig(synthetic=True, batch_size=4, synthetic_eval_size=8))
        evaluate_gan(self.generator, self.discriminator, loaders["test"], sample_count=4, max_batches=1)
        self.assertTrue(self.generator.training)
        self.assertFalse(self.discriminator.training)

    def test_invalid_configuration_and_empty_loader_fail_clearly(self):
        with self.assertRaises(ValueError):
            GANConfig(feature_matching_weight=-1).validate()
        with self.assertRaises(ValueError):
            GANConfig(max_steps_per_epoch=0).validate()
        with self.assertRaises(ValueError):
            profile_configs("invalid", "mnist", "vanilla")
        with self.assertRaises(ValueError):
            evaluate_gan(self.generator, self.discriminator, [], sample_count=4)


if __name__ == "__main__":
    unittest.main()
