from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.distributions import Independent, Normal, kl_divergence
from torch.utils.data import TensorDataset

from hw03_vae.data import BinarizedImages, make_loaders, seed_everything, synthetic_loaders
from hw03_vae.models import (
    LatentRealNVP, ModelConfig, VAE, VAEOutput, diagonal_gaussian_kl,
    diagonal_gaussian_log_prob, elbo_terms,
)
from hw03_vae.train import ExperimentConfig, evaluate, load_checkpoint, run_experiment, train_epoch


class MathematicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        seed_everything(14)

    def test_analytic_kl_matches_distribution_and_zero_at_prior(self):
        mu = torch.tensor([[1.0, -0.5, 0.7], [0.0, 2.0, -1.0]], dtype=torch.double)
        logvar = torch.tensor([[-0.4, 0.1, 0.8], [1.2, -0.7, 0.0]], dtype=torch.double)
        q = Independent(Normal(mu, (0.5 * logvar).exp()), 1)
        p = Independent(Normal(torch.zeros_like(mu), torch.ones_like(mu)), 1)
        torch.testing.assert_close(diagonal_gaussian_kl(mu, logvar), kl_divergence(q, p))
        torch.testing.assert_close(diagonal_gaussian_kl(torch.zeros_like(mu), torch.zeros_like(mu)), torch.zeros(2, dtype=torch.double))
        z = torch.randn_like(mu)
        torch.testing.assert_close(diagonal_gaussian_log_prob(z, mu, logvar), q.log_prob(z))

    def test_realnvp_inverse_and_jacobian_for_nonidentity_conditional_flow(self):
        flow = LatentRealNVP(3, steps=3, hidden_dim=7, context_dim=2).double()
        with torch.no_grad():
            for layer in flow.layers:
                nn.init.normal_(layer.conditioner[-1].weight, std=0.15)
                nn.init.normal_(layer.conditioner[-1].bias, std=0.1)
        z0 = torch.randn(4, 3, dtype=torch.double)
        context = torch.randn(4, 2, dtype=torch.double)
        z, logdet = flow(z0, context)
        restored, inverse_logdet = flow.inverse(z, context)
        self.assertFalse(torch.allclose(z0, z))
        torch.testing.assert_close(restored, z0, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(logdet + inverse_logdet, torch.zeros_like(logdet), atol=1e-10, rtol=1e-10)
        jacobian = torch.autograd.functional.jacobian(
            lambda value: flow(value.unsqueeze(0), context[:1])[0].squeeze(0), z0[0],
        )
        sign, actual_logdet = torch.linalg.slogdet(jacobian)
        self.assertGreater(float(sign), 0)
        torch.testing.assert_close(actual_logdet, logdet[0], atol=1e-10, rtol=1e-10)

    def test_identity_flow_starts_as_base_posterior(self):
        flow = LatentRealNVP(4, steps=4, hidden_dim=8, context_dim=3)
        z0, context = torch.randn(5, 4), torch.randn(5, 3)
        z, logdet = flow(z0, context)
        torch.testing.assert_close(z, z0, atol=0, rtol=0)
        torch.testing.assert_close(logdet, torch.zeros(5), atol=0, rtol=0)

    def test_elbo_reductions_beta_and_sampled_negative_kl(self):
        images = torch.zeros(2, 1, 2, 2, dtype=torch.double)
        mu = torch.tensor([[1.0, 0.0], [2.0, -1.0]], dtype=torch.double)
        zeros = torch.zeros_like(mu)
        scalars = torch.zeros(2, dtype=torch.double)
        output = VAEOutput(torch.zeros_like(images), mu, zeros, mu, mu, scalars, scalars, scalars, scalars, False)
        terms = elbo_terms(images, output, beta=2.0)
        nll = torch.full((2,), 4 * math.log(2), dtype=torch.double)
        kl = torch.tensor([0.5, 2.5], dtype=torch.double)
        torch.testing.assert_close(terms.reconstruction_nll, nll)
        torch.testing.assert_close(terms.negative_elbo, nll + kl)
        torch.testing.assert_close(terms.loss, (nll + 2 * kl).mean())
        flow_output = replace(output, has_flow=True, log_q=torch.tensor([-2.0, 1.0], dtype=torch.double), log_p=scalars)
        flow_terms = elbo_terms(images, flow_output)
        torch.testing.assert_close(flow_terms.kl, flow_output.log_q)
        self.assertLess(float(flow_terms.kl[0]), 0.0)  # An MC estimate must not be clipped.

    def test_flow_density_and_reparameterized_gradients(self):
        model = VAE(ModelConfig(latent_dim=4, hidden_dim=24, base_channels=4, flow_steps=2, flow_hidden_dim=12))
        with torch.no_grad():
            for layer in model.posterior_flow.layers:
                nn.init.normal_(layer.conditioner[-1].weight, std=0.05)
                layer.conditioner[-1].bias.fill_(0.1)
        images = torch.randint(0, 2, (3, 1, 28, 28)).float()
        output = model(images)
        self.assertGreater(float(output.log_det.detach().abs().sum()), 0)
        torch.testing.assert_close(output.log_q, output.log_q0 - output.log_det)
        objective = elbo_terms(images, output).loss
        objective.backward()
        self.assertTrue(all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters()))
        self.assertGreater(sum(float(parameter.grad.abs().sum()) for parameter in model.posterior_flow.parameters() if parameter.grad is not None), 0)
        self.assertGreater(float(model.mu_head.weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.logvar_head.weight.grad.abs().sum()), 0)

    def test_shapes_probabilities_seed_and_traversals(self):
        for steps in (0, 2):
            with self.subTest(flow_steps=steps):
                model = VAE(ModelConfig(latent_dim=4, hidden_dim=24, base_channels=4, flow_steps=steps, flow_hidden_dim=12))
                images = torch.zeros(3, 1, 28, 28)
                output = model(images)
                self.assertEqual(output.logits.shape, images.shape)
                reconstruction = model.reconstruct(images)
                generated = model.sample(7, seed=99)
                self.assertEqual(generated.shape, (7, 1, 28, 28))
                self.assertTrue(bool(((generated >= 0) & (generated <= 1)).all()))
                torch.testing.assert_close(model.sample(7, seed=99), generated, atol=0, rtol=0)
                torch.testing.assert_close(model.reconstruct(images), reconstruction, atol=0, rtol=0)
                binary = model.sample(7, seed=99, binary=True)
                self.assertTrue(bool(((binary == 0) | (binary == 1)).all()))
                self.assertEqual(model.latent_traversal([0, 2], steps=5).shape, (2, 5, 1, 28, 28))


class DataTests(unittest.TestCase):
    def test_binarization_fixed_eval_and_dynamic_training(self):
        images = torch.full((2, 1, 28, 28), 0.5)
        dataset = TensorDataset(images, torch.tensor([0, 1]))
        validation = BinarizedImages(dataset, dynamic=False, seed=97)
        training = BinarizedImages(dataset, dynamic=True)
        torch.testing.assert_close(validation[0][0], validation[0][0], atol=0, rtol=0)
        self.assertFalse(torch.equal(training[0][0], training[0][0]))
        self.assertTrue(bool(((validation[0][0] == 0) | (validation[0][0] == 1)).all()))

    def test_split_uses_official_training_only_and_is_reproducible(self):
        class FakeMNIST(TensorDataset):
            def __init__(self, root, train, transform, download):
                count = 100 if train else 40
                super().__init__(torch.full((count, 1, 28, 28), 0.5), torch.arange(count) % 10)
                self.train = train

        fake = types.ModuleType("torchvision")
        fake.datasets = types.SimpleNamespace(MNIST=FakeMNIST, FashionMNIST=FakeMNIST)
        fake.transforms = types.SimpleNamespace(ToTensor=lambda: None)
        with patch.dict(sys.modules, {"torchvision": fake}):
            one = make_loaders("mnist", batch_size=8, validation_size=20, download=False, split_seed=12)
            two = make_loaders("mnist", batch_size=8, validation_size=20, download=False, split_seed=12)
        train = one.train.dataset
        validation = one.validation.dataset
        self.assertTrue(set(train.indices).isdisjoint(validation.indices))
        self.assertEqual(set(train.indices) | set(validation.indices), set(range(100)))
        self.assertEqual(train.indices, two.train.dataset.indices)
        self.assertTrue(train.dataset.dataset.train)
        self.assertTrue(validation.dataset.dataset.train)
        self.assertFalse(one.test.dataset.dataset.dataset.train)
        self.assertEqual(one.sizes(), {"train": 80, "validation": 20, "test": 40})


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        seed_everything(4)
        self.config = ModelConfig(latent_dim=4, hidden_dim=24, base_channels=4, flow_steps=2, flow_hidden_dim=12)

    def test_synthetic_overfit_reduces_validation_negative_elbo(self):
        model = VAE(self.config)
        loaders = synthetic_loaders(batch_size=8, seed=4, examples=32)
        before = evaluate(model, loaders.validation, samples=2, seed=7)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
        for _ in range(5):
            train_epoch(model, loaders.train, optimizer)
        after = evaluate(model, loaders.validation, samples=2, seed=7)
        self.assertLess(after["negative_elbo_nats"], before["negative_elbo_nats"] - 10)

    def test_evaluation_repeatability_mode_and_example_weighting(self):
        model = VAE(self.config)
        loaders = synthetic_loaders(batch_size=3, seed=4, examples=40)
        model.train()
        one = evaluate(model, loaders.validation, samples=3, seed=55)
        two = evaluate(model, loaders.validation, samples=3, seed=55)
        self.assertTrue(model.training)
        self.assertEqual(one, two)
        self.assertEqual(one["examples"], 5)
        self.assertAlmostEqual(one["negative_elbo_nats"], one["reconstruction_nll_nats"] + one["kl_nats"], places=4)
        self.assertAlmostEqual(one["elbo_nats"], -one["negative_elbo_nats"])

    def test_evaluation_weights_short_final_batch_by_examples(self):
        model = VAE(replace(self.config, flow_steps=0)).double()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.decoder[-1].bias.fill_(0.7)
        # The two batches have different means and different sizes (3 and 2).
        images = torch.cat((torch.zeros(3, 1, 28, 28), torch.ones(2, 1, 28, 28))).double()
        loader = torch.utils.data.DataLoader(TensorDataset(images), batch_size=3)
        metrics = evaluate(model, loader, samples=2)
        expected = torch.nn.functional.binary_cross_entropy_with_logits(
            torch.full_like(images, 0.7), images, reduction="none",
        ).flatten(1).sum(-1).mean()
        self.assertAlmostEqual(metrics["negative_elbo_nats"], float(expected), places=9)

    def test_run_saves_best_checkpoint_metrics_and_figures(self):
        config = ExperimentConfig(
            dataset="synthetic", model=self.config, epochs=2, batch_size=8,
            learning_rate=3e-3, evaluation_samples=2, device="cpu", seed=4,
        )
        with tempfile.TemporaryDirectory(prefix="cv1_vae_test_") as temporary:
            result = run_experiment(config, output_root=temporary, verbose=False)
            expected = {
                "config.json", "history.json", "test_metrics.json", "best.pt", "last.pt",
                "curves.png", "reconstructions.png", "samples.png", "samples_binary.png", "traversals.png",
            }
            self.assertEqual({path.name for path in result.run_dir.iterdir()}, expected)
            self.assertTrue(all((result.run_dir / name).stat().st_size > 0 for name in expected))
            saved_config = json.loads((result.run_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_config["dataset"], "synthetic")
            self.assertEqual(saved_config["sizes"], {"train": 48, "validation": 8, "test": 8})
            self.assertEqual(len(json.loads((result.run_dir / "history.json").read_text())), 2)
            restored, metadata = load_checkpoint(result.run_dir / "best.pt")
            self.assertEqual(metadata["epoch"], result.best_epoch)
            expected_epoch = min(result.history, key=lambda row: row["validation"]["negative_elbo_nats"])["epoch"]
            self.assertEqual(result.best_epoch, expected_epoch)
            torch.testing.assert_close(restored.sample(4, seed=22), result.model.sample(4, seed=22), atol=0, rtol=0)
            metrics = json.loads((result.run_dir / "test_metrics.json").read_text())
            self.assertEqual(metrics["examples"], 8)
            self.assertTrue(math.isfinite(metrics["negative_elbo_nats"]))

    def test_invalid_configuration_and_continuous_targets_are_rejected(self):
        with self.assertRaises(ValueError):
            ModelConfig(latent_dim=1, flow_steps=1)
        with self.assertRaises(ValueError):
            ExperimentConfig(beta=-1)
        with self.assertRaises(ValueError):
            ExperimentConfig(run_name="../outside")
        with self.assertRaises(ValueError):
            ExperimentConfig(train_limit=0)
        model = VAE(self.config)
        fractional = torch.utils.data.DataLoader(TensorDataset(torch.full((2, 1, 28, 28), 0.5)), batch_size=2)
        with self.assertRaisesRegex(ValueError, "binarized"):
            evaluate(model, fractional)


if __name__ == "__main__":
    unittest.main()
