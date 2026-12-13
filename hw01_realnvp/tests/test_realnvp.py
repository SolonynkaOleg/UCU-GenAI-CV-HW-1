"""Meaningful CPU checks, runnable without torchvision or downloaded datasets."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from hw01_realnvp.data import synthetic_loaders
from hw01_realnvp.model import AffineCoupling, LogitTransform, RealNVP, RealNVPConfig, Squeeze, uniform_dequantize
from hw01_realnvp.train import TrainConfig, evaluate, evaluate_selected_run, fit, load_checkpoint, seed_everything


class RealNVPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        seed_everything(12)

    def make_model(self):
        return RealNVP(RealNVPConfig(hidden_channels=4, couplings_per_stage=2, residual_blocks=0))

    def test_squeeze_permutation_and_inverse(self):
        x = torch.arange(2 * 3 * 4 * 6).reshape(2, 3, 4, 6)
        layer = Squeeze()
        self.assertEqual(tuple(layer(x).shape), (2, 12, 2, 3))
        self.assertTrue(torch.equal(layer.inverse(layer(x)), x))
        with self.assertRaises(ValueError):
            layer(torch.zeros(1, 1, 3, 4))

    def test_coupling_nonidentity_inverse_and_numerical_jacobian(self):
        layer = AffineCoupling(1, 2, 2, hidden_channels=4, residual_blocks=0).double()
        nn_last = layer.conditioner[-1]
        torch.nn.init.normal_(nn_last.weight, std=0.1)
        torch.nn.init.normal_(nn_last.bias, std=0.1)
        x = torch.randn(1, 1, 2, 2, dtype=torch.float64, requires_grad=True)
        z, logdet = layer(x)
        recovered, inverse_logdet = layer.inverse(z)
        torch.testing.assert_close(recovered, x, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(logdet + inverse_logdet, torch.zeros_like(logdet), atol=1e-10, rtol=0)
        jacobian = torch.autograd.functional.jacobian(lambda flat: layer(flat.reshape(1, 1, 2, 2))[0].flatten(), x.flatten())
        sign, numerical = torch.linalg.slogdet(jacobian)
        self.assertEqual(float(sign), 1.0)
        torch.testing.assert_close(logdet[0], numerical, atol=1e-9, rtol=1e-9)
        self.assertFalse(torch.allclose(x, z))

    def test_logit_jacobian_and_inverse(self):
        layer = LogitTransform(0.01)
        x = torch.tensor([0.0, 0.2, 0.7, 1.0], dtype=torch.float64).reshape(1, 1, 2, 2).requires_grad_()
        y, ld = layer(x)
        recovered, ild = layer.inverse(y)
        torch.testing.assert_close(recovered, x, atol=1e-12, rtol=0)
        torch.testing.assert_close(ld + ild, torch.zeros_like(ld), atol=1e-12, rtol=0)
        jacobian = torch.autograd.functional.jacobian(lambda v: layer(v.reshape_as(x))[0].flatten(), x.flatten())
        torch.testing.assert_close(ld[0], torch.linalg.slogdet(jacobian)[1])

    def test_dequantization_bins_and_bpd_correction(self):
        x = torch.tensor([0.0, 127.0 / 255.0, 1.0]).reshape(3, 1, 1, 1)
        u = uniform_dequantize(x, torch.Generator().manual_seed(1))
        self.assertTrue(bool((u >= torch.round(x * 255) / 256).all()))
        self.assertTrue(bool((u < (torch.round(x * 255) + 1) / 256).all()))
        model = self.make_model()
        images = torch.randint(0, 256, (2, 1, 28, 28)).float() / 255
        u = uniform_dequantize(images, torch.Generator().manual_seed(6))
        expected = model.log_prob_continuous(u) - 784 * math.log(256)
        actual = model.log_prob(images, torch.Generator().manual_seed(6))
        torch.testing.assert_close(actual, expected)

    def test_multiscale_roundtrip_gradients_and_sampling(self):
        model = self.make_model().double()
        for module in model.modules():
            if isinstance(module, AffineCoupling):
                torch.nn.init.normal_(module.conditioner[-1].weight, std=0.015)
        x = torch.rand(3, 1, 28, 28, dtype=torch.float64) * 0.98 + 0.01
        latents, ld = model(x)
        self.assertEqual([tuple(z.shape) for z in latents], [(3, 2, 14, 14), (3, 8, 7, 7)])
        self.assertEqual(sum(z[0].numel() for z in latents), 784)
        recovered, ild = model.inverse(latents)
        torch.testing.assert_close(recovered, x, rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(ld + ild, torch.zeros_like(ld), rtol=0, atol=1e-8)
        loss = -model.log_prob(x).mean()
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(bool(torch.isfinite(g).all()) for g in gradients))
        self.assertTrue(any(float(g.abs().sum()) > 0 for g in gradients))
        samples = model.sample(7)
        self.assertEqual(tuple(samples.shape), (7, 1, 28, 28))
        self.assertTrue(bool(torch.isfinite(samples).all()))
        self.assertTrue(bool(((samples >= 0) & (samples <= 1)).all()))

    def test_full_model_tiny_jacobian(self):
        model = RealNVP(RealNVPConfig(image_shape=(1, 4, 4), levels=2, hidden_channels=3,
                                     couplings_per_stage=2, residual_blocks=0)).double()
        for module in model.modules():
            if isinstance(module, AffineCoupling):
                torch.nn.init.normal_(module.conditioner[-1].weight, std=0.03)
        x = torch.rand(16, dtype=torch.float64) * 0.8 + 0.1
        def flat_forward(flat):
            return torch.cat([z.flatten() for z in model(flat.reshape(1, 1, 4, 4))[0]])
        jacobian = torch.autograd.functional.jacobian(flat_forward, x)
        _, reported = model(x.reshape(1, 1, 4, 4))
        torch.testing.assert_close(reported[0], torch.linalg.slogdet(jacobian)[1], rtol=1e-8, atol=1e-8)

    def test_train_eval_selected_checkpoint_and_all_examples(self):
        loaders = synthetic_loaders(batch_size=3, seed=12, counts=(7, 5, 5))
        model = self.make_model()
        initial = {key: value.clone() for key, value in model.state_dict().items()}
        config = TrainConfig(dataset="synthetic", epochs=2, batch_size=3, sample_count=4, seed=12)
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)
            summary = fit(model, loaders, config, out, synthetic=True)
            self.assertTrue(summary["synthetic"])
            self.assertIsNone(summary["test"])
            history = json.loads((out / "history.json").read_text())
            self.assertEqual(history[-1]["train"]["examples"], 7)
            self.assertEqual(history[-1]["validation"]["examples"], 5)
            selected, checkpoint = load_checkpoint(out / "best.pt")
            self.assertEqual(checkpoint["epoch"], summary["best_epoch"])
            first = evaluate(selected, loaders["validation"], seed=13)
            second = evaluate(selected, loaders["validation"], seed=13)
            self.assertEqual(first, second)
            self.assertAlmostEqual(first["bpd"], summary["best_validation_bpd"], places=6)
            test = evaluate_selected_run(out, loaders["test"], dequantization_samples=2)
            self.assertEqual(test["examples"], 5)
            self.assertTrue(math.isfinite(test["bpd"]))
            self.assertTrue((out / "samples_best.png").is_file())
            self.assertTrue((out / "curves.png").is_file())
            self.assertTrue(any(not torch.equal(initial[key], value) for key, value in model.state_dict().items()))
            with self.assertRaises(FileExistsError):
                fit(model, loaders, config, out, synthetic=True)


if __name__ == "__main__":
    unittest.main()
