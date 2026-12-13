import json
import math
import tempfile
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from hw02_autoencoder.data import split_indices, synthetic_loaders
from hw02_autoencoder.model import Autoencoder
from hw02_autoencoder.train import TrainConfig, evaluate, load_checkpoint, run_experiment, run_latent_sweep


class AutoencoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        torch.manual_seed(17)

    def test_shapes_ranges_and_gradients(self):
        for latent_dim in (2, 16, 64):
            model = Autoencoder(latent_dim, base_channels=4)
            images = torch.rand(3, 1, 28, 28)
            latent = model.encode(images)
            reconstructed = model.decode(latent)
            self.assertEqual(tuple(latent.shape), (3, latent_dim))
            self.assertEqual(reconstructed.shape, images.shape)
            self.assertTrue(bool(((reconstructed >= 0) & (reconstructed <= 1)).all()))
            (reconstructed - images).square().mean().backward()
            for parameter in model.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
            self.assertGreater(model.encoder[0].weight.grad.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            model(torch.zeros(2, 28, 28))

    def test_reproducible_disjoint_splits_and_held_out_test(self):
        train, validation = split_indices(100, 20, seed=7)
        self.assertEqual((train, validation), split_indices(100, 20, seed=7))
        self.assertFalse(set(train) & set(validation))
        self.assertEqual(set(train) | set(validation), set(range(100)))
        self.assertNotEqual(train, split_indices(100, 20, seed=8)[0])
        loaders = synthetic_loaders()
        self.assertIs(loaders.train.dataset.dataset, loaders.validation.dataset.dataset)
        self.assertIsNot(loaders.train.dataset.dataset, loaders.test.dataset.dataset)
        self.assertFalse(set(loaders.train.dataset.indices) & set(loaders.validation.dataset.indices))

    def test_metric_weights_final_partial_batch(self):
        class ZeroModel(nn.Module):
            def forward(self, inputs):
                return torch.zeros_like(inputs)
        images = torch.stack([torch.ones(1, 28, 28), torch.ones(1, 28, 28), torch.zeros(1, 28, 28)])
        metrics = evaluate(ZeroModel(), DataLoader(TensorDataset(images), batch_size=2), device="cpu")
        self.assertAlmostEqual(metrics["mse"], 2 / 3)
        self.assertAlmostEqual(metrics["squared_error_per_image"], 784 * 2 / 3)
        self.assertEqual(metrics["images"], 3)
        self.assertEqual(metrics["pixels"], 3 * 784)

    def test_actual_learning_and_checkpoint_round_trip(self):
        config = TrainConfig(latent_dim=4, base_channels=4, epochs=3, batch_size=16, learning_rate=0.01)
        loaders = synthetic_loaders(batch_size=config.batch_size)
        with tempfile.TemporaryDirectory() as directory:
            result = run_experiment(config, loaders, directory, dataset_name="synthetic", device="cpu", verbose=False)
            self.assertLess(result["validation_mse"], result["initial_validation_mse"] * 0.75)
            self.assertTrue(math.isfinite(result["test_mse"]))
            path = Path(directory)
            expected = ("config.json", "history.json", "results.json", "best.pt", "loss.png", "reconstructions.png")
            self.assertTrue(all((path / name).stat().st_size > 0 for name in expected))
            history = json.loads((path / "history.json").read_text())
            self.assertEqual(len(history), config.epochs)
            self.assertAlmostEqual(result["validation_mse"], min(row["validation_mse"] for row in history))
            restored, checkpoint = load_checkpoint(path / "best.pt")
            self.assertEqual(checkpoint["epoch"], result["best_epoch"])
            self.assertAlmostEqual(evaluate(restored, loaders.test)["mse"], result["test_mse"])
            twice, _ = load_checkpoint(path / "best.pt")
            inputs = next(iter(loaders.test))[0]
            self.assertTrue(torch.equal(restored(inputs), twice(inputs)))

    def test_two_latent_sizes_save_comparison_and_validate_configuration(self):
        config = TrainConfig(base_channels=2, epochs=1, batch_size=16, limit_train=16, limit_validation=8, limit_test=8)
        with tempfile.TemporaryDirectory() as directory:
            results = run_latent_sweep(datasets=("synthetic",), latent_sizes=(2, 8), config=config,
                                       output_dir=directory, device="cpu", verbose=False)
            self.assertEqual([row["latent_dim"] for row in results], [2, 8])
            self.assertEqual([row["dimension_reduction_ratio"] for row in results], [392, 98])
            for filename in ("sweep_config.json", "comparison.json", "comparison.csv", "latent_size_vs_error.png"):
                self.assertGreater((Path(directory) / filename).stat().st_size, 0)
            for options in ({"latent_sizes": ()}, {"latent_sizes": (2, 2)}, {"latent_sizes": (0,)},
                            {"datasets": ("missing",)}, {"datasets": ()}):
                with self.assertRaises(ValueError):
                    run_latent_sweep(config=config, output_dir=directory, **options)
        for options in ({"epochs": 0}, {"learning_rate": float("nan")}, {"latent_dim": -1}):
            with self.assertRaises(ValueError):
                TrainConfig(**options)


if __name__ == "__main__":
    unittest.main()
