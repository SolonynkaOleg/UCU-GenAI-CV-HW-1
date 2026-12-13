"""Check the actual optimized notebook helpers and held-out reconstruction metric."""

import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from hw02_autoencoder.model import Autoencoder
from hw02_autoencoder.train import TrainConfig, load_checkpoint


ROOT = Path(__file__).resolve().parents[1]


def notebook_helpers():
    notebook = json.loads((ROOT / "02_autoencoder_fast.ipynb").read_text(encoding="utf-8"))
    source = next("".join(c["source"]) for c in notebook["cells"]
                  if c.get("id") == "fast-training-implementation")
    namespace = {"Path": Path, "torch": torch, "Autoencoder": Autoencoder, "DEVICE": "cpu"}
    exec(compile(source, "02_autoencoder_fast.ipynb", "exec"), namespace)
    return namespace


class FastAutoencoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_metric_weights_partial_batches_and_does_not_modify_weights(self):
        helpers = notebook_helpers()
        model = nn.Conv2d(1, 1, 1)
        images = torch.rand(7, 1, 28, 28)
        weights = {name: value.clone() for name, value in model.state_dict().items()}
        with torch.no_grad():
            expected = (model(images) - images).square().double().mean().item()
        actual = helpers["fast_evaluate"](model, images, 3, torch.device("cpu"))
        self.assertAlmostEqual(actual, expected, places=10)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, weights[name]))

    def test_decoder_initialization_uses_training_pixel_mean(self):
        helpers = notebook_helpers()
        model = Autoencoder(2, 4)
        training = torch.full((8, 1, 28, 28), 0.13)
        mean = helpers["initialize_decoder"](model, training)
        self.assertAlmostEqual(mean, 0.13, places=6)
        self.assertAlmostEqual(model.decoder[-2].bias.sigmoid().item(), 0.13, places=6)
        self.assertLess(model.decoder[-2].weight.std().item(), 0.02)

    def test_health_check_rejects_black_output_but_accepts_reconstruction(self):
        helpers = notebook_helpers()
        images = torch.rand(11, 1, 28, 28)
        class BlackModel(nn.Module):
            def forward(self, x):
                return torch.zeros_like(x)
        zero_mse = images.square().double().mean().item()
        with self.assertRaisesRegex(RuntimeError, "collapsed"):
            helpers["check_reconstruction_health"](BlackModel(), images, zero_mse, "cpu")
        health = helpers["check_reconstruction_health"](nn.Identity(), images, 0.0, "cpu")
        self.assertAlmostEqual(health["zero_validation_mse"], zero_mse, places=10)
        self.assertGreater(health["validation_reconstruction_mean"], 0.1)

    def test_offline_sweep_learns_and_exports_loadable_checkpoints(self):
        helpers = notebook_helpers()
        config = TrainConfig(epochs=4, base_channels=4, batch_size=17, learning_rate=0.005)
        with tempfile.TemporaryDirectory(prefix=".fast-ae-test-", dir=ROOT) as directory:
            results = helpers["run_latent_sweep"](
                datasets=("synthetic",), latent_sizes=(2, 8), config=config,
                data_root=Path(directory) / "data", output_dir=directory, device="cpu")
            self.assertEqual(len(results), 2)
            for result in results:
                self.assertLess(result["validation_mse"], result["initial_validation_mse"])
                self.assertEqual(result["test_images"], 32)
                run = Path(result["run_dir"])
                model, checkpoint = load_checkpoint(run / "best.pt")
                self.assertEqual(model.latent_dim, result["latent_dim"])
                self.assertEqual(checkpoint["epoch"], result["best_epoch"])
                self.assertTrue((run / "reconstructions.png").is_file())
                self.assertTrue((run / "loss.png").is_file())
            self.assertTrue((Path(directory) / "latent_size_vs_error.png").is_file())
            self.assertTrue((Path(directory) / "comparison.csv").is_file())

    def test_cached_real_data_matches_original_split_and_pixels(self):
        from hw02_autoencoder.data import load_mnist_data
        cache = ROOT / "data"
        if not (cache / "MNIST" / "raw" / "train-images-idx3-ubyte").is_file():
            self.skipTest("Official MNIST cache unavailable; this test never downloads.")
        helpers = notebook_helpers()
        config = TrainConfig(limit_train=11, limit_validation=7, limit_test=5)
        original = load_mnist_data("mnist", cache, download=False, batch_size=3,
                                  limit_train=11, limit_validation=7, limit_test=5)
        splits = helpers["fast_data"]("mnist", cache, config, torch.device("cpu"))
        for name, loader in (("train", original.train), ("validation", original.validation),
                             ("test", original.test)):
            expected = torch.stack([loader.dataset[i][0] for i in range(len(loader.dataset))])
            self.assertTrue(torch.equal(splits[name], expected))


if __name__ == "__main__":
    unittest.main()
