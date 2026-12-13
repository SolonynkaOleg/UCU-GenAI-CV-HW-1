"""Validate the actual embedded VAE runner and original observation protocol."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from hw03_vae.data import make_loaders, seed_everything
from hw03_vae.models import VAE, ModelConfig
from hw03_vae.train import ExperimentConfig, evaluate, load_checkpoint


ROOT = Path(__file__).resolve().parents[1]


class FastVAETests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix=".fast-vae-test-", dir=ROOT)
        self.addCleanup(self.temporary.cleanup)
        nb = json.loads((ROOT / "03_vae_fast.ipynb").read_text(encoding="utf-8"))
        source = next("".join(c["source"]) for c in nb["cells"] if c.get("id") == "fast-vae-implementation")
        self.helpers = {"Path": Path, "torch": torch, "json": json, "DEVICE": "cpu",
                        "OUTPUT_ROOT": Path(self.temporary.name), "TEST_SAMPLES": 2,
                        "seed_everything": seed_everything}
        exec(compile(source, "03_vae_fast.ipynb", "exec"), self.helpers)

    def test_vectorized_metric_matches_original_with_partial_batch(self):
        model = VAE(ModelConfig(latent_dim=4, hidden_dim=16, base_channels=4))
        images = torch.randint(0, 2, (7, 1, 28, 28)).float()
        loader = DataLoader(TensorDataset(images), batch_size=3)
        original_forward = model.forward
        with patch.object(model, "forward", side_effect=lambda x, **_: original_forward(x, deterministic=True)):
            expected = evaluate(model, loader, beta=4.0, samples=2)
            actual = self.helpers["evaluate_fast"](model, images, beta=4.0, samples=2, batch_size=3)
        for key in ("negative_elbo_nats", "objective_nats", "kl_nats", "reconstruction_nll_nats"):
            self.assertAlmostEqual(actual[key], expected[key], places=3)
        self.assertEqual(actual["examples"], 7)
        self.assertAlmostEqual(actual["objective_nats"], actual["reconstruction_nll_nats"] + 4 * actual["kl_nats"], places=4)

    def test_seeded_evaluation_is_repeatable_without_resetting_training_rng(self):
        model = VAE(ModelConfig(latent_dim=4, hidden_dim=16, base_channels=4, flow_steps=2))
        images = torch.randint(0, 2, (5, 1, 28, 28)).float()
        rng = torch.get_rng_state().clone()
        first = self.helpers["evaluate_fast"](model, images, samples=3, seed=11, batch_size=3)
        second = self.helpers["evaluate_fast"](model, images, samples=3, seed=11, batch_size=3)
        self.assertEqual(first, second)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_full_profile_refuses_silent_cpu_fallback(self):
        notebook = json.loads((ROOT / "03_vae_fast.ipynb").read_text(encoding="utf-8"))
        source = next("".join(c["source"]) for c in notebook["cells"]
                      if c["cell_type"] == "code" and "ALLOW_CPU_FULL = False" in "".join(c["source"]))
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "GPU is unavailable"):
                exec(compile(source, "03_vae_fast.ipynb", "exec"), {"PROFILE": "full", "torch": torch})

    def test_cached_real_binarization_matches_original_and_uses_proper_splits(self):
        if not (ROOT / "data/MNIST/raw/train-images-idx3-ubyte").is_file():
            self.skipTest("Cached MNIST is absent; no downloads in this test.")
        config = ExperimentConfig(train_limit=13, validation_limit=9, test_limit=7)
        actual = self.helpers["prepare_fast_data"](config, ROOT / "data")
        original = make_loaders("mnist", ROOT / "data", train_limit=13,
                                validation_limit=9, test_limit=7, download=False)
        for name in ("validation", "test"):
            dataset = getattr(original, name).dataset
            expected = torch.stack([dataset[i][0] for i in range(len(dataset))])
            self.assertTrue(torch.equal(actual[name], expected))
        subset = original.train.dataset
        raw = subset.dataset.dataset
        expected_train = raw.data[subset.indices].unsqueeze(1).float() / 255
        self.assertTrue(torch.equal(actual["train"], expected_train))
        self.assertFalse(set(original.train.dataset.indices) & set(original.validation.dataset.indices))

    def test_ordinary_and_flow_runs_save_valid_checkpoints_metrics_and_figures(self):
        for steps in (0, 2):
            with self.subTest(flow_steps=steps):
                config = ExperimentConfig(dataset="synthetic", epochs=3, batch_size=8,
                    learning_rate=0.003, evaluation_samples=2,
                    model=ModelConfig(latent_dim=4, base_channels=4, hidden_dim=32,
                                      flow_steps=steps, flow_hidden_dim=16))
                run = self.helpers["run_experiment"](config, ROOT / "data", self.helpers["OUTPUT_ROOT"])
                self.assertEqual(run.test_metrics["examples"], 8)
                self.assertLess(run.history[-1]["train"]["negative_elbo_nats"],
                                run.history[0]["train"]["negative_elbo_nats"])
                model, checkpoint = load_checkpoint(run.run_dir / "best.pt")
                self.assertEqual(checkpoint["best_epoch"], run.best_epoch)
                self.assertEqual(model.config.flow_steps, steps)
                for name in ("curves.png", "reconstructions.png", "samples.png", "samples_binary.png", "traversals.png", "last.pt"):
                    self.assertTrue((run.run_dir / name).is_file())


if __name__ == "__main__":
    unittest.main()
