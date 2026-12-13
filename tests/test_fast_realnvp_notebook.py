"""Numerical and real-data checks of the embedded fast RealNVP implementation."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from hw01_realnvp.model import RealNVP, RealNVPConfig
from hw01_realnvp.train import TrainConfig, evaluate, load_checkpoint, make_generator, seed_everything
from hw01_realnvp.plotting import save_grid


ROOT = Path(__file__).resolve().parents[1]


class FastRealNVPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        notebook = json.loads((ROOT / "01_realnvp_fast.ipynb").read_text(encoding="utf-8"))
        source = next("".join(c["source"]) for c in notebook["cells"]
                      if c.get("id") == "fast-realnvp-implementation")
        self.helpers = {"Path": Path, "torch": torch, "DEVICE": torch.device("cpu"),
                        "RealNVP": RealNVP, "RealNVPConfig": RealNVPConfig,
                        "seed_everything": seed_everything, "make_generator": make_generator,
                        "load_checkpoint": load_checkpoint, "save_grid": save_grid}
        exec(compile(source, "01_realnvp_fast.ipynb", "exec"), self.helpers)

    def pair(self):
        config = RealNVPConfig(image_shape=(1, 4, 4), levels=1, hidden_channels=4,
                               couplings_per_stage=2, residual_blocks=0)
        original = RealNVP(config)
        for layer in original.modules():
            if hasattr(layer, "conditioner"):
                torch.nn.init.normal_(layer.conditioner[-1].weight, std=0.01)
        fast = self.helpers["FastRealNVP"](config)
        fast.load_state_dict(original.state_dict())
        return original, fast

    def test_nonidentity_likelihood_and_gradients_match_original(self):
        original, fast = self.pair()
        pixels = torch.randint(0, 256, (3, 1, 4, 4), dtype=torch.uint8)
        expected = original.log_prob(pixels.float() / 255, make_generator(torch.device("cpu"), 7))
        actual = fast.log_prob_uint8(pixels, make_generator(torch.device("cpu"), 7))
        torch.testing.assert_close(actual, expected)
        (-expected.mean()).backward()
        (-actual.mean()).backward()
        for first, second in zip(original.parameters(), fast.parameters()):
            torch.testing.assert_close(first.grad, second.grad)
        with self.assertRaises(TypeError):
            fast.log_prob_uint8(pixels.float())

    def test_quality_revision_restores_original_baseline_capacity_and_update_budget(self):
        config = self.helpers["QUALITY_MODEL_CONFIG"]
        self.assertEqual(config, RealNVPConfig())
        self.assertEqual(self.helpers["FULL_EPOCHS"], 40)
        self.assertEqual(self.helpers["BATCH_SIZE"], 128)
        self.assertFalse(self.helpers["SHOW_TRAINING_SAMPLES"])

    def test_validation_weights_partial_batches_and_is_seeded(self):
        original, fast = self.pair()
        pixels = torch.randint(0, 256, (7, 1, 4, 4), dtype=torch.uint8)
        loader = DataLoader(TensorDataset(pixels.float() / 255), batch_size=3)
        expected = evaluate(original, loader, seed=13)
        actual = self.helpers["evaluate_fast"](fast, pixels, seed=13, batch_size=3)
        self.assertAlmostEqual(actual["bpd"], expected["bpd"], places=6)
        self.assertEqual(actual["examples"], 7)
        repeated = self.helpers["evaluate_fast"](fast, pixels, seed=13, samples=4, batch_size=3)
        self.assertEqual(repeated, self.helpers["evaluate_fast"](fast, pixels, seed=13, samples=4, batch_size=3))

    def test_cached_pixels_and_split_order_match_original(self):
        from hw01_realnvp.data import make_loaders
        if not (ROOT / "data/MNIST/raw/train-images-idx3-ubyte").is_file():
            self.skipTest("Cached MNIST absent; this test never downloads.")
        pixels = self.helpers["prepare_fast_pixels"]("mnist", ROOT / "data", 42)
        loaders = make_loaders("mnist", ROOT / "data", download=False)
        for name in ("train", "validation", "test"):
            self.assertEqual(len(pixels[name]), len(loaders[name].dataset))
            for index in (0, 1, len(pixels[name]) - 1):
                expected = loaders[name].dataset[index][0]
                torch.testing.assert_close(pixels[name][index].float() / 255, expected)

    def test_short_training_saves_original_compatible_checkpoint_and_plots(self):
        pixels = self.helpers["prepare_fast_pixels"]("synthetic", ROOT / "data")
        model = self.helpers["FastRealNVP"](RealNVPConfig(hidden_channels=4, couplings_per_stage=2, residual_blocks=0))
        with tempfile.TemporaryDirectory(prefix=".fast-flow-test-", dir=ROOT) as directory:
            run_dir = Path(directory) / "run"
            summary = self.helpers["fit_fast"](model, pixels, TrainConfig(dataset="synthetic", epochs=3,
                        batch_size=4, sample_count=8), run_dir, synthetic=True)
            restored, checkpoint = load_checkpoint(run_dir / "best.pt")
            self.assertEqual(checkpoint["epoch"], summary["best_epoch"])
            torch.testing.assert_close(restored.sample(4, generator=make_generator(torch.device("cpu"), 3)),
                                       model.sample(4, generator=make_generator(torch.device("cpu"), 3)))
            history = json.loads((run_dir / "history.json").read_text())
            self.assertLess(history[-1]["train"]["bpd"], history[0]["train"]["bpd"])
            for name in ("last.pt", "curves.png", "samples_best.png", "summary.json"):
                self.assertTrue((run_dir / name).is_file())

    def test_full_profile_rejects_silent_cpu_fallback(self):
        notebook = json.loads((ROOT / "01_realnvp_fast.ipynb").read_text(encoding="utf-8"))
        source = next("".join(c["source"]) for c in notebook["cells"]
                      if c["cell_type"] == "code" and "ALLOW_CPU_FULL = False" in "".join(c["source"]))
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "GPU is unavailable"):
                exec(compile(source, "01_realnvp_fast.ipynb", "exec"), {"PROFILE": "full"})


if __name__ == "__main__":
    unittest.main()
