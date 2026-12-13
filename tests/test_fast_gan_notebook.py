"""Exercise fast GAN data caching and revised collapse-sensitive training."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from hw04_gan.data import DataConfig, make_loaders
from hw04_gan.experiments import profile_configs


ROOT = Path(__file__).resolve().parents[1]


class FastGANTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix=".fast-gan-test-", dir=ROOT)
        self.addCleanup(self.temporary.cleanup)
        notebook = json.loads((ROOT / "04_gan_fast.ipynb").read_text(encoding="utf-8"))
        source = next("".join(c["source"]) for c in notebook["cells"]
                      if c.get("id") == "fast-gan-implementation")
        self.helpers = {"torch": torch, "Path": Path, "DEVICE": "cpu",
                        "make_loaders": make_loaders, "profile_configs": profile_configs}
        exec(compile(source, "04_gan_fast.ipynb", "exec"), self.helpers)

    def test_tensor_batches_preserve_labels_partial_batch_and_shuffle_state(self):
        labels = torch.arange(11)
        images = labels.float().reshape(11, 1, 1, 1)
        loader = self.helpers["TensorBatchLoader"](images, labels, 4, shuffle=True, seed=7)
        self.assertEqual(len(loader), 3)
        state = loader.generator.get_state()
        batches = list(loader)
        self.assertEqual([len(x) for x, _ in batches], [4, 4, 3])
        actual = torch.cat([y for _, y in batches])
        self.assertEqual(sorted(actual.tolist()), list(range(11)))
        self.assertTrue(torch.equal(torch.cat([x.flatten() for x, _ in batches]), actual.float()))
        loader.generator.set_state(state)
        self.assertTrue(torch.equal(torch.cat([y for _, y in loader]), actual))

    def test_cached_real_mnist_preserves_pixels_labels_and_reuses_tensors(self):
        if not (ROOT / "data/MNIST/raw/train-images-idx3-ubyte").is_file():
            self.skipTest("Official MNIST cache unavailable; no download in this test.")
        config = DataConfig(train_limit=11, test_limit=7, download=False, batch_size=4)
        original = make_loaders(config, ROOT / "data")
        cached = self.helpers["make_loaders"](config, ROOT / "data")
        repeated = self.helpers["make_loaders"](config, ROOT / "data")
        for name in ("train", "validation", "test"):
            data = cached[name].dataset
            self.assertEqual(len(data), len(original[name].dataset))
            for i in (0, len(data) - 1):
                x, y = original[name].dataset[i]
                torch.testing.assert_close(data[i][0], x)
                self.assertEqual(data[i][1].item(), y)
            self.assertEqual(data.tensors[0].data_ptr(), repeated[name].dataset.tensors[0].data_ptr())

    def test_rgb_materialization_keeps_channel_order_and_normalization(self):
        import numpy as np
        class RGBData:
            data = np.arange(2 * 32 * 32 * 3, dtype=np.uint8).reshape(2, 32, 32, 3)
            targets = [3, 7]
        images, labels = self.helpers["materialize_dataset"](RGBData())
        self.assertEqual(images.shape, (2, 3, 32, 32))
        self.assertEqual(labels.tolist(), [3, 7])
        expected = torch.tensor(RGBData.data[0, 10, 11]).float() / 255 * 2 - 1
        torch.testing.assert_close(images[0, :, 10, 11], expected)

    def test_all_four_core_variants_train_and_export_compatible_checkpoints(self):
        variants = ("vanilla", "conditional", "conditional_patch", "conditional_fm")
        rows = self.helpers["run_experiments"](self.temporary.name, ROOT / "data", "smoke",
                "cpu", 42, ("mnist",), variants, {"epochs": 2})
        self.assertEqual(len(rows), 4)
        for row in rows:
            run_dir = Path(row["run_dir"])
            g, d, checkpoint = self.helpers["load_checkpoint"](run_dir / "checkpoint_latest.pt")
            self.assertEqual(checkpoint["epoch"], 2)
            self.assertEqual(g.conditional, row["variant"] != "vanilla")
            self.assertEqual(d.patch, row["variant"] == "conditional_patch")
            self.assertEqual(row["test_examples"], 16)
            self.assertTrue(torch.isfinite(torch.tensor(row["g_loss"])))
            self.assertTrue(torch.isfinite(torch.tensor(row["d_loss"])))
            self.assertTrue((run_dir / "samples_epoch_002.png").is_file())
            self.assertTrue((run_dir / "loss_curves.png").is_file())
            self.assertTrue((run_dir / "fresh_samples.png").is_file())
            diagnostics = json.loads((run_dir / "diversity_diagnostics.json").read_text())
            self.assertEqual(checkpoint["architecture"], "fast_v2")
            if g.conditional:
                self.assertEqual(len(diagnostics["within_class_pairwise_l1"]), 10)
        self.assertTrue((Path(self.temporary.name) / "smoke/comparison.csv").is_file())

    def test_full_profile_rejects_silent_cpu_fallback(self):
        notebook = json.loads((ROOT / "04_gan_fast.ipynb").read_text(encoding="utf-8"))
        source = next("".join(c["source"]) for c in notebook["cells"]
                      if c["cell_type"] == "code" and "ALLOW_CPU_FULL = False" in "".join(c["source"]))
        with patch("torch.cuda.is_available", return_value=False), patch.dict(os.environ,
                {"CV1_PROFILE": "full", "CV1_OUTPUT_ROOT": self.temporary.name}):
            with self.assertRaisesRegex(RuntimeError, "GPU is unavailable"):
                exec(compile(source, "04_gan_fast.ipynb", "exec"),
                     {"Path": Path, "os": os, "IN_COLAB": False, "PROJECT_ROOT": ROOT})

    def test_generator_train_eval_agree_and_noise_changes_outputs(self):
        from hw04_gan.fast_models import Generator
        g = Generator(16, 8, True)
        z, labels = torch.randn(8, 16), torch.zeros(8, dtype=torch.long)
        train = g(z, labels)
        g.eval()
        torch.testing.assert_close(g(z, labels), train)
        self.assertGreater(float(train.detach().std(dim=0).mean()), .001)
        # Output for one example must not depend on the other examples in its batch.
        torch.testing.assert_close(g(z[:1], labels[:1]), train[:1], atol=1e-6, rtol=1e-5)

    def test_deviation_detects_within_class_collapse_even_with_different_classes(self):
        from hw04_gan.fast_models import class_stddev
        labels = torch.tensor([0, 0, 1, 1])
        prototypes = torch.tensor([0., 0., 1., 1.]).reshape(4, 1, 1, 1)
        collapsed = class_stddev(prototypes, labels)
        varied = class_stddev(prototypes + torch.tensor([-.2, .2, -.2, .2]).reshape(4, 1, 1, 1), labels)
        self.assertLess(float(collapsed.max()), .001)
        self.assertGreater(float(varied.min()), .19)
        self.assertTrue(torch.equal(class_stddev(prototypes[:1], labels[:1]), torch.zeros(1, 1, 1, 1)))

    def test_class_feature_matching_cannot_cancel_opposite_class_errors(self):
        from hw04_gan.fast_training import feature_matching_loss
        real = torch.zeros(4, 2)
        fake = torch.tensor([[1., 1.], [1., 1.], [-1., -1.], [-1., -1.]], requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1])
        self.assertEqual(float(feature_matching_loss(real, fake).detach()), 0.)
        loss = feature_matching_loss(real, fake, labels)
        self.assertGreater(float(loss.detach()), .9)
        loss.backward()
        self.assertGreater(float(fake.grad.abs().sum()), 0.)

    def test_embedded_modules_match_sources_and_full_bonus_budget(self):
        sources = self.helpers["FAST_IMPLEMENTATION_SOURCES"]
        for name, source in sources.items():
            self.assertEqual(source, (ROOT / "hw04_gan" / name).read_text(encoding="utf-8"))
        notebook = json.loads((ROOT / "04_gan_fast.ipynb").read_text(encoding="utf-8"))
        bonus = next("".join(c["source"]) for c in notebook["cells"] if c.get("id") == "b27abdd4")
        setup = bonus.split("RESUME_PROGRESSIVE_FROM = None")[0]
        namespace = {"PROFILE": "full"}
        exec(setup, namespace)
        config = namespace["PROGRESSIVE_TRAINING_OVERRIDES"]
        self.assertEqual(sum(config["fade_steps"]) + sum(config["stabilization_steps"]), 10000)


if __name__ == "__main__":
    unittest.main()
