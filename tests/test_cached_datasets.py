"""Exercise all four independent pipelines on cached official datasets.

These tests never download data. They are skipped in a fresh checkout until the
datasets have been downloaded by a real-data notebook run.
"""

from pathlib import Path
import unittest

import torch


DATA_ROOT = Path(__file__).resolve().parents[1] / "data"


def cache_ready(folder: str) -> bool:
    filenames = (
        "train-images-idx3-ubyte", "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte",
    )
    return all((DATA_ROOT / folder / "raw" / name).is_file() for name in filenames)


class CachedDatasetIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def _assert_batch(self, loader, lower: float = 0.0):
        images, labels = next(iter(loader))
        self.assertEqual(tuple(images.shape), (4, 1, 28, 28))
        self.assertEqual(labels.dtype, torch.long)
        self.assertTrue(bool(((labels >= 0) & (labels < 10)).all()))
        self.assertTrue(bool(torch.isfinite(images).all()))
        self.assertTrue(bool(((images >= lower) & (images <= 1)).all()))
        return images, labels

    def _assert_step(self, model, loss):
        self.assertTrue(bool(torch.isfinite(loss)))
        before = [parameter.detach().clone() for parameter in model.parameters()]
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(bool(torch.isfinite(gradient).all()) for gradient in gradients))
        optimizer.step()
        self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before, model.parameters())))

    def _exercise(self, dataset: str):
        from hw01_realnvp.data import make_loaders as flow_loaders
        from hw01_realnvp.model import RealNVP, RealNVPConfig
        from hw02_autoencoder.data import load_mnist_data
        from hw02_autoencoder.model import Autoencoder
        from hw03_vae.data import make_loaders as vae_loaders
        from hw03_vae.models import ModelConfig, VAE, elbo_terms
        from hw04_gan.data import DataConfig, make_loaders as gan_loaders
        from hw04_gan.models import Discriminator, Generator
        from hw04_gan.training import discriminator_step, generator_step

        torch.manual_seed(123)
        with self.subTest(homework="realnvp", dataset=dataset):
            loaders = flow_loaders(dataset, DATA_ROOT, batch_size=4, download=False)
            self.assertEqual([len(loaders[name].dataset) for name in ("train", "validation", "test")],
                             [55000, 5000, 10000])
            images, _ = self._assert_batch(loaders["train"])
            model = RealNVP(RealNVPConfig(hidden_channels=4, couplings_per_stage=2, residual_blocks=0))
            self._assert_step(model, -model.log_prob(images).mean())

        with self.subTest(homework="autoencoder", dataset=dataset):
            loaders = load_mnist_data(dataset, DATA_ROOT, batch_size=4, download=False)
            self.assertEqual([len(getattr(loaders, name).dataset) for name in ("train", "validation", "test")],
                             [55000, 5000, 10000])
            images, _ = self._assert_batch(loaders.train)
            model = Autoencoder(latent_dim=4, base_channels=4)
            self._assert_step(model, (model(images) - images).square().mean())

        with self.subTest(homework="vae", dataset=dataset):
            loaders = vae_loaders(dataset, DATA_ROOT, batch_size=4, download=False)
            self.assertEqual(list(loaders.sizes().values()), [55000, 5000, 10000])
            images, _ = self._assert_batch(loaders.train)
            self.assertTrue(bool(((images == 0) | (images == 1)).all()))
            first, second = loaders.validation.dataset[0][0], loaders.validation.dataset[0][0]
            self.assertTrue(torch.equal(first, second))
            model = VAE(ModelConfig(latent_dim=4, hidden_dim=16, base_channels=2,
                                    flow_steps=2, flow_hidden_dim=8))
            self._assert_step(model, elbo_terms(images, model(images)).loss)

        with self.subTest(homework="gan", dataset=dataset):
            loaders = gan_loaders(DataConfig(dataset=dataset, batch_size=4, download=False), DATA_ROOT)
            self.assertEqual([len(loaders[name].dataset) for name in ("train", "validation", "test")],
                             [55000, 5000, 10000])
            images, labels = self._assert_batch(loaders["train"], lower=-1)
            self.assertLess(float(images.min()), 0)
            generator = Generator(latent_dim=8, hidden_channels=4, conditional=True)
            discriminator = Discriminator(hidden_channels=4, conditional=True, patch=True)
            d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=1e-4)
            g_optimizer = torch.optim.Adam(generator.parameters(), lr=1e-4)
            noise = torch.randn(4, 8)
            d_metrics = discriminator_step(generator, discriminator, d_optimizer, images, labels, noise)
            g_metrics = generator_step(generator, discriminator, g_optimizer, images, labels, noise,
                                       feature_matching_weight=1.0)
            for value in (*d_metrics.values(), *g_metrics.values()):
                self.assertTrue(torch.isfinite(torch.tensor(value)).item())

    @unittest.skipUnless(cache_ready("MNIST"), "Official MNIST cache is not available; no automatic downloads.")
    def test_mnist_pipelines_and_real_batch_updates(self):
        self._exercise("mnist")

    @unittest.skipUnless(cache_ready("FashionMNIST"), "Official Fashion-MNIST cache is not available; no automatic downloads.")
    def test_fashion_mnist_pipelines_and_real_batch_updates(self):
        self._exercise("fashion_mnist")

    @unittest.skipUnless(
        all((DATA_ROOT / "cifar-10-batches-py" / name).is_file()
            for name in ("data_batch_1", "data_batch_2", "data_batch_3", "data_batch_4", "data_batch_5", "test_batch")),
        "Official CIFAR-10 cache is not available; no automatic downloads.",
    )
    def test_cifar10_splits_and_progressive_real_batch_updates(self):
        from hw04_gan.progressive_data import CIFARDataConfig, make_cifar10_datasets
        from hw04_gan.progressive_models import (
            ProgressiveDiscriminator, ProgressiveGenerator, resize_real_images,
        )

        torch.manual_seed(123)
        datasets = make_cifar10_datasets(CIFARDataConfig(download=False), DATA_ROOT)
        self.assertEqual([len(datasets[name]) for name in ("train", "validation", "test")],
                         [45000, 5000, 10000])
        self.assertIs(datasets["train"].dataset, datasets["validation"].dataset)
        self.assertFalse(set(datasets["train"].indices) & set(datasets["validation"].indices))
        self.assertIsNot(datasets["train"].dataset, datasets["test"])
        images, labels = next(iter(torch.utils.data.DataLoader(datasets["train"], batch_size=4)))
        self.assertEqual(tuple(images.shape), (4, 3, 32, 32))
        self.assertTrue(bool(((images >= -1) & (images <= 1)).all()))
        self.assertTrue(bool(((labels >= 0) & (labels < 10)).all()))
        generator = ProgressiveGenerator(latent_dim=8, channels=(8, 8, 4, 4))
        discriminator = ProgressiveDiscriminator(channels=(8, 8, 4, 4))
        for stage, resolution in enumerate((4, 8, 16, 32)):
            with self.subTest(resolution=resolution):
                real = resize_real_images(images, stage, alpha=0.5)
                fake = generator(torch.randn(4, 8), stage, alpha=0.5)
                self.assertEqual(tuple(fake.shape), (4, 3, resolution, resolution))
                critic_loss = discriminator(fake.detach(), stage, 0.5).mean() - discriminator(real, stage, 0.5).mean()
                self._assert_step(discriminator, critic_loss)
                discriminator.requires_grad_(False)
                try:
                    self._assert_step(generator, -discriminator(fake, stage, 0.5).mean())
                finally:
                    discriminator.requires_grad_(True)


if __name__ == "__main__":
    unittest.main()
