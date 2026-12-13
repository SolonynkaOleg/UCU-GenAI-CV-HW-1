# 03 — VAE, latent-flow VAE and β-VAE

Both VAE variants reconstruct and generate recognizable MNIST digits and coarse Fashion-MNIST silhouettes. A latent posterior flow improves the held-out ELBO slightly on both datasets, without an equally clear visual improvement. The β sweep exposes the reconstruction/regularization trade-off.

The original assignment's compression section is covered in the companion [Autoencoder report](./02_autoencoder.md).

## Experiment and objective

The [fast notebook](../03_vae_fast.ipynb) ran eight 10-epoch models on Tesla T4 in FP32: VAE and flow-VAE on both datasets, plus no-flow β-VAE at β=0.5 and 4, reusing β=1 baselines. All use 16 latent coordinates, base convolution width 32, hidden size 256, Adam learning rate 0.0003, batch size 256 and gradient clipping at 10. Seed 42 fixes the 55,000/5,000 train/validation split; each official 10,000-image test set is held out.

The observation model is **Bernoulli on binarized images**, not the original 8-bit grayscale distribution. Training uses dynamic binarization; validation/test use fixed per-index binarizations. Reconstruction grids display decoder probabilities. Separate binary sample grids are also saved.

The ordinary objective is reconstruction NLL + KL to a standard-normal prior. Flow-VAE applies four encoder-conditioned affine RealNVP couplings to the approximate posterior: `log qK = log q0 − sum(log|det J|)`. Its sampled KL is `log qK − log p`. The prior remains standard normal, so generation samples it directly into the decoder. The flow enriches inference, rather than defining a learned prior.

Checkpoint selection uses unweighted validation negative ELBO, estimated with one posterior sample; test metrics use five samples. All selected checkpoints are epoch 10. Numbers are nats/image and Monte Carlo bound estimates, **not exact likelihood, accuracy or 8-bit image BPD**. Flow-VAE has 1,910,625 parameters versus 1,688,289 for VAE, so the comparison is not parameter matched.

## VAE versus flow-VAE

| Dataset | Model | Reconstruction NLL ↓ | KL | Negative ELBO ↓ |
| --- | --- | ---: | ---: | ---: |
| MNIST | VAE | 73.928 | 24.622 | 98.551 |
| MNIST | flow-VAE | 73.111 | 23.682 | 96.793 |
| Fashion-MNIST | VAE | 224.865 | 16.752 | 241.618 |
| Fashion-MNIST | flow-VAE | 224.232 | 16.147 | 240.379 |

Source: [comparison.json](../hw03_vae/results/final/comparison.json). Flow improves negative ELBO by 1.758 nats/image on MNIST and 1.239 on Fashion-MNIST. Both reconstruction NLL and KL contribute. One seed and unequal parameter counts limit conclusions about general superiority.

![VAE and flow-VAE held-out comparison](../hw03_vae/results/final/comparison.png)

| Run | Loss/metric plots | Input versus reconstruction | Prior samples |
| --- | --- | --- | --- |
| MNIST VAE | [Curves](../hw03_vae/results/final/mnist_vae_beta1/curves.png) | [Reconstructions](../hw03_vae/results/final/mnist_vae_beta1/reconstructions.png) | [Generation](../hw03_vae/results/final/mnist_vae_beta1/samples.png) |
| MNIST flow-VAE | [Curves](../hw03_vae/results/final/mnist_flow_vae_beta1/curves.png) | [Reconstructions](../hw03_vae/results/final/mnist_flow_vae_beta1/reconstructions.png) | [Generation](../hw03_vae/results/final/mnist_flow_vae_beta1/samples.png) |
| Fashion VAE | [Curves](../hw03_vae/results/final/fashion_mnist_vae_beta1/curves.png) | [Reconstructions](../hw03_vae/results/final/fashion_mnist_vae_beta1/reconstructions.png) | [Generation](../hw03_vae/results/final/fashion_mnist_vae_beta1/samples.png) |
| Fashion flow-VAE | [Curves](../hw03_vae/results/final/fashion_mnist_flow_vae_beta1/curves.png) | [Reconstructions](../hw03_vae/results/final/fashion_mnist_flow_vae_beta1/reconstructions.png) | [Generation](../hw03_vae/results/final/fashion_mnist_flow_vae_beta1/samples.png) |

![MNIST flow-VAE prior samples: Bernoulli means](../hw03_vae/results/final/mnist_flow_vae_beta1/samples.png)

![Fashion-MNIST VAE prior samples: Bernoulli means](../hw03_vae/results/final/fashion_mnist_vae_beta1/samples.png)

## Bonus: β-VAE

Training optimizes `reconstruction NLL + β × KL`. The table retains the **ordinary, unweighted** negative ELBO so comparisons are not confused by different objective weights.

| Dataset | β | Reconstruction NLL ↓ | KL | Negative ELBO ↓ |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 0.5 | 69.283 | 32.289 | 101.572 |
| MNIST | 1 | 73.928 | 24.622 | 98.551 |
| MNIST | 4 | 104.891 | 10.059 | 114.950 |
| Fashion-MNIST | 0.5 | 218.819 | 24.975 | 243.794 |
| Fashion-MNIST | 1 | 224.865 | 16.752 | 241.618 |
| Fashion-MNIST | 4 | 244.641 | 6.929 | 251.570 |

![β sweep: reconstruction, KL and negative ELBO](../hw03_vae/results/final/beta_comparison.png)

At β=0.5, lower reconstruction NLL comes with larger KL on both datasets. At β=4, KL decreases and reconstruction worsens. β=1 has the best ordinary negative ELBO among the tested β values. This does not make it optimal for every visual preference.

![MNIST β=4 latent traversals](../hw03_vae/results/final/mnist_vae_beta4/traversals.png)

Varying individual coordinates changes stroke shape, thickness and sometimes digit identity together. [Fashion β=4 traversals](../hw03_vae/results/final/fashion_mnist_vae_beta4/traversals.png) change broad silhouette/intensity while several coordinates have weak effects. These are mixed factors, not proof of disentanglement. Visual samples show variation but no classifier/feature-based diversity metric was computed. Reconstructions, generations and traversals for every β are in the [inventory](../hw03_vae/results/final/README.md), including actual Bernoulli samples alongside probability means.

## Discussion

**What worked well?** The models learned recognizable digits, clothing outlines and nonzero KL (about 16–25 nats for β=1 models), which is inconsistent with complete posterior collapse. The posterior flow modestly improves the bound, and β changes the measured trade-off as expected.

**What did not turn out as expected?** Better flow-VAE ELBO does not yield a clear, consistent visual advantage. Fashion generations are noticeably smoother and less detailed than digits; some MNIST samples remain ambiguous. High β does not produce clearly isolated semantic factors in the inspected traversals.

**Why might quality be limited?** Binarization removes grayscale information, especially clothing texture. Probability means look smooth, a 16-dimensional bottleneck and compact decoder limit detail, and the 10-epoch runs are still improving at the end. The richer posterior does not directly increase decoder capacity. Positive aggregate KL alone cannot establish that every latent coordinate is useful.

**How could results improve?** Extend training using validation curves, compare latent size and flow depth, repeat seeds, and test a likelihood appropriate for grayscale pixels in a separate experiment. Assess disentanglement with multiple traversal anchors and suitable factors/metrics before claiming it. A tighter likelihood estimate and independently validated feature-space evaluation would strengthen comparisons.

The [original archive](../results/archives/03_vae_full_2026-12-11.zip) preserves best/last checkpoints, configurations and the export manifest. AI assistance was used for implementation, checks and report drafting; all empirical results above come from this saved run.
