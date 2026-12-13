# 02 — Autoencoder: compression versus reconstruction

Increasing latent size consistently reduced reconstruction error. Two coordinates preserve coarse shapes; 64 reconstruct MNIST well, while Fashion-MNIST still loses texture and small details. This is the compression section of the original VAE homework and accompanies the [VAE report](./03_vae.md).

## Experiment

The [fast notebook](../02_autoencoder_fast.ipynb) trained six convolutional autoencoders: latent sizes 2, 16 and 64 on both datasets. Pixels are scaled to [0,1] without binarization. Two stride-two convolutions and a linear bottleneck encode the image; a linear projection and transposed convolutions with a sigmoid decode it. Base width is 32.

All models use the same seeded 55,000/5,000 train/validation split and separate 10,000-image test set. Training used 10 epochs, Adam, learning rate 0.0003 and batch size 256. The saved runtime is **CPU**, with FP32 and AMP disabled. Small output weights and a training-pixel-mean sigmoid bias avoid a saturated starting point. Best validation checkpoints are restored before test evaluation; all six were selected at epoch 10.

MSE averages squared error over every example and pixel; lower is better. Summed squared error per image is 784 × MSE. It is not accuracy or likelihood.

## Results and artefacts

| Dataset | Latent size | Dimension reduction, 784/d | Parameters | Validation MSE | Test MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST | 2 | 392× | 82,371 | 0.051083 | 0.050616 |
| MNIST | 16 | 49× | 170,193 | 0.014985 | 0.014322 |
| MNIST | 64 | 12.25× | 471,297 | 0.004463 | 0.004218 |
| Fashion-MNIST | 2 | 392× | 82,371 | 0.035071 | 0.034944 |
| Fashion-MNIST | 16 | 49× | 170,193 | 0.016295 | 0.016330 |
| Fashion-MNIST | 64 | 12.25× | 471,297 | 0.012097 | 0.012165 |

Source: [comparison.json](../hw02_autoencoder/results/final/comparison.json). Dimension reduction counts coordinates, **not compressed bytes**: latent precision and model storage also matter. Parameter count changes with bottleneck size, so this is not a parameter-matched comparison.

![Reconstruction error versus latent size](../hw02_autoencoder/results/final/latent_size_vs_error.png)

Originals are above reconstructions; the same examples are used across latent sizes for each dataset.

![MNIST, latent size 2](../hw02_autoencoder/results/final/mnist/latent_2/reconstructions.png)

![MNIST, latent size 64](../hw02_autoencoder/results/final/mnist/latent_64/reconstructions.png)

![Fashion-MNIST, latent size 2](../hw02_autoencoder/results/final/fashion_mnist/latent_2/reconstructions.png)

![Fashion-MNIST, latent size 64](../hw02_autoencoder/results/final/fashion_mnist/latent_64/reconstructions.png)

| Dataset | Latent 2 loss curves | Latent 16 loss curves | Latent 64 loss curves |
| --- | --- | --- | --- |
| MNIST | [Train/validation](../hw02_autoencoder/results/final/mnist/latent_2/loss.png) | [Train/validation](../hw02_autoencoder/results/final/mnist/latent_16/loss.png) | [Train/validation](../hw02_autoencoder/results/final/mnist/latent_64/loss.png) |
| Fashion-MNIST | [Train/validation](../hw02_autoencoder/results/final/fashion_mnist/latent_2/loss.png) | [Train/validation](../hw02_autoencoder/results/final/fashion_mnist/latent_16/loss.png) | [Train/validation](../hw02_autoencoder/results/final/fashion_mnist/latent_64/loss.png) |

The [inventory](../hw02_autoencoder/results/final/README.md) includes latent-16 reconstructions, configurations and histories. The [archive](../results/archives/02_autoencoder_full_2026-12-11.zip) preserves all checkpoints, so these results need no new training.

## Discussion

**What worked well?** All models improved over initialization, and test error decreased with latent size. At size 64, MNIST retains digit identity and most strokes. Even size 2 beats the black-image validation baseline: MSE 0.0511 versus 0.1117 on MNIST, and 0.0351 versus 0.2080 on Fashion-MNIST. The final models have not collapsed to all-black outputs.

**What did not turn out as expected?** At size 2, a 2 or 4 can become an ambiguous rounded prototype. Clothing silhouettes survive but prints and checks disappear even at size 64. Fashion has lower MSE than MNIST at size 2, but higher MSE at size 64: MSE depends on image statistics and is not recognition accuracy.

**Why might quality be limited?** A tiny bottleneck discards information, and MSE favors smooth averages of details that cannot be recovered. Decoder capacity and the 10-epoch budget may also matter. All best checkpoints occur at the last epoch, so convergence has not been established.

**How could results improve?** Extend training while monitoring validation, add intermediate latent sizes such as 8 and 32, and compare capacity with controlled parameter counts. If changing the loss, retain held-out MSE and aligned examples for comparison. A conventional autoencoder has no learned sampling prior, so unconditional generation is not claimed.

AI assistance was used for implementation, checks and report drafting. Tables and images come from the completed saved experiments.
