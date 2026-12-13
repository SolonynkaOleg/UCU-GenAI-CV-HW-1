# 01 — RealNVP: likelihood and image generation

The final run learned useful image densities on MNIST and Fashion-MNIST. Generated digits and clothing are recognizable and varied, although malformed shapes remain.

## Experiment

The [fast notebook](../01_realnvp_fast.ipynb) trained one RealNVP per dataset for 40 epochs on NVIDIA L4 in FP32. Both datasets use 55,000 training, 5,000 validation and 10,000 official test images, with seed 42. The architecture combines affine coupling layers, checkerboard/channel masks, squeeze operations and two scales that factor out latent variables. Conditioners have width 64, two residual blocks and three couplings per mask type per stage.

Training used Adam, batch size 128, initial learning rate 0.0005 with cosine decay, weight decay 0.000001 and gradient clipping at 5. Uniform dequantization and a contracted logit transform include both the logit Jacobian and 8-bit bin correction. Minimum validation BPD selects the checkpoint; test evaluation averages four dequantization draws per image.

BPD is a uniform-dequantization negative-log-likelihood upper bound in bits per pixel dimension. Lower is better; it is not accuracy or exact integrated discrete likelihood.

## Results and artefacts

| Dataset | Selected epoch | Validation BPD | Test BPD | Saved run time |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 39 | 1.1356 | **1.1300** | 14.8 min |
| Fashion-MNIST | 40 | 2.9714 | **2.9802** | 14.4 min |

Source: [comparison.json](../hw01_realnvp/results/final/comparison.json). At epoch 40, train/validation BPD is 1.1345/1.1357 for MNIST and 2.9560/2.9714 for Fashion-MNIST. The curves settle close together, with no large gap suggesting obvious overfitting.

![MNIST train and validation BPD](../hw01_realnvp/results/final/mnist/quality/curves.png)

![Fashion-MNIST train and validation BPD](../hw01_realnvp/results/final/fashion_mnist/quality/curves.png)

These grids sample the standard-normal prior at temperature 1.0 and invert the flow.

![MNIST generations at temperature 1.0](../hw01_realnvp/results/final/mnist/quality/samples_temperature_1.0.png)

![Fashion-MNIST generations at temperature 1.0](../hw01_realnvp/results/final/fashion_mnist/quality/samples_temperature_1.0.png)

Temperature experiments: MNIST at [0.5](../hw01_realnvp/results/final/mnist/quality/samples_temperature_0.5.png) / [0.7](../hw01_realnvp/results/final/mnist/quality/samples_temperature_0.7.png), and Fashion-MNIST at [0.5](../hw01_realnvp/results/final/fashion_mnist/quality/samples_temperature_0.5.png) / [0.7](../hw01_realnvp/results/final/fashion_mnist/quality/samples_temperature_0.7.png). Lower temperature changes the sampling distribution; these grids do not replace temperature-1 results or change test BPD.

The [artefact inventory](../hw01_realnvp/results/final/README.md) links every saved image, history and configuration. The [original archive](../results/archives/01_realnvp_full_2026-12-11.zip) retains best/last checkpoints and its export manifest.

## Discussion

**What worked well?** Both held-out BPD and sample structure improved. Digits show varied strokes and clothing samples include trousers, footwear, bags and tops. During checkpoint review, real-image forward/inverse reconstruction errors stayed below 0.000003, supporting a numerically consistent inverse.

**What did not turn out as expected?** Better likelihood did not make every image plausible. Some digits combine incompatible strokes; garments can have broken outlines, holes or ambiguous identity. Temperature 0.7 cleans up some samples but does not consistently repair geometry. The earlier smaller 15-epoch run reached test BPD 1.3535/3.3355 and produced fragmented images, as recorded in [validation notes](../VALIDATION.md). The final run changes both capacity and budget, so the comparison does not isolate either factor.

**Why might quality be limited?** Fitting pixel likelihood does not guarantee coherent object geometry. Conditioner capacity, flow depth and finite training may limit structure; these are hypotheses, not causes isolated by this single-seed run.

**How could results improve?** Compare deeper couplings or stronger conditioners under a fixed budget, select with validation data and repeat promising settings across seeds. The final curves are near a plateau, so extra epochs alone may have diminishing returns. Judge likelihood together with generation quality.

AI assistance was used for implementation, checks and report drafting. Numbers and figures come from the completed saved run; visual judgements are qualitative.
