# 04 — GAN variants and progressive growing

The revised run produces varied digits and clothing instead of the near-identical MNIST class prototypes seen in the first fast run. Feature matching gives the most convincing MNIST label control in the inspected grids. PatchGAN is not a consistent overall improvement. The progressive bonus learns some object-like structure, but CIFAR-10 quality remains limited.

## Experiment

The [revised fast notebook](../04_gan_fast.ipynb) trained four variants on each dataset: vanilla GAN, class-conditional GAN, cGAN with PatchGAN, and cGAN with feature matching. All eight models trained for 25 epochs on NVIDIA A100-SXM4-40GB in FP32, using 55,000/5,000 train/validation images and all 10,000 official test images. Shared settings: seed 42, latent size 96, width 48, batch 256 and Adam learning rate 0.0002 with betas (0,0.9).

G uses GroupNorm and nearest-neighbor upsampling plus convolutions. D uses spectral normalization and a minibatch-deviation channel; conditional variants calculate deviation within classes and use label projection. The PatchGAN head returns spatial logits; the others use a global head. Each batch alternates D and nonsaturating BCE G updates with new noise. Feature matching adds weight 10 times the squared difference of per-class mean D features. These stabilization settings are shared across the variants; the revised vanilla model is a stabilized unconditional BCE GAN.

## Core results and artefacts

| Dataset | Variant | Final train G total | Final train D BCE | Mean within-class pixel L1 |
| --- | --- | ---: | ---: | ---: |
| MNIST | Vanilla | 0.7329 | 0.6656 | — |
| MNIST | cGAN | 0.7293 | 0.6720 | 0.1418 |
| MNIST | cGAN + PatchGAN | 0.6954 | 0.6909 | 0.1335 |
| MNIST | cGAN + feature matching | 0.7342 | 0.6770 | 0.1369 |
| Fashion-MNIST | Vanilla | 0.7155 | 0.6784 | — |
| Fashion-MNIST | cGAN | 0.7089 | 0.6848 | 0.1849 |
| Fashion-MNIST | cGAN + PatchGAN | 0.6959 | 0.6922 | 0.1912 |
| Fashion-MNIST | cGAN + feature matching | 0.7188 | 0.6843 | 0.1904 |

Sources: [comparison](../hw04_gan/results/final/full/comparison.json) and per-run diversity JSON files in the [inventory](../hw04_gan/results/final/README.md). Within-class distances use 10 fresh images per class on [0,1] pixels; unconditional models have no requested classes. Larger distance may reflect useful variation, wrong-class images or noise, so it is not automatically better. G total includes feature matching where enabled and is not directly comparable to pure adversarial loss.

| Run | Loss and validation plots | Fixed-noise generations | 100 fresh generations |
| --- | --- | --- | --- |
| MNIST, Vanilla | [Losses](../hw04_gan/results/final/full/mnist/vanilla/loss_curves.png) | [Epoch 25](../hw04_gan/results/final/full/mnist/vanilla/samples_epoch_025.png) | [Fresh noise](../hw04_gan/results/final/full/mnist/vanilla/fresh_samples.png) |
| MNIST, cGAN | [Losses](../hw04_gan/results/final/full/mnist/conditional/loss_curves.png) | [Epoch 25](../hw04_gan/results/final/full/mnist/conditional/samples_epoch_025.png) | [Fresh noise](../hw04_gan/results/final/full/mnist/conditional/fresh_samples.png) |
| MNIST, cGAN + PatchGAN | [Losses](../hw04_gan/results/final/full/mnist/conditional_patch/loss_curves.png) | [Epoch 25](../hw04_gan/results/final/full/mnist/conditional_patch/samples_epoch_025.png) | [Fresh noise](../hw04_gan/results/final/full/mnist/conditional_patch/fresh_samples.png) |
| MNIST, cGAN + feature matching | [Losses](../hw04_gan/results/final/full/mnist/conditional_fm/loss_curves.png) | [Epoch 25](../hw04_gan/results/final/full/mnist/conditional_fm/samples_epoch_025.png) | [Fresh noise](../hw04_gan/results/final/full/mnist/conditional_fm/fresh_samples.png) |
| Fashion-MNIST, Vanilla | [Losses](../hw04_gan/results/final/full/fashion_mnist/vanilla/loss_curves.png) | [Epoch 25](../hw04_gan/results/final/full/fashion_mnist/vanilla/samples_epoch_025.png) | [Fresh noise](../hw04_gan/results/final/full/fashion_mnist/vanilla/fresh_samples.png) |
| Fashion-MNIST, cGAN | [Losses](../hw04_gan/results/final/full/fashion_mnist/conditional/loss_curves.png) | [Epoch 25](../hw04_gan/results/final/full/fashion_mnist/conditional/samples_epoch_025.png) | [Fresh noise](../hw04_gan/results/final/full/fashion_mnist/conditional/fresh_samples.png) |
| Fashion-MNIST, cGAN + PatchGAN | [Losses](../hw04_gan/results/final/full/fashion_mnist/conditional_patch/loss_curves.png) | [Epoch 25](../hw04_gan/results/final/full/fashion_mnist/conditional_patch/samples_epoch_025.png) | [Fresh noise](../hw04_gan/results/final/full/fashion_mnist/conditional_patch/fresh_samples.png) |
| Fashion-MNIST, cGAN + feature matching | [Losses](../hw04_gan/results/final/full/fashion_mnist/conditional_fm/loss_curves.png) | [Epoch 25](../hw04_gan/results/final/full/fashion_mnist/conditional_fm/samples_epoch_025.png) | [Fresh noise](../hw04_gan/results/final/full/fashion_mnist/conditional_fm/fresh_samples.png) |

![MNIST cGAN with feature matching: one requested class per row](../hw04_gan/results/final/full/mnist/conditional_fm/fresh_samples.png)

![Fashion-MNIST cGAN with feature matching, epoch 25](../hw04_gan/results/final/full/fashion_mnist/conditional_fm/samples_epoch_025.png)

**MNIST:** Vanilla now shows multiple digit shapes. Plain cGAN remains weak at label adherence: its row requested as 2 includes shapes resembling 8 and 3. PatchGAN preserves variation but mixes or deforms some 2/3/5 shapes. Feature matching is visually strongest here: most requested rows are identifiable, with changes in slant and stroke width, although malformed digits remain.

**Fashion-MNIST:** All variants generate recognizable clothing and footwear silhouettes. Conditional rows broadly match the requested categories, with variation in shape and brightness. Fine texture, bags and sandals remain imperfect; some samples have holes or broken contours. Feature matching has no equally clear overall advantage on this dataset.

Losses stay finite and core curves settle without a numerical blow-up. D scores near 0.5 and BCE near 0.69 are not accuracy or proof of good generation. Saved reference distances use only 64 held-out reference images, not the entire test set. No FID, classifier-based label accuracy or semantic coverage metric was computed.

## Bonus: Progressive GAN on CIFAR-10

The model completed **10,000 G updates**, growing through 4→8→16→32 pixels with symmetric fade-in and stabilization. Channels are (128,128,64,32), latent size 64, stage batches (64,64,32,32), fades (0,500,500,500) and stabilization budgets (500,1000,1500,5500). The objective is WGAN-GP with penalty weight 10, drift 0.001, one critic update per G update, and Adam learning rate 0.001 with betas (0,0.99).

CIFAR uses 45,000 training, 5,000 validation and 10,000 test images; final numerical diagnostics deliberately evaluate only **256 test images** with 32 reference images. The saved [progress/metrics summary](../hw04_gan/results/final/progressive_cifar10/full/summary.json) confirms completion. Critic real/fake scores are −0.900/−2.558, giving a gap of 1.658. These unbounded scores are not probabilities or accuracy, and their sign is not a failure signal.

![Evolution of the same latent inputs across resolutions](../hw04_gan/results/final/progressive_cifar10/full/resolution_evolution.png)

See also the [final 32×32 grid](../hw04_gan/results/final/progressive_cifar10/full/stage_32_stabilize_end.png), [new-seed restored samples](../hw04_gan/results/final/progressive_cifar10/full/restored_samples.png) and [loss/growth curves](../hw04_gan/results/final/progressive_cifar10/full/loss_curves.png). Compared with the earlier 1,800-update review, there is more object-like structure, including car-like silhouettes; many images remain ambiguous. Losses oscillate substantially. Raw RGB outputs are linear: 2.77% of the measured generated values fall outside [-1,1] and are clipped for display.

## Discussion

**What worked well?** The revised core models preserve much more variation within requested MNIST classes. Fresh-noise checkpoint review also confirmed this improvement, rather than only a favorable fixed grid. Feature matching gives a useful conditional MNIST result, and progressive growth reaches every intended resolution with increasingly structured samples.

**What did not turn out as expected?** Diversity did not guarantee correct labels: plain cGAN still mixes digit identities. PatchGAN does not clearly beat the global D, and the bonus remains far from consistently recognizable CIFAR objects. The first-to-final comparison changes architecture, optimizer settings, capacity and training duration together; no single modification can be credited in isolation.

**Why might quality be limited?** Local patch decisions may emphasize texture over global digit identity. Plain adversarial learning does not explicitly measure generated-label accuracy. Small networks and finite training may limit detail, particularly on RGB CIFAR. These are plausible explanations; one seed and visual inspection do not establish causal effects or complete mode coverage.

**How could results improve?** Validate a classifier independently to measure label consistency and generated class counts, repeat seeds, and use feature-based quality/diversity diagnostics. Tune conditioning and feature-matching weight on validation, compare local/global D under controlled budgets, and extend/tune the progressive run while inspecting sample evolution. Avoid choosing settings by GAN loss alone.

The [original archive](../results/archives/04_gan_full_2026-12-11.zip) preserves checkpoints and the embedded implementation snapshots. The [inventory](../hw04_gan/results/final/README.md) links all extracted metrics, losses and image stages. AI assistance was used for implementation, checks and report drafting; quantitative findings come from the saved run and visual comparisons are qualitative.
