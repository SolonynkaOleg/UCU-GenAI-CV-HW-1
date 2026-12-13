# Validation results

Validated locally on 2026-11-13 using Windows, Python 3.12.10, PyTorch 2.14.0+cpu and torchvision 0.29.2+cpu. CUDA was unavailable.

## Unit and integration tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```

**Result: 57 tests passed in 64.840 seconds, with no skipped tests.**

| Area | Tests | Main checks |
| --- | ---: | --- |
| RealNVP | 7 | Nonidentity inverse, numerical Jacobians, logit/dequantization corrections, multi-scale shapes, gradients, checkpoints and artefacts |
| Autoencoder | 5 | Latent shapes, disjoint splits, correctly weighted MSE, actual learning, checkpoint round-trip and latent-size comparison |
| VAE / flow-VAE | 13 | Analytic KL, flow density correction and Jacobian, ELBO/beta arithmetic, gradients, binarization, sample weighting, short overfit and saved runs |
| GAN | 16 | Label conditioning, scalar/patch logits, separate G/D updates, feature matching, reproducible sampling, checkpoints and exact training resumption |
| Progressive GAN bonus | 13 | RGB stages, exact fade endpoints, normalization, own-example gradient penalty, phase schedule, color plots and exact mid-fade resume |
| Cached official datasets | 3 | Four independent MNIST/Fashion-MNIST pipelines and every progressive RGB resolution on CIFAR-10, including real-batch optimizer updates |

MNIST, Fashion-MNIST and CIFAR-10 were downloaded into the local ignored cache. The real-data integration tests checked the 55,000/5,000/10,000 MNIST splits and 45,000/5,000/10,000 CIFAR-10 splits, image/label formats, preprocessing and finite optimizer steps. The progressive check covers 4, 8, 16 and 32 pixel RGB stages. These tests use only training batches for optimization. They skip automatically on machines without the relevant cached dataset and never download data themselves.

## Real CIFAR-10 progressive debug run

A separate quick-profile experiment trained the progressive WGAN-GP on 1,024 real CIFAR-10 training images, with 128 validation and 128 test images reserved from their proper splits. Seed 42, latent size 32, channels (32, 32, 16, 8) and batch size 16 were used. The model completed all 110 generator updates: 20 stabilization updates at 4 pixels, then 10 fade and 20 stabilization updates at each of 8, 16 and 32 pixels. This took 56.28 seconds on CPU, including evaluation and plots.

Final held-out diagnostics evaluated 64 test images, with 32 references retained for pixel-distance diagnostics. Configuration, history, progress, checkpoints, fixed-noise stage grids and loss/evolution figures were saved. Retained evidence: [evolution](./hw04_gan/figures/progressive_cifar_quick_evolution.png), [losses](./hw04_gan/figures/progressive_cifar_quick_losses.png), [configuration](./hw04_gan/figures/progressive_cifar_quick_config.json), [history](./hw04_gan/figures/progressive_cifar_quick_history.json) and [summary](./hw04_gan/figures/progressive_cifar_quick_summary.json).

The original CIFAR host stalled. The unchanged archive was fetched from the [MIT course mirror](https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python) and verified against torchvision's official MD5 `c58f30108f718f92721af3b95e74349a` before extraction. [Provenance](./hw04_gan/figures/progressive_cifar_quick_provenance.json) records the source and timing.

The samples contain color and texture but no recognizable CIFAR objects, with similar magenta-biased outputs at the final stage. This short debugging run establishes real-data execution, not convergence or useful generation quality.

## Notebook execution

Each notebook was executed from top to bottom in a fresh Jupyter kernel using the same virtual environment. The validator selected the offline synthetic smoke profile, disabled package installation and directed outputs into separate validation folders.

| Notebook | Result | Elapsed time |
| --- | --- | ---: |
| [RealNVP](./01_realnvp.ipynb) | Passed | 16.96 s |
| [Autoencoder](./02_autoencoder.ipynb) | Passed | 19.03 s |
| [VAE / flow-VAE](./03_vae.ipynb) | Passed | 47.12 s |
| [GAN, including Progressive GAN](./04_gan.ipynb) | Passed | 101.42 s |

These times include kernel startup, short training, checkpoint handling and figure generation. They are execution diagnostics, not training-performance benchmarks.

The updated GAN notebook executes all ten core experiment paths and the entire progressive smoke schedule. A separate bonus-only fresh-kernel check also passed with the core experiments disabled (16.07 seconds), verifying that the bonus can run independently.

Reproduce all notebook checks with:

```powershell
.\.venv\Scripts\python.exe scripts/validate_notebooks.py
```

The [validator](./scripts/validate_notebooks.py) saves executed notebooks, artefacts and a JSON report under `outputs/notebook_validation/`. Source notebooks remain free of validation outputs.

## Additional checks and scope

- All four notebook schemas and Python code-cell syntax are valid.
- Homework code, notebook text and reports are in English.
- Each homework owns its implementation; homework packages import neither another homework package nor shared helpers.
- Plot generation works without a graphical desktop using Agg canvases.
- Full MNIST/Fashion-MNIST/CIFAR-10 training, benchmark metrics and meaningful generated-image quality comparisons have not been completed.
- Beta-VAE exploration and the Progressive GAN/CIFAR-10 bonus are implemented. The latter has both offline tests and a completed short real-data growth schedule.

For implementation details and remaining experiment work, see the [RealNVP report](./reports/01_realnvp.md), [Autoencoder report](./reports/02_autoencoder.md), [VAE report](./reports/03_vae.md) and [GAN report](./reports/04_gan.md).

## Colab export update: 2026-12-11

All four notebooks now end with independent ZIP export/download cells. Seven new tests in [test_notebook_exports.py](./tests/test_notebook_exports.py) passed in 1.435 seconds. Every test exercises all four implementations, covering archive contents and manifests, checkpoint filtering, missing results, recursive-export prevention, unique filenames, the Colab download hook and each notebook's configured output selection. The download API was mocked; an actual browser download in a hosted Colab session was not tested locally. The earlier 57 model/data tests were not rerun for this export-only update.

All four updated notebooks were also executed from start to finish in fresh local CPU kernels with the offline synthetic smoke profile:

| Notebook | Result | Elapsed time | Exported experiment files |
| --- | --- | ---: | ---: |
| RealNVP | Passed | 43.65 s | 10 |
| Autoencoder | Passed | 61.83 s | 16 |
| VAE / flow-VAE | Passed | 73.96 s | 22 |
| GAN and Progressive GAN | Passed | 106.99 s | 117 |

Each resulting ZIP passed CRC integrity checks, contained plots and checkpoints, and matched its manifest file count and byte sizes. The [validator](./scripts/validate_notebooks.py) saves this execution report and the generated archives under `outputs/colab_export_validation/` when invoked with `--output-dir outputs/colab_export_validation`.

The [source packager](./scripts/package_project.py) creates `exports/CV-1-source.zip` for Colab upload without GitHub. This is separate from experiment-result ZIPs. The bundle contains the four notebooks, homework packages, tests and documentation, and excludes datasets, environments, caches and training outputs. Smoke checks establish execution and export correctness; full training is still needed for meaningful generation-quality results.

## Automatic Google Drive setup: 2026-12-11

The four notebooks now load `CV-1-source.zip` from the root of My Drive automatically in a fresh Colab runtime, extract the Python modules locally and install the project dependencies. Full training and persistent Drive outputs are the Colab defaults; offline smoke and local storage remain the local defaults. Result ZIPs also default to Drive when Drive output storage is enabled.

The updated [Drive setup tests](./tests/test_notebook_drive_setup.py) and [export tests](./tests/test_notebook_exports.py) passed: **13 tests in 1.851 seconds**, each covering all four notebooks. They exercise a simulated Colab mount followed by real ZIP extraction, the dependency installation command, existing-checkout reuse, missing/wrong archives, path traversal rejection, environment-specific defaults, persistent ZIP destinations and the earlier export checks. Drive authorization and package installation are mocked in these setup tests; this does not constitute a hosted Colab/GPU run.

All four notebooks passed fresh-kernel offline CPU smoke execution after the setup change: RealNVP 27.98 s, Autoencoder 18.17 s, VAE/flow-VAE 29.33 s, GAN/Progressive GAN 67.15 s. The execution report and result ZIPs are under `outputs/drive_setup_validation/`. Notebook schemas and all code-cell syntax are valid.

The previously generated source ZIP was checked against the workspace: all 35 homework Python modules are unchanged, so users can keep that uploaded ZIP and replace only their notebook files. The source bundle has also been rebuilt to include the updated notebooks and instructions. Earlier model/data unit tests were not repeated for this setup-only update.

## Separate optimized Autoencoder notebook: 2026-12-11

[02_autoencoder_fast.ipynb](./02_autoencoder_fast.ipynb) embeds an independent optimized runner while importing the existing Autoencoder architecture and plotting helpers. The original notebook and homework Python modules are unchanged. Its real-data budget is two complete datasets, three latent sizes and ten epochs per model. GPU tensor caching, AMP network operations, FP32 loss/evaluation and device-side epoch metric accumulation are supported; CUDA speed and precision behavior have not been tested on the local CPU-only machine.

Three targeted tests passed in 4.962 seconds: exact weighting of a partial evaluation batch with unchanged model weights, short actual learning with two bottlenecks and loadable best checkpoints/plots/comparison exports, and matching cached official MNIST preprocessing and split order against the original loader. The optimized notebook also passed a fresh-kernel offline CPU smoke execution in 9.07 seconds, including its plots and results ZIP. Evidence is under `outputs/fast_autoencoder_validation/`. Its schema and code-cell syntax are valid. This check does not establish GPU speedup or full-data reconstruction quality.

## Autoencoder stability correction after the first T4 run: 2026-12-11

The user's first full T4 run of the fast notebook produced nearly all-black MNIST reconstructions at latent sizes 2 and 16. Reloading those checkpoints and recomputing MSE on all 10,000 official test images reproduced the exported values (approximately 0.113958), equal to the all-zero reconstruction baseline. MNIST latent 64 and all three Fashion-MNIST models learned meaningful reconstructions. This is a training failure, not evidence that latent size 16 inherently cannot reconstruct MNIST. The precise causal role of AMP versus optimization has not been isolated.

The fast notebook now defaults to FP32 training, learning rate 0.0003 and small output-layer weights with a sigmoid bias set from the training-set pixel mean. It retains GPU tensor caching and the 60-epoch full sweep. A validation-only health check explicitly rejects nearly all-black failed models; baseline and prediction-mean diagnostics are exported with valid results. The original notebook and model package are unchanged.

Five focused tests passed in 8.156 seconds, including decoder initialization and rejection of a deliberately black-output model. A fresh-kernel offline CPU smoke run passed in 39.80 seconds. A separate real-data CPU check trained both affected latent sizes for two epochs each using all 55,000 MNIST training images, 5,000 validation images and the proper 10,000-image test set:

| Latent size | Validation MSE | Test MSE | Validation probe output mean |
| --- | ---: | ---: | ---: |
| 2 | 0.055275 | 0.055362 | 0.130718 |
| 16 | 0.023269 | 0.022503 | 0.134010 |

Both beat the all-zero validation baseline by more than 10% and passed the reconstruction health check. Evidence is under `outputs/fast_autoencoder_stability_real/` and `outputs/fast_autoencoder_stable_validation/`. These are two-epoch CPU diagnostics; a new full T4 run is still required to establish the corrected GPU results and timing.

## Separate optimized VAE notebook: 2026-12-11

[03_vae_fast.ipynb](./03_vae_fast.ipynb) embeds the optimized runner and reuses the original VAE/conditional posterior-flow mathematics. It defaults to FP32, 10 epochs and full real datasets, with GPU tensor caching, dynamic training binarization, fixed held-out binarization, device-side metric accumulation and vectorized posterior evaluation. The enabled beta bonus uses beta 0.5, 1 and 4, reusing ordinary beta-1 runs: eight trained models / 80 epochs total. Full mode raises an actionable error when CUDA is absent instead of silently selecting CPU. The source ZIP need not be replaced.

Five focused tests passed in 14.555 seconds: agreement with original ELBO/beta metrics including a partial final batch, seeded flow evaluation without altering the training RNG, exact cached official MNIST held-out binarization/splits and training grayscale pixels, successful ordinary/flow short training with checkpoint/plot export, and rejection of full-mode CPU fallback. The original mathematical tests were also executed by the notebook's preflight cell.

A fresh-kernel CPU smoke run passed in 40.03 seconds, including ordinary VAE, flow-VAE, beta 0.5/4 runs, the reused beta-1 comparison, all plots and the ZIP with 44 experiment files. Evidence is under `outputs/fast_vae_validation/`. Schema, code-cell syntax, manifest counts and ZIP CRC were verified.

A separate two-epoch real-MNIST CPU debug run used 2,048 training, 128 validation and 128 test examples from their correct splits, full-width models, batch size 256 and learning rate 0.0003. Ordinary VAE, four-layer flow-VAE and beta-4 VAE all reduced training negative ELBO and produced finite test bounds (294.16, 291.77 and 297.45 nats/image respectively, with two posterior evaluation draws). Evidence is under `outputs/fast_vae_real_debug/`. These short subset runs establish real-data execution only; GPU timing, convergence, meaningful generation quality and disentanglement remain unverified.

## Separate optimized RealNVP notebook: 2026-12-11

[01_realnvp_fast.ipynb](./01_realnvp_fast.ipynb) embeds a uint8 tensor pipeline and an optimized logit/likelihood entry point while retaining the original affine couplings and multi-scale model implementation. Original homework modules and notebook are unchanged. The complete logit Jacobian and 8-bit bin correction remain; NLL is averaged over noise draws. Training uses FP32, full official data splits, widths 32/48, two couplings of each mask type per stage, one residual block per conditioner and two scales. Four models run for 15 epochs each (60 epochs total). This lower-budget architecture/schedule is not equivalent in quality to the original larger 240-epoch sweep. Full mode refuses silent CPU fallback.

Five focused tests passed in 6.351 seconds: nonidentity fast likelihood and parameter gradients agree with the original implementation; partial-batch evaluation agrees with original BPD and multi-draw evaluation is repeatable; official cached MNIST pixels and split ordering match; short training improves the objective and saves original-compatible checkpoints and plots; full-mode CPU fallback is rejected. An initial fresh-kernel check caught a missing local JSON import, which was corrected before final validation.

The final fresh-kernel CPU smoke execution passed in 13.69 seconds, including validation selection, four-draw test evaluation, figures and a 10-file result ZIP. Schema, code-cell syntax, archive CRC and manifest counts passed. Evidence is under `outputs/fast_realnvp_validation_final/`.

Separate CPU real-data debug runs trained the actual fast baseline for two epochs on 1,024 training, 128 validation and 128 test examples from each dataset's proper split. Training BPD decreased on both datasets; four-draw test BPD was 4.3151 for MNIST and 5.9618 for Fashion-MNIST. Evidence is under `outputs/fast_realnvp_real_debug/`. These tiny debugging runs establish execution and finite likelihoods only, not convergence or reasonable generated-image quality. GPU speedup and full-profile generation remain unmeasured.

## Separate optimized GAN notebook: 2026-12-11

[04_gan_fast.ipynb](./04_gan_fast.ipynb) retains the original tested adversarial models/losses and alternating G/D training functions. Tensor caches remove repeated PIL transforms and are reused across variants; core tensor batches can stay on GPU. FP32 and original per-batch finite checks remain, so this version does not claim to remove every GPU synchronization. Full mode trains four variants on both complete datasets for ten epochs each (eight models / 80 epochs), at width 32, latent size 64 and batch size 256. The combined PatchGAN+feature-matching variant is an optional addition.

The enabled CIFAR bonus caches RGB inputs as CPU tensors and keeps the original progressive WGAN-GP implementation and all four resolutions. Its reduced 1,800-update schedule uses fade steps (0,100,100,100), stabilization (200,300,400,600) and channels (64,64,32,16). Held-out bonus diagnostics are capped at eight batches with actual counts saved. A previously checksum-verified mirror is configured; archive MD5 validation is retained. Full/quick mode blocks silent CPU fallback. Each execution uses separate timestamped outputs and the existing source ZIP is sufficient.

Five focused tests passed in 46.068 seconds: cached MNIST split/pixel/label equivalence and tensor reuse; correct partial batches, label alignment and reproducible shuffle state; RGB channel order and normalization; all four core variants training with valid original-compatible checkpoints and figures; and rejection of accidental CPU full runs. The final fresh-kernel smoke run passed in 78.08 seconds, including eight core runs, the complete synthetic progressive schedule, checkpoint restoration, plots and result ZIP. The ZIP passed CRC and manifest checks. Evidence is under `outputs/fast_gan_validation_final/`.

Separate real-data CPU debug checks executed all four core variants with two training updates each on real MNIST and a short complete ten-update progressive schedule on a 512-image real CIFAR training subset, with separate 64-image validation/test subsets. Losses and held-out diagnostics were finite. Evidence is under `outputs/fast_gan_real_debug/`. These checks establish real-data execution only, not perceptual quality, convergence or mode coverage. Full GPU timing and image quality remain unmeasured. The smaller models and budgets can reduce quality relative to longer original runs.

## RealNVP capacity/training revision after the first T4 fast run: 2026-12-11

The user's first reduced fast run completed on T4 in approximately 794 seconds across four models. Best test BPD was 1.3535 on MNIST and 3.3355 on Fashion-MNIST, with width-48 models selected. Generated images were fragmented/noisy, including at temperature 0.7, so reasonable visual generation quality was not established. Original checkpoint inversion on real images had maximum errors around 1e-6, with finite weights; no obvious inverse implementation failure was found.

The existing [01_realnvp_fast.ipynb](./01_realnvp_fast.ipynb) now keeps its optimized input/likelihood pipeline but restores the original baseline architecture (width 64, three couplings of each mask type per stage, two residual blocks, two scales). One model per dataset trains for 40 epochs at batch size 128, giving 80 total epochs and the original baseline's optimization-update count. Learning rate remains 0.0005 with a 40-epoch cosine schedule. FP32 and all likelihood corrections remain. Colab displays fixed-seed grids during training every five epochs; final grids include temperatures 0.5, 0.7 and 1.0. This starts fresh models and does not resume earlier checkpoints.

Six focused tests passed in 6.511 seconds, including an explicit architecture/budget regression check plus the earlier gradient/likelihood/data/checkpoint/CPU-guard checks. The revised notebook passed a fresh CPU smoke execution in 15.44 seconds, including test evaluation and ZIP export. Schema, code-cell syntax, ZIP CRC and manifest counts passed. Evidence is under `outputs/realnvp_quality_revision_validation/`.

Two-epoch CPU pipeline checks using the actual larger architecture on 256 training / 128 validation / 128 test examples from each official dataset's proper split produced decreasing training BPD and finite four-draw test estimates (MNIST 3.5715; Fashion-MNIST 5.4384). Evidence is under `outputs/realnvp_quality_real_debug/`. These four-update debugging runs establish numerical execution only. The revised full T4 timing and generation quality remain unverified; this substantially larger run will take longer than the earlier reduced sweep, and improvement is not guaranteed.

## Fast GAN v2 after the first L4 result: 2026-12-11

The user-provided fast GAN archive completed eight real-data models (10 epochs each) and all 1,800 progressive updates. Archive CRC, histories and restored G weights were valid/finite. Visual review found restricted MNIST coverage, severe within-class repetition in conditional variants, Fashion silhouettes with artifacts, and mostly unrecognizable CIFAR textures. Forty stored fixed noises were distinct. Independent fresh-noise generation confirmed low within-class pixel variation (MNIST conditional PatchGAN mean pairwise L1 0.003198 on [0,1] pixels); overall pairwise distance had hidden class-prototype collapse.

[04_gan_fast.ipynb](./04_gan_fast.ipynb) now embeds separate revised modules without changing the original models/training notebook. G uses GroupNorm and resize-convolution. D uses spectral normalization, conditional projection and within-class minibatch deviation; feature matching compares class means. Full training is eight models x 25 epochs, width 48, latent 96, Adam 0.0002 with betas (0,0.9), batch 256. Bonus schedule is 10,000 updates with channels (128,128,64,32). Cached FP32 data, full core test/validation splits, capped bonus diagnostics, timestamped Drive storage and ZIP export remain. New per-model fresh-noise grids and per-class distances expose repeated prototypes without claiming semantic accuracy. Exported implementation snapshots preserve the revised code. Previous v1 core checkpoints cannot resume the revised architecture.

Nine focused tests passed on final code in 42.789 seconds. Checks cover all four variants' training, new checkpoint restoration, class-specific diagnostic exports, cached pixels/labels/splits, shuffle/partial batches, RGB normalization, CPU guard, train/eval and per-example G invariance, sensitivity to within-class collapse, class-feature-error cancellation, embedded/source equivalence and the full bonus schedule count. The final fresh-kernel notebook passed in 87.80 seconds: eight core synthetic runs plus complete synthetic progressive growth, restored sampling, all plots and archive export. ZIP CRC passed for 121 files, including eight fresh-sample grids and three implementation snapshots. Notebook schema and new Python syntax passed. Evidence: `outputs/fast_gan_v2_final_validation/`.

These are execution/correctness checks, not a full revised GPU training run. Revised real-data quality, speed, within-class diversity and bonus convergence remain to be measured. The revision deliberately has a larger budget than v1 and will take longer; no quality improvement or runtime multiplier is asserted.

## Final report preparation from supplied archives: 2026-12-13

Four completed 2026-12-11 real-data exports are preserved under `results/archives/` with numbered topic/date filenames. `results/index.json` maps their original names and records SHA-256 hashes, sizes and extracted paths. Moving/renaming preserved all four archive hashes. CRC and original export-manifest counts/sizes passed. All 274 extracted PNG/JSON/CSV files are byte-identical to the archive entries; 167 PNGs decoded successfully. There are 383 valid local links across the four reports, four inventories and results index README. All reports contain empirical results, figures and each requested discussion question.

The reports replace preliminary synthetic-only drafts and cover the final RealNVP, corrected Autoencoder, VAE/flow-VAE/beta sweep, revised GAN and progressive bonus runs. Tables were checked against the saved JSON metrics; beta-weighted objectives, binary-image ELBO, grayscale RealNVP BPD, GAN diagnostic scores and compression coordinate ratios are distinguished. Training code, notebooks, archived checkpoints and numerical results were not changed. No model was trained or retrained while preparing these reports.

## Report navigation reorganization: 2026-12-13

The four reports now live in top-level `reports/` as numbered topic files, with an index and prominent links at the start of the root README. Relative image/data links, cross-report links, artefact inventories, results index and Markdown references in all eight notebooks were updated. All 429 local documentation/image links checked across the root README, reports and inventories resolve. All eight notebooks retain exactly the same code-cell contents as the previous source bundle. No experiment code or saved result was changed. The source packager now includes the reports directory; the rebuilt ZIP includes all five report Markdown files and passes CRC.
