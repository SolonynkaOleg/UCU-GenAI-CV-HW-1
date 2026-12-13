# Generative models homework

## Reports

**Start here:** the completed experiment reports are collected in [reports/](./reports/README.md). Each includes measured results, loss/metric plots, reconstructed/generated images, and discussion of what worked, what did not, possible causes and improvements. No training is needed to read them.

| Part | Report | Saved plots and metrics | Notebook used |
| --- | --- | --- | --- |
| 01 ? RealNVP | **[Likelihood and image generation](./reports/01_realnvp.md)** | [Artefacts](./hw01_realnvp/results/final/README.md) | [Notebook](./01_realnvp_fast.ipynb) |
| 02 ? Autoencoder | **[Compression versus reconstruction](./reports/02_autoencoder.md)** | [Artefacts](./hw02_autoencoder/results/final/README.md) | [Notebook](./02_autoencoder_fast.ipynb) |
| 03 ? VAE | **[VAE, flow-VAE and ?-VAE](./reports/03_vae.md)** | [Artefacts](./hw03_vae/results/final/README.md) | [Notebook](./03_vae_fast.ipynb) |
| 04 ? GAN | **[GAN variants and Progressive GAN](./reports/04_gan.md)** | [Artefacts](./hw04_gan/results/final/README.md) | [Notebook](./04_gan_fast.ipynb) |

These reports document the completed 2026-12-11 runs, including both bonuses. The original assignment has three homework submissions: the Autoencoder and VAE reports belong together.

The [results index](./results/README.md) links the original result archives, preserved checkpoints and provenance. Figures and metrics remain in each homework's `results/final/` folder. Training code is organized by homework; notebooks stay at the project root. The sections below describe project setup and training.

## Project notebooks

| Part | Notebook | Code folder |
| --- | --- | --- |
| RealNVP | [01_realnvp.ipynb](./01_realnvp.ipynb) | [hw01_realnvp/](./hw01_realnvp/) |
| Autoencoder | [02_autoencoder.ipynb](./02_autoencoder.ipynb) | [hw02_autoencoder/](./hw02_autoencoder/) |
| VAE, flow-VAE, optional beta-VAE | [03_vae.ipynb](./03_vae.ipynb) | [hw03_vae/](./hw03_vae/) |
| GAN, conditional GAN, modifications and Progressive GAN | [04_gan.ipynb](./04_gan.ipynb) | [hw04_gan/](./hw04_gan/) |

An optional separate [02_autoencoder_fast.ipynb](./02_autoencoder_fast.ipynb) provides a smaller GPU-oriented Autoencoder experiment. The four original notebooks are unchanged by this addition.

The separate [03_vae_fast.ipynb](./03_vae_fast.ipynb) similarly provides an optimized VAE, flow-VAE and beta-VAE workflow. It works with the existing Drive source ZIP and leaves the original VAE notebook unchanged.

For RealNVP, use the separate [01_realnvp_fast.ipynb](./01_realnvp_fast.ipynb). Its embedded runner also works with the existing ZIP and leaves the original implementation/notebook unchanged.

The separate [04_gan_fast.ipynb](./04_gan_fast.ipynb) completes the set of optional fast notebooks, covering the core GAN comparisons and a reduced Progressive GAN bonus.

### Revised fast GAN (v2)

[04_gan_fast.ipynb](./04_gan_fast.ipynb) embeds its revised models, training and diagnostics, so an existing Drive source ZIP is sufficient. Start a fresh GPU runtime and Run all; previous fast-v1 checkpoints have a different architecture. Full training runs eight models for 25 epochs with width 48, latent size 96 and FP32 cached inputs. The optional progressive CIFAR bonus runs 10,000 updates with channels `(128,128,64,32)`. This raises the training budget deliberately; it is not a prediction of generation quality. Disable `RUN_PROGRESSIVE_BONUS` to run the core experiments first.

The revised generator uses GroupNorm and resize-convolution; D uses spectral normalization, within-class minibatch deviation and conditional label projection. Feature matching compares class means. Every model saves `fresh_samples.png` and `diversity_diagnostics.json`, including per-class pixel distances to expose repeated class prototypes. Pixel diversity is not semantic accuracy or perceptual quality. Implementation snapshots are included in the exported results. Results and automatic ZIP export retain the existing timestamped Drive locations.

The original GAN modules/notebook are unchanged. The separate fast modules are [fast_models.py](./hw04_gan/fast_models.py), [fast_training.py](./hw04_gan/fast_training.py) and [fast_diagnostics.py](./hw04_gan/fast_diagnostics.py). After editing those files, refresh the embedded notebook code with `python scripts/embed_fast_gan.py`.

### RealNVP fast pipeline with a larger training budget

The current [01_realnvp_fast.ipynb](./01_realnvp_fast.ipynb) revision responds to the first reduced-budget run: width-32/48 models at 15 epochs learned likelihood but generated fragmented digits and noisy clothes. It now trains **one width-64 model per dataset for 40 epochs: two models / 80 epochs total**, with three coupling layers of each mask type per stage, two residual blocks per conditioner and two scales. Batch size 128 restores the original baseline's number of optimization updates. Adam starts at 0.0005 with a 40-epoch cosine schedule. The earlier saved small-model runs provide the architecture/budget comparison.

The optimized uint8 cache, batched dequantization, logit path and device-side epoch metric accumulation are retained. Both the complete logit Jacobian and 8-bit bin correction remain, with FP32 throughout. Full mode requires CUDA by default (`ALLOW_CPU_FULL = True` permits deliberate CPU use). Original model modules and the Drive source ZIP remain compatible.

Expect a longer run than the earlier 13-minute reduced sweep. Increased capacity/training may improve samples but does not guarantee it. Fixed-seed generations are saved after epoch 1, every five epochs and at the end; Colab displays these during training unless `SHOW_TRAINING_SAMPLES = False`. The final temperature-1 grid samples the actual prior; temperatures 0.5/0.7 are additional altered sampling distributions and do not change reported BPD. Inspect generation quality alongside validation likelihood.

Each invocation starts from scratch in a new folder under `MyDrive/CV-1-results/hw01_realnvp_fast/` or `outputs/hw01_realnvp_fast/` locally. Automatic resumption is not implemented. The validation-best epoch is restored and tested with four dequantization draws. Grids, curves, configurations, best/last checkpoints and ZIP export remain available. Use the same Drive ZIP, open the updated notebook, select T4 and choose Run all. Validate locally with `python scripts/validate_notebooks.py --notebooks 01_realnvp_fast.ipynb`. Revised GPU timing and generation quality still need measurement.

### Faster Autoencoder option

The fast notebook uses the existing source ZIP and embeds its optimized training implementation in its own cells. In Colab, keep `CV-1-source.zip` in the root of My Drive, open this new notebook, select a GPU and choose Run all. No replacement ZIP or additional package is required.

Its full profile trains both complete datasets with latent sizes 2, 16 and 64 for 10 epochs each: 60 epochs total, compared with 300 in the original notebook. This smaller training budget is not a claim of equal reconstruction quality or convergence. Inspect validation curves before deciding whether to extend it.

Images are converted to float tensors once, optionally cached on GPU (about 220 MB), and batched with tensor indexing. Training metrics stay on the device until each epoch ends. Training, validation and test use FP32 by default. AMP is an explicit opt-in after checking numerical stability. The learning rate is 0.0003, and the output layer starts near the training pixel mean to avoid sigmoid saturation. A validation-only check rejects nearly all-black failed reconstructions. cuDNN benchmarking favors speed over exact repeatability. CPU smoke disables CUDA features automatically. The same official train/validation/test split is retained, with no full-profile dataset subsampling.

Results go to `MyDrive/CV-1-results/hw02_autoencoder_fast/` in Colab and to `outputs/hw02_autoencoder_fast/` locally. Checkpoints, plots, configurations, comparisons and ZIP export are retained. GPU speedup has not been benchmarked locally.

### Faster VAE option

Open [03_vae_fast.ipynb](./03_vae_fast.ipynb) in Colab with the same root-of-My-Drive source ZIP, select a GPU and choose Run all. Full mode explicitly refuses CPU fallback by default, including CPU-only PyTorch installations. `ALLOW_CPU_FULL = True` permits deliberate CPU use. Smoke remains offline and CPU-compatible.

The full profile keeps all official data and the original convolutional models: 10 epochs, batch size 256, learning rate 0.0003, latent size 16 and four posterior RealNVP layers for flow-VAE. Ordinary VAE and flow-VAE run on both datasets (four models). Beta-VAE bonus runs at beta 0.5 and 4 reuse the beta-1 ordinary VAE baselines, giving three beta values on each dataset without retraining beta 1. The enabled bonus means **eight models / 80 epochs total**; `RUN_BETA = False` reduces this to four models / 40 epochs. This short budget does not guarantee convergence or disentanglement.

FP32 is the default throughout. Training pixels are converted once and dynamically binarized in tensor batches. Held-out binary observations exactly match the original per-index protocol. Data are optionally cached on GPU and reused between variants; metric sums remain on-device until the end of each epoch/evaluation. Validation uses one posterior draw per image and test uses five vectorized draws. These metrics estimate ELBO, not exact likelihood or classification accuracy. Checkpoint selection uses unweighted negative ELBO for all beta values, and weighted beta objectives are recorded separately.

Each invocation has a timestamped result folder under `MyDrive/CV-1-results/hw03_vae_fast/` or `outputs/hw03_vae_fast/` locally. Saved evidence includes reconstruction/generation grids, binary samples, latent traversals, ELBO/reconstruction/KL curves, configurations, best/last checkpoints, core/bonus comparisons and a result ZIP. This version trains from scratch; automatic checkpoint resumption is not implemented. Inspect grids and KL alongside the bounds: the black/white output check does not detect all forms of posterior collapse or low sample diversity.

Validate it with `python scripts/validate_notebooks.py --notebooks 03_vae_fast.ipynb`. CPU tests and short real-MNIST diagnostics passed; full GPU generation quality and speedup remain to be measured.

Validate this optional notebook with:

```powershell
.\.venv\Scripts\python.exe scripts/validate_notebooks.py --notebooks 02_autoencoder_fast.ipynb
```

**Current status:** RealNVP, Autoencoder, VAE/flow-VAE, GAN and the Progressive GAN/CIFAR-10 bonus are implemented, with independent homework pipelines and CPU tests. Local notebooks default to synthetic smoke experiments; Colab defaults to full training with Drive persistence. Full training and generation-quality comparisons on MNIST, Fashion-MNIST and CIFAR-10 remain pending. Beta-VAE experiments are also supported.

Each homework owns its model, data, training, plotting and testing code. Duplication is intentional at this stage so the four parts can be developed independently.

## Local setup

Open this folder in VS Code. Create a virtual environment and install the package (PowerShell example):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[notebook,test]"
```

Select this environment as the notebook kernel. Leave `REPO_URL` empty in the setup cell: the project is located by checking the current directory and its parents. Set `PROJECT_DIR` explicitly if the kernel starts in another working directory.

Import modules directly, for example:

```python
from hw01_realnvp.model import RealNVP, RealNVPConfig
from hw02_autoencoder.model import Autoencoder
from hw03_vae.models import VAE, ModelConfig
from hw04_gan.models import Generator, Discriminator
```

Model architectures and training loops live in the corresponding homework folder. The notebooks contain experiment settings, function calls, plots and explanations.

## Experiment profiles

- `smoke` is the local default in every notebook: small independent synthetic datasets, reduced model sizes and short training. It checks execution and artefact creation without downloading datasets. Its images and metrics are not evidence of MNIST generation quality.
- `full` is the Colab default and runs the actual homework experiments on MNIST and Fashion-MNIST. Select it in the notebook configuration before running the training cells, preferably with a GPU.
- The Autoencoder and GAN notebooks also provide a `quick` profile for a reduced real-data run.
- VAE exposes an optional `RUN_BETA` setting for additional beta-VAE runs and latent traversals.
- The GAN notebook has independent `RUN_CORE_EXPERIMENTS` and `RUN_PROGRESSIVE_BONUS` toggles. To run only the bonus, disable the core experiments and enable the progressive section. Its smoke profile uses synthetic RGB data; quick/full profiles train on real CIFAR-10.

All notebooks accept `CV1_PROFILE` as an environment override. `CV1_OUTPUT_ROOT` redirects outputs to `<root>/<homework>/`. Set `CV1_INSTALL_DEPENDENCIES=0` only when dependencies are already installed; this skips the initial package installation.

The final cell in each notebook exports results to ZIP. `CV1_EXPORT_DIR` overrides its destination, `CV1_DOWNLOAD_RESULTS=0` disables the Colab browser download, and `CV1_EXPORT_RESULTS=0` skips the export entirely. Each notebook contains its own export implementation.

### Progressive GAN bonus

The [bonus implementation](./hw04_gan/progressive_training.py) trains one generator/critic pair through 4, 8, 16 and 32 pixel RGB stages. New blocks fade in before stabilization. It includes equalized learning rates, pixel normalization, minibatch standard deviation, WGAN-GP, stage-aware resumable checkpoints and fixed-latent resolution-evolution grids.

Run the bonus independently of the MNIST experiment matrix:

```powershell
.\.venv\Scripts\python.exe -m hw04_gan.progressive_experiments --profile smoke --device cpu
```

Use `--profile quick` for a small real CIFAR-10 debugging run, or `--profile full --device cuda` for the full schedule on a GPU. The [CIFAR data configuration](./hw04_gan/progressive_data.py) also accepts an explicit archive mirror URL; downloaded archives are checked against torchvision's official checksum. See the [GAN report](./reports/04_gan.md) for method details, artefacts and interpretation limits.

## Validation

See [VALIDATION.md](./VALIDATION.md) for the recorded local results, coverage and limits of the checks.

Using the environment installed above, run the package tests and execute all four notebooks in fresh Jupyter kernels:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe scripts/validate_notebooks.py
```

The tests cover numerical flow Jacobians and inversion, likelihood/ELBO reductions, held-out data splits, gradients, actual short training, checkpoint loading and saved plots. GAN tests additionally cover conditional labels, separate generator/discriminator updates, patch losses, feature matching and training resumption.

Additional integration tests exercise all four pipelines on cached official MNIST and Fashion-MNIST batches, and the progressive RGB model at every resolution on CIFAR-10. They never download data and are skipped when the relevant caches are absent.

The [notebook validator](./scripts/validate_notebooks.py) forces the offline smoke profile and disables dependency installation. It uses the calling Python interpreter for each kernel and saves executed notebooks, their artefacts and a JSON execution report under `outputs/notebook_validation/`. To check one notebook, add `--notebooks 01_realnvp.ipynb` (or another root notebook name). These checks validate implementation and execution; full real-data experiments are needed to assess image quality.

## Google Colab

### Ready to run from Google Drive

1. Upload `CV-1-source.zip` to the **root of My Drive**, with that exact filename.
2. Upload the four updated root notebooks to Drive as separate `.ipynb` files. Open the one you want with Google Colaboratory.
3. Select a GPU runtime, then choose **Runtime > Run all**. Approve the Google Drive access prompt.

No extra setup cell is needed. The first code cell mounts Drive when needed, reads `/content/drive/MyDrive/CV-1-source.zip`, extracts the project to `/content/CV-1`, makes the homework modules importable and installs the package dependencies. Dataset downloads happen automatically when training starts. You can keep your previously uploaded source ZIP for this notebook-only setup update: the model and training modules are unchanged.

Colab selects `PROFILE = "full"` and persistent result storage automatically. For a short setup check, change the `PROFILE` setting to `"smoke"` before running the cells. Local execution continues to default to offline smoke experiments and local outputs. An explicit `CV1_OUTPUT_ROOT` overrides the default Drive output selection.

The four notebooks run independently; run one at a time. No notebook needs another notebook's checkpoints or outputs. The GAN notebook has separate core/bonus toggles described above.

After a runtime reset, run the setup again to restore the local code and packages from Drive. Within an existing runtime, setup reuses the extracted checkout. If you replace the source ZIP with changed Python code, start a fresh runtime to load the replacement. Uploaded notebooks do not automatically update when the ZIP changes; upload the updated `.ipynb` files separately.

### Optional setup settings

- `DRIVE_ZIP`: change this only if the archive has another filename or lives in a Drive subfolder.
- `PROJECT_DIR`: point to an already extracted project instead.
- `REPO_URL`: optionally clone the project from GitHub when a local checkout is absent. Opening a GitHub notebook alone does not fetch its Python modules.
- `SAVE_TO_DRIVE`: defaults to enabled in Colab, disabled locally. Drive authorization is requested when needed.

Colab's runtime disk is temporary; your notebook, source ZIP and results stored in Drive persist independently of that runtime. See the [official Colab FAQ](https://research.google.com/colaboratory/faq.html).

To rebuild the clean source bundle after changing the project, run the [source packager](./scripts/package_project.py):

```powershell
.\.venv\Scripts\python.exe scripts/package_project.py
```

It creates `exports/CV-1-source.zip` with the `CV-1/` project folder inside, excluding datasets, environments and training outputs.

### Where results are saved

The local paths below are relative to the extracted/cloned project. In Colab, results default to `MyDrive/CV-1-results/<homework>/`. The configuration cell prints the exact absolute path for every run.

| Notebook | Default output location | Default ZIP selection |
| --- | --- | --- |
| RealNVP | `hw01_realnvp/outputs/<profile_timestamp>/` | Current run |
| Autoencoder | `hw02_autoencoder/outputs/<timestamp>/` | Current latent-size sweep |
| VAE | `hw03_vae/outputs/` | Homework output folder, including its saved variants/runs |
| GAN and Progressive GAN | `outputs/hw04_gan/` | Homework output folder, including core/bonus outputs |

Outputs include `.pt` checkpoints, JSON/CSV configurations and metrics, and PNG plots/generated grids. For VAE and GAN, set `RESULTS_TO_EXPORT` in the last cell to a specific run folder if you only want that run.

Persistent storage is already enabled by default in Colab (`SAVE_TO_DRIVE`); leave it enabled **before running the output configuration and training cells**. Results then go to `MyDrive/CV-1-results/<homework>/`, including checkpoints written during training. Dataset caches remain on the runtime disk.

### Automatic ZIP export and download

The last cell of every notebook creates a timestamped ZIP under `MyDrive/CV-1-results/exports/` in Colab (or the project's `exports/` folder locally) and calls Colab's browser-download API. Locally, it creates the same ZIP and prints its path. You can also run this cell manually to export partial results after an interrupted training cell, as long as the runtime and configured results folder still exist.

The ZIP contains:

- `results/`: all selected experiment files, preserving subfolders;
- `export_manifest.json`: file list/sizes, profile, export time, Python and package versions.

Set `INCLUDE_CHECKPOINTS = False` for a smaller plots-and-metrics archive, or `DOWNLOAD_ZIP = False` to keep the ZIP without starting a download. Datasets and source files are separate from the results archive. Save your edited notebook using File > Download > Download .ipynb if you also want its current cell edits and displayed outputs.

ZIP export happens after training reaches the final cell. For long runs, use Drive persistence as well: a final export cannot recover files from a runtime that has already been deleted. Source: [Colab runtime/file persistence](https://research.google.com/colaboratory/faq.html) and the [official download implementation](https://github.com/googlecolab/colabtools/blob/main/google/colab/files.py).

## Data, outputs and reports

- Every homework folder contains its own data, model, training and plotting code.
- `data/` is the shared dataset cache, created at runtime and excluded from Git.
- Output locations are listed in the Colab table above. They are created at runtime and excluded from Git.
- `exports/` contains ZIP bundles and is excluded from Git.
- Completed reports are collected in [reports/](./reports/README.md), with one numbered Markdown file per part.
- Final-run figures and metrics are already extracted into each homework's `results/final/` directory and linked from the reports. Historical smoke/debug figures remain separate in `figures/`; the final reports use the completed real-data results.
- The VAE report should include or link to the Autoencoder results, as they belong to the same original homework.

Dependencies are not pinned to exact versions yet. Before the final experiments, record environment versions alongside each run configuration for reproducibility.
