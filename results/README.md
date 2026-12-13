# Completed experiment results

These are the four completed real-data runs used in the final reports. The archive filenames were shortened and moved into one folder; **archive contents, checkpoints and internal export paths were not changed**. No training was repeated to prepare the reports.

| Part | Report | Browse plots and metrics | Full archive, including checkpoints |
| --- | --- | --- | --- |
| 01 — RealNVP | [Report](../reports/01_realnvp.md) | [Artefacts](../hw01_realnvp/results/final/README.md) | [01_realnvp_full_2026-12-11.zip](./archives/01_realnvp_full_2026-12-11.zip) |
| 02 — Autoencoder compression | [Report](../reports/02_autoencoder.md) | [Artefacts](../hw02_autoencoder/results/final/README.md) | [02_autoencoder_full_2026-12-11.zip](./archives/02_autoencoder_full_2026-12-11.zip) |
| 03 — VAE, flow-VAE and β-VAE | [Report](../reports/03_vae.md) | [Artefacts](../hw03_vae/results/final/README.md) | [03_vae_full_2026-12-11.zip](./archives/03_vae_full_2026-12-11.zip) |
| 04 — GAN variants and Progressive GAN | [Report](../reports/04_gan.md) | [Artefacts](../hw04_gan/results/final/README.md) | [04_gan_full_2026-12-11.zip](./archives/04_gan_full_2026-12-11.zip) |

The original assignment has three homework submissions: parts 02 and 03 belong together. Four reports match the four working notebooks. Reports are collected in the top-level [reports folder](../reports/README.md) with numbered topic filenames.

## Original names and provenance

| Part | Original exported filename |
| --- | --- |
| 01 | `hw01_realnvp_fast_full_20261211T212002_396634Z.zip` |
| 02 | `hw02_autoencoder_fast_full_20261211T190810_387497Z.zip` |
| 03 | `hw03_vae_fast_full_20261211T193932_823559Z.zip` |
| 04 | `hw04_gan_fast_full_20261211T215149_121020Z.zip` |

[index.json](./index.json) records original/new names, original export times, byte sizes, SHA-256 hashes and every extracted artefact. Renaming preserved each archive's SHA-256. ZIP CRC checks and original manifest file counts/sizes were also verified. Internal manifests retain their original Google Drive paths as provenance; those absolute runtime paths are not local prerequisites.

Readable PNG/JSON/CSV copies live in each homework's `results/final/` directory and are linked from its inventory. Checkpoints stay inside the archives to avoid duplicating model weights. The GAN archive also preserves the implementation snapshots associated with its revised architecture. Other run configurations and checkpoint metadata are retained in their archives.

## Viewing and retaining the work

Reports, existing curves and sample grids can be viewed without running Python, mounting Drive or training again. Keep the archives to retain trained weights. New generation/reconstruction requires extracting a checkpoint and loading it with the matching model implementation; older GAN v1 and final GAN v2 architectures are different. The accompanying fast notebooks are the entry points corresponding to these runs. The current training notebooks do not automatically become read-only result viewers by opening these reports.

All report images and numerical tables originate from the supplied archives. They were not regenerated or enhanced for presentation. Single-seed results and qualitative visual assessments are identified as such; none of these reports claims measured classification accuracy, FID or proven disentanglement. AI tools assisted code, validation and report drafting. The reports should be read and checked by the student before submission.
