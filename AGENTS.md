# HELIOS agent guide

This repository contains the WACV HELIOS code for generalized category discovery on AID, NWPU-RESISC45, and RSSDIVCS. Read `README.md` before running commands.

- Work from the repository root. Training uses `python -m train.train_helios` via `scripts/train.sh`. Inference uses `scripts/eval.sh`.
- Configure paths with `HELIOS_DATA_ROOT`, `HELIOS_AID_ROOT`, `HELIOS_NWPU_ROOT`, `HELIOS_RSSDIVCS_ROOT`, `HELIOS_DINO_WEIGHTS`, `HELIOS_DINOV2_WEIGHTS`, and `HELIOS_OUTPUT_ROOT`. Do not put personal paths in source files.
- Preserve ImageFolder names and ordering. RSSDIVCS has an additional `images/` level. The seed-1 class partition is reconstructed from Section F. Known IDs are remapped first. The image holdout uses `--seed`.
- Match the training dataset, seed, labelled proportion and DINO version at evaluation. Busemann inference defaults to the unlabelled pool. Use `--eval_split test` for the 20% holdout. CSV predictions contain raw cluster IDs.
- Training needs DINO weights and a positive even batch size. Default inference requires matching backbone, projection and prototype files in one folder. Use `--eval_method kmeans` for earlier backbone-only checkpoints.
- The paper figures and project page are in `docs/`. Keep the paper citation and HypCD acknowledgement in sync with the README.
- Keep datasets, pretrained weights, checkpoints, logs, and local research notes out of commits. The root `.gitignore` covers standard locations and checkpoint extensions.
- Respect the user's execution limits. Distinguish published results from measurements made with this release.
