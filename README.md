# Uncertainty-Aware Hyperbolic Category Discovery for Remote Sensing

This repository contains our current method for semi-supervised/generalized category discovery on remote-sensing datasets. The implementation extends a HypSelEx-style hyperbolic contrastive framework with three main components:

- **Busemann ideal-boundary prototypes**: cluster prototypes are normalized toward the Poincare-ball boundary and used through a Busemann-style distance, encouraging class directions to expand toward infinity instead of crowding near finite centroids.
- **Evidential Dirichlet uncertainty**: an evidential head predicts Dirichlet evidence from ViT/DINO features. Pairwise certainty gates the label-smoothing/confusion matrix so uncertain remote-sensing patches have less influence on the hierarchy.
- **Depth-adaptive curvature**: each hierarchy level receives a learnable curvature value, regularized by a volume-matching loss so deeper levels can use geometry appropriate to their branching structure.

The main training logic is in `train/train_Ours.py`. The direct-run scripts are `scripts/train_Ours.cmd` and `scripts/eval_Ours.cmd`; they are intended for normal `bash`/`nohup` execution, not SLURM.

## Method Overview

The model starts from a DINO or DINOv2 ViT backbone and learns a projection into a Poincare ball. During training, it repeatedly extracts hierarchical prototypes from labeled and unlabeled data, builds pseudo-labels at multiple hierarchy levels, and optimizes a mixture of supervised contrastive, unsupervised contrastive, hyperbolic, angular, uncertainty, and curvature losses.

At a high level:

1. A ViT backbone extracts image features.
2. A projection head maps features into a hyperbolic representation.
3. Semi-supervised K-Means builds hierarchical cluster assignments.
4. Cluster prototypes are normalized as ideal boundary directions.
5. Busemann distance pulls samples toward their boundary prototype directions.
6. Evidential uncertainty gates the pairwise confusion factor used for label smoothing.
7. Adaptive curvature supplies level-specific curvature for contrastive distances.

## Supported Datasets

The current experiments focus on remote-sensing datasets:

- `aid`
- `rssdivcs`
- `nwpu`

The code still supports several original category-discovery datasets through the data loaders, such as `cub`, `aircraft`, `cifar10`, `cifar100`, `scars`, and `herbarium_19`, but the current method and scripts are tuned primarily for remote-sensing experiments.

Set dataset paths, pretrained checkpoints, and output roots in `config.py`.

## Environment

Create and activate an environment, then install the repository requirements:

```bash
conda create --name ours python=3.8
conda activate ours
pip install -r requirements.txt
```

Install `kmeans_pytorch` if it is not already available:

```bash
git clone https://github.com/subhadarship/kmeans_pytorch
cd kmeans_pytorch
pip install --editable .
```

Download DINO/DINOv2 pretrained weights and update the paths in `config.py`:

- `dino_pretrain_path`
- `dinov2_pretrain_path`
- `exp_root`
- dataset root paths

## Training

The training script accepts seven positional arguments, followed by optional Python flags:

```bash
bash scripts/train_Ours.cmd <dataset> <dino> <unsupervised_smoothing> <hyper_max_weight> <c> <cr> <device> [extra_flags]
```

Argument meanings:

- `dataset`: remote-sensing dataset name, e.g. `aid`, `rssdivcs`, `nwpu`.
- `dino`: backbone version, usually `v1` or `v2`.
- `unsupervised_smoothing`: smoothing strength for unsupervised contrastive targets.
- `hyper_max_weight`: maximum weight assigned to the hyperbolic-distance loss.
- `c`: base Poincare curvature.
- `cr`: Poincare clipping radius passed to `ToPoincare` when nonzero.
- `device`: GPU device, e.g. `cuda:0`, `cuda:1`, or simply `0`.
- `extra_flags`: any additional arguments accepted by `train/train_Ours.py`.

Example direct runs:

```bash
bash scripts/train_Ours.cmd aid v1 1.0 0.5 0.05 1.0 cuda:0 --gpu_clustering False
bash scripts/train_Ours.cmd rssdivcs v1 1.0 0.5 0.05 1.0 cuda:1 --gpu_clustering False
bash scripts/train_Ours.cmd nwpu v1 1.0 0.5 0.05 1.0 cuda:2 --gpu_clustering False
```

Example background runs:

```bash
mkdir -p logs
nohup bash scripts/train_Ours.cmd aid v1 1.0 0.5 0.05 1.0 cuda:0 --gpu_clustering False > logs/nohup_aid_cuda_0.log 2>&1 &
nohup bash scripts/train_Ours.cmd rssdivcs v1 1.0 0.5 0.05 1.0 cuda:1 --gpu_clustering False > logs/nohup_rssdivcs_cuda_1.log 2>&1 &
nohup bash scripts/train_Ours.cmd nwpu v1 1.0 0.5 0.05 1.0 cuda:2 --gpu_clustering False > logs/nohup_nwpu_cuda_2.log 2>&1 &
```

The script currently sets:

- `--batch_size 128`
- `--epochs 200`
- `--grad_from_block 10`
- `--sup_con_weight 0.35`
- `--mlp_out_dim 32`
- `--c_reg_weight 0.01`
- `--evidence_reg_weight 0.1`
- `--max_hierarchy_levels 5`

You can override many training options by appending extra flags after the device argument.

## Evaluation

Use `scripts/eval_Ours.cmd` with a dataset name, DINO version, and checkpoint path:

```bash
bash scripts/eval_Ours.cmd <dataset> <dino> <eval_model_path>
```

Example:

```bash
bash scripts/eval_Ours.cmd aid v1 "/home/sadia/Ours/dev_outputs/HypSelEx_aid/log/<run>/checkpoints/model_best.pt"
```

The evaluation script calls `train/train_Ours.py` with `--eval_only` and `--eval_model_path`. If you need a different GPU, update the `--device` value inside `scripts/eval_Ours.cmd`.

## Important Hyper-Parameters

The most important parameters to tune are:

- `--c`: base hyperbolic curvature.
- `--cr`: clipping radius inside the Poincare ball.
- `--hyper_max_weight`: maximum hyperbolic-loss weight.
- `--unsupervised_smoothing`: strength of confusion-factor label smoothing.
- `--sup_con_weight`: supervised contrastive loss weight.
- `--c_reg_weight`: volume-matching regularization for adaptive curvature.
- `--evidence_reg_weight`: Dirichlet KL regularization for evidential uncertainty.
- `--max_hierarchy_levels`: number of learnable hierarchy curvatures.
- `--gpu_clustering`: whether to use GPU K-Means.
- `--kmeans_iter_limit`: maximum K-Means iterations.

See `To-do.md` for the full hyper-parameter guide and paper-grade ablation plan.

## Outputs

Training logs are written to `logs/`, for example:

```text
logs/ours_dinov1_aid_us1.0_hmw0.5_c0.05_cr1.0_cuda_0.txt
logs/nohup_aid_cuda_0.log
```

Experiment outputs and checkpoints are saved under `exp_root`, typically:

```text
dev_outputs/HypSelEx_<dataset>/log/<timestamp>/checkpoints/
```

Common checkpoint files include:

- `model.pt`
- `model_best.pt`
- `model_proj_head.pt`
- `model_proj_head_best.pt`

## Recommended Ablations

For a strong research paper, compare the full method against:

- original HypSelEx-style baseline,
- Busemann prototypes only,
- evidential uncertainty only,
- depth-adaptive curvature only,
- Busemann + evidential uncertainty,
- Busemann + adaptive curvature,
- evidential uncertainty + adaptive curvature,
- full method.

Also report sensitivity to `--c`, `--hyper_max_weight`, `--unsupervised_smoothing`, `--c_reg_weight`, and `--evidence_reg_weight`, preferably across at least three random seeds.

## Troubleshooting

- If K-Means produces `center_shift=nan`, use `--gpu_clustering False`.
- If training becomes unstable, reduce `--lr`, reduce `--hyper_max_weight`, or increase numerical regularization carefully.
- If GPU memory is high, reduce `--batch_size` or `--mlp_out_dim`.
- If running on a non-default GPU, pass the target device to `scripts/train_Ours.cmd`, e.g. `cuda:2`.

## Acknowledgement

This codebase builds on hyperbolic category discovery and generalized category discovery code. The current repository is adapted for remote-sensing category discovery with uncertainty-aware Busemann learning and depth-adaptive hyperbolic geometry.