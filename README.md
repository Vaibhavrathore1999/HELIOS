# HELIOS: Hyperbolic Generalized Category Discovery for Remote Sensing

**Accepted at WACV** · [Paper PDF](https://arxiv.org/pdf/2612.00689) · [arXiv](https://arxiv.org/abs/2612.00689) · [Project page](https://vaibhavrathore1999.github.io/HELIOS/) · [Citation](#citation)

Sadia Hussain* · Vaibhav Rathore* · Divyam Gupta · Saurabh Prasad · Aleksandra Pizurica · Biplab Banerjee

\* Equal contribution

HELIOS learns to recognize labelled aerial scene categories and discover new ones from unlabelled examples. It uses a DINO vision transformer, a Poincaré ball with a learned curvature at each level of the scene hierarchy, and an evidential head that reduces the influence of uncertain pairs.

![HELIOS architecture from Figure 3 of the paper](docs/framework.png)

This release adapts the later training implementation to the equations and settings in the paper. The paper reports the benchmark results. The revised implementation has not been verified against those numbers.

## Setup

Use Python 3.10 or newer. Install a PyTorch and torchvision pair compatible with your GPU, then run:

```bash
pip install -r requirements.txt
```

Download the ViT-Base DINO checkpoint from the [official DINO project](https://github.com/facebookresearch/dino). For DINOv2 runs, obtain the compatible ViT-Base checkpoint from [DINOv2](https://github.com/facebookresearch/dinov2). Set the corresponding environment variable to the checkpoint file. Training needs pretrained weights; evaluation with a trained HELIOS checkpoint does not.

```bash
export HELIOS_DINO_WEIGHTS=/path/to/dino_vitbase16_pretrain.pth
export HELIOS_DATA_ROOT=/path/to/datasets
```

Place datasets in ImageFolder layout, with one directory per class. Set `HELIOS_DATA_ROOT` for all three or override individual locations:

| Dataset | Default location under `HELIOS_DATA_ROOT` | Override |
| --- | --- | --- |
| AID | `AID/<class>/*.jpg` | `HELIOS_AID_ROOT` |
| NWPU-RESISC45 | `NWPU-RESISC45/<class>/*.jpg` | `HELIOS_NWPU_ROOT` |
| RSSDIVCS | `RSSDIVCS/images/<class>/*.jpg` | `HELIOS_RSSDIVCS_ROOT` |

The loaders reserve 20% of each class for testing and label 50% of the remaining known-class images. The rest form the unlabelled discovery pool. You supply the datasets and weights.

| Dataset | Known | Novel | Hierarchy levels |
| --- | ---: | ---: | ---: |
| AID | 15 | 15 | 4 |
| NWPU-RESISC45 | 25 | 20 | 5 |
| RSSDIVCS | 35 | 34 or 35 | 6 |

**Split reconstruction.** Section F specifies class seed 1. The release uses NumPy `RandomState(1).permutation` on the sorted ImageFolder classes, then maps known IDs first. The original list of class names was unavailable, so exact membership may differ. The image holdout uses `--seed` (default 1). The labelled subset uses the original loader's fixed seed 0. Table 3 lists 69 RSSDIVCS classes. The loader also accepts the 70-folder distribution and uses all its classes.

## Train

From the repository root:

```bash
bash scripts/train.sh aid --device cuda:0 --gpu_clustering False
bash scripts/train.sh nwpu --device cuda:0 --gpu_clustering False
bash scripts/train.sh rssdivcs --device cuda:0 --gpu_clustering False
```

Training uses ViT-B/16 with the last two blocks unfrozen, a 64-dimensional projection, 200 epochs of SGD, and batches of 128 split equally between the two pools. The hyperbolic loss weight rises to 1.0 over training. Curvatures start at 0.05 and feature clipping is disabled. Extra arguments go to `python -m train.train_helios`. For DINOv2 use `--dino v2` and the ViT-B/14 weights with four register tokens.

Runs go to `outputs/HELIOS_<dataset>/log/<run>/` or the directory configured with `HELIOS_OUTPUT_ROOT`. The `checkpoints/` folder contains the final backbone (`model.pt`) and the snapshot with the highest known-class K-Means accuracy on the test split (`model_best.pt`). This selection criterion comes from the research code and uses test labels. Use the final snapshot for evaluation independent of that selection. Each snapshot includes separate projection, prototype, evidence and curvature files.

## Evaluate a checkpoint

```bash
bash scripts/eval.sh aid /path/to/model.pt --device cuda:0 --predictions clusters.csv
bash scripts/eval.sh aid /path/to/model.pt --eval_split test
```

The default split is the unlabelled training pool. The first command assigns each image to its closest ideal prototype by Busemann distance (Eq. 10). It writes relative paths and cluster IDs to CSV. The second command evaluates the disjoint test split. Match the training dataset, class folders, `--seed`, `--prop_train_labels` and `--dino`.

Keep `model.pt`, `model_proj_head.pt` and `model_prototypes.pt` together. For the best snapshot use the corresponding three `_best.pt` files. Cluster IDs are local to the snapshot.

For scoring, Hungarian matching on labelled training examples fixes the known-class mapping (Section 4.7). Novel classes have no labelled examples. To compute accuracy, the evaluator matches the remaining cluster IDs to novel labels on the scored split. This scoring convention leaves the exported cluster IDs unchanged.

Older backbone-only checkpoints support the separate K-Means diagnostic. It fits clusters on the selected split and requires the original class and image partitions for comparable scores.

```bash
bash scripts/eval.sh aid /path/to/model_best.pt --eval_method kmeans --eval_split test
```

## Pretrained checkpoints

The checkpoints currently available with this project are earlier backbone-only runs. They can be evaluated with the K-Means diagnostic above. They do not contain the prototype metadata needed for the default Busemann inference path. Label these as legacy K-Means checkpoints when sharing them.

Suggested Drive filenames:

| Drive filename | Local source |
| --- | --- |
| `HELIOS_AID_seed1_legacy_kmeans_best_2026-06-11.pt` | AID `best_11June/model_best.pt` |
| `HELIOS_AID_seed1_legacy_kmeans_best_2026-06-08.pt` | AID `best_08June/model_best.pt` |
| `HELIOS_NWPU_seed1_legacy_kmeans_best_2026-06-11.pt` | NWPU `best_11June/model_best.pt` |
| `HELIOS_RSSDIVCS_seed1_legacy_kmeans_best_2026-06-11.pt` | RSSDIVCS `best_11June/model_best.pt` |

Each file is about 343 MB. Do not rename them to imply that they contain Busemann prototypes or reproduce a particular paper score. The files are hosted in the public [Hugging Face checkpoint repository](https://huggingface.co/vaibhaviitb1999/HELIOS-checkpoints). Keep them out of Git and GitHub Releases.

| Checkpoint | Download |
| --- | --- |
| AID, June 11 | [Download](https://huggingface.co/vaibhaviitb1999/HELIOS-checkpoints/resolve/main/HELIOS_AID_seed1_legacy_kmeans_best_2026-06-11.pt) |
| AID, June 8 | [Download](https://huggingface.co/vaibhaviitb1999/HELIOS-checkpoints/resolve/main/HELIOS_AID_seed1_legacy_kmeans_best_2026-06-08.pt) |
| NWPU, June 11 | [Download](https://huggingface.co/vaibhaviitb1999/HELIOS-checkpoints/resolve/main/HELIOS_NWPU_seed1_legacy_kmeans_best_2026-06-11.pt) |
| RSSDIVCS, June 11 | [Download](https://huggingface.co/vaibhaviitb1999/HELIOS-checkpoints/resolve/main/HELIOS_RSSDIVCS_seed1_legacy_kmeans_best_2026-06-11.pt) |

Download a checkpoint and evaluate it with the legacy K-Means path, for example:

```bash
bash scripts/eval.sh aid /path/to/HELIOS_AID_seed1_legacy_kmeans_best_2026-06-11.pt \
  --eval_method kmeans --eval_split test --dino v1
```

This diagnostic requires the matching dataset and class order. The released file provides backbone weights only. A new checkpoint trained with the current code will include projection and prototype companions and can use Busemann inference.

## Citation

```bibtex
@misc{hussain2026helios,
  title={HELIOS: Hyperbolic Generalized Category Discovery for Remote Sensing},
  author={Sadia Hussain and Vaibhav Rathore and Divyam Gupta and Saurabh Prasad and Aleksandra Pizurica and Biplab Banerjee},
  year={2026},
  eprint={2612.00689},
  archivePrefix={arXiv}
}
```

## Acknowledgement

HELIOS builds on the [HypCD codebase](https://github.com/Visual-AI/HypCD) by Yuanpei Liu, Zhenqi He, and Kai Han. We thank the HypCD authors for releasing their implementation. This repository retains their MIT copyright notice in `LICENSE`. Please also cite their CVPR 2025 paper when using this code:

```bibtex
@inproceedings{liu2025hyperbolic,
  title={Hyperbolic Category Discovery},
  author={Liu, Yuanpei and He, Zhenqi and Han, Kai},
  booktitle={CVPR},
  year={2025}
}
```
