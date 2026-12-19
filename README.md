# HELIOS: Hyperbolic Generalized Category Discovery for Remote Sensing

**WACV 2027** · [Paper](https://arxiv.org/abs/2612.00689) · [Project page](https://vaibhavrathore1999.github.io/HELIOS/) · [Code](https://github.com/Vaibhavrathore1999/HELIOS)

Sadia Hussain*, Vaibhav Rathore*, Divyam Gupta, Saurabh Prasad, Aleksandra Pizurica, and Biplab Banerjee

*Equal contribution

HELIOS discovers known and novel scene categories in remote sensing images using hyperbolic representations, evidential pseudo-labels, and adaptive curvature.

![HELIOS framework](docs/framework.png)

## Setup

Install PyTorch and torchvision for your CUDA version, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Download DINO ViT-B/16 weights from [DINO](https://github.com/facebookresearch/dino). Set the dataset and weight paths:

```bash
export HELIOS_DATA_ROOT=/path/to/datasets
export HELIOS_DINO_WEIGHTS=/path/to/dino_vitbase16_pretrain.pth
```

For DINOv2, set `HELIOS_DINOV2_WEIGHTS` to the ViT-B/14 checkpoint and pass `--dino v2`.

## Datasets

Use ImageFolder layout. Class folders are sorted alphabetically. RSSDIVCS expects an additional `images/` directory.

| Dataset | Location | Known / novel classes |
| --- | --- | ---: |
| AID | `AID/<class>/` | 15 / 15 |
| NWPU-RESISC45 | `NWPU-RESISC45/<class>/` | 25 / 20 |
| RSSDIVCS | `RSSDIVCS/images/<class>/` | 35 / 34 or 35 |

Set `HELIOS_AID_ROOT`, `HELIOS_NWPU_ROOT`, or `HELIOS_RSSDIVCS_ROOT` to override an individual dataset path. The loader uses a seeded 20% test split and labels 50% of known training images. The class split is reconstructed from the paper's seed because the original class list was not available.

## Train and evaluate

Train with the provided scripts:

```bash
bash scripts/train.sh aid --device cuda:0
bash scripts/train.sh nwpu --device cuda:0
bash scripts/train.sh rssdivcs --device cuda:0
```

Evaluate a newly trained model with Busemann prototype assignment:

```bash
bash scripts/eval.sh aid /path/to/model.pt --predictions clusters.csv
```

Use `--eval_split test` to evaluate the held-out test set. Keep `model.pt`, `model_proj_head.pt`, and `model_prototypes.pt` together. Checkpoints and logs are saved under `outputs/` by default. Set `HELIOS_OUTPUT_ROOT` to change the output directory.

## Pretrained checkpoints

The available checkpoints are legacy backbone-only runs for K-Means evaluation. They do not include the prototype metadata required for Busemann inference. Each file is about 343 MB.

| Dataset | Checkpoint |
| --- | --- |
| AID | [June 11](https://huggingface.co/vaibhaviitb1999/HELIOS-checkpoints/resolve/main/HELIOS_AID_seed1_legacy_kmeans_best_2026-06-11.pt) · [June 8](https://huggingface.co/vaibhaviitb1999/HELIOS-checkpoints/resolve/main/HELIOS_AID_seed1_legacy_kmeans_best_2026-06-08.pt) |
| NWPU-RESISC45 | [Download](https://huggingface.co/vaibhaviitb1999/HELIOS-checkpoints/resolve/main/HELIOS_NWPU_seed1_legacy_kmeans_best_2026-06-11.pt) |
| RSSDIVCS | [Download](https://huggingface.co/vaibhaviitb1999/HELIOS-checkpoints/resolve/main/HELIOS_RSSDIVCS_seed1_legacy_kmeans_best_2026-06-11.pt) |

Evaluate a legacy checkpoint using K-Means:

```bash
bash scripts/eval.sh aid /path/to/checkpoint.pt --eval_method kmeans --eval_split test
```

Use the matching dataset and class order when comparing results. The published paper results are reported in the paper. Results from the revised release code have not been independently reproduced.

## Citation

```bibtex
@misc{hussain2026helios,
  title={HELIOS: Hyperbolic Generalized Category Discovery for Remote Sensing},
  author={Hussain, Sadia and Rathore, Vaibhav and Gupta, Divyam and Prasad, Saurabh and Pizurica, Aleksandra and Banerjee, Biplab},
  year={2026},
  eprint={2612.00689},
  archivePrefix={arXiv}
}
```

## Acknowledgements

HELIOS builds on [HypCD](https://github.com/Visual-AI/HypCD) by Yuanpei Liu, Zhenqi He, and Kai Han. Please cite their [CVPR 2025 paper](https://github.com/Visual-AI/HypCD) when using this code. The repository retains the HypCD MIT license.

```bibtex
@inproceedings{liu2025hyperbolic,
  title={Hyperbolic Category Discovery},
  author={Liu, Yuanpei and He, Zhenqi and Han, Kai},
  booktitle={CVPR},
  year={2025}
}
```
