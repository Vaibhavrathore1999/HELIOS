#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo 'Usage: bash scripts/train.sh {aid|nwpu|rssdivcs} [extra train.train_helios arguments]' >&2
  exit 2
fi

dataset=$1
shift
python -m train.train_helios \
  --dataset_name "$dataset" \
  --batch_size 128 \
  --grad_from_block 10 \
  --epochs 200 \
  --sup_con_weight 0.35 \
  --weight_decay 5e-5 \
  --lr 0.1 \
  --eval_funcs v2 \
  --c 0.05 \
  --cr 0 \
  --dino v1 \
  --mlp_out_dim 64 \
  --unsupervised_smoothing 1.0 \
  --hyper_max_weight 1.0 \
  --c_reg_weight 0.01 \
  --evidence_reg_weight 0.1 \
  --gpu_clustering False \
  "$@"
