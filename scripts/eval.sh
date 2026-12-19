#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo 'Usage: bash scripts/eval.sh {aid|nwpu|rssdivcs} /path/to/model_best.pt [extra train.train_helios arguments]' >&2
  exit 2
fi

dataset=$1
checkpoint=$2
shift 2
python -m train.train_helios \
  --dataset_name "$dataset" \
  --eval_only \
  --eval_model_path "$checkpoint" \
  --eval_funcs v2 \
  --gpu_clustering False \
  "$@"
