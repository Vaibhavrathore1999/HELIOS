#!/bin/bash

# Estimate optimal K after features have been extracted.
#
# Usage:
#   bash scripts/estimate_k_aid.cmd <dataset> <exp_id> [search_mode]
#
# Example:
#   bash scripts/estimate_k_aid.cmd aid best_11June binary

data=$1
exp_id=$2
search_mode=${3:-binary}

if [ -z "$data" ] || [ -z "$exp_id" ]; then
    echo "Usage: bash scripts/estimate_k_aid.cmd <dataset> <exp_id> [binary|brent]"
    exit 1
fi

mkdir -p logs

date
python methods/estimate_k/estimate_k.py \
    --dataset_name "$data" \
    --model_name vit_dino \
    --warmup_model_exp_id "$exp_id" \
    --max_classes 50 \
    --prop_train_labels 0.5 \
    --seed 1 \
    --search_mode "$search_mode" \
    --batch_size 128 \
    --num_workers 4 \
    2>&1 | tee "logs/estimate_k_${data}_${exp_id}.log"
date
