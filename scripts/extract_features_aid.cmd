#!/bin/bash

# Extract ViT features from a best checkpoint for estimate_k.py (AID / RS datasets).
#
# Usage:
#   bash scripts/extract_features_aid.cmd <dataset> <dino> <model_best.pt> <exp_id> [device]
#
# Example:
#   bash scripts/extract_features_aid.cmd aid v1 \
#     "/home/sadia/Ours/dev_outputs/HypSelEx_aid/log/best_11June/checkpoints/model_best.pt" \
#     best_11June cuda:1

data=$1
dino=$2
eval_model_path=$3
exp_id=$4
device=${5:-cuda:0}

if [ -z "$eval_model_path" ] || [ -z "$exp_id" ]; then
    echo "Usage: bash scripts/extract_features_aid.cmd <dataset> <dino> <model_best.pt> <exp_id> [device]"
    exit 1
fi

mkdir -p logs osr_novel_categories/extracted_features_public_impl

date
python methods/estimate_k/extract_features_aid.py \
    --dataset_name "$data" \
    --dino "$dino" \
    --eval_model_path "$eval_model_path" \
    --exp_id "$exp_id" \
    --device "$device" \
    --prop_train_labels 0.5 \
    --seed 1 \
    --batch_size 128 \
    --num_workers 4 \
    2>&1 | tee "logs/extract_features_${data}_${exp_id}.log"
date
