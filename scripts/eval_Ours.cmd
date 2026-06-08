#!/bin/bash

# ------------------ DINO ------------------
# bash scripts/eval_Ours.cmd aid v1 /path/to/model_best.pt
# bash scripts/eval_Ours.cmd rssdivcs v1 /path/to/model_best.pt
# bash scripts/eval_Ours.cmd nwpu v1 /path/to/model_best.pt

data=$1
dino=$2
eval_model_path=$3
us=1.0
hmw=1.0
c=0.1
cr=1.5

dim=32

mkdir -p logs

if [ -z "$eval_model_path" ]; then
    echo "Usage: bash scripts/eval_Ours.cmd <dataset> <dino_version> <eval_model_path>"
    echo "Example: bash scripts/eval_Ours.cmd aid v1 '/home/sadia/Ours/dev_outputs/HypSelEx_aid/log/<run>/checkpoints/model_best.pt'"
    exit 1
fi

date
python -m train.train_Ours \
    --dataset_name $data \
    --batch_size 128 \
    --grad_from_block 10 \
    --epochs 200 \
    --base_model vit_dino \
    --num_workers 4 \
    --use_ssb_splits 'True' \
    --sup_con_weight 0.35 \
    --weight_decay 5e-5 \
    --contrast_unlabel_only 'False' \
    --transform 'imagenet' \
    --lr 0.1 \
    --eval_funcs 'v2' \
    --c $c \
    --cr $cr \
    --dino ${dino} \
    --mlp_out_dim ${dim} \
    --unsupervised_smoothing ${us} \
    --eval_only \
    --eval_model_path "$eval_model_path" \
    --hyper_max_weight ${hmw} \
    --device cuda:3 \
    --c_reg_weight 0.01 \
    --evidence_reg_weight 0.1 \
    --max_hierarchy_levels 5 \
    2>&1 | tee logs/eval_ours_dino${dino}_${data}_${device_tag}.txt
date
