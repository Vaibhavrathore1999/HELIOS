#!/bin/bash

# Usage (direct run, no SLURM):

# mkdir -p logs && nohup bash scripts/train_Ours.cmd aid v1 1.0 0.5 0.05 1.0 cuda:0 --gpu_clustering False > logs/nohup_aid_cuda_0.log 2>&1 &
# mkdir -p logs && nohup bash scripts/train_Ours.cmd rssdivcs v1 1.0 0.5 0.05 1.0 cuda:1 --gpu_clustering False > logs/nohup_rssdivcs_cuda_1.log 2>&1 &
# mkdir -p logs && nohup bash scripts/train_Ours.cmd nwpu v1 1.0 0.5 0.05 1.0 cuda:2 --gpu_clustering False > logs/nohup_nwpu_cuda_2.log 2>&1 &

data=$1
dino=$2
us=$3
hmw=$4
c=$5
cr=$6
device=${7:-cuda:0}

# Discard the first 7 arguments so $@ only contains the extra flags
shift 7

if [[ "$device" =~ ^[0-9]+$ ]]; then
    device="cuda:${device}"
fi
device_tag=${device//:/_}
dim=32

mkdir -p logs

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
    --hyper_max_weight ${hmw} \
    --device ${device} \
    --c_reg_weight 0.01 \
    --evidence_reg_weight 0.1 \
    --max_hierarchy_levels 5 \
    "$@" \
    2>&1 | tee logs/ours_dino${dino}_${data}_us${us}_hmw${hmw}_c${c}_cr${cr}_${device_tag}.txt
date