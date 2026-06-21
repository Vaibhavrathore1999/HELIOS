#!/bin/bash

# Ablation launcher for ablation.py (method variants + hyperparameter sweeps).
#
# Usage:
#   bash scripts/ablation.cmd <variant> <dataset> <device> [extra_flags]
#
# Method variants (from To-do.md "Main Method Variants"):
#   baseline              - original HypSelEx: fixed c, no Busemann / evidential / adaptive
#   busemann              - boundary prototypes + Busemann distance only
#   evidential            - evidential gating only
#   adaptive              - depth-adaptive curvature only
#   busemann_evidential   - Busemann + evidential, fixed curvature
#   busemann_adaptive     - Busemann + adaptive curvature, no evidential
#   evidential_adaptive   - evidential + adaptive curvature, no Busemann
#   full                  - all components enabled (proposed method)
#   curvature_sweep       - sweep base curvature c over {0.01, 0.03, 0.05, 0.08, 0.1} (full method)
#
# Examples:
#   bash scripts/ablation.cmd full aid cuda:0 --gpu_clustering False
#   bash scripts/ablation.cmd baseline aid cuda:1
#   bash scripts/ablation.cmd busemann rssdivcs cuda:2 --seed 2
#   bash scripts/ablation.cmd curvature_sweep aid cuda:0 --gpu_clustering False
#
# Hyperparameter sweeps (keep variant=full, override one flag):
#   bash scripts/ablation.cmd full aid cuda:0 --c 0.03
#   bash scripts/ablation.cmd full aid cuda:0 --hyper_max_weight 0.5
#   bash scripts/ablation.cmd full aid cuda:0 --evidence_reg_weight 0.2
#   bash scripts/ablation.cmd full aid cuda:0 --c_reg_weight 0.05
#   bash scripts/ablation.cmd full aid cuda:0 --prop_train_labels 0.25
#
# Uncertainty-type ablation (full method, vary --uncertainty_mode):
#   bash scripts/ablation.cmd full aid cuda:1 --uncertainty_mode softmax --gpu_clustering False
#   bash scripts/ablation.cmd full aid cuda:2 --uncertainty_mode aleatoric --gpu_clustering False
#   bash scripts/ablation.cmd full aid cuda:3 --uncertainty_mode evidential --gpu_clustering False
#
# Background runs:
#   mkdir -p logs && nohup bash scripts/ablation.cmd full aid cuda:0 --gpu_clustering False > logs/nohup_ablation_aid.log 2>&1 &
#
# Run ALL 8 method variants on AID (sequential, one GPU):
#   bash scripts/ablation.cmd all aid cuda:3 --gpu_clustering False
#
# Run ALL 8 on AID in parallel across 3 free GPUs (0, 1, 3):
#   bash scripts/run_ablation_aid_parallel.cmd
#
# Multi-seed:
#   for seed in 1 2 3; do bash scripts/ablation.cmd full aid cuda:0 --seed $seed; done

variant=$1
data=$2
device=${3:-cuda:0}

if [[ -z "$variant" || -z "$data" ]]; then
    echo "Usage: bash scripts/ablation.cmd <variant> <dataset> <device> [extra_flags]"
    echo "Variants: all | baseline | busemann | evidential | adaptive | busemann_evidential | busemann_adaptive | evidential_adaptive | full | curvature_sweep"
    exit 1
fi

shift 3

# Run every method variant sequentially on the same dataset/GPU
if [[ "$variant" == "all" ]]; then
    variants=(baseline busemann evidential adaptive busemann_evidential busemann_adaptive evidential_adaptive full)
    script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    for v in "${variants[@]}"; do
        echo ""
        echo "############################################"
        echo "# Starting variant: $v | dataset: $data | device: $device"
        echo "############################################"
        bash "${script_dir}/ablation.cmd" "$v" "$data" "$device" "$@"
    done
    echo ""
    echo "=== All ${#variants[@]} ablation variants finished for dataset=$data ==="
    exit 0
fi

# Sweep base curvature c over {0.01, 0.03, 0.05, 0.08, 0.1} with full method
if [[ "$variant" == "curvature_sweep" ]]; then
    curvature_values=(0.01 0.03 0.05 0.08 0.1)
    script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    for c_val in "${curvature_values[@]}"; do
        echo ""
        echo "############################################"
        echo "# Curvature sweep: c=$c_val | dataset: $data | device: $device"
        echo "############################################"
        bash "${script_dir}/ablation.cmd" full "$data" "$device" --c "$c_val" "$@"
    done
    echo ""
    echo "=== Curvature sweep finished for dataset=$data ==="
    exit 0
fi

if [[ "$device" =~ ^[0-9]+$ ]]; then
    device="cuda:${device}"
fi
device_tag=${device//:/_}

# Default training hyperparameters (match scripts/train_Ours.cmd)
dino=v1
us=1.0
hmw=0.5
c=0.05
cr=1.0
dim=64

use_busemann=True
boundary_prototypes=True
use_evidential_gating=True
use_adaptive_curvature=True
c_reg_weight=0.01
evidence_reg_weight=0.1
uncertainty_mode=evidential

case "$variant" in
    baseline)
        use_busemann=False
        boundary_prototypes=False
        use_evidential_gating=False
        use_adaptive_curvature=False
        c_reg_weight=0.0
        evidence_reg_weight=0.0
        ;;
    busemann)
        use_busemann=True
        boundary_prototypes=True
        use_evidential_gating=False
        use_adaptive_curvature=False
        c_reg_weight=0.0
        evidence_reg_weight=0.0
        ;;
    evidential)
        use_busemann=False
        boundary_prototypes=False
        use_evidential_gating=True
        use_adaptive_curvature=False
        c_reg_weight=0.0
        ;;
    adaptive)
        use_busemann=False
        boundary_prototypes=False
        use_evidential_gating=False
        use_adaptive_curvature=True
        evidence_reg_weight=0.0
        ;;
    busemann_evidential)
        use_busemann=True
        boundary_prototypes=True
        use_evidential_gating=True
        use_adaptive_curvature=False
        c_reg_weight=0.0
        ;;
    busemann_adaptive)
        use_busemann=True
        boundary_prototypes=True
        use_evidential_gating=False
        use_adaptive_curvature=True
        evidence_reg_weight=0.0
        ;;
    evidential_adaptive)
        use_busemann=False
        boundary_prototypes=False
        use_evidential_gating=True
        use_adaptive_curvature=True
        ;;
    full)
        ;;
    *)
        echo "Unknown variant: $variant"
        echo "Valid variants: baseline | busemann | evidential | adaptive | busemann_evidential | busemann_adaptive | evidential_adaptive | full | curvature_sweep"
        exit 1
        ;;
esac

mkdir -p logs

echo "=== Ablation: variant=$variant dataset=$data device=$device ==="
echo "    use_busemann=$use_busemann boundary_prototypes=$boundary_prototypes"
echo "    use_evidential_gating=$use_evidential_gating use_adaptive_curvature=$use_adaptive_curvature"
echo "    uncertainty_mode=$uncertainty_mode"
echo "    c=$c cr=$cr us=$us hmw=$hmw c_reg=$c_reg_weight evidence_reg=$evidence_reg_weight"
date

python -m train.ablation \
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
    --use_busemann ${use_busemann} \
    --boundary_prototypes ${boundary_prototypes} \
    --use_evidential_gating ${use_evidential_gating} \
    --uncertainty_mode ${uncertainty_mode} \
    --use_adaptive_curvature ${use_adaptive_curvature} \
    --c_reg_weight ${c_reg_weight} \
    --evidence_reg_weight ${evidence_reg_weight} \
    --max_hierarchy_levels 5 \
    "$@" \
    2>&1 | tee logs/ablation_${variant}_dino${dino}_${data}_us${us}_hmw${hmw}_c${c}_cr${cr}_${device_tag}.txt

date
