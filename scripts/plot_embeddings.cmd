#!/bin/bash

# Draw t-SNE or UMAP plots of the embeddings on the TEST set using the best checkpoint.
# Points are colored by class with a legend of class names (o = old/known, ^ = new/novel).
#
# Usage:
#   bash scripts/plot_embeddings.cmd <dataset> <dino> <model_best.pt> <method> [feature_type] [device]
#
#   <method>        : tsne | umap          (umap needs: pip install umap-learn)
#   [feature_type]  : backbone | projection   (default: backbone)
#   [device]        : cuda:0 | cuda:1 | ...    (default: cuda:0)
#
# Examples:
#   bash scripts/plot_embeddings.cmd aid v1 '/home/sadia/Ours/dev_outputs/HypSelEx_aid/log/<run>/checkpoints/model_best.pt' tsne
#   bash scripts/plot_embeddings.cmd aid v1 '/home/sadia/Ours/dev_outputs/HypSelEx_aid/log/<run>/checkpoints/model_best.pt' umap projection cuda:1
#
# Extra args (perplexity, n_neighbors, num_classes, max_per_class, ...) can be appended and are forwarded:
#   bash scripts/plot_embeddings.cmd aid v1 <ckpt> tsne backbone cuda:1 --num_classes 10 --max_per_class 40
# Cluster metrics (ACC/NMI/ARI/Silhouette) are computed by default; disable with --compute_metrics False

data=$1
dino=$2
eval_model_path=$3
method=$4
feature_type=${5:-backbone}
device=${6:-cuda:0}

# These MUST match the training run that produced the checkpoint (see scripts/eval_Ours.cmd)
c=0.1
cr=1.5
dim=64

if [ -z "$eval_model_path" ] || [ -z "$method" ]; then
    echo "Usage: bash scripts/plot_embeddings.cmd <dataset> <dino> <model_best.pt> <method> [feature_type] [device]"
    echo "  <method> = tsne | umap ; [feature_type] = backbone | projection"
    echo "Example: bash scripts/plot_embeddings.cmd aid v1 '/path/to/checkpoints/model_best.pt' tsne backbone cuda:1"
    exit 1
fi

# Drop the positional args so $@ holds only optional forwarded flags
shift 6 2>/dev/null || shift $#

mkdir -p plots

date
python -m train.plot_embeddings \
    --dataset_name "$data" \
    --dino "$dino" \
    --eval_model_path "$eval_model_path" \
    --method "$method" \
    --feature_type "$feature_type" \
    --base_model vit_dino \
    --transform 'imagenet' \
    --use_ssb_splits 'True' \
    --prop_train_labels 0.5 \
    --batch_size 128 \
    --num_workers 4 \
    --mlp_out_dim ${dim} \
    --c ${c} \
    --cr ${cr} \
    --classes_to_plot all \
    --output_dir plots \
    --device "$device" \
    "$@"
date
