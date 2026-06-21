"""
t-SNE / UMAP visualization of the learned embeddings on the AID (or other RS) TEST set,
using the best model checkpoint produced by train/train_Ours.py.

This is a standalone, read-only script: it loads the frozen best checkpoint, extracts
features for the held-out test split, projects them to 2D with t-SNE OR UMAP (your choice),
and saves a scatter plot colored by class, with a legend of human-readable class names.

It mirrors the model/dataset construction in train/train_Ours.py but does NOT modify it.

Examples
--------
# t-SNE on backbone (ViT) features for AID test set
bash scripts/plot_embeddings.cmd aid v1 \
  "/home/sadia/Ours/dev_outputs/HypSelEx_aid/log/(16.06.2026_|_08.34.40.094)/checkpoints/model_best.pt" \
  tsne backbone cuda:2 \
  --num_classes 10 --max_per_class 40

# UMAP on the hyperbolic projection-head embedding
python -m train.plot_embeddings \
    --dataset_name aid --dino v1 \
    --eval_model_path /path/to/checkpoints/model_best.pt \
    --method umap --feature_type projection --device cuda:1
"""

import argparse
import os
import random
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import hyptorch.nn as hypnn
from models import vision_transformer as vits1
from models import vision_transformer2 as vits2
from data.augmentations import get_transform
from data.get_datasets import get_datasets, get_class_splits
from project_utils.general_utils import str2bool
from project_utils.cluster_and_log_utils import split_cluster_acc_v2
from project_utils.cluster_utils import nmi_score, ari_score, purity_score
from config import dino_pretrain_path, dinov2_pretrain_path

warnings.filterwarnings("ignore")


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(args, device):
    """Build the ViT backbone and load the best fine-tuned checkpoint."""
    if args.dino == 'v1':
        model = vits1.__dict__['vit_base']()
        state_dict = torch.load(dino_pretrain_path, map_location='cpu')
    else:
        model = vits2.__dict__['vit_base']()
        state_dict = torch.load(dinov2_pretrain_path, map_location='cpu')
    model.load_state_dict(state_dict)

    print(f'Loading best backbone weights from {args.eval_model_path}')
    best_state = torch.load(args.eval_model_path, map_location='cpu')
    model.load_state_dict(best_state, strict=True)
    model.to(device)
    model.eval()
    return model


def build_projection_head(args, device):
    """Build Sequential(DINOHead, ToPoincare) and load the best proj-head checkpoint."""
    projection_head = vits1.__dict__['DINOHead'](
        in_dim=args.feat_dim, out_dim=args.mlp_out_dim, nlayers=args.num_mlp_layers
    )
    if args.cr != 0:
        hyperbolic_projector = hypnn.ToPoincare(
            c=args.c, ball_dim=args.mlp_out_dim, riemannian=args.riemannian, clip_r=args.cr
        )
    else:
        hyperbolic_projector = hypnn.ToPoincare(
            c=args.c, ball_dim=args.mlp_out_dim, riemannian=args.riemannian
        )
    projection_head = nn.Sequential(projection_head, hyperbolic_projector)

    proj_path = args.proj_head_path
    if proj_path is None:
        # Derive sibling checkpoint: model_best.pt -> model_proj_head_best.pt
        if args.eval_model_path.endswith('_best.pt'):
            proj_path = args.eval_model_path[:-len('_best.pt')] + '_proj_head_best.pt'
        else:
            proj_path = args.eval_model_path[:-3] + '_proj_head_best.pt'
    print(f'Loading best projection-head weights from {proj_path}')
    projection_head.load_state_dict(torch.load(proj_path, map_location='cpu'), strict=False)
    projection_head.to(device)
    projection_head.eval()
    return projection_head


@torch.no_grad()
def extract_features(model, projection_head, loader, args, device):
    feats, labels = [], []
    for batch in tqdm(loader, desc='Extracting features'):
        images, label = batch[0], batch[1]
        if isinstance(images, (list, tuple)):
            images = images[0]
        images = images.to(device)

        out = model(images)
        if args.feature_type == 'projection':
            out = projection_head(out)
        else:
            # L2-normalize backbone features (matches the clustering eval pipeline)
            out = out / (out.norm(dim=-1, keepdim=True) + 1e-8)

        out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
        feats.append(out.cpu().numpy())
        labels.append(label.cpu().numpy())

    feats = np.concatenate(feats, axis=0)
    labels = np.concatenate(labels, axis=0).astype(int)
    feats = np.nan_to_num(feats, nan=0.0, posinf=1.0, neginf=-1.0)
    return feats, labels


def get_class_names(test_dataset, args):
    """Map each contiguous (remapped) label -> human-readable class folder name."""
    ordered = list(args.train_classes) + list(args.unlabeled_classes)
    base = getattr(test_dataset, 'classes', None)
    if base is not None:
        try:
            return [str(base[c]) for c in ordered]
        except Exception:
            pass
    return [f'class_{i}' for i in range(len(ordered))]


def maybe_subsample(feats, labels, max_per_class, seed):
    if max_per_class is None or max_per_class <= 0:
        return feats, labels
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(labels):
        idxs = np.where(labels == c)[0]
        if len(idxs) > max_per_class:
            idxs = rng.choice(idxs, size=max_per_class, replace=False)
        keep.extend(idxs.tolist())
    keep = np.array(sorted(keep))
    return feats[keep], labels[keep]


def maybe_select_classes(feats, labels, num_classes, num_labeled, seed):
    """Keep at most num_classes, balanced between old (known) and new (novel) when possible."""
    if num_classes is None or num_classes <= 0:
        return feats, labels

    rng = np.random.default_rng(seed)
    unique = sorted(np.unique(labels).tolist())
    old = [c for c in unique if c < num_labeled]
    new = [c for c in unique if c >= num_labeled]

    n_old = num_classes // 2
    n_new = num_classes - n_old
    selected = []
    if old:
        pick = rng.choice(old, size=min(n_old, len(old)), replace=False)
        selected.extend(np.atleast_1d(pick).tolist())
    if new:
        pick = rng.choice(new, size=min(n_new, len(new)), replace=False)
        selected.extend(np.atleast_1d(pick).tolist())

    # Top up if one split had fewer classes than requested
    if len(selected) < num_classes:
        remaining = [c for c in unique if c not in selected]
        need = num_classes - len(selected)
        if remaining:
            extra = rng.choice(remaining, size=min(need, len(remaining)), replace=False)
            selected.extend(np.atleast_1d(extra).tolist())

    selected = sorted(set(int(c) for c in selected))
    keep = np.isin(labels, selected)
    print(f'Selected {len(selected)} classes: {selected}')
    return feats[keep], labels[keep]


def run_kmeans(feats, num_clusters, seed):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=num_clusters, random_state=seed, n_init=10, max_iter=300)
    return km.fit_predict(feats)


def compute_cluster_metrics(feats, labels, num_labeled, seed):
    """
    Cluster-quality metrics on the high-dimensional embedding space (before t-SNE/UMAP).
    Runs K-Means with k = number of ground-truth classes present, then reports ACC / NMI / ARI / etc.
    """
    from sklearn.metrics import silhouette_score, davies_bouldin_score, homogeneity_completeness_v_measure

    num_clusters = len(np.unique(labels))
    mask_old = labels < num_labeled
    preds = run_kmeans(feats, num_clusters, seed)

    all_acc, old_acc, new_acc = split_cluster_acc_v2(labels, preds, mask_old)
    nmi = float(nmi_score(labels, preds))
    ari = float(ari_score(labels, preds))
    purity = float(purity_score(labels, preds))
    homogeneity, completeness, v_measure = homogeneity_completeness_v_measure(labels, preds)

    silhouette = None
    db_index = None
    if num_clusters >= 2 and len(labels) > num_clusters:
        silhouette = float(silhouette_score(feats, preds, metric='euclidean'))
        db_index = float(davies_bouldin_score(feats, preds))

    metrics = {
        'n_samples': int(len(labels)),
        'n_classes': int(num_clusters),
        'kmeans_k': int(num_clusters),
        'acc_all': float(all_acc),
        'acc_old': float(old_acc),
        'acc_new': float(new_acc),
        'nmi': nmi,
        'ari': ari,
        'purity': purity,
        'homogeneity': float(homogeneity),
        'completeness': float(completeness),
        'v_measure': float(v_measure),
        'silhouette': silhouette,
        'davies_bouldin': db_index,
    }
    return metrics


def format_metrics(metrics):
    lines = [
        'Cluster quality metrics (K-Means on embedding space, before t-SNE/UMAP)',
        f"  Samples: {metrics['n_samples']}  |  Classes (k): {metrics['n_classes']}",
        f"  ACC  — All: {metrics['acc_all']:.4f}  |  Old: {metrics['acc_old']:.4f}  |  New: {metrics['acc_new']:.4f}",
        f"  NMI: {metrics['nmi']:.4f}  |  ARI: {metrics['ari']:.4f}  |  Purity: {metrics['purity']:.4f}",
        f"  Homogeneity: {metrics['homogeneity']:.4f}  |  Completeness: {metrics['completeness']:.4f}  |  V-measure: {metrics['v_measure']:.4f}",
    ]
    if metrics['silhouette'] is not None:
        lines.append(
            f"  Silhouette: {metrics['silhouette']:.4f} (higher=better)  |  "
            f"Davies-Bouldin: {metrics['davies_bouldin']:.4f} (lower=better)"
        )
    return '\n'.join(lines)


def save_metrics(metrics, path):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(format_metrics(metrics) + '\n')
    print(f'Saved metrics to {path}')


def metrics_summary_for_plot(metrics):
    parts = [
        f"ACC All/Old/New: {metrics['acc_all']:.3f}/{metrics['acc_old']:.3f}/{metrics['acc_new']:.3f}",
        f"NMI={metrics['nmi']:.3f}  ARI={metrics['ari']:.3f}",
    ]
    if metrics['silhouette'] is not None:
        parts.append(f"Silhouette={metrics['silhouette']:.3f}")
    return '  |  '.join(parts)


def reduce_2d(feats, args):
    if args.method == 'tsne':
        from sklearn.manifold import TSNE
        perplexity = min(args.perplexity, max(5, (len(feats) - 1) // 3))
        reducer = TSNE(
            n_components=2, perplexity=perplexity, learning_rate='auto',
            init='pca', metric='euclidean', random_state=args.seed, verbose=1,
        )
        return reducer.fit_transform(feats)

    if args.method == 'umap':
        try:
            import umap
        except ImportError as exc:
            raise SystemExit(
                "UMAP is not installed in this environment. Install it with:\n"
                "    pip install umap-learn\n"
                "or choose --method tsne instead."
            ) from exc
        reducer = umap.UMAP(
            n_components=2, n_neighbors=args.n_neighbors, min_dist=args.min_dist,
            metric='euclidean', random_state=args.seed, verbose=True,
        )
        return reducer.fit_transform(feats)

    raise ValueError(f'Unknown method: {args.method}')


def build_color_list(n):
    cmaps = ['tab20', 'tab20b', 'tab20c']
    colors = []
    for name in cmaps:
        cm = plt.get_cmap(name)
        colors.extend([cm(i) for i in range(cm.N)])
    if n > len(colors):
        extra = plt.get_cmap('hsv')
        colors.extend([extra(i / n) for i in range(n)])
    return colors[:n]


def plot_embedding(emb, labels, class_names, args, metrics=None):
    num_labeled = len(list(args.train_classes))
    present = sorted(np.unique(labels).tolist())
    colors = build_color_list(len(class_names))

    fig, ax = plt.subplots(figsize=(13, 9))
    legend_handles = []
    for c in present:
        m = labels == c
        is_old = c < num_labeled
        marker = 'o' if is_old else '^'
        ax.scatter(
            emb[m, 0], emb[m, 1], s=18, color=colors[c], marker=marker,
            alpha=0.75, linewidths=0.2, edgecolors='white',
        )
        tag = 'old' if is_old else 'new'
        legend_handles.append(
            Line2D([0], [0], marker=marker, linestyle='', markersize=7,
                   markerfacecolor=colors[c], markeredgecolor='white',
                   label=f'{class_names[c]} ({tag})')
        )

    title = args.title or (
        f'{args.method.upper()} of {args.dataset_name.upper()} test set '
        f'({args.feature_type} features)'
    )
    ax.set_title(title, fontsize=13)
    if metrics is not None:
        ax.text(
            0.02, 0.02, metrics_summary_for_plot(metrics),
            transform=ax.transAxes, fontsize=8, va='bottom', ha='left',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.85, edgecolor='0.8'),
        )
    ax.set_xlabel(f'{args.method}-1')
    ax.set_ylabel(f'{args.method}-2')
    ax.set_xticks([])
    ax.set_yticks([])

    ncol = 1 if len(legend_handles) <= 20 else 2
    ax.legend(
        handles=legend_handles, loc='center left', bbox_to_anchor=(1.01, 0.5),
        fontsize=8, ncol=ncol, frameon=False, title='Classes (o = old, ^ = new)',
    )
    fig.tight_layout()

    os.makedirs(args.output_dir, exist_ok=True)
    base = args.output_name or (
        f'{args.method}_{args.dataset_name}_{args.feature_type}_dino{args.dino}'
        + (f'_{args.num_classes}c' if args.num_classes > 0 else '')
        + (f'_{args.max_per_class}pc' if args.max_per_class > 0 else '')
    )
    png_path = os.path.join(args.output_dir, base + '.png')
    pdf_path = os.path.join(args.output_dir, base + '.pdf')
    fig.savefig(png_path, dpi=300, bbox_inches='tight')
    fig.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved plot to:\n  {png_path}\n  {pdf_path}')
    return base


def main():
    parser = argparse.ArgumentParser(
        description='t-SNE / UMAP embedding visualization for the test set',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # data / model
    parser.add_argument('--dataset_name', type=str, default='aid')
    parser.add_argument('--base_model', type=str, default='vit_dino')
    parser.add_argument('--dino', type=str, default='v1', choices=['v1', 'v2'])
    parser.add_argument('--eval_model_path', type=str, required=True,
                        help='Path to best backbone checkpoint (model_best.pt)')
    parser.add_argument('--proj_head_path', type=str, default=None,
                        help='Path to proj-head checkpoint; auto-derived if omitted')
    parser.add_argument('--use_ssb_splits', type=str2bool, default=True)
    parser.add_argument('--prop_train_labels', type=float, default=0.5)
    parser.add_argument('--transform', type=str, default='imagenet')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device', type=str, default='cuda:0')

    # hyperbolic projection-head config (must match training)
    parser.add_argument('--mlp_out_dim', type=int, default=64)
    parser.add_argument('--c', type=float, default=0.05)
    parser.add_argument('--cr', type=float, default=1.0)
    parser.add_argument('--riemannian', type=bool, default=False)

    # what to visualize
    parser.add_argument('--method', type=str, required=True, choices=['tsne', 'umap'],
                        help='Dimensionality reduction method')
    parser.add_argument('--feature_type', type=str, default='backbone',
                        choices=['backbone', 'projection'],
                        help='backbone = ViT [CLS] features; projection = hyperbolic head output')
    parser.add_argument('--classes_to_plot', type=str, default='all',
                        choices=['all', 'old', 'new'])
    parser.add_argument('--num_classes', type=int, default=0,
                        help='Use only N classes (balanced old/new when possible; 0 = all)')
    parser.add_argument('--max_per_class', type=int, default=0,
                        help='Subsample at most N points per class (0 = use all)')

    # t-SNE / UMAP knobs
    parser.add_argument('--perplexity', type=float, default=30.0)
    parser.add_argument('--n_neighbors', type=int, default=15)
    parser.add_argument('--min_dist', type=float, default=0.1)

    # output
    parser.add_argument('--output_dir', type=str, default='plots')
    parser.add_argument('--output_name', type=str, default=None)
    parser.add_argument('--title', type=str, default=None)
    parser.add_argument('--compute_metrics', type=str2bool, default=True,
                        help='Run K-Means on embeddings and report cluster quality metrics')

    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available()
                          and args.device.startswith('cuda') else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    print(f'Using device: {device}')

    args = get_class_splits(args)
    set_random_seed(args.seed)
    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)
    args.feat_dim = 768
    args.num_mlp_layers = 3
    args.interpolation = 3
    args.crop_pct = 0.875

    # Test-time transform only
    _, test_transform = get_transform(args.transform, image_size=args.image_size, args=args)

    _, test_dataset, _, _ = get_datasets(args.dataset_name, test_transform, test_transform, args)
    class_names = get_class_names(test_dataset, args)
    print(f'Test set size: {len(test_dataset)} | {len(class_names)} classes')

    test_loader = DataLoader(test_dataset, num_workers=args.num_workers,
                             batch_size=args.batch_size, shuffle=False)

    model = build_model(args, device)
    projection_head = None
    if args.feature_type == 'projection':
        projection_head = build_projection_head(args, device)

    feats, labels = extract_features(model, projection_head, test_loader, args, device)

    # Optional class filtering (old / new / all)
    if args.classes_to_plot == 'old':
        keep = labels < args.num_labeled_classes
        feats, labels = feats[keep], labels[keep]
    elif args.classes_to_plot == 'new':
        keep = labels >= args.num_labeled_classes
        feats, labels = feats[keep], labels[keep]

    feats, labels = maybe_select_classes(
        feats, labels, args.num_classes, args.num_labeled_classes, args.seed
    )
    feats, labels = maybe_subsample(feats, labels, args.max_per_class, args.seed)
    print(f'Plotting {feats.shape[0]} points from {len(np.unique(labels))} classes')

    metrics = None
    if args.compute_metrics:
        print('Computing cluster quality metrics on embedding space...')
        metrics = compute_cluster_metrics(
            feats, labels, args.num_labeled_classes, args.seed
        )
        print(format_metrics(metrics))

    print(f'Reducing dim {feats.shape[1]} with {args.method.upper()}...')
    emb = reduce_2d(feats, args)
    base = plot_embedding(emb, labels, class_names, args, metrics=metrics)

    if metrics is not None:
        metrics_path = os.path.join(args.output_dir, base + '_metrics.txt')
        save_metrics(metrics, metrics_path)


if __name__ == '__main__':
    main()
