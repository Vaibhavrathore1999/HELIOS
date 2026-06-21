"""
Extract ViT backbone features from a trained checkpoint for AID (or other RS datasets),
saved in the layout expected by methods/estimate_k/estimate_k.py:

    <root_dir>/vit_dino_<dataset>_<exp_id>/train/<class_id>/<uq_idx>.npy
    <root_dir>/vit_dino_<dataset>_<exp_id>/test/<class_id>/<uq_idx>.npy

Example:
    python methods/estimate_k/extract_features_aid.py \
        --dataset_name aid \
        --eval_model_path /home/sadia/Ours/dev_outputs/HypSelEx_aid/log/best_11June/checkpoints/model_best.pt \
        --exp_id best_11June \
        --device cuda:1
"""

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import vision_transformer as vits1
from models import vision_transformer2 as vits2
from data.augmentations import get_transform
from data.get_datasets import get_datasets, get_class_splits
from project_utils.general_utils import str2bool
from config import dino_pretrain_path, dinov2_pretrain_path, feature_extract_dir


def build_model(args, device):
    if args.dino == 'v1':
        model = vits1.__dict__['vit_base']()
        state_dict = torch.load(dino_pretrain_path, map_location='cpu')
    else:
        model = vits2.__dict__['vit_base']()
        state_dict = torch.load(dinov2_pretrain_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model.load_state_dict(torch.load(args.eval_model_path, map_location='cpu'), strict=True)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def extract_split(model, loader, save_root, fold, device):
    os.makedirs(save_root, exist_ok=True)
    n_saved = 0
    for batch in tqdm(loader, desc=f'Extract {fold}'):
        images = batch[0]
        labels = batch[1]
        uq_idxs = batch[2]
        if isinstance(images, (list, tuple)):
            images = images[0]
        images = images.to(device)

        feats = model(images)
        feats = torch.nn.functional.normalize(feats, dim=-1).cpu().numpy()

        for f, t, uq in zip(feats, labels.numpy(), uq_idxs.numpy()):
            class_dir = os.path.join(save_root, str(int(t)))
            os.makedirs(class_dir, exist_ok=True)
            out_path = os.path.join(class_dir, f'{int(uq)}.npy')
            # torch.save keeps compatibility with FeatureVectorDataset (torch.load)
            torch.save(f, out_path)
            n_saved += 1
    return n_saved


def main():
    parser = argparse.ArgumentParser(
        description='Extract AID/RS features for estimate_k.py',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--dataset_name', type=str, default='aid')
    parser.add_argument('--dino', type=str, default='v1', choices=['v1', 'v2'])
    parser.add_argument('--eval_model_path', type=str, required=True)
    parser.add_argument('--exp_id', type=str, default=None,
                        help='Suffix for output dir (default: parent folder of checkpoint)')
    parser.add_argument('--model_name', type=str, default='vit_dino')
    parser.add_argument('--root_dir', type=str, default=feature_extract_dir)
    parser.add_argument('--prop_train_labels', type=float, default=0.5)
    parser.add_argument('--use_ssb_splits', type=str2bool, default=True)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()

    if args.exp_id is None:
        args.exp_id = Path(args.eval_model_path).resolve().parent.parent.name

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith('cuda') else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)

    args = get_class_splits(args)
    args.image_size = 224
    args.interpolation = 3
    args.crop_pct = 0.875

    _, test_transform = get_transform('imagenet', image_size=args.image_size, args=args)
    train_dataset, test_dataset, _, _ = get_datasets(
        args.dataset_name, test_transform, test_transform, args
    )

    # Save paths must use raw ImageFolder class ids (same as FeatureVectorDataset)
    for ds in (train_dataset.labelled_dataset, train_dataset.unlabelled_dataset, test_dataset):
        ds.target_transform = None

    save_dir = os.path.join(args.root_dir, f'{args.model_name}_{args.dataset_name}_{args.exp_id}')
    print(f'Checkpoint: {args.eval_model_path}')
    print(f'Saving features to: {save_dir}')

    model = build_model(args, device)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    n_train = extract_split(model, train_loader, os.path.join(save_dir, 'train'), 'train', device)
    n_test = extract_split(model, test_loader, os.path.join(save_dir, 'test'), 'test', device)

    print(f'Done. Saved {n_train} train + {n_test} test feature vectors.')
    print(f'Next run estimate_k with: --warmup_model_exp_id {args.exp_id}')


if __name__ == '__main__':
    main()
