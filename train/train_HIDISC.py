### # script supports two modes:

### 🔹 Training mode (default)
### CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1python -m train.train_HIDISC --dataset_name aid/rssdivcs/nwpu --dino v1 --c 0.5(# → trains + logs + saves)


### 🔹 Evaluation mode
### python -m train.train_HIDISC \
    # --dataset_name aid \
    # --eval_only \
    # --eval_model_path "/path/to/model_best.pt"

# cd ~/HypCD

# # NWPU
# CUDA_VISIBLE_DEVICES=0 python -m train.train_HIDISC \
#   --dataset_name nwpu --dino v1 --c 0.05 --epochs 200 --prop_train_labels 0.8

# # AID
# CUDA_VISIBLE_DEVICES=0 python -m train.train_HIDISC \
#   --dataset_name aid --dino v1 --c 0.05 --epochs 200

# # RSSDIVCS (70 classes)
# CUDA_VISIBLE_DEVICES=0 python -m train.train_HIDISC \
#   --dataset_name rssmotion --dino v1 --c 0.05 --epochs 200

import argparse
import os
import sys
import time
import random
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import numpy as np

from tqdm import tqdm
from sklearn.cluster import KMeans
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.optim import SGD, lr_scheduler
from project_utils.cluster_utils import AverageMeter
from project_utils.general_utils import init_experiment, get_mean_lr, str2bool
from project_utils.cluster_and_log_utils import log_accs_from_preds
from models import vision_transformer as vits1
# vits2 (DINOv2) imports xformers — load only when --dino v2 to avoid env mismatch on v1 runs

from data.augmentations import get_transform
from data.get_datasets import get_datasets, get_class_splits

from config import exp_root, dino_pretrain_path, dinov2_pretrain_path

import warnings
from loguru import logger
warnings.filterwarnings("ignore", category=DeprecationWarning)

#29.04.2026
from util.HIDISC_loss import PenalizedBusemannLoss, hyperbolic_info_nce_logits
from util.HIDISC_hutils import hypo_dist
from util.HIDISC_pmath import expmap0


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class ContrastiveLearningViewGenerator(object):
    """Take two random crops of one image as the query and key."""

    def __init__(self, base_transform, n_views=2):
        self.base_transform = base_transform
        self.n_views = n_views

    def __call__(self, x):
        return [self.base_transform(x) for i in range(self.n_views)]

def train(projection_head, model, train_loader, test_loader, unlabelled_train_loader, args):

    device = next(model.parameters()).device
    # defining optimizer 
    optimizer = SGD(list(projection_head.parameters()) + list(model.parameters()), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    exp_lr_scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 1e-3)
    best_test_acc_lab = 0

    ## 29.04.2026 HIDISC additions ----

    curvature = nn.Parameter(torch.tensor(args.c, device=device))
    optimizer.add_param_group({'params': [curvature]})

    num_classes = args.num_labeled_classes + args.num_unlabeled_classes

    prototypes = nn.Parameter(
    expmap0(
        F.normalize(torch.randn(num_classes, args.hyp_dim).to(device), dim=1),
        c=curvature
    )
    )
    optimizer.add_param_group({'params': [prototypes]})

    busemann_loss_fn = PenalizedBusemannLoss(phi=0.75).to(device)

    for epoch in range(args.epochs):

        loss_record = AverageMeter()
        projection_head.train()
        model.train()

        start = time.perf_counter()
        for batch_idx, batch in enumerate(train_loader):
            data_time = time.perf_counter() - start

            images, class_labels, uq_idxs, mask_lab = batch
            mask_lab = mask_lab[:, 0]

            class_labels, mask_lab = class_labels.to(device), mask_lab.to(device).bool()
            
            class_labels = class_labels.repeat(2)
            mask_lab = mask_lab.repeat(2)
            
            images = torch.cat(images, dim=0).to(device)

            # # Extract features with base model
            # features = model(images)
            # pstr = ''

            # # Pass features through projection head
            # features = projection_head(features)

            ###starts 29.04.2026

            features = model(images)

            # ONLY MLP, not hyperbolic layer
            proj_feats = projection_head(features)
            proj_feats = F.normalize(proj_feats, dim=-1)
            diversity_loss = -proj_feats.var(dim=0).mean()

            ### ends
                        ###### 29.04.2026 HIDISC additions ----starts
            # =========================
            # HIDISC LOSS STARTS HERE
            # =========================

            # ---- Hyperbolic mapping ----
            z = expmap0(proj_feats, c=curvature)

            # ---- Tangent CutMix ----
            B = proj_feats.size(0)
            idx = torch.randperm(B, device=device)

            f1, f2 = proj_feats, proj_feats[idx]
            lam = torch.rand(B, 1, device=device)

            f_mix = lam * f1 + (1 - lam) * f2
            z_mix = expmap0(f_mix, c=curvature)

            # ---- Pseudo-labels ----
            with torch.no_grad():
                dist = hypo_dist(z, prototypes)
                pseudo_labels = dist.argmin(dim=1)

            batch_labels = class_labels.clone()
            batch_labels[~mask_lab] = pseudo_labels[~mask_lab]

            # ---- Prototype selection ----
            batch_prototypes = prototypes[batch_labels]

            # ---- Losses ----

            # 1. Busemann
            loss_busemann = busemann_loss_fn(z, batch_prototypes)

            # 2. Contrastive
            contrastive_logits, contrastive_labels = hyperbolic_info_nce_logits(
                features=z,
                device=device,
                n_views=args.n_views,
                c=curvature,
                alpha_d=1.0
            )
            loss_contrastive = torch.nn.CrossEntropyLoss()(contrastive_logits, contrastive_labels)

            # 3. Outlier
            dist2proto = hypo_dist(z_mix, prototypes)
            min_dist, _ = dist2proto.min(dim=1)

            repel_margin = min_dist.mean().detach()
            loss_outlier = F.relu(repel_margin - min_dist).mean()

            # ---- Final loss ----
            loss = 0.60 * loss_busemann + 0.25 * loss_contrastive + 0.15 * loss_outlier + 0.05 * diversity_loss

            ###### 29.04.2026 HIDISC additions ----ends
            loss_record.update(loss.item(), class_labels.size(0))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            #29.04.2026
            with torch.no_grad():
                prototypes.data = F.normalize(prototypes.data, dim=1)
                curvature.clamp_(0.01, 2.0)

            whole_time = time.perf_counter() - start
            start = time.perf_counter()
            if batch_idx % args.print_freq == 0:
                args.logger.info(
                    'Epoch: [{}][{}/{}] time {:.3f} data {:.3f} loss {:.4f} '
                    'busemann {:.4f} contrastive {:.4f} outlier {:.4f} curv {:.4f}'.format(
                        epoch, batch_idx, len(train_loader),
                        whole_time, data_time, loss.item(),
                        loss_busemann.item(), loss_contrastive.item(), loss_outlier.item(),
                        curvature.item(),
                    )
                )

        # args.logger.info('Train Epoch: {} Avg Loss: {:.4f} | Seen Class Acc Euc: {:.4f} | Seen Class Acc Hyp: {:.4f}'.format(epoch, loss_record.avg, train_acc_record_euc.avg, train_acc_record_hyp.avg))

        # Step schedule
        exp_lr_scheduler.step()

        if epoch:
            with torch.no_grad():
                args.logger.info('Testing on unlabelled examples in the training data...')
                all_acc, old_acc, new_acc = test_kmeans(model, projection_head, unlabelled_train_loader, epoch=epoch, save_name='Train ACC Unlabelled', args=args)
                args.logger.info('Testing on disjoint test set...')
                all_acc_test, old_acc_test, new_acc_test = test_kmeans(model, projection_head, test_loader, epoch=epoch, save_name='Test ACC', args=args)
            # ----------------
            # LOG
            # ----------------
            args.logger.info('Train Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc, old_acc, new_acc))
            args.logger.info('Test Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc_test, old_acc_test, new_acc_test))

            torch.save(model.state_dict(), args.model_path)
            args.logger.info("model saved to {}.".format(args.model_path))

            torch.save(projection_head.state_dict(), args.model_path[:-3] + '_proj_head.pt')
            args.logger.info("projection head saved to {}.".format(args.model_path[:-3] + '_proj_head.pt'))

            if old_acc_test > best_test_acc_lab:
                best_test_acc_lab = old_acc_test

                args.logger.info(f'Best ACC on Old Classes on disjoint test set: {old_acc_test:.4f}...')
                args.logger.info('Best Train Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc, old_acc, new_acc))

                best_path = args.model_path[:-3] + '_best.pt'
                torch.save(model.state_dict(), best_path)
                args.logger.info("model saved to {}.".format(best_path))

                torch.save(projection_head.state_dict(), args.model_path[:-3] + '_proj_head_best.pt')
                args.logger.info("projection head saved to {}.".format(args.model_path[:-3] + '_proj_head_best.pt'))

                torch.save({
                    'prototypes': prototypes.data,
                    'curvature': curvature.data,
                }, args.model_path[:-3] + '_hidisc_best.pt')
                args.logger.info("HIDISC state saved to {}.".format(args.model_path[:-3] + '_hidisc_best.pt'))





def test_kmeans(model, projection_head, test_loader, epoch, save_name, args):

    model.eval()

    all_feats = []
    targets = np.array([])
    mask = np.array([])

    args.logger.info('Collating features...')
    # First extract all features
    for batch_idx, (images, label, _) in enumerate(tqdm(test_loader)):

        device = next(model.parameters()).device
        images = images.to(device)

        # Pass features through base model and then additional learnable transform (linear layer)
        feats = model(images)
        feats = projection_head(feats)
        feats = torch.nn.functional.normalize(feats, dim=-1)

        all_feats.append(feats.detach().cpu().float().numpy())
        targets = np.append(targets, label.cpu().numpy())
        # After target_transform, old (known) classes are 0 .. num_labeled_classes-1
        mask = np.append(mask, np.array([x.item() < args.num_labeled_classes for x in label]))

    # -----------------------
    # K-MEANS
    # -----------------------
    args.logger.info('Fitting K-Means...')
    all_feats = np.concatenate(all_feats)
    kmeans = KMeans(n_clusters=args.num_labeled_classes + args.num_unlabeled_classes, random_state=0).fit(all_feats)
    preds = kmeans.labels_
    args.logger.info('Done!')

    # -----------------------
    # EVALUATE
    # -----------------------
    all_acc, old_acc, new_acc = log_accs_from_preds(y_true=targets, y_pred=preds, mask=mask, T=epoch, eval_funcs=args.eval_funcs, save_name=save_name, writer=args.writer)

    return all_acc, old_acc, new_acc


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='cluster', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--num_workers', default=4, type=int)   #default=16
    parser.add_argument('--eval_funcs', nargs='+', help='Which eval functions to use', default=['v1', 'v2'])

    parser.add_argument('--warmup_model_dir', type=str, default=None)
    parser.add_argument('--model_name', type=str, default='vit_dino', help='Format is {model_name}_{pretrain}')
    parser.add_argument('--dataset_name', type=str, default='nwpu',
                        help='options: aid, nwpu, rssdivcs (and cifar10, cub, scars if loaders enabled)')
    parser.add_argument('--test_split', type=float, default=0.2,
                        help='Held-out test fraction per class for RS datasets (no official test split)')
    parser.add_argument('--prop_train_labels', type=float, default=0.5)
    parser.add_argument('--use_ssb_splits', type=str2bool, default=False)

    parser.add_argument('--grad_from_block', type=int, default=11)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--save_best_thresh', type=float, default=None)
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--epochs', default=50, type=int)
    parser.add_argument('--exp_root', type=str, default=exp_root)
    parser.add_argument('--transform', type=str, default='imagenet')

    parser.add_argument('--base_model', type=str, default='vit_dino')
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--sup_con_weight', type=float, default=0.5)
    parser.add_argument('--n_views', default=2, type=int)
    parser.add_argument('--contrast_unlabel_only', type=str2bool, default=False)
    parser.add_argument('--print_freq', default=10, type=int)
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--dino', type=str, default='v1')

    # hyperbolic
    parser.add_argument('--eval_only', action='store_true', default=False)
    parser.add_argument('--eval_model_path', default=None, type=str)
    parser.add_argument('--hyper_start_epoch', default=0, type=int)
    parser.add_argument('--hyper_end_epoch', default=200, type=int)
    parser.add_argument('--c', type=float, default=0.05, help='Curvature for the hyperbolic space.')
    
    parser.add_argument('--cr', type=float, default=2.3)
    parser.add_argument('--riemannian', type=bool, default=False)
    parser.add_argument('--hyp_dim', default=256, type=int)
    parser.add_argument('--hyper_max_weight', type=float, default=1.0)
    # ----------------------
    # INIT
    # ----------------------
    args = parser.parse_args()
    set_random_seed(args.seed)
    args.logger = logger
    args.logger.remove()
    args.logger.add(sys.stdout)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    args = get_class_splits(args)

    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)

    init_experiment(args, runner_name=[f'HIDISC_{args.dataset_name}'])
    args.logger.info(f'Dataset: {args.dataset_name} | known classes: {args.num_labeled_classes} | unknown: {args.num_unlabeled_classes}')
    args.logger.info(f'Using evaluation function {args.eval_funcs[0]} to print results')
    # Add a handler for stdout and configure it to log to stdout as well
    # args.logger.add(sys.stdout)

    # ----------------------
    # BASE MODEL
    # ----------------------
    if args.base_model == 'vit_dino':

        args.interpolation = 3
        args.crop_pct = 0.875
        pretrain_path = dino_pretrain_path

        # DINO version
        if args.dino == 'v1':
            model = vits1.__dict__['vit_base']()
        elif args.dino == 'v2':
            from models import vision_transformer2 as vits2
            model = vits2.__dict__['vit_base']()
            pretrain_path = dinov2_pretrain_path
        else:
            raise AttributeError('Unsupported DINO version')

        model.load_state_dict(torch.load(pretrain_path, map_location='cpu'))

        if args.warmup_model_dir is not None:
            args.logger.info(f'Loading weights from {args.warmup_model_dir}')
            model.load_state_dict(torch.load(args.warmup_model_dir, map_location='cpu'))

        model = model.to(device)

        # feat_dim fixed for ViT-B; image_size set by get_class_splits (224 for RS datasets)
        if not hasattr(args, 'image_size') or args.image_size is None:
            args.image_size = 224
        args.feat_dim = 768
        args.num_mlp_layers = 3
        args.mlp_out_dim = 256

        # ----------------------
        # HOW MUCH OF BASE MODEL TO FINETUNE
        # ----------------------
        for m in model.parameters():
            m.requires_grad = False

        # Only finetune layers from block 'args.grad_from_block' onwards
        for name, m in model.named_parameters():
            if 'block' in name:
                block_num = int(name.split('.')[1])
                if block_num >= args.grad_from_block:
                    m.requires_grad = True
    else:
        raise NotImplementedError

    # --------------------
    # CONTRASTIVE TRANSFORM
    # --------------------
    train_transform, test_transform = get_transform(args.transform, image_size=args.image_size, args=args)
    train_transform = ContrastiveLearningViewGenerator(base_transform=train_transform, n_views=args.n_views)

    # --------------------
    # DATASETS
    # --------------------
    train_dataset, test_dataset, unlabelled_train_examples_test, datasets = get_datasets(args.dataset_name, train_transform, test_transform, args)

    # --------------------
    # SAMPLER
    # Sampler which balances labelled and unlabelled examples in each batch
    # --------------------
    label_len = len(train_dataset.labelled_dataset)
    unlabelled_len = len(train_dataset.unlabelled_dataset)
    sample_weights = [1 if i < label_len else label_len / unlabelled_len for i in range(len(train_dataset))]
    sample_weights = torch.DoubleTensor(sample_weights)
    sampler = torch.utils.data.WeightedRandomSampler(sample_weights, num_samples=len(train_dataset))

    # --------------------
    # DATALOADERS
    # --------------------
    train_loader = DataLoader(train_dataset, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=False, sampler=sampler, drop_last=True)
    test_loader_unlabelled = DataLoader(unlabelled_train_examples_test, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=False)
    test_loader_labelled = DataLoader(test_dataset, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=False)

    # ----------------------
    # PROJECTION HEAD
    # ----------------------
    mlp = vits1.__dict__['DINOHead2'](in_dim=args.feat_dim, bottleneck_dim=args.hyp_dim)

    # hyperbolic projection
    projection_head = mlp
    projection_head = projection_head.to(device)

    # ----------------------
    # TRAIN
    # and --eval_only if you only want to evaluate a trained model without training
    # ----------------------
    if args.eval_only:
        assert args.eval_model_path is not None, "Provide --eval_model_path"

        print(f'Loading model from {args.eval_model_path}')
        model.load_state_dict(torch.load(args.eval_model_path, map_location='cpu'))
        model = model.to(device)
        model.eval()

        # 🔥 FIX: load projection head
        proj_path = args.eval_model_path.replace(
        'model_best.pt', 'model_proj_head_best.pt')
        print(f'Loading projection head from {proj_path}')
        projection_head.load_state_dict(torch.load(proj_path, map_location='cpu'))
        projection_head = projection_head.to(device)
        projection_head.eval()

        with torch.no_grad():
            args.logger.info('Testing on unlabelled training data...')
            all_acc, old_acc, new_acc = test_kmeans(
                model, projection_head, test_loader_unlabelled, epoch=0,
                save_name='Train ACC Unlabelled', args=args
            )

            args.logger.info('Testing on disjoint test set...')
            all_acc_test, old_acc_test, new_acc_test = test_kmeans(
                model, projection_head, test_loader_labelled, epoch=0,
                save_name='Test ACC', args=args
            )

        args.logger.info(
            'Train Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(
                all_acc, old_acc, new_acc)
        )
        args.logger.info(
            'Test Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(
                all_acc_test, old_acc_test, new_acc_test)
        )

        exit()
    
    else:
        train(projection_head, model, train_loader, test_loader_labelled, test_loader_unlabelled, args)