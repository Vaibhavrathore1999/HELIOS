import argparse
import inspect
import os
import random
import math
import torch
import numpy as np
import torch.nn as nn
import hyptorch.nn as hypnn

from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.optim import SGD, lr_scheduler
from sklearn.cluster import KMeans
from project_utils.cluster_utils import AverageMeter
from project_utils.general_utils import init_experiment, get_mean_lr, str2bool
from project_utils.cluster_and_log_utils import log_accs_from_preds
from methods.clustering.faster_mix_k_means_pytorch import K_Means as SemiSupKMeans
from models import vision_transformer as vits1
from data.augmentations import get_transform
from data.get_datasets import get_datasets, get_class_splits
from tqdm import tqdm

from config import exp_root, dino_pretrain_path, dinov2_pretrain_path

from hyptorch.pmath import dist_matrix, expmap0, project



def set_random_seed(seed: int) -> None:
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def busemann_distance(x, p_ideal):
    """Busemann function for points x inside the Poincare ball toward ideal
    boundary prototypes p_ideal (||p||=1).
    B_p(x) = log(||x - p||^2 / (1 - ||x||^2))
    x: [N, d], p_ideal: [K, d] with ||p_ideal||=1
    Returns: [N, K]
    """
    x_norm_sq = x.pow(2).sum(dim=-1, keepdim=True)
    dist_sq = x_norm_sq + 1.0 - 2 * torch.matmul(x, p_ideal.T)
    denom = torch.clamp(1.0 - x_norm_sq, min=1e-5)
    return torch.log(torch.clamp(dist_sq, min=1e-8) / denom)


class AdaptiveCurvature(nn.Module):
    def __init__(self, max_levels=5, c_init=0.05):
        super().__init__()
        self.raw_c = nn.Parameter(torch.full((max_levels,), math.log(math.exp(c_init) - 1)))

    def forward(self, level_idx):
        level_idx = min(int(level_idx), self.raw_c.numel() - 1)
        c_val = F.softplus(self.raw_c[level_idx])
        # Safety: if NaN detected, return safe default
        if torch.isnan(c_val) or torch.isinf(c_val):
            return torch.tensor(0.05, device=self.raw_c.device)
        return torch.clamp(c_val, min=1e-6, max=1.0)

    def get_all(self):
        return F.softplus(self.raw_c)

    def volume_matching_loss(self, radii, branching_factors, dim):
            loss = torch.tensor(0.0, device=self.raw_c.device)
            for l in range(len(branching_factors)):
                c_l = self.forward(l)
                c_l = torch.clamp(c_l, min=1e-6, max=1.0)
                sqrt_c = torch.sqrt(c_l)

                # Detach delta_r so gradients only flow to the curvature parameter
                delta_r = torch.clamp(radii[l].detach(), min=1e-6, max=100.0)

                bf = torch.clamp(branching_factors[l].float(), min=1.0001, max=1000.0)
                target = torch.log(bf)

                # Removed the (dim - 1) explosion factor
                predicted = sqrt_c * delta_r

                predicted = torch.clamp(predicted, min=-20.0, max=20.0)
                loss = loss + (predicted - target).pow(2)
            return loss

class EvidentialHead(nn.Module):
    def __init__(self, in_dim, num_clusters):
        super().__init__()
        self.evidence_layer = nn.Linear(in_dim, num_clusters)
        self.softplus = nn.Softplus()

    def forward(self, x):
        evidence = self.softplus(self.evidence_layer(x))
        # Clamp evidence to prevent torch.lgamma from returning Inf/NaN
        return torch.clamp(evidence, min=1e-6, max=50.0)


def dirichlet_kl_divergence(alpha, num_classes):
    """KL(Dir(alpha) || Dir(1,...,1)) for regularization."""
    ones = torch.ones_like(alpha)
    sum_alpha = alpha.sum(dim=-1, keepdim=True)
    kl = (torch.lgamma(sum_alpha) - torch.lgamma(torch.tensor(float(num_classes), device=alpha.device))
          - torch.lgamma(alpha).sum(dim=-1, keepdim=True)
          + ((alpha - ones) * (torch.digamma(alpha) - torch.digamma(sum_alpha))).sum(dim=-1, keepdim=True))
    return kl.mean()


class ContrastiveLearningViewGenerator(object):
    """Take two random crops of one image as the query and key."""

    def __init__(self, base_transform, n_views=2):
        self.base_transform = base_transform
        self.n_views = n_views

    def __call__(self, x):
        return [self.base_transform(x) for i in range(self.n_views)]


def contrastive_pair(tangent, z, groups, c, weights, temperature, instance=None, smoothing=1.0):
    """Equations 5 and 11–14. Keep the certainty of both members of a pair."""
    diagonal = torch.eye(len(groups), dtype=torch.bool, device=z.device)
    positive = (groups[:, None] == groups[None, :]) & ~diagonal
    target = F.normalize(positive.float(), p=1, dim=1)
    if instance is not None:
        same = (instance[:, None] == instance[None, :]) & ~diagonal
        target = (1 - smoothing) * same.float() + smoothing * target
    target = target * weights

    def loss(similarity):
        logits = (similarity / temperature).masked_fill(diagonal, -torch.inf)
        log_prob = F.log_softmax(logits, dim=1).masked_fill(diagonal, 0)
        return -(target * log_prob).sum(dim=1).mean()

    unit = F.normalize(tangent, dim=1)
    return loss(unit @ unit.T), loss(-dist_matrix(z, z, c=c))


class BalancedBatchSampler:
    """Each batch has equal numbers from the labelled and unlabelled pools."""

    def __init__(self, labelled, unlabelled, batch_size):
        self.labelled = labelled
        self.unlabelled = unlabelled
        self.half = batch_size // 2
        self.steps = (labelled + unlabelled) // batch_size

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            left = torch.randint(self.labelled, (self.half,))
            right = torch.randint(self.unlabelled, (self.half,)) + self.labelled
            yield torch.cat([left, right]).tolist()


def ball(tangent, c):
    """Map a shared tangent vector separately for each level (Eq. 2)."""
    return project(expmap0(tangent, c=c), c=c)


def train(projection_head, model, train_loader, test_loader, unlabelled_train_loader, merge_train_loader, args, adaptive_c, evidence_head):
    all_params = list(projection_head.parameters()) + list(model.parameters())
    if adaptive_c is not None:
        all_params += list(adaptive_c.parameters())
    if evidence_head is not None:
        all_params += list(evidence_head.parameters())
    optimizer = SGD(all_params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)

    exp_lr_scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 1e-3)

    best_epoch = 0
    mean_gaps = None

    best_test_acc_lab = -1.0
    unsupervised_smoothing = args.unsupervised_smoothing
    train_report_interval = args.train_report_interval
    prototype_extraction_interval = args.prototype_extraction_interval
    for epoch in range(args.epochs):
        loss_record = AverageMeter()
        train_acc_record = AverageMeter()

        loss_cons_record = AverageMeter()

        with torch.no_grad():
            if epoch % prototype_extraction_interval == 0:
                projection_head.eval()
                encoder = nn.Sequential(model, projection_head[0])
                uq_index, all_preds, cluster_protos_list, preds_ind_list, metrics = extract_labeled_protos(encoder, merge_train_loader, args=args)
                # Measure finite centroid radii before projecting directions to the boundary.
                radii = []
                branching_factors = []
                for i, centers in enumerate(cluster_protos_list):
                    c = adaptive_c(i)
                    points = ball(centers, c)
                    radii.append(dist_matrix(points, torch.zeros_like(points[:1]), c=c).flatten())
                    cluster_protos_list[i] = F.normalize(points, dim=1)
                gaps = [(r[preds_ind_list[i]] - radii[i+1][preds_ind_list[i+1]]).abs().mean()
                        for i, r in enumerate(radii[:-1])]
                gaps.append(radii[-1].mean())  # The root is at the origin.
                current = torch.stack(gaps)
                if mean_gaps is None:
                    mean_gaps = current
                else:
                    mean_gaps.lerp_(current, 1 - args.cluster_momentum)
                radii_for_curvature = mean_gaps

                for i in range(len(preds_ind_list) - 1):
                    k_current = cluster_protos_list[i].shape[0]
                    k_next = cluster_protos_list[i + 1].shape[0]
                    branching_factors.append(torch.tensor(float(k_current) / max(k_next, 1), device=device))
                if len(preds_ind_list) > 0:
                    branching_factors.append(torch.tensor(2.0, device=device))


        projection_head.train()
        model.train()

        for batch_idx, batch in enumerate(tqdm(train_loader)):
            loss_angle, loss_distance = 0.0, 0.0

            images, class_labels, uq_idxs, mask_lab = batch
            mask_lab = mask_lab[:, 0]

            class_labels, mask_lab = class_labels.to(device), mask_lab.to(device).bool()
            images = torch.cat(images, dim=0).to(device)

            # Extract features with base model
            features = model(images)

            # Pass features through projection head
            all_features = features.detach()
            tangent = projection_head[0](features)
            if args.cr > 0:
                tangent = tangent * (args.cr / tangent.norm(dim=1, keepdim=True).clamp_min(args.cr))
            c_level0 = adaptive_c(0)
            features = ball(tangent, c_level0)

            # Evidential uncertainty
            evidence = evidence_head(all_features)
            alpha = evidence + 1
            S = alpha.sum(dim=-1, keepdim=True)
            num_clusters_total = args.num_labeled_classes + args.num_unlabeled_classes
            uncertainty = num_clusters_total / S
            certainty = 1.0 - uncertainty
            joint_certainty = certainty @ certainty.T

            labelled = mask_lab.repeat(2)
            categories = class_labels[mask_lab].repeat(2)
            weights = joint_certainty.detach()
            sup_con_loss_angle, sup_con_loss = contrastive_pair(
                tangent[labelled], features[labelled], categories, c_level0,
                weights[labelled][:, labelled], args.temperature)

            # The first positive is the other view. At coarser levels, each
            # positive set also contains images assigned to the same parent.
            unseen = ~labelled
            instance = torch.arange(len(mask_lab), device=device)[~mask_lab].repeat(2)
            contrastive_loss_angle = contrastive_loss = 0.0
            for i, directions in enumerate(cluster_protos_list):
                c = adaptive_c(i)
                z = ball(tangent, c)
                with torch.no_grad():
                    distances = busemann_distance(c.sqrt() * z, directions)
                    first, second = distances.chunk(2)
                    assignments = (first + second).argmin(dim=1)
                    if i == 0:
                        pseudo_labels_l0 = assignments
                        contrastive_logits = -distances[labelled]
                        contrastive_labels = categories
                groups = instance if i == 0 else assignments[~mask_lab].repeat(2)
                angle, distance = contrastive_pair(
                    tangent[unseen], z[unseen], groups, c, weights[unseen][:, unseen],
                    args.temperature, instance, unsupervised_smoothing)
                contrastive_loss_angle += angle
                contrastive_loss += distance

            loss_distance = args.sup_con_weight * sup_con_loss + (1 - args.sup_con_weight) * contrastive_loss
            loss_angle = args.sup_con_weight * sup_con_loss_angle + (1 - args.sup_con_weight) * contrastive_loss_angle

            # Total contrastive loss with angle-to-distance schedule
            lambda_distance = (epoch - (args.hyper_start_epoch - 1)) / ((args.hyper_end_epoch - 1) - (args.hyper_start_epoch - 1))
            lambda_distance = torch.max(torch.tensor([0, lambda_distance])).item()
            lambda_distance = torch.min(torch.tensor([1, lambda_distance])).item()
            lambda_distance = lambda_distance * args.hyper_max_weight

            loss_in = (1 - lambda_distance) * loss_angle + lambda_distance * loss_distance

            # Volume-matching curvature regularization
            vol_loss = torch.tensor(0.0, device=device)
            if adaptive_c is not None and len(branching_factors) > 0:
                vol_loss = adaptive_c.volume_matching_loss(
                    radii_for_curvature[:len(branching_factors)],
                    branching_factors[:len(branching_factors)],
                    dim=args.mlp_out_dim
                )
                loss_in = loss_in + args.c_reg_weight * vol_loss

            # Evidential Deep Learning loss (Sensoy et al. 2018).
            evid_fit_loss = torch.tensor(0.0, device=device)
            kl_loss = torch.tensor(0.0, device=device)
            lambda_kl = 0.0
            if evidence_head is not None:
                evid_target = torch.where(mask_lab, class_labels, pseudo_labels_l0).long()
                evid_target_full = torch.cat([evid_target, evid_target], dim=0)
                y_onehot = F.one_hot(evid_target_full, num_clusters_total).float()

                if args.evid_fit_weight > 0:
                    # Bayes-risk MSE: Sum_k (y_k - alpha_k/S)^2 + alpha_k(S-alpha_k)/(S^2(S+1))
                    p = alpha / S
                    err_term = (y_onehot - p).pow(2).sum(dim=-1)
                    var_term = (alpha * (S - alpha) / (S.pow(2) * (S + 1))).sum(dim=-1)
                    evid_fit_loss = (err_term + var_term).mean()

                    # KL uses the masked concentration alpha_tilde = y + (1-y)*alpha,
                    # so evidence at the (pseudo-)label class is never penalized --
                    # only evidence assigned to the wrong classes is pulled to 1.
                    alpha_tilde = y_onehot + (1 - y_onehot) * alpha
                    kl_loss = dirichlet_kl_divergence(alpha_tilde, num_clusters_total)
                else:
                    kl_loss = dirichlet_kl_divergence(alpha, num_clusters_total)

                if args.evid_anneal_epochs > 0:
                    lambda_kl = min(1.0, epoch / args.evid_anneal_epochs)
                else:
                    lambda_kl = 1.0

                loss_in = loss_in + args.evidence_reg_weight * (args.evid_fit_weight * evid_fit_loss + lambda_kl * kl_loss)

            # Train acc
            _, pred = contrastive_logits.max(1)
            acc = (pred == contrastive_labels).float().mean().item()
            train_acc_record.update(acc, pred.size(0))

            loss_cons_record.update(loss_in.item(), class_labels.size(0))
            loss = loss_in
            loss_record.update(loss.item(), class_labels.size(0))
            optimizer.zero_grad()
            loss.backward()
            # Clip gradients to prevent explosion, especially for adaptive curvature
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=5.0)
            optimizer.step()

            # Recover non-finite parameters
            if adaptive_c is not None:
                with torch.no_grad():
                    if torch.isnan(adaptive_c.raw_c).any() or torch.isinf(adaptive_c.raw_c).any():
                        print(f"WARNING: NaN/Inf detected in adaptive_c at epoch {epoch}, batch {batch_idx}. Resetting...")
                        adaptive_c.raw_c.data = torch.full_like(adaptive_c.raw_c, math.log(math.exp(args.c) - 1))
            if evidence_head is not None:
                for param in evidence_head.parameters():
                    if torch.isnan(param).any() or torch.isinf(param).any():
                        print(f"WARNING: NaN/Inf detected in evidence_head at epoch {epoch}, batch {batch_idx}. Resetting...")
                        param.data.zero_()

            # Print all loss components for monitoring
            print(f'[E:{epoch} B:{batch_idx:3d}] Total={loss.item():.4f} | '
                  f'Contra={contrastive_loss.item():.4f} ContraAngle={contrastive_loss_angle.item():.4f} | '
                  f'SupCon={sup_con_loss.item():.4f} SupConAngle={sup_con_loss_angle.item():.4f} | '
                  f'LossDist={loss_distance:.4f} LossAngle={loss_angle:.4f} | '
                  f'VolLoss={vol_loss.item():.6f} KL={kl_loss.item():.6f} EDLFit={evid_fit_loss.item():.6f} LambdaKL={lambda_kl:.4f} | '
                  f'Lambda={lambda_distance:.3f}')

        print('Epoch: {} Avg Loss: {:.3f} | Constrastive: {:.3f} '.format(epoch, loss_record.avg, loss_cons_record.avg))

        with torch.no_grad():
            if (epoch + 1) % train_report_interval == 0:
                print('Testing on unlabelled examples in the training data...')
                all_acc, old_acc, new_acc = test_kmeans(model, unlabelled_train_loader, epoch=epoch, save_name='Train ACC Unlabelled', args=args, Use_GPU=args.gpu_clustering)
            else:
                all_acc, old_acc, new_acc = metrics["all_acc"], metrics["old_acc"], metrics["new_acc"]
            print('Testing on disjoint test set...')
            all_acc_test, old_acc_test, new_acc_test = test_kmeans(model, test_loader, epoch=epoch, save_name='Test ACC', args=args, Use_GPU=args.gpu_clustering)

        args.writer.add_scalar('Loss', loss_record.avg, epoch)
        args.writer.add_scalar('Train Acc Labelled Data', train_acc_record.avg, epoch)
        args.writer.add_scalar('LR', get_mean_lr(optimizer), epoch)

        if (epoch + 1) % train_report_interval == 0:
            print('Train Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc, old_acc, new_acc))
            print('Test Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc_test, old_acc_test, new_acc_test))

        # Step schedule
        exp_lr_scheduler.step()

        def save_checkpoint(suffix):
            base = os.path.join(args.model_dir, 'model')
            torch.save(model.state_dict(), base + suffix)
            torch.save(projection_head.state_dict(), base + '_proj_head' + suffix)
            torch.save(evidence_head.state_dict(), base + '_evidence_head' + suffix)
            torch.save({
                'directions': cluster_protos_list[0].detach().cpu(),
                'curvature': adaptive_c(0).detach().cpu(),
                'dino': args.dino,
                'dataset': args.dataset_name,
                'classes': train_loader.dataset.labelled_dataset.classes,
                'known': args.train_classes,
                'seed': args.seed,
                'prop_train_labels': args.prop_train_labels,
                'clip': args.cr,
            }, base + '_prototypes' + suffix)
            torch.save({
                'state_dict': adaptive_c.state_dict(),
                'epoch': epoch,
                'max_hierarchy_levels': args.max_hierarchy_levels,
                'c_init': args.c,
            }, base + '_adaptive_c' + suffix)

        save_checkpoint('.pt')
        if old_acc_test > best_test_acc_lab:
            save_checkpoint('_best.pt')
            best_test_acc_lab = old_acc_test
            best_epoch = epoch
        print(f'Best test Old accuracy {best_test_acc_lab:.4f} at epoch {best_epoch}')


def extract_labeled_protos(model, train_loader, args):
    model.eval()

    all_feats = []
    targets = np.array([])
    mask = np.array([])
    ids = np.array([])
    mask_cls = np.array([])
    metrics = dict()

    for batch_idx, (images, label, uq_idx, mask_lab_) in enumerate(tqdm(train_loader)):
        images = images[0].to(device)
        label, mask_lab_ = label.to(device), mask_lab_.to(device).bool()

        # Pass features through base model and then additional learnable transform (linear layer)
        feats = model(images)
        # Safer normalization: add epsilon to prevent division by zero
        feats_norm = feats / (feats.norm(dim=-1, keepdim=True) + 1e-8)
        # Sanitize on GPU before moving to CPU
        feats_norm = torch.nan_to_num(feats_norm, nan=0.0, posinf=1.0, neginf=-1.0)
        all_feats.append(feats_norm.cpu().numpy())
        targets = np.append(targets, label.cpu().numpy())
        ids = np.append(ids, uq_idx.cpu().numpy())
        mask = np.append(mask, mask_lab_.cpu().bool().numpy())
        mask_cls = np.append(mask_cls, np.array([True if x.item() in range(len(args.train_classes)) else False for x in label]))

    mask = mask.astype(bool)
    mask_cls = mask_cls.astype(bool)
    # -----------------------
    # K-MEANS
    # -----------------------
    # print('Fitting K-Means...')
    all_feats = np.concatenate(all_feats)
    # Sanitize and clip to prevent extreme values
    all_feats = np.nan_to_num(all_feats, nan=0.0, posinf=1.0, neginf=-1.0)
    all_feats = np.clip(all_feats, -10.0, 10.0)
    l_feats = all_feats[mask]  # Get labelled set
    u_feats = all_feats[~mask]  # Get unlabelled set
    l_targets = targets[mask]  # Get labelled targets
    u_targets = targets[~mask]  # Get unlabelled targets
    n_samples = len(targets)

    if args.unbalanced:
        cluster_size = None
    else:
        cluster_size = math.ceil(n_samples / (args.num_labeled_classes + args.num_unlabeled_classes))
    kmeanssem = SemiSupKMeans(k=args.num_labeled_classes + args.num_unlabeled_classes, tolerance=1e-4,
                              max_iterations=10, init='k-means++',
                              n_init=1, random_state=None, n_jobs=None, pairwise_batch_size=1024,
                              mode=None, protos=None, cluster_size=cluster_size)

    l_feats, u_feats, l_targets, u_targets = (torch.from_numpy(x).to(device) for x in (l_feats, u_feats, l_targets, u_targets))

    kmeanssem.fit_mix(u_feats, l_feats, l_targets)
    all_preds = kmeanssem.labels_
    mask_cls = mask_cls[~mask]
    preds = all_preds.cpu().numpy()[~mask]
    all_acc, old_acc, new_acc = log_accs_from_preds(y_true=u_targets.cpu().numpy(), y_pred=preds, mask=mask_cls, eval_funcs=args.eval_funcs, save_name='SS-K-Means Train ACC Unlabelled', print_output=True)
    metrics["all_acc"], metrics["old_acc"], metrics["new_acc"] = all_acc, old_acc, new_acc
    prototype_higher = []
    prototypes = kmeanssem.cluster_centers_
    prototype_higher.append(prototypes.clone())
    n_labeled = args.num_labeled_classes
    n_novel = args.num_unlabeled_classes
    # Preserve the labelled-first loader order at every level. Repartitioning
    # by predicted class would silently permute the unlabelled examples.
    level_l_targets = l_targets.long()
    preds_higher = [all_preds.clone()]
    while n_labeled > 1:
        label_proto = prototype_higher[-1][:n_labeled].cpu().numpy()
        n_labeled = max(n_labeled // 2, 1)
        n_novel = max(n_novel // 2, 1)
        parents = KMeans(n_init=10, n_clusters=n_labeled, random_state=0).fit_predict(label_proto)
        level_l_targets = torch.from_numpy(parents).to(device).long()[level_l_targets]
        if args.unbalanced:
            cluster_size = None
        else:
            cluster_size = math.ceil(n_samples / (n_labeled + n_novel))
        # sskmeans on features with new level labels
        kmeans_higher = SemiSupKMeans(k=n_labeled + n_novel, tolerance=1e-4,
                                      max_iterations=10, init='k-means++',
                                      n_init=1, random_state=None, n_jobs=None, pairwise_batch_size=1024,
                                      mode=None, protos=None, cluster_size=cluster_size)
        kmeans_higher.fit_mix(u_feats, l_feats, level_l_targets)
        preds_level = kmeans_higher.labels_
        prototypes_level = kmeans_higher.cluster_centers_
        prototype_higher.append(prototypes_level.clone())
        preds_higher.append(preds_level.to(device).clone())

    return ids, all_preds, prototype_higher, preds_higher, metrics


@torch.no_grad()
def evaluate_prototypes(model, loader, support, args):
    """Assign images to the fixed finest-level directions (Eq. 10)."""
    import csv
    from pathlib import Path
    from scipy.optimize import linear_sum_assignment

    path = Path(args.eval_model_path)
    if path.name not in ('model.pt', 'model_best.pt'):
        raise ValueError('Keep the original model.pt or model_best.pt filename and its companion files')
    suffix = path.name[len('model'):]
    def companion(name):
        return torch.load(path.with_name('model_' + name + suffix), map_location='cpu', weights_only=True)

    state = companion('prototypes')
    if (state['dataset'] != args.dataset_name or state['dino'] != args.dino
            or state['classes'] != loader.dataset.classes or state['known'] != args.train_classes
            or state['seed'] != args.seed or state['prop_train_labels'] != args.prop_train_labels):
        raise ValueError('Dataset, class order, DINO version, seed and labelled fraction must match the checkpoint')
    directions = state['directions'].to(device)
    c = state['curvature'].to(device)
    head = nn.Sequential(vits1.DINOHead(in_dim=args.feat_dim, out_dim=directions.shape[1],
                                       nlayers=args.num_mlp_layers))
    head.load_state_dict(companion('proj_head'))
    head.to(device).eval()
    model.eval()
    def predict(data):
        predictions, targets = [], []
        for images, labels, _ in tqdm(data):
            tangent = head(model(images.to(device)))
            if state['clip'] > 0:
                radius = state['clip']
                tangent = tangent * (radius / tangent.norm(dim=1, keepdim=True).clamp_min(radius))
            distances = busemann_distance(c.sqrt() * ball(tangent, c), directions)
            predictions.append(distances.argmin(dim=1).cpu())
            targets.append(labels)
        return torch.cat(predictions).numpy(), torch.cat(targets).numpy()

    # Fit the known-class correspondence on labelled training data only (Sec. 4.7).
    known = args.num_labeled_classes
    count = len(directions)
    support_ids, support_labels = predict(support)
    votes = np.zeros((count, known), dtype=np.int64)
    np.add.at(votes, (support_ids, support_labels), 1)
    rows, cols = linear_sum_assignment(-votes)
    assignment = np.full(count, -1, dtype=np.int64)
    assignment[rows] = cols
    predictions, targets = predict(loader)
    if args.predictions:
        with open(args.predictions, 'w', newline='', encoding='utf-8') as output:
            writer = csv.writer(output)
            writer.writerow(['image', 'cluster'])
            for (filename, _), cluster in zip(loader.dataset.samples, predictions):
                writer.writerow([os.path.relpath(filename, loader.dataset.root), int(cluster)])
    # Novel classes have no support labels. Resolve the permutation of the
    # remaining cluster IDs for ACC only, after exporting raw predictions.
    remaining = np.flatnonzero(assignment < 0)
    novel = targets >= known
    votes = np.zeros((count, count - known), dtype=np.int64)
    np.add.at(votes, (predictions[novel], targets[novel] - known), 1)
    rows, cols = linear_sum_assignment(-votes[remaining])
    assignment[remaining[rows]] = known + cols
    correct = assignment[predictions] == targets
    old_acc = correct[~novel].mean() if (~novel).any() else float('nan')
    new_acc = correct[novel].mean() if novel.any() else float('nan')
    print(f'{args.eval_split}: All {correct.mean():.4f} | Old {old_acc:.4f} | New {new_acc:.4f}')
    return correct.mean(), old_acc, new_acc


@torch.no_grad()
def test_kmeans(model, test_loader, epoch, save_name, args, Use_GPU=True):
    model.eval()
    all_feats = []

    targets = np.array([])
    mask = np.array([])

    # First extract all features
    for batch_idx, (images, label, _) in enumerate(tqdm(test_loader)):
        images = images.to(device)
        # Pass features through base model and then additional learnable transform (linear layer)
        feats = model(images)
        # Safer normalization: add epsilon to prevent division by zero
        feats_norm = feats / (feats.norm(dim=-1, keepdim=True) + 1e-8)
        # Sanitize on GPU before moving to CPU
        feats_norm = torch.nan_to_num(feats_norm, nan=0.0, posinf=1.0, neginf=-1.0)
        all_feats.append(feats_norm.cpu().numpy())
        targets = np.append(targets, label.cpu().numpy())
        mask = np.append(mask, np.array([True if x.item() in range(len(args.train_classes)) else False for x in label]))

    # Get portion of mask_cls which corresponds to the unlabelled set
    mask = mask.astype(bool)
    all_feats = np.concatenate(all_feats)
    # Double sanitization: numpy side as well
    all_feats = np.nan_to_num(all_feats, nan=0.0, posinf=1.0, neginf=-1.0)
    # Ensure no extreme values that could cause issues
    all_feats = np.clip(all_feats, -10.0, 10.0)
    # -----------------------
    # EVALUATE
    # -----------------------
    if Use_GPU:
        from kmeans_pytorch import kmeans
        kmeans_signature = inspect.signature(kmeans).parameters
        kmeans_kwargs = dict(
            X=torch.from_numpy(all_feats).to(device),
            num_clusters=args.num_unlabeled_classes + args.num_labeled_classes,
            distance='euclidean',
            device=device,
        )
        if 'tqdm_flag' in kmeans_signature:
            kmeans_kwargs['tqdm_flag'] = False
        if 'iter_limit' in kmeans_signature:
            kmeans_kwargs['iter_limit'] = args.kmeans_iter_limit
        preds, prototypes = kmeans(**kmeans_kwargs)
        preds, prototypes = preds.cpu().numpy(), prototypes.cpu().numpy()
    else:
        kmeanss = KMeans(n_init=10, n_clusters=args.num_labeled_classes + args.num_unlabeled_classes, random_state=0).fit(all_feats)
        preds = kmeanss.labels_

    # -----------------------
    # EVALUATE
    # -----------------------
    all_acc, old_acc, new_acc = log_accs_from_preds(y_true=targets, y_pred=preds, mask=mask, T=epoch, eval_funcs=args.eval_funcs, save_name=save_name, writer=args.writer, print_output=args.eval_only)

    return all_acc, old_acc, new_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='HELIOS training and evaluation', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--eval_funcs', nargs='+', help='Which eval functions to use', choices=['v2'], default=['v2'])

    parser.add_argument('--dataset_name', type=str, default='aid', choices=['aid', 'nwpu', 'rssdivcs'])
    parser.add_argument('--prop_train_labels', type=float, default=0.5)

    parser.add_argument('--grad_from_block', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=5e-5)
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--exp_root', type=str, default=exp_root)
    parser.add_argument('--seed', default=1, type=int)

    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--sup_con_weight', type=float, default=0.35)
    parser.add_argument('--n_views', default=2, type=int, choices=[2])
    parser.add_argument('--mlp_out_dim', default=64, type=int)

    parser.add_argument('--cluster_momentum', type=float, default=0.9, help='EMA decay for radial gaps')

    parser.add_argument('--unsupervised_smoothing', type=float, default=1)

    parser.add_argument('--train_report_interval', default=200, type=int)
    parser.add_argument('--prototype_extraction_interval', default=1, type=int)

    parser.add_argument('--gpu_clustering', type=str2bool, default=False)
    parser.add_argument('--kmeans_iter_limit', type=int, default=100)
    parser.add_argument('--unbalanced', type=str2bool, default=False)
    parser.add_argument('--device', type=str, default='cuda:0', help='cpu or cuda:<index>')

    # hyperbolic
    parser.add_argument('--eval_only', action='store_true', default=False)
    parser.add_argument('--eval_model_path', default=None, type=str)
    parser.add_argument('--hyper_start_epoch', default=0, type=int)
    parser.add_argument('--hyper_end_epoch', type=int, help='Defaults to the training duration')
    parser.add_argument('--c', default=0.05, type=float)
    parser.add_argument('--cr', type=float, default=0)
    parser.add_argument('--riemannian', type=str2bool, default=False)
    parser.add_argument('--dino', default='v1', choices=['v1', 'v2'])
    parser.add_argument('--hyper_max_weight', default=1.0, type=float)

    # busemann + evidential + adaptive curvature
    parser.add_argument('--c_reg_weight', type=float, default=0.01)
    parser.add_argument('--evidence_reg_weight', type=float, default=0.1)

    parser.add_argument('--evid_fit_weight', type=float, default=1.0,
                        help='Weight of the evidential Bayes risk term')
    parser.add_argument('--evid_anneal_epochs', type=int, default=10,
                        help='Epochs to ramp up masked KL regularization')
    parser.add_argument('--eval_split', choices=['test', 'unlabelled'], default='unlabelled')
    parser.add_argument('--eval_method', choices=['busemann', 'kmeans'], default='busemann')
    parser.add_argument('--predictions', help='Optional CSV of image paths and predicted cluster IDs')
    args = parser.parse_args()
    if args.eval_only and not args.eval_model_path:
        parser.error('--eval_model_path is required with --eval_only')
    if args.batch_size < 2 or args.epochs < 1 or args.batch_size % 2:
        parser.error('Use a positive even batch size and at least one epoch')
    if args.hyper_end_epoch is None:
        args.hyper_end_epoch = args.epochs
    if min(args.prototype_extraction_interval, args.train_report_interval) < 1:
        parser.error('Intervals must be positive')
    if args.hyper_end_epoch <= args.hyper_start_epoch:
        parser.error('hyper_end_epoch must be greater than hyper_start_epoch')
    if args.temperature <= 0 or not 0 <= args.cluster_momentum < 1:
        parser.error('Require positive temperature and EMA decay in [0, 1)')
    if not 0 <= args.unsupervised_smoothing <= 1:
        parser.error('Require smoothing in [0, 1]')
    if args.c <= 0 or not 0 < args.prop_train_labels <= 1:
        parser.error('Require c > 0 and 0 < prop_train_labels <= 1')

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith('cuda') else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    args.device = str(device)
    print(f'Using device: {device}')
    args = get_class_splits(args)
    set_random_seed(args.seed)

    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)
    args.max_hierarchy_levels = args.num_labeled_classes.bit_length()

    args.interpolation = 3
    args.crop_pct = 0.875
    args.feat_dim = 768
    args.num_mlp_layers = 3
    train_transform, test_transform = get_transform('imagenet', image_size=args.image_size, args=args)
    train_transform = ContrastiveLearningViewGenerator(base_transform=train_transform, n_views=args.n_views)
    train_dataset, test_dataset, unlabelled_train_examples_test, _ = get_datasets(
        args.dataset_name, train_transform, test_transform, args)

    if args.dino == 'v1':
        model = vits1.vit_base()
        weights = dino_pretrain_path
    else:
        from models import vision_transformer2 as vits2
        model = vits2.vit_base()
        weights = dinov2_pretrain_path
    if args.eval_only:
        weights = args.eval_model_path
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    model.to(device)

    if args.eval_only:
        dataset = test_dataset if args.eval_split == 'test' else unlabelled_train_examples_test
        loader = DataLoader(dataset, num_workers=args.num_workers, batch_size=args.batch_size // 2)
        args.writer = None
        if args.eval_method == 'busemann':
            labelled = train_dataset.labelled_dataset
            labelled.transform = test_transform
            support = DataLoader(labelled, batch_size=args.batch_size // 2, num_workers=args.num_workers)
            evaluate_prototypes(model, loader, support, args)
        else:
            if args.predictions:
                parser.error('--predictions requires --eval_method busemann')
            test_kmeans(model, loader, epoch=0, save_name=args.eval_split, args=args,
                        Use_GPU=args.gpu_clustering)
        raise SystemExit(0)

    if len(train_dataset) < args.batch_size:
        parser.error('batch_size exceeds the training set size')
    init_experiment(args, runner_name=[f'HELIOS_{args.dataset_name}'])
    model.requires_grad_(False)
    for block in model.blocks[args.grad_from_block:]:
        block.requires_grad_(True)

    # --------------------
    # SAMPLER
    # Sampler which balances labelled and unlabelled examples in each batch
    # --------------------
    label_len = len(train_dataset.labelled_dataset)
    unlabelled_len = len(train_dataset.unlabelled_dataset)
    sampler = BalancedBatchSampler(label_len, unlabelled_len, args.batch_size)

    # --------------------
    # DATALOADERS
    # --------------------
    merge_train_loader = DataLoader(train_dataset, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=False)
    train_loader = DataLoader(train_dataset, num_workers=args.num_workers, batch_sampler=sampler)
    test_loader_unlabelled = DataLoader(unlabelled_train_examples_test, num_workers=args.num_workers, batch_size=int(args.batch_size / 2), shuffle=False)
    test_loader_labelled = DataLoader(test_dataset, num_workers=args.num_workers, batch_size=int(args.batch_size / 2), shuffle=False)

    # ----------------------
    # PROJECTION HEAD
    # ----------------------
    projection_head = vits1.__dict__['DINOHead'](in_dim=args.feat_dim, out_dim=args.mlp_out_dim, nlayers=args.num_mlp_layers)
    if args.cr != 0:
        hyperbolic_projector = hypnn.ToPoincare(c=args.c, ball_dim=args.mlp_out_dim, riemannian=args.riemannian, clip_r=args.cr).to(device)
    else:
        hyperbolic_projector = hypnn.ToPoincare(c=args.c, ball_dim=args.mlp_out_dim, riemannian=args.riemannian).to(device)
    projection_head = nn.Sequential(projection_head, hyperbolic_projector)
    projection_head.to(device)

    # ----------------------
    # ADAPTIVE CURVATURE + EVIDENTIAL HEAD
    # ----------------------
    adaptive_c = AdaptiveCurvature(max_levels=args.max_hierarchy_levels, c_init=args.c).to(device)
    evidence_head = EvidentialHead(in_dim=args.feat_dim, num_clusters=args.num_labeled_classes + args.num_unlabeled_classes).to(device)

    # ----------------------
    # TRAIN
    # ----------------------
    try:
        train(projection_head, model, train_loader, test_loader_labelled, test_loader_unlabelled,
              merge_train_loader, args, adaptive_c=adaptive_c, evidence_head=evidence_head)
    finally:
        args.writer.close()
