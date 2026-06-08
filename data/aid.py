"""
GCD splits for AID (ImageFolder: root/<class_name>/*.jpg).

Unlike CIFAR-10, AID has no official train/test files — we hold out test_split (default 20%)
per class first, then build labelled / unlabelled only on the train portion (like CIFAR train split).

Tiny example (15 known + 15 unknown classes, test_split=0.2, prop_train_labels=0.5):
  - full corpus:        all images under aid_root (30 classes; count varies by class)
  - train pool (80%):   used for GCD labelled + unlabelled
  - test (20%):         disjoint eval set, all 30 classes
  - train_labelled:     50% of known-class train images (see __main__ output for exact counts)
  - train_unlabelled:   rest of train pool
  - overlap labelled/unlabelled and train/test: empty (by uq_idx)

ImageFolder labels = sorted class folder names (alphabetical). range(15) = first 15 folders.

Run from repo root:  python -m data.aid
Or directly:        python data/aid.py
"""

import sys
from pathlib import Path

_HYPCD_ROOT = Path(__file__).resolve().parent.parent
if __name__ == '__main__' and str(_HYPCD_ROOT) not in sys.path:
    sys.path.insert(0, str(_HYPCD_ROOT))

import numpy as np
from torchvision.datasets import ImageFolder
from copy import deepcopy

from data.data_utils import subsample_instances
from config import aid_root


class CustomAID(ImageFolder):
    """AID + stable image id (uq_idx). Example: position 42 keeps uq_idx=42 after subsampling."""

    def __init__(self, root, transform=None):
        super().__init__(root=root, transform=transform)
        self.uq_idxs = np.array(range(len(self)))

    def __getitem__(self, index):
        img, label = super().__getitem__(index)
        uq_idx = self.uq_idxs[index]
        return img, label, uq_idx


def subsample_dataset(dataset, idxs):
    """
    Keep only rows at positions idxs (ImageFolder uses samples/targets, not CIFAR's data array).
    Example: idxs=[0, 5, 9] -> 3 images; uq_idxs stay [0, 5, 9].
    """
    if len(idxs) > 0:
        idxs = np.asarray(idxs)
        dataset.samples = [dataset.samples[i] for i in idxs]
        dataset.targets = [dataset.targets[i] for i in idxs]
        dataset.uq_idxs = dataset.uq_idxs[idxs]
        return dataset
    return None


def positions_for_uq_idxs(dataset, uq_idxs_to_keep):
    """
    Map global uq_idxs -> row positions in this dataset.
    Needed after train/test holdout: uq_idx may not equal row index in whole_training_set.
    """
    uq_set = set(uq_idxs_to_keep)
    return np.array([i for i, uq in enumerate(dataset.uq_idxs) if uq in uq_set])


def subsample_classes(dataset, include_classes=range(15)):
    """
    Keep only images whose label is in include_classes (known / old classes for GCD).
    Example: include_classes=range(2) -> only the first two alphabetical class folders.
    """
    cls_idxs = [x for x, t in enumerate(dataset.targets) if t in include_classes]
    return subsample_dataset(dataset, cls_idxs)


def get_train_test_indices(dataset, test_split=0.2, seed=0):
    """
    Stratified train/test split on the full corpus (AID has no built-in test set).
    Example: 200 images/class, test_split=0.2 -> 160 train + 40 test per class.
    Returns positions in dataset (not uq_idx).
    """
    rng = np.random.default_rng(seed)
    train_idxs, test_idxs = [], []
    targets = np.array(dataset.targets)
    for cls in np.unique(targets):
        cls_idxs = np.where(targets == cls)[0]
        n_test = int(test_split * len(cls_idxs))
        v_ = rng.choice(cls_idxs, size=n_test, replace=False)
        t_ = [i for i in cls_idxs if i not in set(v_)]
        train_idxs.extend(t_)
        test_idxs.extend(v_)
    return np.array(train_idxs), np.array(test_idxs)


def get_train_val_indices(train_dataset, val_split=0.2):
    """
    Per-class train/val split on the labelled pool (optional, same as cifar.py).
    Example: 100 labelled images in class 0, val_split=0.2 -> 80 train, 20 val.
    """
    train_classes = np.unique(train_dataset.targets)
    train_idxs, val_idxs = [], []
    targets = np.array(train_dataset.targets)
    for cls in train_classes:
        cls_idxs = np.where(targets == cls)[0]
        n_val = int(val_split * len(cls_idxs))
        v_ = np.random.choice(cls_idxs, replace=False, size=n_val)
        t_ = [i for i in cls_idxs if i not in set(v_)]
        train_idxs.extend(t_)
        val_idxs.extend(v_)
    return train_idxs, val_idxs


def get_aid_datasets(train_transform, test_transform,
                     train_classes=range(15),
                     prop_train_labels=0.8,
                     split_train_val=False,
                     test_split=0.2,
                     seed=0):
    """
    Build GCD splits mirroring cifar.get_cifar_10_datasets and data.nwpu.get_nwpu_datasets.

    Example with train_classes=range(15), prop_train_labels=0.8, test_split=0.2:
      Step 0: load all images from aid_root (30 classes)
      Step 1: train pool (80%) | test (20%) — disjoint by uq_idx
      Step 2: known classes on train pool only
      Step 3: labelled = prop_train_labels fraction of known-class train images
      Step 4: unlabelled = rest of train pool (by uq_idx)
      Step 5: test = held-out 20% (all 30 classes)
    """
    np.random.seed(seed)

    # Step 0: full ImageFolder (30 class subfolders under aid_root)
    full_dataset = CustomAID(root=aid_root, transform=train_transform)

    # Step 1: train / test holdout (fixes old bug: train and test were the same images)
    train_idxs, test_idxs = get_train_test_indices(full_dataset, test_split=test_split, seed=seed)
    whole_training_set = subsample_dataset(deepcopy(full_dataset), train_idxs)
    test_dataset = subsample_dataset(deepcopy(full_dataset), test_idxs)
    test_dataset.transform = test_transform

    # Step 2-3: known classes only, then prop_train_labels fraction as labelled
    train_dataset_labelled = subsample_classes(
        deepcopy(whole_training_set), include_classes=train_classes
    )
    subsample_indices = subsample_instances(
        train_dataset_labelled, prop_indices_to_subsample=prop_train_labels
    )
    train_dataset_labelled = subsample_dataset(train_dataset_labelled, subsample_indices)

    # Optional val split on labelled pool
    val_train_idxs, val_idxs = get_train_val_indices(train_dataset_labelled)
    train_dataset_labelled_split = subsample_dataset(deepcopy(train_dataset_labelled), val_train_idxs)
    val_dataset_labelled_split = subsample_dataset(deepcopy(train_dataset_labelled), val_idxs)
    val_dataset_labelled_split.transform = test_transform

    # Step 4: unlabelled = train pool images not in labelled pool (match by uq_idx, index by position)
    unlabelled_uqs = set(whole_training_set.uq_idxs) - set(train_dataset_labelled.uq_idxs)
    unlabelled_pos = positions_for_uq_idxs(whole_training_set, unlabelled_uqs)
    train_dataset_unlabelled = subsample_dataset(deepcopy(whole_training_set), unlabelled_pos)

    train_dataset_labelled = train_dataset_labelled_split if split_train_val else train_dataset_labelled
    val_dataset_labelled = val_dataset_labelled_split if split_train_val else None

    return {
        'train_labelled': train_dataset_labelled,
        'train_unlabelled': train_dataset_unlabelled,
        'val': val_dataset_labelled,
        'test': test_dataset,
    }


if __name__ == '__main__':
    # Matches get_class_splits('aid'): 15 known + 15 unknown; prop=0.5 for easy sanity checks
    x = get_aid_datasets(
        None, None,
        split_train_val=False,
        train_classes=range(15),
        prop_train_labels=0.5,
        test_split=0.2,
        seed=0,
    )

    print('Printing lens...')
    for k, v in x.items():
        if v is not None:
            print(f'{k}: {len(v)}')

    print('Printing labelled and unlabelled overlap (should be empty set)...')
    print(set.intersection(set(x['train_labelled'].uq_idxs), set(x['train_unlabelled'].uq_idxs)))

    train_uq = set(x['train_labelled'].uq_idxs) | set(x['train_unlabelled'].uq_idxs)
    test_uq = set(x['test'].uq_idxs)
    print('Printing train vs test overlap (should be empty set)...')
    print(train_uq & test_uq)

    print('Printing total instances in train pool (labelled + unlabelled)...')
    print(len(train_uq))

    print(f'Num classes in full test set: {len(set(x["test"].targets))}')
    print(f'Num Labelled Classes: {len(set(x["train_labelled"].targets))}')
    print(f'Num Unlabelled Classes (in train pool): {len(set(x["train_unlabelled"].targets))}')
    print(f'Len labelled set: {len(x["train_labelled"])}')
    print(f'Len unlabelled set: {len(x["train_unlabelled"])}')
