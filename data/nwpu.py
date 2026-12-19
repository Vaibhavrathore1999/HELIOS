"""
GCD splits for NWPU-RESISC45 (ImageFolder: root/<class_name>/*.jpg).

Unlike CIFAR-10, NWPU has no official train/test files — we hold out test_split (default 20%)
per class first, then build labelled / unlabelled only on the train portion (like CIFAR train split).

Tiny example (22 known + 23 unknown classes, 700 img/class, test_split=0.2, prop_train_labels=0.5):
  - full corpus:        31_500 images (45 classes), uq_idx 0..31499
  - train pool (80%):   25_200 images  -> used for GCD labelled + unlabelled
  - test (20%):          6_300 images  -> disjoint eval set, all 45 classes
  - train_labelled:     ~6_160  (50% of known-class train images)
  - train_unlabelled:   ~19_040 (rest of train pool)
  - overlap labelled/unlabelled: empty (by uq_idx)

ImageFolder labels = sorted class folder names (alphabetical). range(22) = first 22 folders A..V.

Run from repo root:  python -m data.nwpu
Or directly:        python data/nwpu.py
"""
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if __name__ == '__main__' and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
from torchvision.datasets import ImageFolder
from copy import deepcopy

from data.data_utils import subsample_instances
from config import nwpu_root


class CustomNWPU(ImageFolder):
    """NWPU + stable image id (uq_idx). Example: position 42 keeps uq_idx=42 after subsampling."""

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
    Needed after train/test holdout: uq_idx 5000 may be at position 120 in whole_training_set.
    (CIFAR does not need this because uq_idx always equals row index in the full train split.)
    """
    uq_set = set(uq_idxs_to_keep)
    return np.array([i for i, uq in enumerate(dataset.uq_idxs) if uq in uq_set])


def subsample_classes(dataset, include_classes=range(22)):
    """
    Keep only images whose label is in include_classes (known / old classes for GCD).
    Example: include_classes=range(2) -> only the first two alphabetical class folders.
    """
    cls_idxs = [x for x, t in enumerate(dataset.targets) if t in include_classes]
    return subsample_dataset(dataset, cls_idxs)


def get_train_test_indices(dataset, test_split=0.2, seed=0):
    """
    Stratified train/test split on the full corpus (NWPU has no built-in test set).
    Example: 700 images/class, test_split=0.2 -> 560 train + 140 test per class.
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


def get_nwpu_datasets(train_transform, test_transform,
                      train_classes=range(22),
                      prop_train_labels=0.8,
                      split_train_val=False,
                      test_split=0.2,
                      seed=0):
    """
    Build GCD splits mirroring cifar.get_cifar_10_datasets.

    Example with train_classes=range(22), prop_train_labels=0.8, test_split=0.2:
      Step 0: load 31_500 images from nwpu_root
      Step 1: train pool 25_200 | test 6_300 (disjoint by uq_idx)  [CIFAR: official train vs test]
      Step 2: known classes on train pool -> 12_320 images (22 * 560)
      Step 3: labelled -> 9_856 (80% of 12_320)
      Step 4: unlabelled = train pool minus labelled uq_idxs -> 15_344
      Step 5: test = held-out 6_300 (all 45 classes)
    """
    np.random.seed(seed)

    # Step 0: full ImageFolder (45 class subfolders under nwpu_root)
    full_dataset = CustomNWPU(root=nwpu_root, transform=train_transform)

    # Step 1: train / test holdout (fixes old bug: train and test were the same 31_500 images)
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

    # A validation split is only needed when explicitly requested.
    val_dataset_labelled = None
    if split_train_val:
        train_idxs, val_idxs = get_train_val_indices(train_dataset_labelled)
        train_dataset_labelled_split = subsample_dataset(deepcopy(train_dataset_labelled), train_idxs)
        val_dataset_labelled = subsample_dataset(deepcopy(train_dataset_labelled), val_idxs)
        if val_dataset_labelled is not None:
            val_dataset_labelled.transform = test_transform
        train_dataset_labelled = train_dataset_labelled_split

    # Step 4: unlabelled = train pool images not in labelled pool (match by uq_idx, index by position)
    unlabelled_uqs = set(whole_training_set.uq_idxs) - set(train_dataset_labelled.uq_idxs)
    unlabelled_pos = positions_for_uq_idxs(whole_training_set, unlabelled_uqs)
    train_dataset_unlabelled = subsample_dataset(deepcopy(whole_training_set), unlabelled_pos)

    return {
        'train_labelled': train_dataset_labelled,
        'train_unlabelled': train_dataset_unlabelled,
        'val': val_dataset_labelled,
        'test': test_dataset,
    }


if __name__ == '__main__':
  # Matches get_class_splits('nwpu'): 22 known + 23 unknown; prop=0.5 for easy sanity checks
    x = get_nwpu_datasets(
        None, None,
        split_train_val=False,
        train_classes=range(22),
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
