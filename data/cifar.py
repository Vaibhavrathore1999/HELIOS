"""
GCD (Generalized Category Discovery) splits for CIFAR.

Tiny example (CIFAR-10, classes 0-4 known, 5-9 unknown, prop_train_labels=0.5):
  - whole_training_set: 50_000 train images, uq_idx 0..49999
  - train_labelled:     ~12_500 images (half of 25k known-class images get labels)
  - train_unlabelled:   ~37_500 images (unknown classes + known-class images without labels)
  - test:               10_000 official test images (all 10 classes, disjoint from train)
Labelled and unlabelled partitions are disjoint (tracked via uq_idx).

Run from repo root:  python -m data.cifar
Or directly:        python data/cifar.py   (path bootstrap below)
"""
import sys
from pathlib import Path

# HypCD root on sys.path when this file is run as a script (not as python -m data.cifar)
_HYPCD_ROOT = Path(__file__).resolve().parent.parent
if __name__ == '__main__' and str(_HYPCD_ROOT) not in sys.path:
    sys.path.insert(0, str(_HYPCD_ROOT))

from torchvision.datasets import CIFAR10, CIFAR100
from copy import deepcopy
import numpy as np

from data.data_utils import subsample_instances
from config import cifar_10_root, cifar_100_root


class CustomCIFAR10(CIFAR10):
    """CIFAR-10 + stable image id (uq_idx). Example: image at position 42 keeps uq_idx=42 after subsampling."""

    def __init__(self, *args, **kwargs):

        super(CustomCIFAR10, self).__init__(*args, **kwargs)

        # uq_idx = permanent id in the original train split (0, 1, 2, ... len-1)
        self.uq_idxs = np.array(range(len(self)))

    def __getitem__(self, item):

        img, label = super().__getitem__(item)
        uq_idx = self.uq_idxs[item]  # e.g. returns (tensor, 3, 1042) for the 1042nd train image

        return img, label, uq_idx

    def __len__(self):
        return len(self.targets)


class CustomCIFAR100(CIFAR100):

    def __init__(self, *args, **kwargs):
        super(CustomCIFAR100, self).__init__(*args, **kwargs)

        self.uq_idxs = np.array(range(len(self)))

    def __getitem__(self, item):
        img, label = super().__getitem__(item)
        uq_idx = self.uq_idxs[item]

        return img, label, uq_idx

    def __len__(self):
        return len(self.targets)


def subsample_dataset(dataset, idxs):
    """
    Keep only rows at positions idxs. Example: idxs=[0, 5, 9] -> dataset shrinks to 3 images;
    their uq_idxs might be [0, 5, 9] so we can still tell which original images they were.
    """
    # Allow for setting in which all empty set of indices is passed

    if len(idxs) > 0:

        dataset.data = dataset.data[idxs]
        dataset.targets = np.array(dataset.targets)[idxs].tolist()
        dataset.uq_idxs = dataset.uq_idxs[idxs]

        return dataset

    else:

        return None


def subsample_classes(dataset, include_classes=(0, 1, 8, 9)):
    """
    Keep only images whose label is in include_classes.
    Example: include_classes=(0, 1) on CIFAR-10 train -> only cat (0) and dog (1) images remain.
    """
    cls_idxs = [x for x, t in enumerate(dataset.targets) if t in include_classes]

    target_xform_dict = {}
    for i, k in enumerate(include_classes):
        target_xform_dict[k] = i

    dataset = subsample_dataset(dataset, cls_idxs)

    # dataset.target_transform = lambda x: target_xform_dict[x]

    return dataset


def get_train_val_indices(train_dataset, val_split=0.2):
    """
    Per-class train/val split on the labelled pool.
    Example: class 0 has 100 labelled images, val_split=0.2 -> 80 train idxs, 20 val idxs.
    """
    train_classes = np.unique(train_dataset.targets)

    # Get train/val indices (positions in train_dataset, not uq_idx)
    train_idxs = []
    val_idxs = []
    for cls in train_classes:

        cls_idxs = np.where(train_dataset.targets == cls)[0]

        v_ = np.random.choice(cls_idxs, replace=False, size=((int(val_split * len(cls_idxs))),))
        t_ = [x for x in cls_idxs if x not in v_]

        train_idxs.extend(t_)
        val_idxs.extend(v_)

    return train_idxs, val_idxs


def get_cifar_10_datasets(train_transform, test_transform, train_classes=(0, 1, 8, 9),
                       prop_train_labels=0.8, split_train_val=False, seed=0):
    """
    Build GCD splits. Example with train_classes=range(5), prop_train_labels=0.8:
      Step 1: whole_training_set = 50k images (classes 0-9)
      Step 2: subsample_classes -> 25k images (classes 0-4 only)
      Step 3: subsample_instances(0.8) -> 20k labelled (80% of 25k)
      Step 4: unlabelled = 50k minus those 20k uq_idxs -> 30k (classes 5-9 + 5k unlabelled class 0-4)
      Step 5: test = separate 10k CIFAR test set
    """
    np.random.seed(seed)

    # Step 1: full official CIFAR train split (50_000 images)
    whole_training_set = CustomCIFAR10(root=cifar_10_root, transform=train_transform, train=True, download=True) #changed download=True to download=False(07.04.'26)

    # Step 2-3: known classes only, then keep only prop_train_labels fraction as "labelled"
    train_dataset_labelled = subsample_classes(deepcopy(whole_training_set), include_classes=train_classes)
    subsample_indices = subsample_instances(train_dataset_labelled, prop_indices_to_subsample=prop_train_labels)
    train_dataset_labelled = subsample_dataset(train_dataset_labelled, subsample_indices)

    # Optional: hold out 20% of labelled pool for validation (only used if split_train_val=True)
    train_idxs, val_idxs = get_train_val_indices(train_dataset_labelled)
    train_dataset_labelled_split = subsample_dataset(deepcopy(train_dataset_labelled), train_idxs)
    val_dataset_labelled_split = subsample_dataset(deepcopy(train_dataset_labelled), val_idxs)
    val_dataset_labelled_split.transform = test_transform

    # Step 4: everything not in the labelled pool (by uq_idx) -> unlabelled train set
    # e.g. if labelled has uq_idxs {1,5,9}, unlabelled gets all other ids from 0..49999
    unlabelled_indices = set(whole_training_set.uq_idxs) - set(train_dataset_labelled.uq_idxs)
    train_dataset_unlabelled = subsample_dataset(deepcopy(whole_training_set), np.array(list(unlabelled_indices)))

    # Step 5: official test split (10_000 images, disjoint from train)
    test_dataset = CustomCIFAR10(root=cifar_10_root, transform=test_transform, train=False, download =True)

    # split_train_val=False (default): use full labelled pool for training, val=None
    train_dataset_labelled = train_dataset_labelled_split if split_train_val else train_dataset_labelled
    val_dataset_labelled = val_dataset_labelled_split if split_train_val else None

    all_datasets = {
        'train_labelled': train_dataset_labelled,
        'train_unlabelled': train_dataset_unlabelled,
        'val': val_dataset_labelled,
        'test': test_dataset,
    }

    return all_datasets


def get_cifar_100_datasets(train_transform, test_transform, train_classes=range(80),
                       prop_train_labels=0.8, split_train_val=False, seed=0):
    """Same GCD pipeline as get_cifar_10_datasets; default 80 known + 20 unknown classes."""

    np.random.seed(seed)

    # Step 1: full CIFAR-100 train split (50_000 images)
    whole_training_set = CustomCIFAR100(root=cifar_100_root, transform=train_transform, train=True, download = True)

    # Get labelled training set which has subsampled classes, then subsample some indices from that
    train_dataset_labelled = subsample_classes(deepcopy(whole_training_set), include_classes=train_classes)
    subsample_indices = subsample_instances(train_dataset_labelled, prop_indices_to_subsample=prop_train_labels)
    train_dataset_labelled = subsample_dataset(train_dataset_labelled, subsample_indices)

    # Split into training and validation sets
    train_idxs, val_idxs = get_train_val_indices(train_dataset_labelled)
    train_dataset_labelled_split = subsample_dataset(deepcopy(train_dataset_labelled), train_idxs)
    val_dataset_labelled_split = subsample_dataset(deepcopy(train_dataset_labelled), val_idxs)
    val_dataset_labelled_split.transform = test_transform

    # Get unlabelled data
    unlabelled_indices = set(whole_training_set.uq_idxs) - set(train_dataset_labelled.uq_idxs)
    train_dataset_unlabelled = subsample_dataset(deepcopy(whole_training_set), np.array(list(unlabelled_indices)))

    # Get test set for all classes
    test_dataset = CustomCIFAR100(root=cifar_100_root, transform=test_transform, train=False, download = True)

    # Either split train into train and val or use test set as val
    train_dataset_labelled = train_dataset_labelled_split if split_train_val else train_dataset_labelled
    val_dataset_labelled = val_dataset_labelled_split if split_train_val else None

    all_datasets = {
        'train_labelled': train_dataset_labelled,
        'train_unlabelled': train_dataset_unlabelled,
        'val': val_dataset_labelled,
        'test': test_dataset,
    }

    return all_datasets


if __name__ == '__main__':

    x = get_cifar_10_datasets(None, None, split_train_val=False,
                         train_classes=range(5), prop_train_labels=0.5)

    print('Printing lens...')
    for k, v in x.items():
        if v is not None:
            print(f'{k}: {len(v)}')

    print('Printing labelled and unlabelled overlap...')
    print(set.intersection(set(x['train_labelled'].uq_idxs), set(x['train_unlabelled'].uq_idxs)))
    print('Printing total instances in train...')
    print(len(set(x['train_labelled'].uq_idxs)) + len(set(x['train_unlabelled'].uq_idxs)))

    print(f'Num Labelled Classes: {len(set(x["train_labelled"].targets))}')
    print(f'Num Unabelled Classes: {len(set(x["train_unlabelled"].targets))}')
    print(f'Len labelled set: {len(x["train_labelled"])}')
    print(f'Len unlabelled set: {len(x["train_unlabelled"])}')