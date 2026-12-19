"""Remote sensing dataset splits for generalized category discovery."""

from copy import deepcopy
from pathlib import Path

import numpy as np

from config import rssdivcs_root

from data.data_utils import MergedDataset
from data.aid import get_aid_datasets
from data.nwpu import get_nwpu_datasets
from data.rssdivcs import get_rssdivcs_datasets

_DATASETS = {
    "aid": (get_aid_datasets, 15, 30),
    "nwpu": (get_nwpu_datasets, 25, 45),
    "rssdivcs": (get_rssdivcs_datasets, 35, 69),
}


def get_class_splits(args):
    """Use the known and novel class split reported for each dataset."""
    if args.dataset_name not in _DATASETS:
        raise ValueError(f"Unsupported dataset: {args.dataset_name}. Choose from {', '.join(_DATASETS)}")
    _, n_known, n_total = _DATASETS[args.dataset_name]
    args.image_size = 224
    # Table 3 lists 69 classes, but some RSSDIVCS distributions contain 70.
    if args.dataset_name == "rssdivcs":
        root = Path(rssdivcs_root) / "images"
        n_total = sum(path.is_dir() for path in root.iterdir())
        if n_total not in (69, 70):
            raise ValueError(f"Expected 69 or 70 class folders under {root}, found {n_total}")
    # Section F specifies a fixed class seed independent of the training seed.
    order = np.random.RandomState(1).permutation(n_total).tolist()
    args.train_classes = sorted(order[:n_known])
    args.unlabeled_classes = sorted(order[n_known:])
    return args


def get_datasets(dataset_name, train_transform, test_transform, args):
    """Return merged training, held out test, unlabelled training, and raw splits."""
    if dataset_name not in _DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Choose from {', '.join(_DATASETS)}")
    get_dataset, _, _ = _DATASETS[dataset_name]
    datasets = get_dataset(
        train_transform=train_transform,
        test_transform=test_transform,
        train_classes=args.train_classes,
        prop_train_labels=args.prop_train_labels,
        split_train_val=False,
        test_split=getattr(args, "test_split", 0.2),
        seed=getattr(args, "seed", 0),
    )
    class_map = {cls: i for i, cls in enumerate(list(args.train_classes) + list(args.unlabeled_classes))}
    for dataset in datasets.values():
        if dataset is not None:
            if len(dataset.classes) != len(class_map):
                raise ValueError(f"Expected {len(class_map)} class folders, found {len(dataset.classes)}")
            dataset.target_transform = class_map.__getitem__

    train_dataset = MergedDataset(
        labelled_dataset=deepcopy(datasets["train_labelled"]),
        unlabelled_dataset=deepcopy(datasets["train_unlabelled"]),
    )
    unlabelled_train_test = deepcopy(datasets["train_unlabelled"])
    unlabelled_train_test.transform = test_transform
    return train_dataset, datasets["test"], unlabelled_train_test, datasets
