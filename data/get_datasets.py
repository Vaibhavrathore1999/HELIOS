"""
Central entry point for training: picks dataset loader, applies class splits, merges labelled+unlabelled.

Typical call chain:
  args = get_class_splits(args)   # e.g. nwpu: known=0..21, unknown=22..44
  train, test, unlab_test, raw = get_datasets('nwpu', train_tf, test_tf, args)

Example (nwpu, prop_train_labels=0.8):
  get_nwpu_datasets builds train_labelled / train_unlabelled / test
  get_datasets remaps labels 0..44 and returns MergedDataset(labelled + unlabelled)
"""
from data.data_utils import MergedDataset

# from data.cifar import get_cifar_10_datasets, get_cifar_100_datasets
# from data.herbarium_19 import get_herbarium_datasets
# from data.stanford_cars import get_scars_datasets
# from data.imagenet import get_imagenet_100_datasets
# from data.cub import get_cub_datasets
# from data.fgvc_aircraft import get_aircraft_datasets
# from data.pets import get_pets_datasets
from data.aid import get_aid_datasets           #16.04.2026
from data.rssdivcs import get_rssdivcs_datasets           #17.04.2026
from data.nwpu import get_nwpu_datasets           #17.04.2026


# from data.cifar import subsample_classes as subsample_dataset_cifar
# from data.herbarium_19 import subsample_classes as subsample_dataset_herb
# from data.stanford_cars import subsample_classes as subsample_dataset_scars
# from data.imagenet import subsample_classes as subsample_dataset_imagenet
# from data.cub import subsample_classes as subsample_dataset_cub
# from data.fgvc_aircraft import subsample_classes as subsample_dataset_air
# from data.pets import subsample_classes as subsample_dataset_pets
from data.aid import subsample_classes as subsample_dataset_aid         #16.04.2026
from data.rssdivcs import subsample_classes as subsample_dataset_rssdivcs         #17.04.2026
from data.nwpu import subsample_classes as subsample_dataset_nwpu         #17.04.2026




from copy import deepcopy
import pickle
import os

from config import osr_split_dir

sub_sample_class_funcs = {
    # 'cifar10': subsample_dataset_cifar,
    # 'cifar100': subsample_dataset_cifar,
    # 'imagenet_100': subsample_dataset_imagenet,
    # 'herbarium_19': subsample_dataset_herb,
    # 'cub': subsample_dataset_cub,
    # 'aircraft': subsample_dataset_air,
    # 'scars': subsample_dataset_scars,
    # 'pets': subsample_dataset_pets,
    'aid': subsample_dataset_aid,       #15.04.2026: added for RS dataset {add a subsample_dataset_aid}
    'rssdivcs': subsample_dataset_rssdivcs,       #17.04.2026
    'nwpu': subsample_dataset_nwpu,       #17.04.2026

}

get_dataset_funcs = {
    # 'cifar10': get_cifar_10_datasets,
    # 'cifar100': get_cifar_100_datasets,
    # 'imagenet_100': get_imagenet_100_datasets,
    # 'herbarium_19': get_herbarium_datasets,
    # 'cub': get_cub_datasets,
    # 'aircraft': get_aircraft_datasets,
    # 'scars': get_scars_datasets,
    # 'pets': get_pets_datasets,
    'aid': get_aid_datasets,
    'rssdivcs': get_rssdivcs_datasets,
    'nwpu': get_nwpu_datasets,

}


def get_datasets(dataset_name, train_transform, test_transform, args):
    """
    :return:
      train_dataset: MergedDataset (labelled + unlabelled for GCD training)
      test_dataset: held-out eval set (all classes)
      unlabelled_train_examples_test: unlabelled train images with test transforms (for clustering eval)
      datasets: raw dict with keys train_labelled, train_unlabelled, val, test
    """
    if dataset_name not in get_dataset_funcs.keys():
        raise ValueError

    # 1) Dataset-specific GCD split (same pattern as cifar.get_cifar_10_datasets)
    get_dataset_f = get_dataset_funcs[dataset_name]
    seed = getattr(args, 'seed', 0)
    test_split = getattr(args, 'test_split', 0.2)
    datasets = get_dataset_f(train_transform=train_transform, test_transform=test_transform,
                            train_classes=args.train_classes,
                            prop_train_labels=args.prop_train_labels,
                            split_train_val=False,
                            test_split=test_split,
                            seed=seed)

    # 2) Remap original class ids -> contiguous 0..(num_classes-1) for the model head
    # Example nwpu: old label 22 (first unknown class) -> new label 22, old 0 -> 0, etc.
    target_transform_dict = {}
    for i, cls in enumerate(list(args.train_classes) + list(args.unlabeled_classes)):
        target_transform_dict[cls] = i  # e.g. {0:0, 1:1, ..., 44:44} when classes are range(45)
    target_transform = lambda x: target_transform_dict[x]

    for split_key, dataset in datasets.items():
        if dataset is not None:
            dataset.target_transform = target_transform

    # 3) Single train loader: [labelled block | unlabelled block]
    train_dataset = MergedDataset(labelled_dataset=deepcopy(datasets['train_labelled']),
                                  unlabelled_dataset=deepcopy(datasets['train_unlabelled']))

    test_dataset = datasets['test']
    # Unlabelled train images with eval transforms (used in some clustering / eval paths)
    unlabelled_train_examples_test = deepcopy(datasets['train_unlabelled'])
    unlabelled_train_examples_test.transform = test_transform

    return train_dataset, test_dataset, unlabelled_train_examples_test, datasets


def get_class_splits(args):
    """
    Set args.train_classes (known / labelled classes) and args.unlabeled_classes (unknown).
    Example cifar10:  train_classes=0,1,2,3,4   unlabeled_classes=5,6,7,8,9
    Example nwpu:     train_classes=0..21       unlabeled_classes=22..44  (45 classes total)
    HypCD training uses these when calling get_*_datasets(..., train_classes=args.train_classes).
    """
    # For FGVC datasets, optionally return bespoke splits
    if args.dataset_name in ('scars', 'cub', 'aircraft','scars_2'):
        if hasattr(args, 'use_ssb_splits'):
            use_ssb_splits = args.use_ssb_splits
        else:
            use_ssb_splits = False

    # -------------
    # GET CLASS SPLITS
    # -------------
    if args.dataset_name == 'cifar10':
        # 5 known + 5 unknown classes (out of 10)
        args.image_size = 32
        args.train_classes = range(5)
        args.unlabeled_classes = range(5, 10)

    elif args.dataset_name == 'cifar100':

        args.image_size = 32
        args.train_classes = range(80)
        args.unlabeled_classes = range(80, 100)

    elif args.dataset_name == 'tinyimagenet':

        args.image_size = 64
        args.train_classes = range(100)
        args.unlabeled_classes = range(100, 200)

    elif args.dataset_name == 'herbarium_19':

        args.image_size = 224
        herb_path_splits = os.path.join(osr_split_dir, 'herbarium_19_class_splits.pkl')

        with open(herb_path_splits, 'rb') as handle:
            class_splits = pickle.load(handle)

        args.train_classes = class_splits['Old']
        args.unlabeled_classes = class_splits['New']

    elif args.dataset_name == 'imagenet_100':

        args.image_size = 224
        args.train_classes = range(50)
        args.unlabeled_classes = range(50, 100)

    elif args.dataset_name == 'scars' or args.dataset_name == 'scars_2':

        args.image_size = 224

        if use_ssb_splits:

            split_path = os.path.join(osr_split_dir, 'scars_osr_splits.pkl')
            with open(split_path, 'rb') as handle:
                class_info = pickle.load(handle)

            args.train_classes = class_info['known_classes']
            open_set_classes = class_info['unknown_classes']
            args.unlabeled_classes = open_set_classes['Hard'] + open_set_classes['Medium'] + open_set_classes['Easy']


        else:

            args.train_classes = range(98)
            args.unlabeled_classes = range(98, 196)

    elif args.dataset_name == 'aircraft':

        args.image_size = 224
        if use_ssb_splits:

            split_path = os.path.join(osr_split_dir, 'aircraft_osr_splits.pkl')
            with open(split_path, 'rb') as handle:
                class_info = pickle.load(handle)

            args.train_classes = class_info['known_classes']
            open_set_classes = class_info['unknown_classes']
            args.unlabeled_classes = open_set_classes['Hard'] + open_set_classes['Medium'] + open_set_classes['Easy']

        else:

            args.train_classes = range(50)
            args.unlabeled_classes = range(50, 100)

    elif args.dataset_name == 'cub':

        args.image_size = 224

        if use_ssb_splits:

            split_path = os.path.join(osr_split_dir, 'cub_osr_splits.pkl')
            with open(split_path, 'rb') as handle:
                class_info = pickle.load(handle)

            args.train_classes = class_info['known_classes']
            open_set_classes = class_info['unknown_classes']
            args.unlabeled_classes = open_set_classes['Hard'] + open_set_classes['Medium'] + open_set_classes['Easy']

        else:

            args.train_classes = range(100)
            args.unlabeled_classes = range(100, 200)

    elif args.dataset_name == 'pets':

        args.image_size = 224
        args.train_classes = range(19)
        args.unlabeled_classes = range(19, 37)

    elif args.dataset_name == 'chinese_traffic_signs':

        args.image_size = 224
        args.train_classes = range(28)
        args.unlabeled_classes = range(28, 56)
    
    # for RS Dataset: 16.04.2026
    
    elif args.dataset_name == 'aid':

        args.image_size = 224
        args.train_classes = range(15)
        args.unlabeled_classes = range(15, 30)

    elif args.dataset_name == 'rssdivcs':

        args.image_size = 224
        args.train_classes = range(35)
        args.unlabeled_classes = range(35, 70)

    elif args.dataset_name == 'nwpu':
        # 22 known + 23 unknown scene classes (out of 45); ImageFolder uses sorted folder names as ids
        args.image_size = 224
        args.train_classes = range(22)
        args.unlabeled_classes = range(22, 45)

    else:

        raise NotImplementedError

    return args