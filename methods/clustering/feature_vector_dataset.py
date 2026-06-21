import torch
from torch.utils.data import Dataset

import os
from copy import deepcopy

from data.data_utils import MergedDataset


class FeatureVectorDataset(Dataset):

    def __init__(self, base_dataset, feature_root):

        """
        Dataset loads feature vectors instead of images
        :param base_dataset: Dataset from which images would come
        :param feature_root: Root directory of features

        feature_root should be structured as:
            feature_root/class_label/uq_idx.pt (torch files)
        """

        self.base_dataset = base_dataset
        self.target_transform = deepcopy(base_dataset.target_transform)

        self.base_dataset.target_transform = None
        self.base_dataset.transform = None

        self.feature_root = feature_root

        if isinstance(self.base_dataset, MergedDataset):
            self.base_dataset.labelled_dataset.target_transform = None
            self.base_dataset.unlabelled_dataset.target_transform = None

    def __getitem__(self, item):

        if isinstance(self.base_dataset, MergedDataset):

            # Get meta info for this instance
            _, label, uq_idx, mask_lab = self.base_dataset[item]

            # Load feature vector
            feat_path = os.path.join(self.feature_root, f'{label}', f'{uq_idx}.npy')
            if not os.path.exists(feat_path):
                raise FileNotFoundError(
                    f'Missing feature file: {feat_path}\n'
                    f'Extract features first, e.g.:\n'
                    f'  bash scripts/extract_features_aid.cmd aid v1 <model_best.pt> best_11June cuda:0'
                )
            feature_vector = torch.load(feat_path, weights_only=False)

            if self.target_transform is not None:
                label = self.target_transform(label)

            return feature_vector, label, uq_idx, mask_lab[0]

        else:

            # Get meta info for this instance
            _, label, uq_idx = self.base_dataset[item]

            # Load feature vector
            feat_path = os.path.join(self.feature_root, f'{label}', f'{uq_idx}.npy')
            if not os.path.exists(feat_path):
                raise FileNotFoundError(
                    f'Missing feature file: {feat_path}\n'
                    f'Extract features first, e.g.:\n'
                    f'  bash scripts/extract_features_aid.cmd aid v1 <model_best.pt> best_11June cuda:0'
                )
            feature_vector = torch.load(feat_path, weights_only=False)

            if self.target_transform is not None:
                label = self.target_transform(label)

            return feature_vector, label, uq_idx


    def __len__(self):
        return len(self.base_dataset)