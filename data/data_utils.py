"""
Helpers used by dataset loaders (cifar.py, nwpu.py, etc.) and get_datasets.py.
"""
import numpy as np
from torch.utils.data import Dataset

def subsample_instances(dataset, prop_indices_to_subsample=0.8):
    """
    Randomly pick a fraction of dataset positions (not uq_idxs).
    Example: dataset has 1000 images, prop=0.8 -> returns 800 index positions, e.g. [3, 7, 12, ...].
    Used to simulate "only 80% of known-class images have human labels" in GCD.
    """
    np.random.seed(0)
    subsample_indices = np.random.choice(range(len(dataset)), replace=False,
                                         size=(int(prop_indices_to_subsample * len(dataset)),))

    return subsample_indices

class MergedDataset(Dataset):
    """
    Concatenates labelled + unlabelled for training.
    Example: 200 labelled + 800 unlabelled -> len=1000.
      item 0..199   -> labelled,   returns labeled_or_not=1
      item 200..999 -> unlabelled, returns labeled_or_not=0
    Both branches still return (img, label, uq_idx, flag); labels exist on unlabelled
    images too but the training loss typically ignores them when flag=0.
    """

    def __init__(self, labelled_dataset, unlabelled_dataset):

        self.labelled_dataset = labelled_dataset
        self.unlabelled_dataset = unlabelled_dataset
        self.target_transform = None

    def __getitem__(self, item):
        # First half of indices: labelled stream; second half: unlabelled stream
        if item < len(self.labelled_dataset):
            img, label, uq_idx = self.labelled_dataset[item]
            labeled_or_not = 1  # e.g. item=0 -> first labelled image

        else:
            img, label, uq_idx = self.unlabelled_dataset[item - len(self.labelled_dataset)]
            labeled_or_not = 0  # e.g. item=200 with 200 labelled -> first unlabelled image

        return img, label, uq_idx, np.array([labeled_or_not])

    def __len__(self):
        return len(self.unlabelled_dataset) + len(self.labelled_dataset)
