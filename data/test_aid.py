### Verify if aid.py is working        #16.04.2026

# from data.aid import get_aid_datasets
# from data.rssdivcs import get_rssdivcs_datasets
from data.nwpu import get_nwpu_datasets


# x = get_aid_datasets(None, None, train_classes=range(15))
# x = get_rssdivcs_datasets(None, None, train_classes=range(35))
x = get_nwpu_datasets(None, None, train_classes=range(22))

print("Labelled:", len(x['train_labelled']))
print("Unlabelled:", len(x['train_unlabelled']))

print("Overlap:",
      set(x['train_labelled'].uq_idxs) &
      set(x['train_unlabelled'].uq_idxs))


# # Verify if get_datasets.py is working          #16.04.2026

from data.get_datasets import get_datasets, get_class_splits
from types import SimpleNamespace
from torchvision import transforms

### Dummy args
args = SimpleNamespace()
# args.dataset_name = 'aid'
# args.dataset_name = 'rssdivcs'
args.dataset_name = 'nwpu'
args.prop_train_labels = 0.8

# Get class splits
args = get_class_splits(args)

# Transforms
t = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

### Run full pipeline
# train_dataset, test_dataset, unlabeled_test, datasets = get_datasets(
#     'aid', t, t, args
# )
# train_dataset, test_dataset, unlabeled_test, datasets = get_datasets(
#     'rssdivcs', t, t, args
# )
train_dataset, test_dataset, unlabeled_test, datasets = get_datasets(
    'nwpu', t, t, args
)

print("Train (merged):", len(train_dataset))
print("Test:", len(test_dataset))
print("Unlabelled test:", len(unlabeled_test))
print("Overlap:",
      set(datasets['train_labelled'].uq_idxs) &
      set(datasets['train_unlabelled'].uq_idxs))