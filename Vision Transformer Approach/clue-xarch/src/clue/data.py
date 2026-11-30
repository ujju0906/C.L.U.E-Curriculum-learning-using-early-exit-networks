"""CIFAR-10/100 datasets exactly as in the friend's notebook (cell 3), plus IndexedDataset.

trainset: augmented training images; scoreset: the SAME training images without augmentation
(used only for difficulty scoring); testset: test images, no augmentation.
"""
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import Dataset

STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616), 10),
    # CIFAR-100 mean/std (standard values, computed on the CIFAR-100 train set)
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762), 100),
}


def num_classes(dataset):
    return STATS[dataset][2]


def get_datasets(dataset="cifar10", root="./data", download=False, subset_train=None, subset_test=None):
    mean, std, _ = STATS[dataset]
    cls = {"cifar10": torchvision.datasets.CIFAR10, "cifar100": torchvision.datasets.CIFAR100}[dataset]
    train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                          T.ToTensor(), T.Normalize(mean, std)])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    trainset = cls(root, train=True, download=download, transform=train_tf)
    # same images, no augmentation — used only for difficulty scoring
    scoreset = cls(root, train=False, download=download, transform=test_tf)
    testset = cls(root, train=False, download=download, transform=test_tf)
    if subset_train:  # smoke tests only
        trainset.data, trainset.targets = trainset.data[:subset_train], trainset.targets[:subset_train]
    if subset_test:
        testset.data, testset.targets = testset.data[:subset_test], testset.targets[:subset_test]
    scoreset.data = trainset.data
    scoreset.targets = trainset.targets
    return trainset, scoreset, testset


class IndexedDataset(Dataset):
    """Returns (x, y, idx); idx is the position in the full training set."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, y = self.ds[i]
        return x, y, i
