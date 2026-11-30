"""Download CIFAR-100 once into the shared cache (run before any training; training uses download=False)."""
import argparse

from torchvision.datasets import CIFAR100

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="/workspace/data")
a = ap.parse_args()
for train in (True, False):
    ds = CIFAR100(a.root, train=train, download=True)
    print("train" if train else "test", len(ds))
