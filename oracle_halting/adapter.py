"""Connects these scripts to the existing project code.

AGENT: implement the two functions below by reusing the repo's model class,
checkpoint format and data pipeline. Do not retrain anything.
"""
import torch


def load_model(checkpoint_path, dataset, device):
    """Return the trained 4-exit model in eval mode on `device`.

    Calling model(images) must return a list of 4 logit tensors,
    shallowest exit first, each of shape (batch, num_classes).
    If the repo model returns something else, wrap it so it does.
    """
    raise NotImplementedError("Implement using the repo's model class")


def get_test_loader(dataset, batch_size=256):
    """Return the standard test-set DataLoader for `dataset`.

    Use the same normalization as training, no augmentation, shuffle=False.
    """
    raise NotImplementedError("Implement using the repo's data code")
