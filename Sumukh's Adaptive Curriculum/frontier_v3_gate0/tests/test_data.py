import numpy as np
import torch

from cifar10_early_exit.data import (Normalizer, TensorSet, augment, batch_slices, epoch_aug_params,
                                     epoch_permutation, train_batches)
from cifar10_early_exit.model import MultiExitResNet18


def fake_set(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    return TensorSet(rng.integers(0, 256, (n, 32, 32, 3), dtype=np.uint8), rng.integers(0, 100, n), "cpu")


def test_every_index_exactly_once_drop_last_false():
    ds = fake_set(1000)
    for epoch in range(3):
        idx = torch.cat([i for i, _, _ in train_batches(ds, 0, epoch, 128, Normalizer("cpu"))])
        assert sorted(idx.tolist()) == list(range(1000))
    sl = batch_slices(1000, 128)
    assert sl[-1] == (896, 1000) and len(sl) == 8


def test_two_arms_same_seed_identical_batches_and_tensors():
    ds = fake_set(1000)
    norm = Normalizer("cpu")
    a = list(train_batches(ds, 3, 0, 128, norm))
    torch.rand(100)  # an arm consuming global RNG in between must not matter
    b = list(train_batches(ds, 3, 0, 128, norm))
    assert all(torch.equal(x[0], y[0]) for x, y in zip(a, b))  # batch index sequences
    assert torch.equal(a[0][1], b[0][1])  # first batch augmented tensors
    c = list(train_batches(ds, 4, 0, 128, norm))
    assert not torch.equal(a[0][0], c[0][0])  # different seed -> different stream
    assert not torch.equal(epoch_permutation(3, 0, 1000), epoch_permutation(3, 1, 1000))


def test_augment_matches_reference_crop_flip():
    ds = fake_set(16)
    dy, dx, flip = epoch_aug_params(0, 0, 16)
    out = augment(ds.x, dy, dx, flip)
    padded = torch.nn.functional.pad(ds.x, (4, 4, 4, 4))
    for i in range(16):
        ref = padded[i, :, dy[i]:dy[i] + 32, dx[i]:dx[i] + 32]
        if flip[i]:
            ref = ref.flip(2)
        assert torch.equal(out[i], ref)


def test_model_init_depends_only_on_seed():
    torch.manual_seed(0)
    m1 = MultiExitResNet18()
    torch.manual_seed(0)
    m2 = MultiExitResNet18()
    for p1, p2 in zip(m1.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(p1, p2)
