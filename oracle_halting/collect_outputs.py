"""Run each saved checkpoint on the test set and save the logits from all exits.

Usage:
    python collect_outputs.py --checkpoints checkpoints.txt --out_dir outputs
"""
import argparse
import os

import numpy as np
import torch

import adapter
from config import NUM_EXITS


def read_checkpoint_list(path):
    entries = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line == "" or line.startswith("#"):
                continue
            name, dataset, ckpt = line.split()
            entries.append((name, dataset, ckpt))
    return entries


def collect(name, dataset, ckpt, out_dir, device):
    model = adapter.load_model(ckpt, dataset, device)
    model.eval()
    loader = adapter.get_test_loader(dataset)

    logits_per_exit = []
    for k in range(NUM_EXITS):
        logits_per_exit.append([])
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            for k in range(NUM_EXITS):
                logits_per_exit[k].append(outputs[k].float().cpu())
            all_labels.append(labels)

    stacked = []
    for k in range(NUM_EXITS):
        stacked.append(torch.cat(logits_per_exit[k]))
    logits = torch.stack(stacked).numpy()      # (exits, samples, classes)
    labels = torch.cat(all_labels).numpy()     # (samples,)

    out_path = os.path.join(out_dir, name + ".npz")
    np.savez(out_path, logits=logits, labels=labels)

    accs = []
    for k in range(NUM_EXITS):
        acc = (logits[k].argmax(axis=1) == labels).mean() * 100
        accs.append(f"{acc:.2f}")
    print(f"{name}: saved {out_path}  per-exit acc = {accs}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", default="checkpoints.txt")
    parser.add_argument("--out_dir", default="outputs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name, dataset, ckpt in read_checkpoint_list(args.checkpoints):
        collect(name, dataset, ckpt, args.out_dir, device)


if __name__ == "__main__":
    main()
