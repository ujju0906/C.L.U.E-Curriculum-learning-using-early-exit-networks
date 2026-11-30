"""Create synthetic exit outputs to test the analysis scripts without a GPU or checkpoints.

Usage:
    python make_fake_outputs.py --out_dir outputs_fake
"""
import argparse
import os

import numpy as np

from config import NUM_EXITS


def make_one(path, seed, num_samples=4000, num_classes=10):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, num_classes, num_samples)
    difficulty = rng.uniform(0, 4, num_samples)
    logits = rng.normal(0, 1, (NUM_EXITS, num_samples, num_classes))
    for k in range(NUM_EXITS):
        strength = (k + 1) - difficulty + rng.normal(0, 0.7, num_samples)
        logits[k, np.arange(num_samples), labels] += 2.0 * strength
    np.savez(path, logits=logits.astype(np.float32), labels=labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="outputs_fake")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    seed = 0
    for method in ["shuffled", "curriculum"]:
        for s in range(2):
            path = os.path.join(args.out_dir, f"fake_{method}_s{s}.npz")
            make_one(path, seed)
            seed += 1
            print("wrote", path)


if __name__ == "__main__":
    main()
