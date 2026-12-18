#!/usr/bin/env python3
"""Recompute paired training-validation mIoU from the archived scene matrices."""
import argparse
from pathlib import Path
import numpy as np


def miou(scenes):
    matrix = scenes.sum(axis=0)
    tp = np.diag(matrix)
    union = matrix.sum(axis=0) + matrix.sum(axis=1) - tp
    return 100 * np.nanmean(np.divide(tp, union, out=np.full(tp.shape, np.nan), where=union > 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="Path to the server evidence snapshot")
    args = parser.parse_args()
    with np.load(args.snapshot / "D0/scene_confusion.npz", allow_pickle=False) as d, \
         np.load(args.snapshot / "F0-masked_max_valid_rows/scene_confusion.npz", allow_pickle=False) as f:
        if not np.array_equal(d["scenes"], f["scenes"]) or not np.array_equal(d["class_names"], f["class_names"]):
            raise ValueError("Scene or class order differs; align before comparing")
        n = len(d["scenes"])
        k = len(d["class_names"])
        a = d["epoch_42_clean"].reshape(n, k, k)
        b = f["epoch_43_clean"].reshape(n, k, k)
        rng = np.random.default_rng(20261218)
        deltas = []
        for _ in range(5000):
            indices = rng.integers(0, n, n)
            deltas.append(miou(b[indices]) - miou(a[indices]))
        print(f"scenes={n}, classes={k}, D0={miou(a):.8f}, F0={miou(b):.8f}, delta={miou(b)-miou(a):.8f}")
        print(f"bootstrap_95_percentile={np.quantile(deltas, [0.025, 0.975]).tolist()}, replicates=5000, seed=20261218")
        print(f"labelled_points_D0={a.sum()}, F0={b.sum()}")


if __name__ == "__main__":
    main()

