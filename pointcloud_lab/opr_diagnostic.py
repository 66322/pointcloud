"""Measure label collisions in a saved, original-point-to-group mapping on CPU."""
import argparse
import json
from pathlib import Path

import numpy as np


def analyze(inverse, labels, classes, strata=None):
    if inverse.ndim != 1 or labels.shape != inverse.shape:
        raise ValueError("inverse and labels must contain one entry per original point")
    if inverse.dtype.kind not in "iu" or labels.dtype.kind not in "iu":
        raise ValueError("inverse and labels must be integer arrays")
    if not inverse.size or np.any(inverse < 0):
        raise ValueError("inverse must give a nonnegative group for every original point")
    if np.any((labels < -1) | (labels >= classes)):
        raise ValueError("labels must be mapped to training IDs with -1 for ignored points")
    valid = labels >= 0
    if not valid.any():
        raise ValueError("frame has no labelled points")
    _, group = np.unique(inverse, return_inverse=True)
    group_count = int(group.max()) + 1
    valid_labels = labels[valid].astype(np.int64, copy=False)
    hist = np.bincount(group[valid] * classes + valid_labels,
                       minlength=group_count * classes).reshape(group_count, classes)
    mixed = (hist > 0).sum(axis=1) > 1
    guess = hist.argmax(axis=1)[group]
    results = {}
    for name, mask in {"all": np.ones(len(inverse), dtype=bool), **(strata or {})}.items():
        if mask.shape != inverse.shape or mask.dtype != np.dtype(bool):
            raise ValueError(f"{name}: expected one boolean per original point")
        selected = valid & mask
        confusion = np.bincount(labels[selected].astype(np.int64, copy=False) * classes + guess[selected],
                                minlength=classes * classes).reshape(classes, classes)
        intersection = confusion.diagonal()
        union = confusion.sum(axis=0) + confusion.sum(axis=1) - intersection
        present = union > 0
        count = int(selected.sum())
        results[name] = {
            "valid_points": count,
            "mixed_group_points": int(np.count_nonzero(mixed[group[selected]])),
            "majority_correct": int(intersection.sum()),
            "majority_oa": float(intersection.sum() / count) if count else None,
            "majority_miou_reference": float(np.mean(intersection[present] / union[present])) if count else None,
            "confusion": confusion.tolist(),
        }
    return {
        "raw_points": int(labels.size), "valid_points": int(valid.sum()), "groups": group_count,
        "labelled_groups": int(np.count_nonzero(hist.sum(axis=1))),
        "mixed_groups": int(mixed.sum()), "strata": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inverse", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--token", required=True)
    parser.add_argument("--mapping", required=True, choices=("ditr_2p5_inverse", "single_5cm_composed"))
    parser.add_argument("--classes", default=16, type=int)
    parser.add_argument("--stratum", action="append", default=[], metavar="NAME=PATH")
    args = parser.parse_args()
    if not 2 <= args.classes <= 256:
        parser.error("--classes must be between 2 and 256")
    masks = {}
    for item in args.stratum:
        name, separator, path = item.partition("=")
        if not separator or not name or not path or name == "all" or name in masks:
            parser.error(f"invalid or repeated stratum: {item}")
        masks[name] = np.load(path, allow_pickle=False)
    result = analyze(np.load(args.inverse, allow_pickle=False), np.load(args.labels, allow_pickle=False),
                     args.classes, masks)
    print(json.dumps({"token": args.token, "mapping": args.mapping, **result}, indent=2))


if __name__ == "__main__":
    main()
