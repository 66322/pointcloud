"""Compare two nuScenes validation results on the same scenes (candidate minus reference)."""
import argparse
import json
from pathlib import Path

import numpy as np


def read_scenes(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if "artifacts" in data:
        data = data["artifacts"].get("scene_confusions.json", {})
    matrices = (data.get("scene_confusions") or data.get("scene_confusion")
                or data.get("scene", {}).get("confusion"))
    if not isinstance(matrices, dict) or len(matrices) < 2:
        raise ValueError(f"{path}: 缺少独立场景的混淆矩阵，不能用全场汇总替代")
    counts = data.get("scene_frames") or data.get("scene", {}).get("frame_count")
    return matrices, data.get("class_names"), counts


def miou(counts):
    tp = np.diagonal(counts, axis1=-2, axis2=-1)
    union = counts.sum(-1) + counts.sum(-2) - tp
    return 100 * (tp / np.maximum(union, 1)).mean(-1)


def paired_bootstrap_scene_miou(reference, candidate, repeats=2000, seed=20261101):
    if reference.keys() != candidate.keys() or len(reference) < 2:
        raise ValueError("需要相同的场景集合，不能只比较交集")
    ids = sorted(reference)
    a, b = [np.asarray([group[k] for k in ids]).reshape(len(ids), 16, 16)
            for group in (reference, candidate)]
    if any(x.dtype.kind not in "iu" or np.any(x < 0) for x in (a, b)):
        raise ValueError("混淆矩阵必须是非负整数")
    if not np.array_equal(a.sum(-1), b.sum(-1)):
        raise ValueError("逐场景真值类别支持不同，请核实点集和标签顺序")
    rng = np.random.default_rng(seed)
    delta = []
    n = len(ids)
    for start in range(0, repeats, 32):
        idx = rng.integers(0, n, size=(min(32, repeats - start), n))
        delta.extend(miou(b[idx].sum(1)) - miou(a[idx].sum(1)))
    left_out = miou(b.sum(0) - b) - miou(a.sum(0) - a)
    return dict(scenes=n, seed=seed, repeats=repeats,
                delta_pp=float(miou(b.sum(0)) - miou(a.sum(0))),
                interval_pp=np.percentile(delta, [2.5, 97.5]).tolist(),
                leave_one_out_pp=[float(left_out.min()), float(left_out.max())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    args = parser.parse_args()
    a, classes_a, frames_a = read_scenes(args.reference)
    b, classes_b, frames_b = read_scenes(args.candidate)
    if classes_a and classes_b and classes_a != classes_b:
        parser.error("类别顺序不一致")
    if frames_a and frames_b and frames_a != frames_b:
        parser.error("各场景帧数不同")
    print(json.dumps(paired_bootstrap_scene_miou(a, b), indent=2))
