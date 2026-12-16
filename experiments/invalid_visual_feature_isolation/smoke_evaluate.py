"""F0 评测入口：在验证集上算 16 类混淆矩阵与逐类 IoU。

与 pointcloud_lab.evaluate 的区别：本入口只评本实验自己的 checkpoint，
协议来自本目录配置，不经过全局注册表与套件展开。

用法：
    python experiments/invalid_visual_feature_isolation/evaluate.py \
        --checkpoint runs/_f0_smoke/checkpoint.pth --backend mock --out runs/_f0_smoke/eval
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import torch
import torch.nn.functional as F

import backends
import model as f0
from backends import read_json, synthetic_batch, write_json

CLASS_NAMES = (
    "barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
    "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
    "other_flat", "sidewalk", "terrain", "manmade", "vegetation",
)


def confusion(pred, target, classes=16):
    pred, target = pred.reshape(-1), target.reshape(-1)
    mask = target != -1
    return torch.bincount(classes * target[mask].long() + pred[mask].long(),
                          minlength=classes * classes).reshape(classes, classes)


def scores(matrix):
    support = matrix.sum(1)
    intersection = matrix.diagonal()
    union = support + matrix.sum(0) - intersection
    iou = torch.where(union > 0, intersection / union.clamp_min(1), torch.zeros_like(intersection))
    accuracy = torch.where(support > 0, intersection / support.clamp_min(1),
                           torch.zeros_like(intersection))
    return {
        "miou_pct": float(100 * iou.mean()),
        "macc_pct": float(100 * accuracy.mean()),
        "oa_pct": float(100 * intersection.sum() / support.sum().clamp_min(1)),
        "labelled_points": int(support.sum()),
        "per_class_iou_pct": {name: (float(100 * value) if union[index] > 0 else None)
                              for index, (name, value) in enumerate(zip(CLASS_NAMES, iou))},
        "target_support": support.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--paths")
    parser.add_argument("--backend", choices=("mock", "upstream"), default="mock")
    parser.add_argument("--batches", type=int, default=4, help="mock 后端评测批次数")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.backend != "mock":
        parser.error("upstream evaluation is not implemented here; use the documented real-data evaluation entry")

    state = torch.load(args.checkpoint, map_location="cpu")
    config = state["config"]
    treatment = state["treatment"]

    if args.backend == "mock":
        network, api = backends.build_mock(config)
    else:
        if not args.paths:
            parser.error("upstream 后端需要 --paths")
        paths = read_json(ROOT / args.paths if not Path(args.paths).is_absolute() else args.paths)
        network, api, _, _ = backends.build_upstream(paths, config)
        network = network.cuda(int(args.gpu)) if torch.cuda.is_available() else network

    if treatment != "plain":
        f0.install(network, api, treatment)
    network.load_state_dict(state["model"])
    network.eval()

    matrix = torch.zeros(16, 16, dtype=torch.int64)
    generator = torch.Generator().manual_seed(config["seed"] + 991)
    with torch.no_grad():
        for _ in range(args.batches):
            data = synthetic_batch(config, generator)
            logits = network(data)["seg_logits"]
            matrix += confusion(logits.argmax(-1), data["segment"]).cpu()

    metrics = scores(matrix)
    metrics.update({"backend": "mock", "data_source": "synthetic", "synthetic_data": True, "valid_scientific_result": False})
    metrics.update({"experiment": "invalid_visual_feature_isolation", "treatment": treatment,
                    "checkpoint": str(args.checkpoint), "batches": args.batches,
                    "note": "mock 后端的数字只证明链路连通，不是科研结果" if args.backend == "mock" else ""})
    write_json(Path(args.out) / "metrics.json", metrics)
    print(f"mIoU={metrics['miou_pct']:.2f} mAcc={metrics['macc_pct']:.2f} OA={metrics['oa_pct']:.2f} "
          f"labelled={metrics['labelled_points']}")
    print(f"结果 {Path(args.out) / 'metrics.json'}")


if __name__ == "__main__":
    main()
