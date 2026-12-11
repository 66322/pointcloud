"""P1 纯点实验 —— 真实评测入口（DITR 测试片段 + 原始点级 16 类指标）。

纯点模型没有图像输入，因此**不存在相机条件**这一维度：只在 `clean` 上评测，输出 16 类
mIoU/mAcc/OA、逐类 IoU，以及距离/密度/语义边界分层指标（可见性分层不适用，因为无图像证据）。

口径与 F0 实验一致：逐 `fragment_list` 前向 → `index` 累加概率 → 总质量归一化 →
`origin_segment`/`inverse` 还原原始点 → 混淆矩阵。标签只允许 0..15/-1/255，异常类别报错。

用法（服务器）：

    python experiments/point/local_structure_residual/evaluate.py \\
        --paths configs/paths.local.json \\
        --config experiments/point/local_structure_residual/configs/local_structure_10ep.json \\
        --train-out runs/p1_lss --gpu 0 --out runs/p1_lss/eval
"""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import torch

CLASS_NAMES = ("barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
               "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
               "other_flat", "sidewalk", "terrain", "manmade", "vegetation")
CLASSES = 16
IGNORE = 255


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", help="默认 <out>/model/model_best.pth")
    parser.add_argument("--method", choices=("b9_fresh_lidar", "ptv3_redesign_pointwise",
                                             "ptv3_redesign_lss"),
                        help="默认取检查点记录；显式给出时必须与之一致")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--train-out",
                        help="训练输出目录；默认检查点为 <train-out>/model/model_best.pth")
    parser.add_argument("--out", required=True, help="评测输出目录（与训练目录分开）")
    parser.add_argument("--allow-subset", action="store_true")
    return parser.parse_args()


def absolute_path(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else Path.cwd() / path).resolve()


def resolve_method(state, override=None):
    recorded = (state.get("lab") or {}).get("treatment")
    if recorded not in {"b9_fresh_lidar", "ptv3_redesign_pointwise", "ptv3_redesign_lss"}:
        raise SystemExit("检查点未记录有效组别（lab.treatment），无法判断该用哪种计算方式")
    if override and override != recorded:
        raise SystemExit(f"--method {override} 与检查点记录的 {recorded} 不一致")
    return recorded


def check_labels(label):
    label = np.asarray(label)
    invalid = (label < -1) | ((label >= CLASSES) & (label != IGNORE))
    if invalid.any():
        values = sorted({int(v) for v in label[invalid]})
        raise ValueError(f"标签超出合法范围（0..{CLASSES - 1} / -1 / {IGNORE}）：{values[:8]}")
    return label


def scores(matrix):
    support = matrix.sum(1)
    intersection = matrix.diagonal()
    union = support + matrix.sum(0) - intersection
    iou = np.where(union > 0, intersection / np.maximum(union, 1), 0.0)
    accuracy = np.where(support > 0, intersection / np.maximum(support, 1), 0.0)
    return {
        "miou_pct": float(100 * iou.mean()),
        "macc_pct": float(100 * accuracy.mean()),
        "oa_pct": float(100 * intersection.sum() / max(int(support.sum()), 1)),
        "labelled_points": int(support.sum()),
        "per_class": {name: {"iou_pct": float(100 * iou[i]), "support": int(support[i])}
                      for i, name in enumerate(CLASS_NAMES) if support[i] > 0},
    }


def frame_probabilities(model, frame, device, classes=CLASSES):
    from pointcept.datasets.utils import collate_fn

    labels = frame["segment"]
    probabilities = torch.zeros((len(labels), classes), device=device)
    fragments = frame.get("fragment_list")
    if not fragments:
        raise ValueError(f"测试帧缺少 fragment_list：{frame.get('name')}")
    for fragment in fragments:
        collated = collate_fn([fragment])
        data = {key: (value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value)
                for key, value in collated.items()}
        logits = model(data)["seg_logits"].float()
        probabilities.index_add_(0, data["index"].long(), logits.softmax(-1))
    masses = probabilities.sum(-1, keepdim=True)
    if not bool(masses.gt(0).all()):
        raise ValueError(f"存在未被片段覆盖的点：{frame.get('name')}")
    probabilities = probabilities / masses
    transformed_probabilities, transformed_labels = probabilities, check_labels(
        np.asarray(labels).reshape(-1))
    if "origin_segment" in frame:
        labels = frame["origin_segment"]
        inverse = np.asarray(frame["inverse"])
        if (inverse.shape != (len(labels),) or not np.issubdtype(inverse.dtype, np.integer)
                or (inverse < 0).any() or (inverse >= len(probabilities)).any()):
            raise ValueError(f"原始点 inverse 映射非法：{frame.get('name')}")
        probabilities = probabilities[inverse]
    labels = check_labels(np.asarray(labels).reshape(-1))
    if len(labels) != len(probabilities):
        raise ValueError(f"原始点标签与概率数量不一致：{frame.get('name')}")
    return probabilities, labels, transformed_probabilities, transformed_labels


def validation_miou(model, dataset, device):
    """训练期验证（纯点、clean）：片段累加 -> 原始点还原 -> 16 类指标，用于选最佳权重。"""
    model.eval()
    matrix = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    with torch.inference_mode():
        for index in range(len(dataset)):
            probabilities, labels, _, _ = frame_probabilities(model, dataset[index], device)
            predicted = probabilities.argmax(-1).cpu().numpy()
            keep = (labels >= 0) & (labels < CLASSES)
            matrix += np.bincount(CLASSES * labels[keep] + predicted[keep],
                                  minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
    return {"frames": len(dataset), **scores(matrix)}


def transformed_coords(frame):
    coords = np.zeros((len(frame["segment"]), 3), dtype=np.float64)
    for fragment in frame["fragment_list"]:
        index = np.asarray(fragment["index"], dtype=np.int64).reshape(-1)
        coords[index] = np.asarray(fragment["coord"], dtype=np.float64).reshape(-1, 3)
    return coords


def strata_masks(xyz, label, cell_size=1.0):
    """距离/密度/语义边界分层（纯点实验适用；无可见性分层）。"""
    xyz = np.asarray(xyz, dtype=np.float64)
    label = np.asarray(label)
    distance = np.linalg.norm(xyz[:, :3], axis=1)
    cells = np.floor(xyz / cell_size).astype(np.int64)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    density = counts[inverse]
    masks = {
        "all": np.ones(len(xyz), dtype=bool),
        "dist_0_15": distance < 15.0,
        "dist_15_35": (distance >= 15.0) & (distance < 35.0),
        "dist_35_plus": distance >= 35.0,
        "density_sparse": density <= 3,
        "density_medium": (density > 3) & (density <= 15),
        "density_dense": density > 15,
    }
    boundary = np.zeros(len(xyz), dtype=bool)
    observed = label >= 0
    if observed.any() and len(counts):
        lo = np.full(len(counts), np.iinfo(np.int64).max, dtype=np.int64)
        hi = np.full(len(counts), -1, dtype=np.int64)
        np.minimum.at(lo, inverse[observed], label[observed])
        np.maximum.at(hi, inverse[observed], label[observed])
        boundary = (hi > lo)[inverse]
    masks["boundary"] = boundary
    masks["interior"] = ~boundary
    return masks


def accumulate(matrices, masks, predicted, label):
    label = check_labels(label)
    for name, mask in masks.items():
        matrix = matrices.setdefault(name, np.zeros((CLASSES, CLASSES), dtype=np.int64))
        target = label[mask]
        keep = (target >= 0) & (target < CLASSES)
        if not keep.any():
            continue
        matrix += np.bincount(CLASSES * target[keep] + np.asarray(predicted)[mask][keep],
                             minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
    return matrices


def main():
    args = parse_args()
    output = absolute_path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    status_path.write_text(json.dumps({"status": "running", "gpu": args.gpu},
                                      ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    try:
        method = _main(args, output)
    except BaseException as error:
        status_path.write_text(json.dumps(
            {"status": "failed", "error": f"{type(error).__name__}: {error}"},
            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        raise
    status_path.write_text(json.dumps({"status": "completed", "method": method},
                                      ensure_ascii=False) + "\n", encoding="utf-8")


def _main(args, output):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol = json.loads(Path(args.config).read_text(encoding="utf-8"))
    paths = json.loads(Path(args.paths).read_text(encoding="utf-8"))
    if args.checkpoint:
        checkpoint_path = absolute_path(args.checkpoint)
    else:
        if not args.train_out:
            raise SystemExit("需要 --train-out（训练目录）或显式 --checkpoint")
        checkpoint_path = absolute_path(args.train_out) / "model/model_best.pth"
    if not checkpoint_path.is_file():
        raise SystemExit(f"找不到检查点：{checkpoint_path}（新策略评测读取 model_best.pth）")
    for key in ("config", "weight", "data_root", "ditr_root", "hf_cache"):
        if key in paths and isinstance(paths[key], str) and paths[key]:
            paths[key] = str(Path(paths[key]).resolve())

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    method = resolve_method(state, args.method)

    if paths.get("hf_cache"):
        os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])

    import importlib
    import timm
    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset
    from pointcept.utils.env import set_seed

    import pipeline
    import real_model
    import setup

    cfg = setup.build_eval_config(paths, protocol, output)
    pipeline.configure_point_only(cfg.data.test, test_mode=True)
    cfg.data.test.test_cfg.aug_transform = [[]]
    cfg = default_setup(cfg)
    set_seed(protocol["seed"])
    cfg.dump(str(output / "eval_config.py"))

    dataset = build_dataset(cfg.data.test)
    frames = len(dataset)
    expected = protocol.get("validation_frames")
    if expected and frames != expected and not args.allow_subset:
        raise SystemExit(f"验证集帧数 {frames} 与协议登记值 {expected} 不一致（确需子集请加 --allow-subset）")

    api = importlib.import_module("pointcept.models.point_transformer_v3.point_transformer_v3m1_image")
    with setup.checkpoint_only_dino_init(timm):
        model = build_model(cfg.model)
    real_model.install(model, api, method)
    model.load_state_dict({k.removeprefix("module."): v for k, v in state["state_dict"].items()},
                          strict=True)
    device = torch.device("cuda")
    model.to(device).eval()

    matrix = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    strata_matrices = {}
    scenes = protocol.get("scene_confusions", False)
    with torch.inference_mode():
        for index in range(frames):
            frame = dataset[index]
            probabilities, labels, transformed, transformed_labels = frame_probabilities(
                model, frame, device)
            predicted = probabilities.argmax(-1).cpu().numpy()
            keep = (labels >= 0) & (labels < CLASSES)
            matrix += np.bincount(CLASSES * labels[keep] + predicted[keep],
                                  minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
            masks = strata_masks(transformed_coords(frame), transformed_labels)
            accumulate(strata_matrices, masks, transformed.argmax(-1).cpu().numpy(),
                       transformed_labels)

    report = {"method": method, "checkpoint": str(checkpoint_path), "frames": frames,
              "condition": "clean", "protocol": protocol,
              "point_level": "fragment_index_accumulation_then_origin_inverse",
              "camera_conditions": "not_applicable: 纯点模型无图像输入",
              **scores(matrix),
              "strata": {name: scores(value) for name, value in sorted(strata_matrices.items())}}
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
    print(f"[{method}/clean] frames={frames} mIoU={report['miou_pct']:.2f} "
          f"mAcc={report['macc_pct']:.2f} OA={report['oa_pct']:.2f}")
    return method


if __name__ == "__main__":
    main()
