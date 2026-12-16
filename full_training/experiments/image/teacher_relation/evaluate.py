"""训练期图像教师 · 关系目标 —— 真实评测入口（原生点学生，6019 帧，单次恒等变换）。

口径（§7 / §2.2 / §10.1）
    * 主比较：**单次原始点全场 mIoU**，val 全 6019 帧、批量 1、原点号回填、恒等变换、
      seed 28024989；
    * 另报：锥外（固定前视不可见区）、20–40 m、≥40 m、逐类 IoU、mAcc、OA；
    * 推理只读点：数据集侧 `with_images=False`（不读图像像素、不加载视觉编码器），
      评测器在预测**之后**按原点号附加参考分区；
    * 权重读 `<训练目录>/model/model_best.pth`（验证最佳），不读带优化器状态的恢复文件；
      `--method p0` 复用的历史自训权重不带本实验记录，需显式指定。

用法（服务器）：

    python experiments/image/teacher_relation/evaluate.py \\
        --paths configs/paths.local.json \\
        --config experiments/image/teacher_relation/configs/teacher_50ep.json \\
        --train-out runs/teacher_relation/t3 --gpu 0 --out runs/teacher_relation/t3/eval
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

from record import CLASS_NAMES, CLASSES          # 逐类名称与类别数只有一份定义

IGNORE = 255


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", help="默认 <train-out>/model/model_best.pth")
    parser.add_argument("--method", choices=("p0", "t1", "t2", "t3"),
                        help="默认取检查点记录；显式给出时必须与之一致")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--train-out", help="训练输出目录；默认检查点为 <train-out>/model/model_best.pth")
    parser.add_argument("--out", required=True, help="评测输出目录（与训练目录分开）")
    parser.add_argument("--allow-subset", action="store_true")
    return parser.parse_args()


def absolute_path(path):
    path = Path(path).expanduser()
    return (path if path.is_absolute() else Path.cwd() / path).resolve()


def resolve_method(state, override=None):
    """组别以检查点记录为准；p0 复用历史自训权重时允许显式指定。"""
    recorded = (state.get("lab") or {}).get("treatment")
    if override == "p0" and recorded not in {"p0", "t1", "t2", "t3"}:
        # 复用的 p0 权重来自官方 PTv3 复现，不携带本实验的 lab 记录。
        return "p0"
    if recorded not in {"p0", "t1", "t2", "t3"}:
        raise SystemExit("检查点未记录有效组别（lab.treatment）；复用历史 p0 权重请显式 --method p0")
    if override and override != recorded:
        raise SystemExit(f"--method {override} 与检查点记录的 {recorded} 不一致")
    return recorded


def check_labels(label):
    label = np.asarray(label)
    invalid = (label < -1) | ((label >= CLASSES) & (label != IGNORE))
    if invalid.any():
        values = sorted({int(value) for value in label[invalid]})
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
        "per_class": {name: {"iou_pct": float(100 * iou[position]),
                             "support": int(support[position])}
                      for position, name in enumerate(CLASS_NAMES) if support[position] > 0},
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
        data = {key: (value.to(device, non_blocking=True) if isinstance(value, torch.Tensor)
                      else value) for key, value in collated.items()}
        logits = model(data)["seg_logits"].float()
        probabilities.index_add_(0, data["index"].long(), logits.softmax(-1))
    masses = probabilities.sum(-1, keepdim=True)
    if not bool(masses.gt(0).all()):
        raise ValueError(f"存在未被片段覆盖的点：{frame.get('name')}")
    probabilities = probabilities / masses
    transformed_probabilities = probabilities
    transformed_labels = check_labels(np.asarray(labels).reshape(-1))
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
    """训练期验证（纯点、单增强）：片段累加 → 原始点还原 → 16 类指标，用于选最佳权重。"""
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


def strata_masks(xyz, label, protocol, cams=None):
    """距离 / 语义边界 / 固定前视分区（分区只用原点号，不递给模型）。"""
    import reader

    xyz = np.asarray(xyz, dtype=np.float64)
    label = np.asarray(label)
    distance = np.linalg.norm(xyz[:, :3], axis=1)
    masks = {
        "all": np.ones(len(xyz), dtype=bool),
        "dist_0_20": distance < 20.0,
        "dist_20_40": (distance >= 20.0) & (distance < 40.0),
        "dist_40_plus": distance >= 40.0,
    }
    cells = np.floor(xyz / 1.0).astype(np.int64)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    masks["density_sparse"] = counts[inverse] <= 3
    masks["density_dense"] = counts[inverse] > 15
    boundary = np.zeros(len(xyz), dtype=bool)
    observed = label >= 0
    if observed.any() and len(counts):
        low = np.full(len(counts), np.iinfo(np.int64).max, dtype=np.int64)
        high = np.full(len(counts), -1, dtype=np.int64)
        np.minimum.at(low, inverse[observed], label[observed])
        np.maximum.at(high, inverse[observed], label[observed])
        boundary = (high > low)[inverse]
    masks["boundary"] = boundary
    masks["interior"] = ~boundary
    camera = protocol["teacher"]["camera"]
    if cams and camera in cams:
        geometry = reader.partition(xyz, cams[camera], protocol["image_native_hw"], protocol)
        masks["front_in_frustum"] = geometry["front_in_frustum"]
        masks["front_out_of_frustum"] = ~geometry["front_in_frustum"]
        masks["front_visible_filtered"] = geometry["front_visible_filtered"]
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

    import paths as path_lib

    protocol = json.loads(Path(args.config).read_text(encoding="utf-8"))
    paths = path_lib.load(args.paths)
    if args.checkpoint:
        checkpoint_path = absolute_path(args.checkpoint)
    else:
        if not args.train_out:
            raise SystemExit("需要 --train-out（训练目录）或显式 --checkpoint")
        checkpoint_path = absolute_path(args.train_out) / "model/model_best.pth"
    if not checkpoint_path.is_file():
        raise SystemExit(f"找不到检查点：{checkpoint_path}（本实验评测读取 model_best.pth）")
    path_lib.prepare(paths)

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    method = resolve_method(state, args.method)

    from pointcept.datasets import build_dataset
    from pointcept.utils.env import set_seed

    import model as model_lib
    import setup

    data_cfg, point_cfg = setup.load_configs(paths, protocol)
    image_audit = setup.configure_data(data_cfg, protocol, method=method)   # 验证/终评纯点
    set_seed(protocol["seed"])
    data_cfg.dump(str(output / "eval_data_config.py"))
    point_cfg.dump(str(output / "eval_ptv3_config.py"))

    dataset = build_dataset(data_cfg.data.test)
    frames = len(dataset)
    expected = protocol.get("validation_frames")
    if expected and frames != expected and not args.allow_subset:
        raise SystemExit(f"验证集帧数 {frames} 与协议登记值 {expected} 不一致"
                         "（确需子集请加 --allow-subset）")

    model = setup.build_point_model(point_cfg, protocol)
    model_lib.install(model, method)
    weights = state["state_dict"] if "state_dict" in state else state
    model.load_state_dict({key.removeprefix("module."): value
                           for key, value in weights.items()}, strict=True)
    device = torch.device("cuda")
    model.to(device).eval()

    matrix = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    strata_matrices = {}
    with torch.inference_mode():
        for index in range(frames):
            frame = dataset[index]
            probabilities, labels, transformed, transformed_labels = frame_probabilities(
                model, frame, device)
            predicted = probabilities.argmax(-1).cpu().numpy()
            keep = (labels >= 0) & (labels < CLASSES)
            matrix += np.bincount(CLASSES * labels[keep] + predicted[keep],
                                  minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
            cams = (dataset.data_list[index % len(dataset.data_list)].get("cams") or {})
            masks = strata_masks(transformed_coords(frame), transformed_labels, protocol, cams)
            accumulate(strata_matrices, masks, transformed.argmax(-1).cpu().numpy(),
                       transformed_labels)

    report = {"method": method, "checkpoint": str(checkpoint_path), "frames": frames,
              "protocol": protocol, "seed": protocol["seed"],
              "inference": "纯点前向（数据集 with_images=False，不读图像像素、不加载视觉编码器）；"
                           "评测后按原点号附加参考分区",
              "image_aux": image_audit,
              "augmentations": 1, "batch_size": 1,
              "point_level": "fragment_index_accumulation_then_origin_inverse",
              **scores(matrix),
              "strata": {name: scores(value) for name, value in sorted(strata_matrices.items())}}
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=1)
                                         + "\n", encoding="utf-8")
    print(f"[{method}] frames={frames} mIoU={report['miou_pct']:.2f} "
          f"mAcc={report['macc_pct']:.2f} OA={report['oa_pct']:.2f}")
    return method


if __name__ == "__main__":
    main()
