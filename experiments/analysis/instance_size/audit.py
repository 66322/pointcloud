"""按 nuScenes 真实目标框尺寸分层评测语义分割。

自足实验实现：**只依赖 numpy + scipy，不导入 `pointcloud_lab`。**

来源与一致性：
    迁移自 `pointcloud_lab/instance_audit.py`（2026-12-10，计算逻辑未改）。
    `CLASS_NAMES` / `LEARNING_MAP` / `confusion` / `scores` 与
    `pointcloud_lab/metrics.py` 同一口径，由 `tests/test_instance_size_consistency.py` 守护；
    旧模块删除时该守卫一并移除。

研究问题：总体 mIoU 掩盖小目标差异。用真实三维标注框的**体积**把点分成 4 档，
分别算语义指标，回答"改进是在小目标上有效，还是只在大面积类上摊平"。

输入来自固定上游数据与既有预测，本模块只做测量，不训练、不评测模型。
"""
from __future__ import annotations

import hashlib
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# 体积分档（m³）：nuScenes 里 <1 多为行人/锥桶，≥12 多为可行驶面/植被
VOLUME_LIMITS = (1.0, 4.0, 12.0)
VOLUME_LABELS = ("below_1", "1_to_4", "4_to_12", "at_least_12")

CLASS_NAMES = (
    "barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
    "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
    "other_flat", "sidewalk", "terrain", "manmade", "vegetation",
)
# nuScenes 原始 32 类 -> 固定 DITR 的 16 类 train ID；-1 表示忽略
LEARNING_MAP = np.array([
    -1, -1, 6, 6, 6, -1, 6, -1, -1, 0, -1, -1, 7, -1, 1, 2,
    2, 3, 4, -1, -1, 5, 8, 9, 10, 11, 12, 13, 14, -1, 15, -1,
], dtype=np.int64)
LABEL_MAPPING_VERSION = "nuscenes16_raw20ignored_v2"


def confusion(pred, target, classes=16):
    pred, target = np.asarray(pred), np.asarray(target)
    if pred.ndim != 1 or pred.shape != target.shape:
        raise ValueError("Predictions and labels must be aligned 1-D arrays")
    if not np.issubdtype(pred.dtype, np.integer) or not np.issubdtype(target.dtype, np.integer):
        raise ValueError("Class arrays must contain integer IDs")
    if np.any((pred < 0) | (pred >= classes)):
        raise ValueError("Prediction IDs outside train-ID range; no automatic remapping")
    if np.any((target < -1) | (target >= classes)):
        raise ValueError("Target IDs outside supported range")
    mask = target != -1
    return np.bincount(
        classes * target[mask].astype(np.int64) + pred[mask],
        minlength=classes * classes,
    ).reshape(classes, classes)


def scores(cm):
    cm = np.asarray(cm)
    support = cm.sum(1)
    intersection = cm.diagonal()
    union = support + cm.sum(0) - intersection
    iou = np.divide(intersection, union, out=np.zeros(len(cm), float), where=union != 0)
    acc = np.divide(intersection, support, out=np.zeros(len(cm), float), where=support != 0)
    present = union > 0
    return {
        "miou_fixed16_pct": float(100 * iou.mean()),
        "miou_present_pct": float(100 * iou[present].mean()) if present.any() else None,
        "macc_fixed16_pct": float(100 * acc.mean()),
        "oa_pct": float(100 * intersection.sum() / support.sum()) if support.sum() else None,
        "present_union_classes": int(present.sum()),
        "labelled_points": int(support.sum()),
        "iou_pct": [float(100 * x) if u else None for x, u in zip(iou, union)],
        "target_support": support.tolist(),
        "union": union.tolist(),
    }


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_infos(path):
    """读取 DITR 的 list-of-frame-dicts 索引（仅可信本地预处理产物）。"""
    with Path(path).open("rb") as stream:
        infos = pickle.load(stream)
    if not isinstance(infos, list):
        raise ValueError("Expected the DITR list-of-frame-dicts index")
    tokens = [str(item["lidar_token"]) for item in infos]
    if len(set(tokens)) != len(tokens):
        raise ValueError("Duplicate lidar tokens in index")
    return infos


def select_infos(infos, limit=None, seed=20261101, tokens=None):
    """稳定哈希排序，与 pickle 列表顺序无关。"""
    by_token = {str(x["lidar_token"]): x for x in infos}
    if tokens is not None:
        if len(set(tokens)) != len(tokens):
            raise ValueError("Duplicate requested tokens")
        missing = set(tokens) - by_token.keys()
        if missing:
            raise ValueError(f"Requested tokens absent from index: {len(missing)}")
        selected = [by_token[x] for x in tokens]
    else:
        selected = sorted(infos, key=lambda x: hashlib.sha256(
            f"{seed}:{x['lidar_token']}".encode()).hexdigest())
    if limit is not None:
        if limit < 1 or limit > len(selected):
            raise ValueError("Limit must be between 1 and available frame count")
        selected = selected[:limit]
    return selected


def resolve_raw(data_root, relative):
    """解析原始数据路径，禁止逃出 data_root/raw。"""
    root = (Path(data_root) / "raw").resolve()
    relative = Path(relative)
    if relative.is_absolute():
        raise ValueError("Expected relative raw-data path in index")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Raw-data path escaped data_root/raw")
    return path


def assign_boxes(xyz, labels, boxes):
    """把点分配给兼容标签的有向框；重叠时按体积更小者优先。"""
    tree = cKDTree(xyz)
    assigned = np.full(len(xyz), -1, dtype=np.int64)
    sizes = np.asarray([row["size"] for row in boxes], dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(sizes).all() or np.any(sizes <= 0):
        raise ValueError("Expected finite positive nuScenes object dimensions")
    volumes = sizes.prod(1)
    for index in sorted(range(len(boxes)), key=lambda i: (volumes[i], boxes[i]["token"])):
        row = boxes[index]
        center = np.asarray(row["translation"], dtype=np.float64)
        half_extent = sizes[index, [1, 0, 2]] / 2  # nuScenes Box 存的是 width, length, height
        query = np.asarray(tree.query_ball_point(center, np.linalg.norm(half_extent)), dtype=np.int64)
        valid = query[(assigned[query] == -1) & (labels[query] == row["train_id"])]
        if not len(valid):
            continue
        rotation = np.asarray(row["rotation"])[[1, 2, 3, 0]]  # [w,x,y,z] -> scipy [x,y,z,w]
        local = Rotation.from_quat(rotation).inv().apply(xyz[valid] - center)
        inside = (np.abs(local) <= half_extent + 1e-6).all(1)
        assigned[valid[inside]] = index
    return assigned, volumes


def instance_annotations(paths, sample_tokens):
    default_samples = paths.get("nuscenes_samples") or resolve_raw(
        paths["data_root"], "v1.0-trainval/sample.json")
    annotation_root = Path(paths.get("nuscenes_annotation_root", Path(default_samples).parent))
    table = read_json(annotation_root / "category.json")
    if any("index" not in row for row in table):
        raise ValueError("Instance audit requires category.json from the nuScenes-lidarseg metadata")
    categories = {row["token"]: int(LEARNING_MAP[row["index"]]) for row in table}
    instances = {row["token"]: categories[row["category_token"]]
                 for row in read_json(annotation_root / "instance.json")}
    by_sample = defaultdict(list)
    for row in read_json(annotation_root / "sample_annotation.json"):
        if row["sample_token"] in sample_tokens and instances[row["instance_token"]] >= 0:
            by_sample[row["sample_token"]].append(dict(row, train_id=instances[row["instance_token"]]))
    return by_sample, annotation_root


def lidar_world_coordinates(frame, xyz):
    world = np.linalg.inv(np.asarray(frame["ref_from_car"]) @ np.asarray(frame["car_from_global"]))
    return xyz @ world[:3, :3].T + world[:3, 3]


def audit(paths, tokens):
    """逐帧把点按真实框体积分层，返回逐档语义指标与逐类实例统计。"""
    infos = select_infos(load_infos(paths["info"]), tokens=tokens)
    by_sample, annotation_root = instance_annotations(paths, {row["token"] for row in infos})
    measurements, unique, confusions, covered = defaultdict(list), defaultdict(set), {}, defaultdict(int)
    reference = Path(paths["baseline_predictions"])
    for frame in infos:
        boxes = by_sample[frame["token"]]
        if not boxes:
            continue
        token = str(frame["lidar_token"])
        raw = np.fromfile(resolve_raw(paths["data_root"], frame["lidar_path"]),
                          np.float32).reshape(-1, 5)[:, :3]
        target = LEARNING_MAP[np.fromfile(resolve_raw(paths["data_root"], frame["gt_segment_path"]), np.uint8)]
        pred = np.load(reference / f"{token}_pred.npy", allow_pickle=False)
        confusion(pred, target)
        xyz = lidar_world_coordinates(frame, raw)
        indices, volumes = assign_boxes(xyz, target, boxes)
        bins = np.searchsorted(VOLUME_LIMITS, volumes, side="right")
        matched = indices >= 0
        for i, row in enumerate(boxes):
            label = CLASS_NAMES[row["train_id"]]
            group = VOLUME_LABELS[bins[i]]
            measurements[label, group].append(float(volumes[i]))
            unique[label, group].add(row["instance_token"])
        count = np.bincount(indices[matched], minlength=len(boxes))
        for i, label in enumerate(VOLUME_LABELS):
            selected = matched.copy()
            selected[matched] = bins[indices[matched]] == i
            cm = confusion(pred[selected], target[selected])
            confusions[label] = confusions.get(label, np.zeros_like(cm)) + cm
            covered[label] += int(((bins == i) & (count > 0)).sum())
    by_class = {f"{cls}/{group}": {
        "box_observations": len(volumes),
        "unique_instances": len(unique[cls, group]),
        "median_volume_m3": float(np.median(volumes)),
    } for (cls, group), volumes in sorted(measurements.items())}
    metrics_by_size = {label: {
        "box_observations_with_matched_points": covered[label],
        **scores(confusions.get(label, np.zeros((16, 16), dtype=np.int64))),
    } for label in VOLUME_LABELS}
    return {
        "counts": {"frames": len(infos),
                   "box_observations": sum(len(v) for v in measurements.values())},
        "volume_thresholds_m3": list(VOLUME_LIMITS),
        "by_class_and_volume": by_class,
        "semantic_metrics_by_volume": metrics_by_size,
        "annotations": str(annotation_root),
        "baseline_predictions": str(reference),
        "scope": "semantic labels restricted to compatible oriented GT boxes",
    }
