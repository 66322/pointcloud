"""Evaluate semantic segmentation by measured nuScenes object-box size."""
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .common import load_infos, read_json, resolve_raw, select_infos
from .metrics import CLASS_NAMES, LEARNING_MAP, confusion, scores

VOLUME_LIMITS = (1., 4., 12.)
VOLUME_LABELS = ("below_1", "1_to_4", "4_to_12", "at_least_12")


def assign_boxes(xyz, labels, boxes):
    """Assign compatible labels in oriented boxes, resolving overlap by smaller volume."""
    tree = cKDTree(xyz)
    assigned = np.full(len(xyz), -1, dtype=np.int64)
    sizes = np.asarray([row["size"] for row in boxes], dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(sizes).all() or np.any(sizes <= 0):
        raise ValueError("Expected finite positive nuScenes object dimensions")
    volumes = sizes.prod(1)
    for index in sorted(range(len(boxes)), key=lambda i: (volumes[i], boxes[i]["token"])):
        row = boxes[index]
        center = np.asarray(row["translation"], dtype=np.float64)
        half_extent = sizes[index, [1, 0, 2]] / 2  # nuScenes Box stores width, length, height.
        query = np.asarray(tree.query_ball_point(center, np.linalg.norm(half_extent)), dtype=np.int64)
        valid = query[(assigned[query] == -1) & (labels[query] == row["train_id"])]
        if not len(valid):
            continue
        rotation = np.asarray(row["rotation"])[[1, 2, 3, 0]]
        local = Rotation.from_quat(rotation).inv().apply(xyz[valid] - center)
        inside = (np.abs(local) <= half_extent + 1e-6).all(1)
        assigned[valid[inside]] = index
    return assigned, volumes


def instance_annotations(paths, sample_tokens):
    default_samples = paths.get("nuscenes_samples") or resolve_raw(paths["data_root"], "v1.0-trainval/sample.json")
    annotation_root = Path(paths.get("nuscenes_annotation_root", Path(default_samples).parent))
    table = read_json(annotation_root / "category.json")
    if any("index" not in row for row in table):
        raise ValueError("Instance audit requires category.json from the nuScenes-lidarseg metadata")
    categories = {row["token"]: int(LEARNING_MAP[row["index"]]) for row in table}
    instances = {row["token"]: categories[row["category_token"]] for row in read_json(annotation_root / "instance.json")}
    by_sample = defaultdict(list)
    for row in read_json(annotation_root / "sample_annotation.json"):
        if row["sample_token"] in sample_tokens and instances[row["instance_token"]] >= 0:
            by_sample[row["sample_token"]].append(dict(row, train_id=instances[row["instance_token"]]))
    return by_sample, annotation_root


def lidar_world_coordinates(frame, xyz):
    world = np.linalg.inv(np.asarray(frame["ref_from_car"]) @ np.asarray(frame["car_from_global"]))
    return xyz @ world[:3, :3].T + world[:3, 3]


def audit(paths, tokens):
    infos = select_infos(load_infos(paths["info"]), tokens=tokens)
    by_sample, annotation_root = instance_annotations(paths, {row["token"] for row in infos})
    measurements, unique, confusions, covered = defaultdict(list), defaultdict(set), {}, defaultdict(int)
    reference = Path(paths["baseline_predictions"])
    for frame in infos:
        boxes = by_sample[frame["token"]]
        if not boxes:
            continue
        token = str(frame["lidar_token"])
        raw = np.fromfile(resolve_raw(paths["data_root"], frame["lidar_path"]), np.float32).reshape(-1, 5)[:, :3]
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
    by_class = {f"{cls}/{group}": {"box_observations": len(volumes), "unique_instances": len(unique[cls, group]),
                                    "median_volume_m3": float(np.median(volumes))}
                for (cls, group), volumes in sorted(measurements.items())}
    metrics_by_size = {label: {"box_observations_with_matched_points": covered[label],
                               **scores(confusions.get(label, np.zeros((16, 16), dtype=np.int64)))}
                       for label in VOLUME_LABELS}
    return {"counts": {"frames": len(infos), "box_observations": sum(len(v) for v in measurements.values())},
            "volume_thresholds_m3": list(VOLUME_LIMITS), "by_class_and_volume": by_class,
            "semantic_metrics_by_volume": metrics_by_size, "annotations": str(annotation_root),
            "baseline_predictions": str(reference), "scope": "semantic labels restricted to compatible oriented GT boxes"}
