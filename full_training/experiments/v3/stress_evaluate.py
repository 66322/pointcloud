"""真实 V3 s1/last/TTA1 压力评测：同一冻结权重、原始点与开发场景。"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import torch

from .conditions import stress
from .latency import restore_rng, rng_state
from .masks import camera_permutation
from .pairing import matrix_from_predictions, miou_fraction
from .reports import atomic_write_json, ingest_eval_summary


def lidar_to_ego(meta):
    """Use real LiDAR-frame calibration, including the upstream ref_from_car representation."""
    if "ref_from_car" in meta:
        transform = np.linalg.inv(np.asarray(meta["ref_from_car"], dtype=np.float64))
    elif "lidar2ego" in meta:
        transform = np.asarray(meta["lidar2ego"], dtype=np.float64)
    elif "lidar2ego_rotation" in meta and "lidar2ego_translation" in meta:
        from pyquaternion import Quaternion

        rotation = np.asarray(meta["lidar2ego_rotation"], dtype=np.float64)
        transform = np.eye(4)
        transform[:3, :3] = Quaternion(rotation).rotation_matrix if rotation.shape == (4,) else rotation
        transform[:3, 3] = meta["lidar2ego_translation"]
    else:
        raise RuntimeError("缺少 LiDAR→ego 标定（ref_from_car/lidar2ego）；不能以 LiDAR z 轴代替自车竖直轴")
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3] @ transform[:3, :3].T, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1.0, atol=1e-6)):
        raise ValueError("LiDAR→ego 标定不是合法刚体变换")
    return transform


def perturb_cameras(meta, degrees):
    """Rotate the camera orientation about the LiDAR-time ego vertical; preserve its center."""
    transform = lidar_to_ego(meta)
    rotation, translation = transform[:3, :3], transform[:3, 3]
    result = {}
    for name, camera in meta["cams"].items():
        cam_rotation = np.asarray(camera["sensor2lidar_rotation"], dtype=np.float64)
        cam_center = np.asarray(camera["sensor2lidar_translation"], dtype=np.float64)
        if float(degrees) == 0.0:
            result[name] = dict(camera)
            continue
        ego_rotation = rotation @ cam_rotation
        ego_center = rotation @ cam_center + translation
        rotated, unchanged_center = stress.yaw_extrinsic(ego_rotation, ego_center, degrees)
        if not np.array_equal(unchanged_center, ego_center):
            raise RuntimeError("偏航扰动意外移动了相机中心")
        result[name] = dict(camera, sensor2lidar_rotation=rotation.T @ rotated,
                            sensor2lidar_translation=cam_center.copy())
    return result


def project(frame, cameras):
    """Use the exact upstream visibility/projection conventions, at original image resolution."""
    from pointcept.datasets.utils import points2image

    coords, masks = [], []
    for index, camera in enumerate(cameras.values()):
        matrix = np.eye(4)
        matrix[:3, :3] = camera["sensor2lidar_rotation"]
        matrix[:3, 3] = camera["sensor2lidar_translation"]
        uv, visible = points2image(frame["coord"], np.linalg.inv(matrix), camera["camera_intrinsics"],
                                   frame["image"][index].shape[:2])
        coords.append(uv)
        masks.append(visible)
    return np.stack(coords, axis=1), np.stack(masks, axis=1)


class StressRawReader:
    def __init__(self, dataset, condition, scene_names):
        self.dataset, self.condition = dataset, condition
        self.reader = dataset.get_data
        self.camera_names = None
        self.pending_restore = None
        self.clean_mask = None
        self.yaw_stats = {name: {"common_visible": 0, "lost_visible": 0, "gained_visible": 0,
                                 "uv_displacement_sum_px": 0.0, "uv_displacement_max_px": 0.0,
                                 "du_sum_px": 0.0, "dv_sum_px": 0.0}
                          for name in stress.RING}
        self.chunks = None
        if condition.family == "chunk_dropout":
            timestamps = [float(meta["timestamp"]) for meta in dataset.data_list]
            self.chunks = stress.chunked_camera_dropout(scene_names, timestamps)

    def restore_meta(self):
        if self.pending_restore is not None:
            meta, cameras = self.pending_restore
            meta["cams"] = cameras
            self.pending_restore = None

    def __call__(self, index):
        self.restore_meta()
        frame = self.reader(index)
        meta = self.dataset.data_list[index % len(self.dataset.data_list)]
        self.camera_names = tuple(meta["cams"])
        permutation = list(camera_permutation(self.camera_names))
        self.clean_mask = np.asarray(frame["image_mask"], dtype=bool)[:, permutation].copy()
        family = self.condition.family
        if family in ("single_outage", "chunk_dropout"):
            dropped = (self.condition.params["dropped"] if family == "single_outage"
                       else self.chunks[index].dropped)
            keep = stress.camera_keep_mask(dropped, self.camera_names)
            return dict(frame, image_mask=np.asarray(frame["image_mask"], dtype=bool) & keep[None, :])
        if family != "yaw":
            return frame
        original = meta["cams"]
        zero_uv, zero_mask = project(frame, perturb_cameras(meta, 0.0))
        if not (np.array_equal(zero_mask, frame["image_mask"])
                and np.array_equal(zero_uv, frame["image_coord"], equal_nan=True)):
            raise RuntimeError("0° 原始投影无法逐位恢复，拒绝使用可能错误的坐标转换")
        cameras = perturb_cameras(meta, self.condition.params["yaw_deg"])
        coords, masks = project(frame, cameras)
        for column, name in enumerate(self.camera_names):
            height, width = frame["image"][column].shape[:2]
            clean = np.asarray(frame["image_mask"][:, column], dtype=bool)
            changed = masks[:, column]
            common = clean & changed
            delta = (coords[common, column] - frame["image_coord"][common, column]) * [672 / width, 378 / height]
            distance = np.linalg.norm(delta, axis=1)
            item = self.yaw_stats[name]
            item["common_visible"] += int(common.sum())
            item["lost_visible"] += int((clean & ~changed).sum())
            item["gained_visible"] += int((~clean & changed).sum())
            item["uv_displacement_sum_px"] += float(distance.sum())
            item["du_sum_px"] += float(delta[:, 0].sum())
            item["dv_sum_px"] += float(delta[:, 1].sum())
            if len(distance):
                item["uv_displacement_max_px"] = max(item["uv_displacement_max_px"], float(distance.max()))
        # ConditionReader must calculate camera depth in the same perturbed geometry.
        # Only the in-memory frame metadata is changed; the caller restores it in finally.
        self.pending_restore = (meta, original)
        meta["cams"] = cameras
        return dict(frame, image_coord=coords, image_mask=masks)


class FrontStressTransform:
    def __init__(self, reader):
        self.reader = reader

    def __call__(self, frame):
        image = np.asarray(frame["image"])
        if image.shape != (6, 378, 672, 3):
            raise RuntimeError(f"前视局部扰动要求已 resize、未 normalize 的六路 RGB，实际 {image.shape}")
        view = self.reader.camera_names.index("CAM_FRONT")
        tensor = torch.from_numpy(image[view].astype(np.float32)).permute(2, 0, 1).unsqueeze(0) / 255.0
        altered = stress.apply_front_stress(tensor, self.reader.condition)
        # Albumentations ImageNormalize scales the original 0..255 pixel convention.
        # Retain float-valued degraded pixels without introducing an extra 8-bit rounding.
        result = image.astype(np.float32, copy=True)
        h0, h1, w0, w1 = stress.front_region_bounds(378, 672)
        result[view, h0:h1, w0:w1] = altered[0, :, h0:h1, w0:w1].permute(1, 2, 0).numpy() * 255.0
        return dict(frame, image=result)


def receipt_identity(record, identity):
    if (record.run_id != identity["run_id"] or record.protocol_hash != identity["protocol_hash"]
            or record.weight_hash != identity["weight_hash"] or record.role != "last" or record.tta != 1):
        raise RuntimeError("正式评测回执与压力评测冻结权重不一致")


def pack_record(record, clean):
    """Reuse existing full-field evaluation receipt, including integer per-scene matrices."""
    return {"condition": record.condition, "frames": record.frames, "scene_ids": list(record.scene_ids),
            "scene_frames": list(record.scene_frames), "matrix": np.asarray(record.matrix).tolist(),
            "scene_matrices": np.asarray(record.scene_matrices).reshape(-1, 16, 16).tolist(),
            "miou_pct": float(record.miou_exact), "miou_exact_pp": str(record.miou_exact),
            "delta_vs_clean_pp": float(record.miou_exact - clean.miou_exact),
            "delta_vs_clean_exact_pp": str(record.miou_exact - clean.miou_exact), "reused": True}


def validate_condition(result, condition, clean, identity):
    if (result.get("identity") != identity or result.get("condition") != condition.name
            or result.get("frames") != clean.frames or result.get("scene_ids") != list(clean.scene_ids)
            or result.get("scene_frames") != list(clean.scene_frames)
            or json.dumps(result.get("condition_spec"), sort_keys=True) != json.dumps(condition.as_dict(), sort_keys=True)):
        raise RuntimeError(f"{condition.name} 压力回执身份或配对场景不符")
    matrix = np.asarray(result["matrix"], dtype=np.int64)
    per_scene = np.asarray(result["scene_matrices"], dtype=np.int64).reshape(-1, 16, 16)
    original = np.asarray(clean.scene_matrices, dtype=np.int64).reshape(-1, 16, 16)
    if (per_scene.shape != original.shape or (per_scene < 0).any() or not np.array_equal(per_scene.sum(0), matrix)
            or not np.array_equal(per_scene.sum(2), original.sum(2))):
        raise RuntimeError(f"{condition.name} 压力回执标签支持或混淆矩阵不符")
    if result.get("miou_exact_pp") != str(miou_fraction(matrix)):
        raise RuntimeError(f"{condition.name} 压力回执 mIoU 不可复算")


def complete_scene_frames(records, cfg, paths):
    """Old E01/E02 summaries lack per-scene frame counts; derive them from their actual dataset."""
    from experiments.fusion._ditr_base import record
    from pointcept.datasets import build_dataset

    dataset = build_dataset(cfg.data.test)
    names = [str(dataset.get_data_name(i)) for i in range(len(dataset))]
    mapping = record.frame_scene_map(paths, names)
    scene_ids, scene_rows = record.scene_layout(mapping, names)
    counts = tuple(np.bincount(scene_rows, minlength=len(scene_ids)).tolist())
    clean = records["clean"]
    clean_scenes = np.asarray(clean.scene_matrices, dtype=np.int64).reshape(-1, 16, 16)
    for name, existing in records.items():
        old_scenes = np.asarray(existing.scene_matrices, dtype=np.int64).reshape(-1, 16, 16)
        if (existing.frames != len(names) or tuple(existing.scene_ids) != tuple(scene_ids)
                or (existing.scene_frames is not None and tuple(existing.scene_frames) != counts)
                or not np.array_equal(old_scenes.sum(2), clean_scenes.sum(2))):
            raise RuntimeError(f"复用的 {name} 回执与实际开发帧/标签支持不一致")
        records[name] = replace(existing, scene_frames=counts)


def evaluate_condition(model, cfg, paths, protocol, identity, condition, clean, device):
    from experiments.fusion._ditr_base import pipeline, record
    from pointcept.datasets import build_dataset
    from .data_wiring import configure_evaluation_dataset

    cfg.data.test.test_cfg.aug_transform = record.tta_pipelines(protocol, 1)
    dataset = build_dataset(cfg.data.test)
    names = [str(dataset.get_data_name(i)) for i in range(len(dataset))]
    mapping = record.frame_scene_map(paths, names)
    scenes = [str(mapping[name]) for name in names]
    if len(names) != clean.frames or set(scenes) != set(clean.scene_ids):
        raise RuntimeError("压力评测开发帧或场景不完整")
    rows = {scene: i for i, scene in enumerate(clean.scene_ids)}
    frame_counts = np.zeros(len(rows), dtype=np.int64)
    matrices = np.zeros((len(rows), 16, 16), dtype=np.int64)
    regions = {name: np.zeros((16, 16), dtype=np.int64) for name in ("front", "other", "outside")}
    source = StressRawReader(dataset, condition, scenes)
    dataset.get_data = source
    dataset = configure_evaluation_dataset(dataset, protocol, "clean", pipeline=pipeline)
    if condition.family in ("front_blur", "front_exposure"):
        transforms = dataset.transform.transforms
        index = next(i for i, transform in enumerate(transforms) if type(transform).__name__ == "ImageResize")
        transforms.insert(index + 1, FrontStressTransform(source))
    late = protocol["v3"]["family"] == "point_independent_correction"
    if late:
        from experiments.fusion.point_independent_correction.evaluate import frame_outputs
    with torch.inference_mode():
        for index in range(len(dataset)):
            try:
                frame = dataset[index]
                reader = dataset.get_data
                labels = np.asarray(reader.original[2]).reshape(-1)
                if late:
                    frame.update(original_mask=reader.original[1], original_views=reader.origin_legal_views)
                    output = frame_outputs(model, frame, device, camera_names=reader.camera_names, collect_stats=False)
                    prediction = output["fused"].argmax(-1).cpu().numpy()
                    outside = ~reader.original[1]
                    point = output["point"].argmax(-1).cpu().numpy()
                    if np.any(prediction[outside] != point[outside]):
                        raise RuntimeError("压力条件中 F05a 在无可用视角处更改了点头")
                else:
                    prediction = record.frame_probabilities(model, frame, device, with_loss=False)[0].argmax(-1).cpu().numpy()
                scene_row = rows[scenes[index]]
                matrices[scene_row] += matrix_from_predictions(prediction, labels)
                frame_counts[scene_row] += 1
                front = source.clean_mask[:, 0]
                any_view = source.clean_mask.any(-1)
                for region, mask in (("front", front), ("other", any_view & ~front), ("outside", ~any_view)):
                    regions[region] += matrix_from_predictions(prediction[mask], labels[mask])
            finally:
                source.restore_meta()
            if (index + 1) % 100 == 0:
                print(f"[stress] {condition.name} {index + 1}/{len(dataset)}", flush=True)
    matrix = matrices.sum(0)
    if not np.array_equal(sum(regions.values()), matrix):
        raise RuntimeError("压力评测三分区不构成原始点全场")
    miou = miou_fraction(matrix)
    result = {"identity": identity, "condition": condition.name, "condition_spec": condition.as_dict(),
              "frames": len(dataset), "scene_ids": list(clean.scene_ids), "scene_frames": frame_counts.tolist(),
              "matrix": matrix.tolist(), "scene_matrices": matrices.tolist(),
              "miou_pct": float(miou), "miou_exact_pp": str(miou), "delta_vs_clean_pp": float(miou - clean.miou_exact),
              "delta_vs_clean_exact_pp": str(miou - clean.miou_exact), "reused": False,
              "region_definition": "原始 clean 的六路物理可见性（front/other/outside）",
              "regions": {name: value.tolist() for name, value in regions.items()}}
    if condition.family == "yaw":
        for item in source.yaw_stats.values():
            count = item["common_visible"]
            item["uv_displacement_mean_px"] = item["uv_displacement_sum_px"] / count if count else None
        result["yaw"] = {"coordinate_convention": stress.YAW_COORDINATE_CONVENTION,
                         "zero_restore_exact": True, "per_camera": source.yaw_stats}
    if source.chunks is not None:
        result["chunk_dropout"] = [item.as_dict() for item in source.chunks]
    validate_condition(result, condition, clean, identity)
    return result


def run(config_path, paths_file, run_dir, output):
    from .replay import load_runtime, load_weights

    output.mkdir(parents=True, exist_ok=True)
    protocol, paths, cfg, model, _ = load_runtime(config_path, paths_file, output / "config")
    if protocol["v3"]["seed"] != stress.STRESS_SEED or protocol["v3"]["train_view"] != "six":
        raise RuntimeError("V3 压力评测只接受 s1 的六路训练模型")
    identity = load_weights(model, protocol, run_dir)
    head = "fused" if protocol["v3"]["family"] == "point_independent_correction" else "main"
    records = {}
    for condition in stress.REUSED_CONDITIONS:
        record = ingest_eval_summary(run_dir / "eval/last/tta1" / condition / head / "summary.json")
        receipt_identity(record, identity)
        records[condition] = record
    complete_scene_frames(records, cfg, paths)
    clean = records["clean"]
    results = {name: pack_record(record, clean) for name, record in records.items()}
    device = torch.device("cuda:0")
    initial = rng_state(device)
    for condition in stress.stress_conditions():
        receipt = output / f"{condition.name}.json"
        if receipt.exists():
            result = json.loads(receipt.read_text(encoding="utf-8"))
            validate_condition(result, condition, clean, identity)
        else:
            restore_rng(initial, device)
            result = evaluate_condition(model, cfg, paths, protocol, identity, condition, clean, device)
            atomic_write_json(receipt, result)
        results[condition.name] = result
    result = {"schema": "v3_full_stress_v1", "identity": identity, "role": "last", "tta": 1,
              "conditions": results, "status": "completed"}
    atomic_write_json(output / "stress.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        parser.error("V3 接续压力评测需显式限制 CUDA_VISIBLE_DEVICES=0")
    run(args.config.resolve(), args.paths.resolve(), args.run_dir.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
