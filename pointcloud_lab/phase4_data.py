"""Fourth-stage fields at the raw-frame and pinned dataset-config boundaries."""
from functools import partial

import numpy as np

from .common import resolve_raw
from .phase4_methods import BACKBONE_METHODS, DEPTH_METHODS, HISTORY_METHODS, POINT_ONLY_METHODS, RING_METHODS


def configure_phase4_data(split, methods):
    if methods & POINT_ONLY_METHODS:
        split["with_images"] = False
        split["transform"] = [step for step in split["transform"] if not step["type"].startswith("Image")]
        if split.get("test_mode"):
            test = split["test_cfg"]
            test["post_transform"] = [step for step in test["post_transform"] if not step["type"].startswith("Image")]
    transforms = list(split["transform"])
    if split.get("test_mode"):
        test = split["test_cfg"]
        transforms += [test["voxelize"], *test["post_transform"]]
    for step in transforms:
        if step["type"] in {"GridSample", "Collect"}:
            if methods & POINT_ONLY_METHODS:
                step["keys"] = tuple(key for key in step["keys"] if not key.startswith("image"))
            keys = ("lab_depth",) if methods & DEPTH_METHODS else ()
            if methods & RING_METHODS:
                keys += ("lab_ring", "lab_scan_index")
            if methods & HISTORY_METHODS:
                keys += ("lab_history",)
            if keys:
                step["keys"] = tuple(dict.fromkeys((*step["keys"], *keys)))
        if "b1_input_518" in methods and step["type"] == "ImageResize":
            step["size"] = [518, 924]
        if methods & ({"b5_dinov2_matched_size", "b5_dinov3_vitl16"} | BACKBONE_METHODS) and step["type"] == "ImageResize":
            step["size"] = [448, 672]  # Divisible by both 14 and 16.


class PointMetadataReader:
    """Carry optical-axis depth or native LiDAR ring/index with the raw points."""

    def __init__(self, dataset, method, cached=None):
        self.dataset = dataset
        self.reader = cached if cached is not None else partial(type(dataset).get_data, dataset)
        self.method = method

    def __call__(self, index):
        raw = self.reader(index)
        info = self.dataset.data_list[index % len(self.dataset.data_list)]
        if self.method in DEPTH_METHODS:
            depth = []
            for camera in info["cams"].values():
                optical_axis = np.asarray(camera["sensor2lidar_rotation"])[:, 2]
                origin = np.asarray(camera["sensor2lidar_translation"])
                depth.append((raw["coord"] - origin) @ optical_axis)
            raw["lab_depth"] = np.stack(depth, axis=1).astype(np.float32)
        if self.method in RING_METHODS:
            path = resolve_raw(self.dataset.data_root, info["lidar_path"])
            points = np.memmap(path, dtype=np.float32, mode="r").reshape(-1, 5)
            rings = np.asarray(points[:, 4])
            if len(rings) != len(raw["coord"]) or np.any(~np.isfinite(rings)) or np.any(
                    (rings < 0) | (rings >= 32) | (rings != np.floor(rings))):
                raise ValueError("Invalid nuScenes ring IDs or raw point alignment")
            raw["lab_ring"] = rings.astype(np.int64)
            raw["lab_scan_index"] = np.arange(len(rings), dtype=np.int64)
        return raw


def previous_in_scene(current, by_sample, metadata):
    sample = metadata[current["token"]]
    previous_token = sample["prev"]
    if not previous_token or previous_token not in by_sample:
        return None
    previous = by_sample[previous_token]
    if (metadata[previous_token]["scene_token"] != sample["scene_token"]
            or previous["timestamp"] >= current["timestamp"]):
        raise ValueError("History must refer to an earlier keyframe in the same scene")
    return previous


class PastLidarReader:
    """Pair each current keyframe with its actual preceding scene keyframe.

    Pairing uses acquisition metadata before augmentation. The model receives
    invariant point distances, intensities and age, and never mutates state.
    """
    def __init__(self, dataset, path=None, cached=None, full_infos=None):
        from .common import read_json

        self.dataset = dataset
        self.reader = cached if cached is not None else partial(type(dataset).get_data, dataset)
        self.by_sample = {info["token"]: info for info in (dataset.data_list if full_infos is None else full_infos)}
        samples = read_json(path or resolve_raw(dataset.data_root, "v1.0-trainval/sample.json"))
        self.metadata = {sample["token"]: sample for sample in samples}

    def __call__(self, index):
        from scipy.spatial import cKDTree
        from .view_coverage import previous_coordinates

        raw = self.reader(index)
        current = self.dataset.data_list[index % len(self.dataset.data_list)]
        previous = previous_in_scene(current, self.by_sample, self.metadata)
        xyz = raw["coord"]
        history = np.zeros((len(xyz), 5), dtype=np.float32)
        if previous is not None:
            path = resolve_raw(self.dataset.data_root, previous["lidar_path"])
            old = np.memmap(path, dtype=np.float32, mode="r").reshape(-1, 5)
            past = previous_coordinates(old[:, :3], previous, current)
            age = current["timestamp"] - previous["timestamp"]
            if len(old) and 0 < age < 1.5:
                distance, row = cKDTree(past).query(xyz, distance_upper_bound=1.5)
                valid = np.isfinite(distance)
                history[valid, 0] = 1
                history[valid, 1] = age
                history[valid, 2] = distance[valid]
                history[valid, 3] = old[row[valid], 3] / 255
                history[valid, 4] = np.linalg.norm(old[row[valid], :3], axis=1) / 50.
        raw["lab_history"] = history
        return raw
