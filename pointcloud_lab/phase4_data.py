"""Fourth-stage fields at the raw-frame and pinned dataset-config boundaries."""
from functools import partial

import numpy as np

from .common import resolve_raw
from .sensor_profile import NUSCENES
from .phase4_methods import (
    BACKBONE_METHODS, CAMERA_LAYOUT_METHODS, DEPTH_METHODS, INCIDENCE_METHODS, NAMED_ROUTE_METHODS, PAST_IMAGE_METHODS, POINT_ONLY_METHODS, RAW_DEPTH_METHODS,
    RING_METHODS, SMALL_UPSAMPLING_METHODS, TEMPORAL_METHODS,
)

PAST_IMAGE_HW = (378, 672)


def configure_point_backbone(backbone, method):
    if method in {"b6_window_256", "b6_window_512"}:
        width = int(method.rsplit("_", 1)[1])
        backbone["enc_patch_size"] = (width,) * len(backbone["enc_patch_size"])
        backbone["dec_patch_size"] = (width,) * len(backbone["dec_patch_size"])
    if method in {"b6_morton_fixed", "b6_hilbert_fixed"}:
        backbone["order"] = ("z",) if method == "b6_morton_fixed" else ("hilbert",)
        backbone["shuffle_orders"] = False


def configure_phase4_data(split, methods, *, named_views=False, teacher_training=False):
    point_only = methods & POINT_ONLY_METHODS and not teacher_training
    if methods & CAMERA_LAYOUT_METHODS and split.get("with_images", True):
        from pointcept.datasets.transform import TRANSFORMS

        from .camera_layout import CAMERA_FIELDS, CollectCameraMetadata

        name = "LabCollectCameraMetadata"
        if name not in TRANSFORMS.module_dict:
            TRANSFORMS.register_module(name=name, module=CollectCameraMetadata)
        steps = split["test_cfg"]["post_transform"] if split.get("test_mode") else split["transform"]
        for position in reversed(range(len(steps))):
            step = steps[position]
            if step["type"] == "Collect" and "image" in step["keys"] and "cam_valid_mask" not in step["keys"]:
                step["keys"] = (*step["keys"], *CAMERA_FIELDS)
                steps.insert(position, {"type": name})
    if methods & RAW_DEPTH_METHODS:
        from pointcept.datasets.transform import TRANSFORMS

        name = "LabRawDepthBuffer"
        if name not in TRANSFORMS.module_dict:
            TRANSFORMS.register_module(name=name, module=BuildRawDepthBuffer)
        # The registered train and test transforms apply all image geometry
        # before filtering points. Rasterize immediately after that geometry.
        steps = split["transform"]
        image_steps = [i for i, s in enumerate(steps) if s["type"].startswith("Image")]
        if not image_steps or any(not s["type"].startswith("Image") for s in steps[:image_steps[-1] + 1]):
            raise ValueError("Original-depth raster requires image transforms before point transforms")
        steps.insert(image_steps[-1] + 1, {"type": name})
    if point_only:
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
            if point_only:
                step["keys"] = tuple(key for key in step["keys"] if not key.startswith("image"))
            keys = ("lab_depth",) if methods & DEPTH_METHODS else ()
            if methods & INCIDENCE_METHODS:
                keys += ("lab_incidence",)
            if named_views and methods & NAMED_ROUTE_METHODS:
                keys += ("lab_camera_keep",)
            if methods & RING_METHODS:
                keys += ("lab_ring", "lab_scan_index")
            if methods & TEMPORAL_METHODS:
                keys += ("lab_history",)
            if methods & PAST_IMAGE_METHODS:
                keys += ("lab_past_coord", "lab_past_mask")
                if step["type"] == "Collect":
                    keys += ("lab_past_image", "lab_past_age")
            if methods & RAW_DEPTH_METHODS and step["type"] == "Collect":
                keys += ("lab_raw_depth_buffer",)
            if keys:
                step["keys"] = tuple(dict.fromkeys((*step["keys"], *keys)))
        if "b1_input_518" in methods and step["type"] == "ImageResize":
            step["size"] = [518, 924]
        if methods & {"b1_local_hires_control", "b1_local_hires_dino"} and step["type"] == "ImageResize":
            step["size"] = [756, 1344]
        if methods & ({"b5_dinov2_matched_size", "b5_dinov3_vitl16"} | BACKBONE_METHODS) and step["type"] == "ImageResize":
            step["size"] = [448, 672]  # Divisible by both 14 and 16.
        if methods & SMALL_UPSAMPLING_METHODS and step["type"] == "ImageResize":
            step["size"] = [224, 224]


class BuildRawDepthBuffer:
    def __call__(self, data):
        from scipy.ndimage import minimum_filter

        cameras, height, width, _ = data["image"].shape
        buffer = np.full((cameras, height, width), np.inf, dtype=np.float32)
        for view in range(cameras):
            uv = data["image_coord"][:, view]
            depth = data["lab_depth"][:, view]
            mask = data["image_mask"][:, view] & np.isfinite(uv).all(1) & np.isfinite(depth) & (depth > 0)
            pixels = np.floor(uv[mask] + .5).astype(np.int64)
            x = pixels[:, 0].clip(0, width - 1)
            y = pixels[:, 1].clip(0, height - 1)
            np.minimum.at(buffer[view], (y, x), depth[mask])
            buffer[view] = minimum_filter(buffer[view], size=3, mode="constant", cval=np.inf)
        data["lab_raw_depth_buffer"] = buffer[None].view(ImmutableImages)
        return data


def surface_incidence_cosine(xyz, camera_centers, cell_width=1.):
    """Local PCA of raw LiDAR cells, evaluated against each camera-to-point ray."""
    cells = np.floor(xyz / cell_width).astype(np.int32)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    points = (xyz - cells * cell_width).astype(np.float32)
    total = np.zeros((len(counts), 3), dtype=np.float32)
    moments = np.zeros((len(counts), 3, 3), dtype=np.float32)
    np.add.at(total, inverse, points)
    np.add.at(moments, inverse, points[:, :, None] * points[:, None, :])
    mean = total / counts[:, None]
    enough = counts >= 4
    normals = np.zeros_like(total)
    eligible = np.flatnonzero(enough)
    if eligible.size:
        cov = moments[eligible] / counts[eligible, None, None] - mean[eligible, :, None] * mean[eligible, None, :]
        eig, vectors = np.linalg.eigh(cov)
        planar = (eig[:, 1] > 1e-5) & (eig[:, 0] <= .3 * eig[:, 1])
        normals[eligible[planar]] = vectors[planar, :, 0]
    point_normals = normals[inverse]
    supported = np.any(point_normals != 0, axis=-1)
    rays = xyz[:, None, :] - camera_centers[None]
    ray_norm = np.linalg.norm(rays, axis=-1)
    cosine = np.abs(np.einsum("nvc,nc->nv", rays, point_normals)) / np.maximum(ray_norm, 1e-8)
    return np.where(supported[:, None] & (ray_norm > 1e-8), cosine.clip(0, 1), 1.).astype(np.float32)


class PointMetadataReader:
    """Carry optical-axis depth or native LiDAR ring/index with the raw points."""

    def __init__(self, dataset, method, cached=None, *, sensor=NUSCENES):
        self.dataset = dataset
        self.reader = cached if cached is not None else partial(type(dataset).get_data, dataset)
        self.method = method
        self.sensor = sensor

    def __call__(self, index):
        raw = self.reader(index)
        info = self.dataset.data_list[index % len(self.dataset.data_list)]
        if self.method in DEPTH_METHODS:
            depth = []
            for camera in info["cams"].values():
                optical_axis = np.asarray(camera["sensor2lidar_rotation"])[:, 2]
                origin = np.asarray(camera["sensor2lidar_translation"])
                depth.append((raw["coord"] - origin) @ optical_axis)
            raw["lab_depth"] = (np.stack(depth, axis=1).astype(np.float32) if depth
                                else np.empty((len(raw["coord"]), 0), dtype=np.float32))
        if self.method in INCIDENCE_METHODS:
            centers = np.asarray([camera["sensor2lidar_translation"] for camera in info["cams"].values()],
                                 dtype=np.float32).reshape(-1, 3)
            raw["lab_incidence"] = surface_incidence_cosine(raw["coord"], centers)
        if self.method in RING_METHODS:
            path = resolve_raw(self.dataset.data_root, info["lidar_path"])
            if self.sensor.ring_column is None or self.sensor.lidar_lines is None:
                raise ValueError(f"{self.sensor.name} has no declared native ring field")
            points = np.memmap(path, dtype="<f4", mode="r").reshape(-1, self.sensor.point_columns)
            rings = np.asarray(points[:, self.sensor.ring_column])
            if len(rings) != len(raw["coord"]) or np.any(~np.isfinite(rings)) or np.any(
                    (rings < 0) | (rings >= self.sensor.lidar_lines) | (rings != np.floor(rings))):
                raise ValueError(f"Invalid {self.sensor.name} ring IDs or raw point alignment")
            raw["lab_ring"] = rings.astype(np.int64)
            raw["lab_scan_index"] = np.arange(len(rings), dtype=np.int64)
        return raw


class SemanticInterventionReader:
    """Paint a single diagnostic region before resize and all TTA fragments."""

    def __init__(self, dataset, mode, classes, cached=None):
        self.reader = cached if cached is not None else partial(type(dataset).get_data, dataset)
        self.mode = mode
        self.classes = tuple(classes)

    def __call__(self, index):
        import cv2

        raw = self.reader(index)
        target = np.isin(raw["segment"], self.classes)
        images = raw["image"].copy()
        _, h, w, _ = images.shape
        footprint = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        for camera, image in enumerate(images):
            coords = raw["image_coord"][:, camera]
            valid = (target & raw["image_mask"][:, camera] & np.isfinite(coords).all(1))
            x, y = np.rint(coords[valid]).astype(np.int64).T
            inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[y[inside], x[inside]] = 1
            region = cv2.dilate(mask, footprint).astype(bool)
            if not region.any():
                continue
            if self.mode == "class_erase":
                image[region] = np.rint(image.mean(axis=(0, 1))).astype(image.dtype)
            else:
                texture = np.roll(image, max(1, w // 2), axis=1)
                image[region] = texture[region]
        return dict(raw, image=images)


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


class ImmutableImages(np.ndarray):
    """TTA shares an immutable array of past images across frame fragments."""

    def __deepcopy__(self, memo):
        memo[id(self)] = self
        return self


def previous_images(xyz, current, previous, data_root, output_hw=PAST_IMAGE_HW, *, max_age_seconds=1.5, keep=None):
    from PIL import Image
    from .geometry import project
    from .view_coverage import previous_coordinates

    names = tuple(current["cams"])
    h, w = output_hw
    images = np.zeros((1, len(names), 3, h, w), dtype=np.float32)
    pixels = np.zeros((len(xyz), len(names), 2), dtype=np.float32)
    visibility = np.zeros((len(xyz), len(names)), dtype=bool)
    ages = np.zeros((1, len(names)), dtype=np.float32)
    if previous is not None:
        rebased = previous_coordinates(xyz, current, previous)
        current_us = round(current["timestamp"] * 1_000_000)
        mean = np.asarray([.485, .456, .406], dtype=np.float32)
        std = np.asarray([.229, .224, .225], dtype=np.float32)
        for index, name in enumerate(names):
            if keep is not None and not keep[index]:
                continue
            camera = previous["cams"].get(name)
            if camera is None:
                continue
            age = (current_us - camera["timestamp"]) / 1_000_000
            if not 0 < age < max_age_seconds:
                continue
            with Image.open(resolve_raw(data_root, camera["data_path"])) as source:
                src_w, src_h = source.size
                uv, mask = project(rebased, camera, (src_h, src_w))
                if not mask.any():
                    continue
                rgb = np.asarray(source.convert("RGB").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
            pixels[mask, index] = uv[mask] * np.asarray([w / src_w, h / src_h])
            visibility[:, index] = mask
            images[0, index] = ((rgb / 255 - mean) / std).transpose(2, 0, 1)
            ages[0, index] = age
    return {"lab_past_image": images.view(ImmutableImages), "lab_past_coord": pixels,
            "lab_past_mask": visibility, "lab_past_age": ages}


class PastFrameReader:
    """Pair each current keyframe with its actual preceding scene keyframe.

    Pairing uses acquisition metadata before augmentation. The model receives
    invariant point distances, intensities and age, and never mutates state.
    """
    def __init__(self, dataset, path=None, cached=None, full_infos=None, *, read_images=False, point_history=True):
        from .common import read_json
        from .raw_cache import spawn_safe_reader

        self.dataset = dataset
        self.reader = spawn_safe_reader(dataset, cached if cached is not None else dataset.get_data)
        self.point_history = point_history
        self.by_sample = {info["token"]: info for info in (dataset.data_list if full_infos is None else full_infos)}
        samples = read_json(path or resolve_raw(dataset.data_root, "v1.0-trainval/sample.json"))
        self.metadata = {sample["token"]: sample for sample in samples}
        self.read_images = read_images

    def __call__(self, index):
        from scipy.spatial import cKDTree
        from .view_coverage import previous_coordinates

        raw = self.reader(index)
        current = self.dataset.data_list[index % len(self.dataset.data_list)]
        previous = previous_in_scene(current, self.by_sample, self.metadata)
        xyz = raw["coord"]
        history = np.zeros((len(xyz), 5), dtype=np.float32)
        if self.point_history and previous is not None and 0 < current["timestamp"] - previous["timestamp"] < 1.5:
            path = resolve_raw(self.dataset.data_root, previous["lidar_path"])
            old = np.memmap(path, dtype=np.float32, mode="r").reshape(-1, 5)
            past = previous_coordinates(old[:, :3], previous, current)
            age = current["timestamp"] - previous["timestamp"]
            if len(old):
                distance, row = cKDTree(past).query(xyz, distance_upper_bound=1.5)
                valid = np.isfinite(distance)
                history[valid, 0] = 1
                history[valid, 1] = age
                history[valid, 2] = distance[valid]
                history[valid, 3] = old[row[valid], 3] / 255
                history[valid, 4] = np.linalg.norm(old[row[valid], :3], axis=1) / 50.
        raw["lab_history"] = history
        if self.read_images:
            keep = raw.get("lab_camera_keep")
            raw.update(previous_images(xyz, current, previous, self.dataset.data_root,
                                       keep=keep[0] if keep is not None and len(keep) else None))
        return raw
