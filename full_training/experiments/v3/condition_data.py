"""Preserve the real per-frame geometry required by V3 conditions through Pointcept."""
import functools
import random

import numpy as np
import torch

from .depth import depth_residuals


DEPTH_KEYS = ("v3_depth", "v3_gap", "v3_known", "v3_reject", "v3_reliability",
              "v3_neighbor_count", "v3_range", "v3_raw_geometry")
ORIGIN_KEYS = ("v3_origin_coord", "v3_origin_strength", "v3_origin_segment", "v3_origin_rep",
               "v3_sample_origin_index")


def condition_names(protocol):
    v3 = protocol.get("v3") or {}
    recipe = protocol.get("condition_recipe") or {}
    return set(v3.get("conditions") or ()) | set(recipe.get("components") or ())


def camera_depth(frame, cameras):
    """Camera-axis depth in the same raw column order as the upstream reader."""
    xyz = np.asarray(frame["coord"], dtype=np.float64)
    depth = np.empty(np.asarray(frame["image_coord"]).shape[:2], dtype=np.float32)
    if len(cameras) != depth.shape[-1]:
        raise ValueError("Camera metadata does not match the upstream projection columns")
    for camera, meta in enumerate(cameras.values()):
        transform = np.eye(4)
        transform[:3, :3] = meta["sensor2lidar_rotation"]
        transform[:3, 3] = meta["sensor2lidar_translation"]
        inverse = np.linalg.inv(transform)
        depth[:, camera] = xyz @ inverse[2, :3] + inverse[2, 3]
    return depth


def projected_attributes(xyz, uv, depth, legal, image, *, reliability=False):
    """Compute risk from all echoes at the actual augmented and resized raster."""
    target_h, target_w = image.shape[1:3]
    if (target_h, target_w) != (378, 672):
        raise ValueError(f"V3 expects the 378x672 image raster, got {image.shape}")
    legal = np.asarray(legal, dtype=bool)
    gap = np.zeros_like(depth)
    known = np.zeros_like(depth, dtype=bool)
    reject = np.zeros_like(known)
    inputs = np.zeros((*depth.shape, 4), dtype=np.float32)
    for camera in range(depth.shape[1]):
        z = depth[:, camera]
        u, v = uv[:, camera].T
        # The upstream image transform updates coordinates only at active projected rows.
        # Invisible/disabled rows therefore cannot participate in the transformed depth raster.
        evidence = depth_residuals(z, u, v, target_h, target_w, echo_mask=legal[:, camera])
        known[:, camera] = legal[:, camera] & evidence["known"].numpy()
        reject[:, camera] = legal[:, camera] & evidence["reject"].numpy()
        gap[:, camera] = np.nan_to_num(evidence["gap"].numpy(), nan=0)
        if reliability:
            rgb = image[camera].astype(np.float32) / 255
            gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
            tiles = gray.reshape(27, 14, 48, 14).transpose(0, 2, 1, 3)
            sat = ((rgb <= 1 / 255) | (rgb >= 254 / 255)).any(-1)
            sat = sat.reshape(27, 14, 48, 14).transpose(0, 2, 1, 3).mean((2, 3))
            safe_u = np.clip(np.nan_to_num(u, nan=0, posinf=0, neginf=0), 0, target_w - 1)
            safe_v = np.clip(np.nan_to_num(v, nan=0, posinf=0, neginf=0), 0, target_h - 1)
            px, py = (safe_u / 14).astype(int), (safe_v / 14).astype(int)
            edge = np.minimum.reduce((safe_u % 14, 14 - safe_u % 14,
                                      safe_v % 14, 14 - safe_v % 14)) / 7
            inputs[:, camera, 0] = np.where(known[:, camera], gap[:, camera] / (0.30 + .01 * np.maximum(z, 0)), 0)
            inputs[:, camera, 1] = edge
            inputs[:, camera, 2] = tiles.std((2, 3))[py, px]
            inputs[:, camera, 3] = sat[py, px]
    if reliability:
        from scipy.spatial import cKDTree

        neighbors = cKDTree(xyz).query_ball_point(xyz, 1.0, return_length=True) - 1
    else:
        neighbors = np.zeros(len(xyz), dtype=np.int64)
    return dict(v3_depth=depth, v3_gap=gap, v3_known=known, v3_reject=reject,
                v3_reliability=inputs, v3_neighbor_count=neighbors.astype(np.float32),
                v3_range=np.linalg.norm(xyz, axis=1).astype(np.float32))


def resized_geometry(frame):
    """Source-order UV/legality after the fixed evaluation image resize."""
    height, width = frame["image"].shape[1:3]
    uv = np.asarray(frame["image_coord"], dtype=np.float64) * np.array([672 / width, 378 / height])
    u, v = uv[..., 0], uv[..., 1]
    legal = (np.asarray(frame["image_mask"], dtype=bool) & np.isfinite(uv).all(-1)
             & (u >= 0) & (u < 672) & (v >= 0) & (v < 378))
    return uv, legal


def depth_attributes(frame, cameras, *, reliability=False):
    """Fixed raw-geometry evaluation and replay, with no TTA pixel approximation."""
    import cv2

    uv, legal = resized_geometry(frame)
    image = np.stack([cv2.resize(camera, (672, 378)) for camera in frame["image"]])
    return projected_attributes(np.asarray(frame["coord"]), uv, camera_depth(frame, cameras), legal, image,
                                reliability=reliability)


class DepthEvidence:
    """Inserted after pixel augmentations and before normalization or voxel sampling."""

    def __init__(self, reliability):
        self.reliability = reliability

    def __call__(self, frame):
        frame.update(projected_attributes(frame["v3_raw_geometry"], frame["image_coord"], frame["v3_depth"],
                                          frame["image_mask"], frame["image"], reliability=self.reliability))
        return frame


class ConditionReader:
    def __init__(self, dataset, *, reliability, origin, depth_gate=False, expose_geometry=True):
        self.dataset = dataset
        reader = dataset.get_data
        self.reader = functools.partial(reader.__func__, dataset) if getattr(reader, "__self__", None) is dataset else reader
        self.reliability = reliability
        self.origin = origin
        self.depth_gate = depth_gate
        self.expose_geometry = expose_geometry

    def set_epoch(self, epoch):
        if hasattr(self.reader, "set_epoch"):
            self.reader.set_epoch(epoch)

    def __getattr__(self, name):
        # Formal evaluation still consults NamedCameraReader.original/raw6.
        reader = self.__dict__.get("reader")
        if reader is None:
            raise AttributeError(name)
        return getattr(reader, name)

    def __call__(self, index):
        frame = self.reader(index)
        if self.reliability is not None:
            cameras = self.dataset.data_list[index % len(self.dataset.data_list)]["cams"]
            frame["v3_depth"] = camera_depth(frame, cameras)
            frame["v3_raw_geometry"] = np.asarray(frame["coord"]).copy()
            if self.expose_geometry:
                self.scaled_uv, self.raw_legal = resized_geometry(frame)
                self.attributes = depth_attributes(frame, cameras, reliability=self.reliability)
                legal = getattr(self.reader, "origin_legal_views", None)
                if self.depth_gate and legal is not None:
                    from .masks import camera_permutation

                    permutation = list(camera_permutation(tuple(cameras)))
                    self.origin_legal_views = legal & ~self.attributes["v3_reject"][:, permutation]
        if self.origin:
            self.origin_strength = np.asarray(frame["strength"]).reshape(-1).copy()
        return frame


class CaptureOrigin:
    """Capture the transformed original points and the actual 5cm GridSample inverse."""
    def __init__(self, transform):
        self.transform = transform
        self.transform.return_inverse = True
        self.transform.keys = tuple(self.transform.keys) + ("v3_sample_origin_index",)

    def __call__(self, frame):
        origin = {"v3_origin_coord": frame["coord"].copy(),
                  "v3_origin_strength": frame["strength"].copy(),
                  "v3_origin_segment": frame["segment"].copy()}
        frame["v3_sample_origin_index"] = np.arange(len(frame["coord"]), dtype=np.int64)
        result = self.transform(frame)
        origin["v3_origin_rep"] = result.pop("inverse")
        return dict(result, **origin)


class CaptureTestOrigin:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, frame):
        raw_coord = frame["coord"].copy()
        raw_strength = frame["strength"].copy()
        data = self.transform(frame)
        data["v3_raw_coord"], data["v3_raw_strength"] = raw_coord, raw_strength
        data["v3_raw_to_presampled"] = data["inverse"].copy()
        return data


class AugmentOrigin:
    """Replay the actual Pointcept scale/flip draw on original points, without consuming RNG twice."""
    def __init__(self, augment):
        self.augment = augment

    def __call__(self, data):
        state = np.random.get_state(), random.getstate()
        result = self.augment(data)
        after = np.random.get_state(), random.getstate()
        try:
            np.random.set_state(state[0])
            random.setstate(state[1])
            result["v3_raw_coord"] = self.augment({"coord": result["v3_raw_coord"].copy()})["coord"]
        finally:
            np.random.set_state(after[0])
            random.setstate(after[1])
        return result


class OriginTestVoxel:
    def __init__(self, transform):
        self.transform = transform
        self.transform.return_inverse = True

    def __call__(self, data):
        coords = data.pop("v3_raw_coord")
        strengths = data.pop("v3_raw_strength")
        inverse = data.pop("v3_raw_to_presampled")
        # The upstream 2.5cm representative is the actual input to the subsequent
        # 5cm TTA partition. Compose that inverse instead of assuming scale commutes
        # with the first voxel grid quantization.
        fragments = self.transform(data)
        for fragment in fragments:
            # Ask GridSample for its own inverse. Recomputing quantized coordinates
            # after the fact can disagree at floating-point voxel boundaries.
            groups = np.asarray(fragment.pop("inverse"), dtype=np.int64)
            raw_groups = groups[inverse]
            rep_groups = groups[fragment["index"]]
            group_to_row = np.full(int(groups.max()) + 1, -1, dtype=np.int64)
            group_to_row[rep_groups] = np.arange(len(rep_groups))
            rows = group_to_row[raw_groups]
            selected = np.flatnonzero(rows >= 0)
            fragment.update(v3_origin_coord=coords[selected], v3_origin_strength=strengths[selected],
                            v3_origin_rep=rows[selected], v3_origin_global=selected)
        return fragments


def prepare_dataset(dataset, protocol, *, evaluation=False):
    names = condition_names(protocol)
    need_depth = bool(names & {"F05a-Z", "D2", "I+D2", "B3"})
    need_origin = "C0" in names
    if not need_depth and not need_origin:
        return dataset
    reliability = bool(names & {"D2", "I+D2"}) if need_depth else None
    dataset.get_data = ConditionReader(dataset, reliability=reliability, origin=need_origin,
                                       depth_gate="F05a-Z" in names, expose_geometry=evaluation)
    if need_depth:
        transforms = dataset.transform.transforms
        insert = next((i for i, transform in enumerate(transforms)
                       if type(transform).__name__ in {"ImageNormalize", "GridSample"}), None)
        if insert is None:
            raise ValueError("V3 depth evidence needs an image/voxel transform boundary")
        transforms.insert(insert, DepthEvidence(reliability))
        for transform in dataset.transform.transforms:
            if type(transform).__name__ == "GridSample":
                transform.keys = tuple(transform.keys) + DEPTH_KEYS
            if type(transform).__name__ == "Collect":
                transform.keys = tuple(transform.keys) + DEPTH_KEYS
        if evaluation:
            dataset.test_voxelize.keys = tuple(dataset.test_voxelize.keys) + DEPTH_KEYS
            for transform in dataset.post_transform.transforms:
                if type(transform).__name__ == "Collect":
                    transform.keys = tuple(transform.keys) + DEPTH_KEYS
    if need_origin and not evaluation:
        for index, transform in enumerate(dataset.transform.transforms):
            if type(transform).__name__ == "GridSample":
                dataset.transform.transforms[index] = CaptureOrigin(transform)
            if type(transform).__name__ == "Collect":
                transform.keys = tuple(transform.keys) + ORIGIN_KEYS
                transform.offset_keys = dict(transform.offset_keys, v3_origin_offset="v3_origin_coord")
    if need_origin and evaluation:
        for index, transform in enumerate(dataset.transform.transforms):
            if type(transform).__name__ == "GridSample":
                dataset.transform.transforms[index] = CaptureTestOrigin(transform)
        dataset.aug_transform = [AugmentOrigin(augment) for augment in dataset.aug_transform]
        dataset.test_voxelize = OriginTestVoxel(dataset.test_voxelize)
        for transform in dataset.post_transform.transforms:
            if type(transform).__name__ == "Collect":
                transform.keys = tuple(transform.keys) + ("v3_origin_coord", "v3_origin_strength",
                                                           "v3_origin_rep", "v3_origin_global")
                transform.offset_keys = dict(transform.offset_keys, v3_origin_offset="v3_origin_coord")
    return dataset


def origin_indices(data):
    """Translate frame-local origin inverse into batch rows before Mix3D."""
    inverse = data["v3_origin_rep"].long().reshape(-1)
    offset = data.get("unmix3d_offset", data["offset"]).long()
    origin_offset = data["v3_origin_offset"].long()
    origin_sizes = torch.diff(origin_offset, prepend=origin_offset.new_zeros(1))
    starts = torch.cat([offset.new_zeros(1), offset[:-1]])
    return inverse + torch.repeat_interleave(starts, origin_sizes)
