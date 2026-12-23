"""Synthetic upstream-like fixtures for the GSRC data-layer tests (NO pointcept / albumentations).

The local CPU environment cannot import the real upstream modules (``ditr_repo/pointcept``
needs ``SharedArray``, ``albumentations``, ...), so the classes below are **synthetic
stand-ins**, not real pointcept code.  They mirror the interfaces and the exact behaviour
of the read upstream files:

* ``ditr_repo/pointcept/datasets/nuscenes.py`` -- ``NuScenesDataset.get_data``:
  ``cam2points[:3,:3] = sensor2lidar_rotation``, ``cam2points[:3,3] =
  sensor2lidar_translation``, ``points2cam = inv(cam2points)``, camera XYZ =
  ``coord @ points2cam[:3,:3].T + points2cam[:3,3]``, native projection with
  ``camera_intrinsics``, mask = positive depth & inside the native image; raw
  ``image_coord`` in native pixels, columns in ``data_list[i]["cams"]`` order, ``image`` is
  ``(CAM, H, W, 3)``; ``get_data_name`` = ``lidar_token``.
* ``ditr_repo/pointcept/datasets/transform.py`` -- ``_ImageTransform`` (per-camera
  albumentations keypoints, updated only where ``image_mask`` is true, mask re-bounded
  against the transformed image size), ``ImageResize`` (``x' = x*W'/W``),
  ``ImageRandomHorizontalFlip`` (``x' = (W-1)-x``, one independent draw per camera),
  ``ImageNormalize``, ``Copy``, ``RandomScale``, ``RandomFlip``, ``GridSample`` (train
  random representative per voxel via ``np.random.randint``; test fragments via
  ``count.max()`` parts, non-keys passed by reference), ``ToTensor`` and ``Collect``.
* ``ditr_repo/pointcept/datasets/defaults.py`` -- ``prepare_train_data`` /
  ``prepare_test_data`` / ``__getitem__`` / ``__len__`` (copied logic: transform, pop
  segment/name, ``origin_segment``/``inverse``, ``aug_transform`` deepcopies,
  ``test_voxelize`` -> fragments, ``test_crop`` None -> single-dict list,
  ``post_transform``).
* ``ditr_repo/pointcept/datasets/utils.py`` -- ``points2image`` formula used by
  ``raw_projection`` (including keeping the projected coordinates of points behind the
  camera, as upstream does).

Real albumentations keypoint arrays may be float32; the synthetic image transforms keep
float64 so the expectation checks in the tests are exact.  ``data.py`` tolerates either
(``_FLIP_TOL_PX``).
"""
from __future__ import annotations

import copy
import random
from types import SimpleNamespace

import numpy as np
import torch

from experiments.alignment.gsrc.protocol import CAMERA_ORDER

# --------------------------------------------------------------------------- constants
NATIVE_HW = (450, 800)                       # synthetic native image (half nuScenes)
NET_HW = (378, 672)                          # GSRC / upstream network input
#: Raw camera column order deliberately differs from the canonical CAMERA_ORDER.
RAW_NAMES = ("CAM_FRONT", "CAM_BACK", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT",
             "CAM_BACK_RIGHT", "CAM_BACK_LEFT")

CAMERA_YAW_DEG = {
    "CAM_FRONT": 0.0, "CAM_FRONT_RIGHT": -55.0, "CAM_BACK_RIGHT": -110.0,
    "CAM_BACK": 180.0, "CAM_BACK_LEFT": 110.0, "CAM_FRONT_LEFT": 55.0,
}
CAMERA_CENTRE_EGO = {
    "CAM_FRONT": (1.5, 0.0, 1.5), "CAM_FRONT_RIGHT": (1.2, -0.7, 1.4),
    "CAM_BACK_RIGHT": (-0.3, -1.0, 1.5), "CAM_BACK": (-1.2, 0.0, 1.5),
    "CAM_BACK_LEFT": (-0.3, 1.0, 1.5), "CAM_FRONT_LEFT": (1.2, 0.7, 1.4),
}


def camera_rotation(yaw_deg):
    """Camera-to-ego rotation: columns = camera right/down/forward axes in ego (x fwd, y left, z up)."""
    psi = np.deg2rad(float(yaw_deg))
    right = np.array([np.sin(psi), -np.cos(psi), 0.0])
    down = np.array([0.0, 0.0, -1.0])
    forward = np.array([np.cos(psi), np.sin(psi), 0.0])
    return np.stack([right, down, forward], axis=1).astype(np.float64)


def camera_intrinsics(native_hw=NATIVE_HW):
    """Native pinhole K scaled from the nuScenes 1600x900 calibration."""
    height, width = float(native_hw[0]), float(native_hw[1])
    fx = 1266.4 * width / 1600.0
    fy = 1266.4 * height / 900.0
    cx = 816.3 * width / 1600.0
    cy = 491.9 * height / 900.0
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def make_cameras(names=RAW_NAMES, native_hw=NATIVE_HW):
    """``data_list[i]['cams']`` mapping camera name -> calibration used by upstream get_data."""
    k = camera_intrinsics(native_hw)
    return {
        str(name): {
            "camera_intrinsics": k.copy(),
            "sensor2lidar_rotation": camera_rotation(CAMERA_YAW_DEG[str(name)]),
            "sensor2lidar_translation": np.array(CAMERA_CENTRE_EGO[str(name)], dtype=np.float64),
            "data_path": f"{name}.jpg",
            "camera_name": str(name),
        }
        for name in names
    }


# --------------------------------------------------------------------------- raw projection
def raw_projection(coord, cam, image_hw):
    """Exact upstream ``NuScenesDataset.get_data`` + ``points2image`` projection."""
    cam2points = np.eye(4, dtype=np.float64)
    cam2points[:3, :3] = cam["sensor2lidar_rotation"]
    cam2points[:3, 3] = cam["sensor2lidar_translation"]
    points2cam = np.linalg.inv(cam2points)
    points = np.asarray(coord)                       # upstream coord is float32
    points_cam = points @ points2cam[:3, :3].T + points2cam[:3, 3]
    k = np.asarray(cam["camera_intrinsics"], dtype=np.float64)
    visibility = points_cam[:, 2] > 0
    points_image = points_cam @ k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        points_image[:, :2] = points_image[:, :2] / points_image[:, 2:]
    height, width = int(image_hw[0]), int(image_hw[1])
    visibility = np.logical_and(visibility, np.all(points_image >= 0, axis=1))
    visibility = np.logical_and(visibility, points_image[:, 0] < width)
    visibility = np.logical_and(visibility, points_image[:, 1] < height)
    return np.asarray(points_image[:, :2], dtype=np.float64), visibility.astype(bool)


def project_all(coord, cams, image_hw):
    """Stack per-camera upstream projections in ``cams`` order -> (uv (N,C,2), mask (N,C))."""
    uvs, masks = [], []
    for cam in cams.values():
        uv, mask = raw_projection(coord, cam, image_hw)
        uvs.append(uv)
        masks.append(mask)
    return np.stack(uvs, axis=1), np.stack(masks, axis=1)


# --------------------------------------------------------------------------- synthetic raw frames
def scene_points(seed=0, random_count=36):
    """Ego-frame points visible to several cameras, incl. a 2-return ray & a dense cluster.

    * index 0/1: (9.5,0,1.5) and (13.5,0,1.5) lie on the CAM_FRONT optical axis at depths
      8 m and 12 m -> identical pixel, two distinct returns (nearer can be unlabelled).
    * indices 2..5: a tight cluster inside one 5 cm voxel (``floor(coord/0.05)`` identical)
      so the train-mode GridSample keeps only one of the four raw returns while the depth
      maps are still built from all of them.
    * the rest: random points around the ego vehicle at 4..14 m.
    """
    fixed = [
        [9.5, 0.0, 1.5], [13.5, 0.0, 1.5],
        [6.01, 0.5, 1.2], [6.02, 0.5, 1.2], [6.03, 0.52, 1.2], [6.04, 0.5, 1.21],
    ]
    rng = np.random.default_rng(int(seed))
    angles = rng.uniform(-np.pi, np.pi, int(random_count))
    dist = rng.uniform(4.0, 14.0, int(random_count))
    x = 1.0 + dist * np.cos(angles)
    y = dist * np.sin(angles)
    z = rng.uniform(0.9, 2.1, int(random_count))
    random_part = np.stack([x, y, z], axis=1)
    return np.concatenate([np.asarray(fixed, dtype=np.float64), random_part], axis=0).astype(np.float32)


def projection_segments(count):
    """Labels for :func:`scene_points`: some returns unlabelled (-1), others 0..15."""
    segment = (np.arange(int(count), dtype=np.int64) % 16).astype(np.int64)
    segment[0] = -1                              # nearest return on the centre ray: unlabelled
    segment[1] = 5                               # second return on the same pixel: labelled
    segment[3] = -1
    segment[4] = -1
    return segment


def projection_frames(count=1, *, random_count=36, seed=0):
    """Frames for :class:`SyntheticNuScenesDataset` (projection-consistent raw)."""
    frames = []
    for offset in range(int(count)):
        coord = scene_points(seed=int(seed) + offset, random_count=random_count)
        frames.append({"name": f"lidar_tok_{int(seed)}_{offset}", "coord": coord,
                       "segment": projection_segments(len(coord))})
    return frames


def make_raw_frame(name, coord, segment=None, *, names=RAW_NAMES, image_hw=(378, 672),
                   raw_uv=None, raw_mask=None, strength=None, image=None, cams=None):
    """Build one prescribed raw frame (upstream get_data dict + calibration under 'cams').

    ``raw_uv`` / ``raw_mask`` (raw camera column order) override the projection-consistent
    defaults; used for the V3-style boundary/NaN mask tests.
    """
    cams = dict(cams) if cams is not None else make_cameras(names, image_hw)
    coord = np.asarray(coord, dtype=np.float32)
    count = int(len(coord))
    if segment is None:
        segment = np.zeros(count, dtype=np.int64)
    if raw_uv is None or raw_mask is None:
        built_uv, built_mask = project_all(coord, cams, image_hw)
        raw_uv = built_uv if raw_uv is None else raw_uv
        raw_mask = built_mask if raw_mask is None else raw_mask
    raw_uv = np.asarray(raw_uv, dtype=np.float64)
    raw_mask = np.asarray(raw_mask, dtype=bool)
    if raw_uv.shape != (count, len(cams), 2) or raw_mask.shape != (count, len(cams)):
        raise ValueError(f"raw uv {raw_uv.shape} / mask {raw_mask.shape} mismatch for {count} points")
    if image is None:
        image = np.zeros((len(cams), int(image_hw[0]), int(image_hw[1]), 3), dtype=np.uint8)
    if strength is None:
        strength = np.ones((count, 1), dtype=np.float32)
    return {
        "name": str(name), "coord": coord, "strength": np.asarray(strength, dtype=np.float32),
        "segment": np.asarray(segment, dtype=np.int64), "image": image,
        "image_coord": raw_uv, "image_mask": raw_mask, "cams": cams,
    }


# =========================================================================== fake upstream transforms
class Compose:
    """Mirror of upstream ``Compose`` (holds instantiated transforms in ``.transforms``)."""

    def __init__(self, transforms=None):
        self.cfg = transforms
        self.transforms = list(transforms) if transforms is not None else []

    def __call__(self, data_dict):
        for transform in self.transforms:
            data_dict = transform(data_dict)
        return data_dict


class Copy:
    """Mirror of upstream ``Copy``."""

    def __init__(self, keys_dict=None):
        self.keys_dict = dict(coord="origin_coord", segment="origin_segment") if keys_dict is None else dict(keys_dict)

    def __call__(self, data_dict):
        for key, value in self.keys_dict.items():
            if isinstance(data_dict[key], np.ndarray):
                data_dict[value] = data_dict[key].copy()
            elif isinstance(data_dict[key], torch.Tensor):
                data_dict[value] = data_dict[key].clone().detach()
            else:
                data_dict[value] = copy.deepcopy(data_dict[key])
        return data_dict


class ImageResize:
    """Mirror of upstream ``ImageResize`` (albumentations Resize keypoints ``x'=x*W'/W``)."""

    def __init__(self, size):
        self.size = (int(size[0]), int(size[1]))

    def __call__(self, data_dict):
        if "image" not in data_dict:
            return data_dict
        coord = data_dict["image_coord"]
        mask = data_dict["image_mask"]
        images = data_dict["image"]
        height0, width0 = images.shape[1], images.shape[2]
        height1, width1 = self.size
        scale = np.array([width1 / float(width0), height1 / float(height0)], dtype=np.float64)
        rows = np.linspace(0, height0 - 1, height1).round().astype(np.int64)
        cols = np.linspace(0, width0 - 1, width1).round().astype(np.int64)
        new_images = []
        for cam, image in enumerate(images):
            visible = mask[:, cam]
            if visible.any():
                pts = np.asarray(coord[visible, cam, :], dtype=np.float64) * scale
                coord[visible, cam, :] = pts
            new_images.append(image[np.ix_(rows, cols)])
        data_dict["image"] = np.stack(new_images)
        _, height, width, _ = data_dict["image"].shape
        mask &= np.all(coord >= 0, axis=2)
        mask &= coord[..., 0] < width
        mask &= coord[..., 1] < height
        return data_dict


class ImageRandomHorizontalFlip:
    """Mirror of upstream ``ImageRandomHorizontalFlip`` -> ``A.HorizontalFlip(p)``.

    One independent draw per camera (``random.random() < p``) unless ``pattern`` fixes the
    per-camera flip decisions.  Keypoints of visible points are mirrored ``x' = (W-1) - x``;
    the image columns are reversed for flipped cameras only.
    """

    def __init__(self, p=0.5, pattern=None):
        self.p = float(p)
        self.pattern = None if pattern is None else tuple(bool(v) for v in pattern)

    def __call__(self, data_dict):
        if "image" not in data_dict:
            return data_dict
        coord = data_dict["image_coord"]
        mask = data_dict["image_mask"]
        images = data_dict["image"]
        new_images = []
        for cam, image in enumerate(images):
            if self.pattern is not None:
                flip = self.pattern[cam]
            else:
                flip = random.random() < self.p
            visible = mask[:, cam]
            if visible.any():
                pts = np.asarray(coord[visible, cam, :], dtype=np.float64)
                if flip:
                    pts = pts.copy()
                    pts[:, 0] = (image.shape[1] - 1.0) - pts[:, 0]
                coord[visible, cam, :] = pts
            new_images.append(image[:, ::-1, :] if flip else image)
        data_dict["image"] = np.stack(new_images)
        _, height, width, _ = data_dict["image"].shape
        mask &= np.all(coord >= 0, axis=2)
        mask &= coord[..., 0] < width
        mask &= coord[..., 1] < height
        return data_dict


class ImageNormalize:
    """Mirror of upstream ``ImageNormalize`` (non-keypoint branch; coords untouched)."""

    def __init__(self, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    def __call__(self, data_dict):
        if "image" in data_dict:
            images = np.asarray(data_dict["image"], dtype=np.float32)
            data_dict["image"] = (images / 255.0 - self.mean[None, None, None, :]) / self.std[None, None, None, :]
        return data_dict


class RandomScale:
    """Mirror of upstream ``RandomScale`` (point-only; ``np.random.uniform`` draw)."""

    def __init__(self, scale=None, anisotropic=False):
        self.scale = scale if scale is not None else [0.95, 1.05]
        self.anisotropic = anisotropic

    def __call__(self, data_dict):
        if "coord" in data_dict:
            scale = np.random.uniform(self.scale[0], self.scale[1], 3 if self.anisotropic else 1)
            data_dict["coord"] *= scale
        return data_dict


class RandomFlip:
    """Mirror of upstream ``RandomFlip`` (point-only; two ``np.random.rand`` draws)."""

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, data_dict):
        if np.random.rand() < self.p:
            if "coord" in data_dict:
                data_dict["coord"][:, 0] = -data_dict["coord"][:, 0]
        if np.random.rand() < self.p:
            if "coord" in data_dict:
                data_dict["coord"][:, 1] = -data_dict["coord"][:, 1]
        return data_dict


class GridSample:
    """Mirror of upstream ``GridSample`` (train random rep per voxel / test fragments)."""

    def __init__(self, grid_size=0.05, hash_type="fnv", mode="train",
                 keys=("coord", "color", "normal", "segment"), return_inverse=False,
                 return_grid_coord=False, return_min_coord=False,
                 return_displacement=False, project_displacement=False):
        self.grid_size = grid_size
        self.hash = self.fnv_hash_vec if hash_type == "fnv" else self.ravel_hash_vec
        assert mode in ["train", "test"]
        self.mode = mode
        self.keys = keys
        self.return_inverse = return_inverse
        self.return_grid_coord = return_grid_coord
        self.return_min_coord = return_min_coord
        self.return_displacement = return_displacement
        self.project_displacement = project_displacement

    def __call__(self, data_dict):
        assert "coord" in data_dict
        scaled_coord = data_dict["coord"] / np.array(self.grid_size)
        grid_coord = np.floor(scaled_coord).astype(int)
        min_coord = grid_coord.min(0)
        grid_coord -= min_coord
        scaled_coord -= min_coord
        min_coord = min_coord * np.array(self.grid_size)
        key = self.hash(grid_coord)
        idx_sort = np.argsort(key)
        key_sort = key[idx_sort]
        _, inverse, count = np.unique(key_sort, return_inverse=True, return_counts=True)
        if self.mode == "train":
            idx_select = (
                np.cumsum(np.insert(count, 0, 0)[0:-1])
                + np.random.randint(0, count.max(), count.size) % count
            )
            idx_unique = idx_sort[idx_select]
            if "sampled_index" in data_dict:
                idx_unique = np.unique(np.append(idx_unique, data_dict["sampled_index"]))
                mask = np.zeros_like(data_dict["segment"]).astype(bool)
                mask[data_dict["sampled_index"]] = True
                data_dict["sampled_index"] = np.where(mask[idx_unique])[0]
            if self.return_inverse:
                data_dict["inverse"] = np.zeros_like(inverse)
                data_dict["inverse"][idx_sort] = inverse
            if self.return_grid_coord:
                data_dict["grid_coord"] = grid_coord[idx_unique]
            if self.return_min_coord:
                data_dict["min_coord"] = min_coord.reshape([1, 3])
            if self.return_displacement:
                displacement = scaled_coord - grid_coord - 0.5
                if self.project_displacement:
                    displacement = np.sum(displacement * data_dict["normal"], axis=-1, keepdims=True)
                data_dict["displacement"] = displacement[idx_unique]
            for key_name in self.keys:
                data_dict[key_name] = data_dict[key_name][idx_unique]
            return data_dict
        if self.mode == "test":
            data_part_list = []
            for i in range(count.max()):
                idx_select = np.cumsum(np.insert(count, 0, 0)[0:-1]) + i % count
                idx_part = idx_sort[idx_select]
                data_part = dict(index=idx_part)
                if self.return_inverse:
                    data_dict["inverse"] = np.zeros_like(inverse)
                    data_dict["inverse"][idx_sort] = inverse
                if self.return_grid_coord:
                    data_part["grid_coord"] = grid_coord[idx_part]
                if self.return_min_coord:
                    data_part["min_coord"] = min_coord.reshape([1, 3])
                if self.return_displacement:
                    displacement = scaled_coord - grid_coord - 0.5
                    if self.project_displacement:
                        displacement = np.sum(displacement * data_dict["normal"], axis=-1, keepdims=True)
                    data_dict["displacement"] = displacement[idx_part]
                for key_name in data_dict.keys():
                    if key_name in self.keys:
                        data_part[key_name] = data_dict[key_name][idx_part]
                    else:
                        data_part[key_name] = data_dict[key_name]
                data_part_list.append(data_part)
            return data_part_list
        raise NotImplementedError

    @staticmethod
    def ravel_hash_vec(arr):
        assert arr.ndim == 2
        arr = arr.copy()
        arr -= arr.min(0)
        arr = arr.astype(np.uint64, copy=False)
        arr_max = arr.max(0).astype(np.uint64) + 1
        keys = np.zeros(arr.shape[0], dtype=np.uint64)
        for j in range(arr.shape[1] - 1):
            keys += arr[:, j]
            keys *= arr_max[j + 1]
        keys += arr[:, -1]
        return keys

    @staticmethod
    def fnv_hash_vec(arr):
        assert arr.ndim == 2
        arr = arr.copy()
        arr = arr.astype(np.uint64, copy=False)
        hashed_arr = np.uint64(14695981039346656037) * np.ones(arr.shape[0], dtype=np.uint64)
        for j in range(arr.shape[1]):
            hashed_arr *= np.uint64(1099511628211)
            hashed_arr = np.bitwise_xor(hashed_arr, arr[:, j])
        return hashed_arr


class ToTensor:
    """Mirror of upstream ``ToTensor`` (ndarray -> torch; image -> (1,CAM,3,H,W) float32)."""

    def __call__(self, data):
        if isinstance(data, torch.Tensor):
            return data
        if isinstance(data, str):
            return data
        if isinstance(data, (bool, np.bool_)):
            return torch.LongTensor([int(data)])
        if isinstance(data, (int, np.integer)):
            return torch.LongTensor([int(data)])
        if isinstance(data, (float, np.floating)):
            return torch.FloatTensor([float(data)])
        if isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.bool_):
            return torch.from_numpy(data)
        if isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.integer):
            return torch.from_numpy(data).long()
        if isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.floating):
            return torch.from_numpy(data).float()
        if isinstance(data, dict):
            if "image" in data:
                data["image"] = torch.stack([
                    torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))).float()
                    for im in data["image"]]).unsqueeze(0)
            return {key: self(value) for key, value in data.items()}
        if isinstance(data, (list, tuple)):
            return [self(item) for item in data]
        raise TypeError(f"type {type(data)} cannot be converted to tensor.")


def point_collate(batch):
    """Mirror of upstream ``pointcept.datasets.utils.collate_fn`` (Mapping branch, no Mix3D)."""
    assert isinstance(batch[0], dict)
    out = {key: _collate_values([item[key] for item in batch]) for key in batch[0]}
    for key in out:
        if "offset" in key:
            out[key] = torch.cumsum(out[key], dim=0)
    return out


def _collate_values(values):
    first = values[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(list(values))
    if isinstance(first, str):
        return list(values)
    if isinstance(first, (list, tuple)):
        return [_collate_values(items) for items in zip(*values)]
    raise TypeError(f"unsupported collate type {type(first).__name__}")


class Collect:
    """Mirror of upstream ``Collect``."""

    def __init__(self, keys, offset_keys_dict=None, **kwargs):
        if offset_keys_dict is None:
            offset_keys_dict = dict(offset="coord")
        self.keys = keys
        self.offset_keys = offset_keys_dict
        self.kwargs = kwargs

    def __call__(self, data_dict):
        data = dict()
        if isinstance(self.keys, str):
            self.keys = [self.keys]
        for key in self.keys:
            data[key] = data_dict[key]
        for key, value in self.offset_keys.items():
            data[key] = torch.tensor([data_dict[value].shape[0]])
        for name, keys in self.kwargs.items():
            name = name.replace("_keys", "")
            assert isinstance(keys, (list, tuple))
            data[name] = torch.cat([data_dict[key].float() for key in keys], dim=1)
        return data


# =========================================================================== fake upstream datasets
def _cfg_get(cfg, name, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


class _UpstreamLikeDataset:
    """Synthetic mirror of ``DefaultDataset`` / ``NuScenesDataset`` dataset methods."""

    def __init__(self, data_list, transform, *, test_mode=False, test_cfg=None, loop=1,
                 ignore_index=-1):
        self.transform = transform if isinstance(transform, Compose) else Compose(transform)
        self.test_mode = bool(test_mode)
        self.loop = 1 if self.test_mode else int(loop)
        self.ignore_index = ignore_index
        self.data_list = list(data_list)
        self.cache = False
        if self.test_mode:
            self.test_cfg = test_cfg
            self.test_voxelize = _cfg_get(test_cfg, "voxelize")
            self.test_crop = _cfg_get(test_cfg, "crop")
            self.post_transform = Compose(_cfg_get(test_cfg, "post_transform") or [])
            self.aug_transform = [Compose(aug) for aug in (_cfg_get(test_cfg, "aug_transform") or [[]])]
        else:
            self.test_cfg = None

    # -- upstream DefaultDataset.prepare_train_data / prepare_test_data / __getitem__ / __len__
    def prepare_train_data(self, idx):
        data_dict = self.get_data(idx)
        data_dict = self.transform(data_dict)
        return data_dict

    def prepare_test_data(self, idx):
        data_dict = self.get_data(idx)
        data_dict = self.transform(data_dict)
        result_dict = dict(segment=data_dict.pop("segment"), name=data_dict.pop("name"))
        if "origin_segment" in data_dict:
            assert "inverse" in data_dict
            result_dict["origin_segment"] = data_dict.pop("origin_segment")
            result_dict["inverse"] = data_dict.pop("inverse")
        data_dict_list = []
        for aug in self.aug_transform:
            data_dict_list.append(aug(copy.deepcopy(data_dict)))
        fragment_list = []
        for data in data_dict_list:
            if self.test_voxelize is not None:
                data_part_list = self.test_voxelize(data)
            else:
                data["index"] = np.arange(data["coord"].shape[0])
                data_part_list = [data]
            for data_part in data_part_list:
                if self.test_crop is not None:
                    data_part = self.test_crop(data_part)
                else:
                    data_part = [data_part]
                fragment_list += data_part
        for i in range(len(fragment_list)):
            fragment_list[i] = self.post_transform(fragment_list[i])
        result_dict["fragment_list"] = fragment_list
        return result_dict

    def __getitem__(self, idx):
        if self.test_mode:
            return self.prepare_test_data(idx)
        return self.prepare_train_data(idx)

    def __len__(self):
        return len(self.data_list) * self.loop


class SyntheticNuScenesDataset(_UpstreamLikeDataset):
    """Projection-consistent synthetic nuScenes dataset (mirrors ``NuScenesDataset.get_data``)."""

    def __init__(self, frames, transform=None, *, test_mode=False, test_cfg=None, names=RAW_NAMES,
                 native_hw=NATIVE_HW, cams=None):
        self.names = tuple(str(name) for name in names)
        self.cams = dict(cams) if cams is not None else make_cameras(self.names, native_hw)
        self.native_hw = (int(native_hw[0]), int(native_hw[1]))
        self.data_list = [
            {"lidar_token": str(frame["name"]), "scene_token": frame.get("scene", "scene_0"),
             "cams": self.cams}
            for frame in frames
        ]
        self.raw_image = np.zeros((len(self.cams), self.native_hw[0], self.native_hw[1], 3), dtype=np.uint8)
        self._raw = []
        for frame in frames:
            coord = np.asarray(frame["coord"], dtype=np.float32)
            segment = np.asarray(frame["segment"], dtype=np.int64)
            uv, mask = project_all(coord, self.cams, self.native_hw)
            raw_strength = frame.get("strength")
            strength = (np.ones((len(coord), 1), dtype=np.float32) if raw_strength is None
                        else np.asarray(raw_strength, dtype=np.float32).reshape(-1, 1))
            self._raw.append({"coord": coord, "segment": segment, "strength": strength,
                              "image_coord": uv, "image_mask": mask})
        super().__init__(self.data_list, transform, test_mode=test_mode, test_cfg=test_cfg)

    def get_data(self, idx):
        item = self._raw[int(idx) % len(self._raw)]
        return {
            "coord": item["coord"].copy(),
            "strength": item["strength"].copy(),
            "segment": item["segment"].copy(),
            "name": self.get_data_name(idx),
            "image": self.raw_image,
            "image_coord": item["image_coord"].copy(),
            "image_mask": item["image_mask"].copy(),
        }

    def get_data_name(self, idx):
        return self.data_list[int(idx) % len(self.data_list)]["lidar_token"]


class PrescribedRawDataset(_UpstreamLikeDataset):
    """Synthetic dataset returning prescribed raw frames (V3-style masks, prefetch, pickling)."""

    def __init__(self, raw_frames, transform=None, *, test_mode=False, test_cfg=None):
        self._raw = list(raw_frames)
        self.data_list = [
            {"lidar_token": str(frame["name"]), "scene_token": frame.get("scene", "scene_0"),
             "cams": frame["cams"]}
            for frame in raw_frames
        ]
        super().__init__(self.data_list, transform, test_mode=test_mode, test_cfg=test_cfg)

    def get_data(self, idx):
        item = self._raw[int(idx) % len(self._raw)]
        return {
            "coord": np.array(item["coord"], dtype=np.float32, copy=True),
            "strength": np.array(item["strength"], dtype=np.float32, copy=True),
            "segment": np.array(item["segment"], dtype=np.int64, copy=True),
            "name": self.get_data_name(idx),
            "image": item["image"],
            "image_coord": np.array(item["image_coord"], copy=True),
            "image_mask": np.array(item["image_mask"], dtype=bool, copy=True),
        }

    def get_data_name(self, idx):
        return self.data_list[int(idx) % len(self.data_list)]["lidar_token"]


# =========================================================================== pipeline builders
def make_train_transforms(*, flip_p=0.5, flip_pattern=None, grid_size=0.05, color_jitter=False):
    """Synthetic mirror of the DITR train pipeline (minus the unused ColorJitter)."""
    return [
        ImageResize(NET_HW),
        ImageRandomHorizontalFlip(p=flip_p, pattern=flip_pattern),
        ImageNormalize(),
        RandomScale(scale=[0.9, 1.1]),
        GridSample(grid_size=grid_size, hash_type="fnv", mode="train",
                   keys=("coord", "strength", "segment", "image_coord", "image_mask"),
                   return_grid_coord=True),
        ToTensor(),
        Collect(keys=("coord", "grid_coord", "segment", "image", "image_coord", "image_mask"),
                feat_keys=("coord", "strength")),
    ]


def make_val_transforms(*, grid_size=0.05):
    """Synthetic mirror of the DITR val pipeline (Resize + Normalize + GridSample + Collect)."""
    return [
        ImageResize(NET_HW),
        ImageNormalize(),
        GridSample(grid_size=grid_size, hash_type="fnv", mode="train",
                   keys=("coord", "strength", "segment", "image_coord", "image_mask"),
                   return_grid_coord=True),
        ToTensor(),
        Collect(keys=("coord", "grid_coord", "segment", "image", "image_coord", "image_mask"),
                feat_keys=("coord", "strength")),
    ]


def make_test_parts(*, aug_pipelines=None, voxel_size=0.05, rep_size=0.025):
    """Synthetic mirror of the DITR test pipeline (transform + test_cfg)."""
    transform = [
        ImageResize(NET_HW),
        Copy(keys_dict={"segment": "origin_segment"}),
        GridSample(grid_size=rep_size, hash_type="fnv", mode="train",
                   keys=("coord", "strength", "segment", "image_coord", "image_mask"),
                   return_inverse=True),
    ]
    if aug_pipelines is None:
        aug_pipelines = [[]]
    test_cfg = SimpleNamespace(
        voxelize=GridSample(grid_size=voxel_size, hash_type="fnv", mode="test",
                            return_grid_coord=True,
                            keys=("coord", "strength", "image_coord", "image_mask")),
        crop=None,
        post_transform=[
            ImageNormalize(),
            ToTensor(),
            Collect(keys=("coord", "grid_coord", "index", "image", "image_coord", "image_mask"),
                    feat_keys=("coord", "strength")),
        ],
        aug_transform=aug_pipelines,
    )
    return transform, test_cfg


def make_train_dataset(frames, *, names=RAW_NAMES, native_hw=NATIVE_HW, flip_p=0.5,
                       flip_pattern=None, grid_size=0.05):
    return SyntheticNuScenesDataset(
        frames, make_train_transforms(flip_p=flip_p, flip_pattern=flip_pattern, grid_size=grid_size),
        names=names, native_hw=native_hw)


def make_val_dataset(frames, *, names=RAW_NAMES, native_hw=NATIVE_HW, grid_size=0.05):
    return SyntheticNuScenesDataset(frames, make_val_transforms(grid_size=grid_size),
                                    names=names, native_hw=native_hw)


def make_test_dataset(frames, *, names=RAW_NAMES, native_hw=NATIVE_HW, aug_pipelines=None,
                      voxel_size=0.05, rep_size=0.025):
    transform, test_cfg = make_test_parts(aug_pipelines=aug_pipelines, voxel_size=voxel_size,
                                         rep_size=rep_size)
    return SyntheticNuScenesDataset(frames, transform, names=names, native_hw=native_hw,
                                    test_mode=True, test_cfg=test_cfg)


def make_prescribed_dataset(raw_frames, *, mode="train", aug_pipelines=None):
    """Prescribed raw frames through the synthetic train / val / test pipelines."""
    if mode == "train":
        return PrescribedRawDataset(raw_frames, make_train_transforms())
    if mode == "val":
        return PrescribedRawDataset(raw_frames, make_val_transforms())
    if mode == "test":
        transform, test_cfg = make_test_parts(aug_pipelines=aug_pipelines)
        return PrescribedRawDataset(raw_frames, transform, test_mode=True, test_cfg=test_cfg)
    raise ValueError(f"unknown mode {mode!r}")
