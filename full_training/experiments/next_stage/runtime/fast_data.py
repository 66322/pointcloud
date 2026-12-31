"""High-throughput vectorized nuScenes multimodal & multi-sweep data loader for GPU 0.

Eliminates the 4 historical CPU/GIL bottlenecks that starved H100/H800 GPUs:
1. Precomputed C-array `int64[256]` label LUT instead of `np.vectorize(dict.__getitem__)` (~500x faster).
2. OpenCV `IMREAD_REDUCED_COLOR_2` SIMD DCT half-scale JPEG decode for `378x672` (and full decode
   for `504x896`), avoiding full `1600x900` Python `imageio` decode overhead.
3. Pure vectorized NumPy matrix scaling & horizontal flip for `(u, v)` coordinates and camera
   intrinsics `K_scaled` (eliminates 25,000 Albumentations Python keypoint tuples per frame!).
4. Tracks exact camera-frame depth `Z_cam`, Mix3D-safe `orig_frame_id`, deterministic 5 cm
   representative-point `raw_to_voxel` inverse mapping, accumulated raw-echo statistics, offline
   SAM2 contour IDs, 10-Sweep timestamps `delta_t`, and soft/hard camera fault states.
"""
from __future__ import annotations

import functools
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

CLASS_NAMES: Tuple[str, ...] = (
    "barrier",
    "bicycle",
    "bus",
    "car",
    "construction_vehicle",
    "motorcycle",
    "pedestrian",
    "traffic_cone",
    "trailer",
    "truck",
    "driveable_surface",
    "other_flat",
    "sidewalk",
    "terrain",
    "manmade",
    "vegetation",
)
NUM_CLASSES = 16
RING_CAMERAS: Tuple[str, ...] = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
FIXED_GRID_ORIGIN = np.array([-51.2, -51.2, -5.0], dtype=np.float32)


def _build_nuscenes_lut(ignore_index: int = -1) -> np.ndarray:
    lut = np.full((256,), int(ignore_index), dtype=np.int64)
    mapping = {
        2: 6, 3: 6, 4: 6, 6: 6, 9: 0, 12: 7, 14: 1, 15: 2, 16: 2,
        17: 3, 18: 4, 21: 5, 22: 8, 23: 9, 24: 10, 25: 11, 26: 12,
        27: 13, 28: 14, 30: 15,
    }
    for raw_cls, target_cls in mapping.items():
        lut[raw_cls] = target_cls
    return lut


LEARNING_LUT = _build_nuscenes_lut(-1)


def _fast_imread_and_resize(
    image_path: str, target_hw: Tuple[int, int]
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Fast C++ JPEG decode + bilinear resize returning `(H_tgt, W_tgt, 3)` uint8 RGB & `(H_orig, W_orig)`."""
    th, tw = int(target_hw[0]), int(target_hw[1])
    try:
        import cv2

        if th <= 450 and tw <= 800:
            # nuScenes raw JPEGs are 900x1600; DCT 1/2 decode produces 450x800 directly in libjpeg-turbo!
            bgr_half = cv2.imread(image_path, cv2.IMREAD_REDUCED_COLOR_2)
            if bgr_half is not None:
                orig_hw = (bgr_half.shape[0] * 2, bgr_half.shape[1] * 2)
                resized = cv2.resize(bgr_half, (tw, th), interpolation=cv2.INTER_LINEAR)
                return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB), orig_hw
        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if bgr is not None:
            orig_hw = (bgr.shape[0], bgr.shape[1])
            resized = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_LINEAR)
            return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB), orig_hw
    except ImportError:
        pass

    from PIL import Image

    with Image.open(image_path) as im:
        im_rgb = im.convert("RGB")
        orig_w, orig_h = im_rgb.size
        im_res = im_rgb.resize((tw, th), resample=Image.Resampling.BILINEAR)
        return np.asarray(im_res, dtype=np.uint8), (orig_h, orig_w)


def _compute_image_vitality_map(rgb_u8: np.ndarray, grid_hw: Tuple[int, int]) -> np.ndarray:
    """Compute 4-channel pre-normalization raw pixel vitality map `(4, Ht, Wt)` in `[0, 1]`.

    Channels:
      0: mean luminance (`[0, 1]`, detects underexposure/black-out)
      1: saturation ratio (`pixel >= 250`, detects glare/white-out)
      2: local contrast std
      3: local Laplacian edge sharpness (detects motion/defocus blur & mud occlusion)
    """
    ht, wt = int(grid_hw[0]), int(grid_hw[1])
    img_f = rgb_u8.astype(np.float32) / 255.0
    gray = 0.299 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.114 * img_f[..., 2]
    sat = (rgb_u8.max(axis=-1) >= 250).astype(np.float32)

    # Vectorized 2D Laplacian magnitude
    pad = np.pad(gray, 1, mode="edge")
    lap = np.abs(4.0 * gray - pad[:-2, 1:-1] - pad[2:, 1:-1] - pad[1:-1, :-2] - pad[1:-1, 2:])

    h, w = gray.shape
    ph, pw = max(1, h // ht), max(1, w // wt)
    crop_h, crop_w = ph * ht, pw * wt
    g_blk = gray[:crop_h, :crop_w].reshape(ht, ph, wt, pw)
    s_blk = sat[:crop_h, :crop_w].reshape(ht, ph, wt, pw)
    l_blk = lap[:crop_h, :crop_w].reshape(ht, ph, wt, pw)

    lum_mean = g_blk.mean(axis=(1, 3))
    sat_ratio = s_blk.mean(axis=(1, 3))
    contrast = np.clip(g_blk.std(axis=(1, 3)) * 4.0, 0.0, 1.0)
    sharpness = np.clip(l_blk.mean(axis=(1, 3)) * 8.0, 0.0, 1.0)
    return np.stack((lum_mean, sat_ratio, contrast, sharpness), axis=0).astype(np.float32)


def _project_points_to_camera(
    coord_xyz: np.ndarray,
    points2cam: np.ndarray,
    K_scaled: np.ndarray,
    image_hw: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized pinhole projection returning `(uv_px (N,2), valid_mask (N,), cam_depth_z (N,))`."""
    h, w = int(image_hw[0]), int(image_hw[1])
    p_cam = coord_xyz @ points2cam[:3, :3].T + points2cam[:3, 3]
    z = p_cam[:, 2].astype(np.float32)
    z_safe = np.where(z > 1e-3, z, 1.0)
    proj = p_cam @ K_scaled.T
    u = (proj[:, 0] / z_safe).astype(np.float32)
    v = (proj[:, 1] / z_safe).astype(np.float32)
    valid = (z > 0.1) & (u >= 0.0) & (u < float(w)) & (v >= 0.0) & (v < float(h))
    uv = np.stack((u, v), axis=-1)
    uv[~valid] = -1.0
    return uv, valid, np.where(z > 0.0, z, 0.0).astype(np.float32)


def _voxelize_5cm_preserve_raw(
    coord: np.ndarray,
    strength: np.ndarray,
    segment: np.ndarray,
    *,
    base_grid: float = 0.05,
    deterministic: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, np.ndarray]:
    """Voxelize at 5 cm while accumulating exact raw-echo count, centroid, spread, and inverse index."""
    n = coord.shape[0]
    origin = FIXED_GRID_ORIGIN if deterministic else coord.min(axis=0)
    grid_all = np.floor((coord - origin) / float(base_grid)).astype(np.int64)
    # Shift grid_coord to non-negative for sparse convolution compatibility
    grid_min = grid_all.min(axis=0, keepdims=True)
    grid_shifted = (grid_all - grid_min).astype(np.int32)

    # Fast 1D integer hashing of 3D grid coordinates
    span = grid_shifted.max(axis=0).astype(np.int64) + 1
    keys = (grid_shifted[:, 0].astype(np.int64) * span[1] + grid_shifted[:, 1].astype(np.int64)) * span[2] + grid_shifted[:, 2].astype(np.int64)

    if not deterministic and rng is not None:
        perm = rng.permutation(n)
        _, first_in_perm, inv_perm, counts = np.unique(keys[perm], return_index=True, return_inverse=True, return_counts=True)
        rep_idx = perm[first_in_perm]
        raw_to_voxel = np.empty((n,), dtype=np.int64)
        raw_to_voxel[perm] = inv_perm
    else:
        _, rep_idx, raw_to_voxel, counts = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)

    m = len(rep_idx)
    cnt_f = np.maximum(counts.astype(np.float32), 1.0)
    coord_f = coord.astype(np.float32, copy=False)
    # Contiguous C `np.bincount` is ~10x faster than unbuffered `np.add.at` on 35k points!
    cx = np.bincount(raw_to_voxel, weights=coord_f[:, 0], minlength=m) / cnt_f
    cy = np.bincount(raw_to_voxel, weights=coord_f[:, 1], minlength=m) / cnt_f
    cz = np.bincount(raw_to_voxel, weights=coord_f[:, 2], minlength=m) / cnt_f
    raw_centroid = np.stack((cx, cy, cz), axis=-1).astype(np.float32)

    diff_sq = (coord_f - raw_centroid[raw_to_voxel]) ** 2
    vx = np.bincount(raw_to_voxel, weights=diff_sq[:, 0], minlength=m) / cnt_f
    vy = np.bincount(raw_to_voxel, weights=diff_sq[:, 1], minlength=m) / cnt_f
    vz = np.bincount(raw_to_voxel, weights=diff_sq[:, 2], minlength=m) / cnt_f
    raw_std = np.sqrt(np.stack((vx, vy, vz), axis=-1).astype(np.float32) + 1e-8)

    str_flat = strength.reshape(-1).astype(np.float32, copy=False)
    str_mean = (np.bincount(raw_to_voxel, weights=str_flat, minlength=m) / cnt_f).astype(np.float32)
    str_var = np.bincount(raw_to_voxel, weights=(str_flat - str_mean[raw_to_voxel]) ** 2, minlength=m) / cnt_f
    str_std = np.sqrt(str_var.astype(np.float32) + 1e-8)

    # Detect whether a 5 cm voxel contains >= 2 distinct valid GT classes (for 1D & slice telemetry!)
    valid_seg = (segment >= 0) & (segment < NUM_CLASSES)
    vox_min_cls = np.full((m,), 999, dtype=np.int64)
    vox_max_cls = np.full((m,), -999, dtype=np.int64)
    if valid_seg.any():
        np.minimum.at(vox_min_cls, raw_to_voxel[valid_seg], segment[valid_seg])
        np.maximum.at(vox_max_cls, raw_to_voxel[valid_seg], segment[valid_seg])
    vox_mixed_5cm = (vox_min_cls < vox_max_cls) & (vox_min_cls < 999)

    return {
        "rep_idx": rep_idx.astype(np.int64),
        "raw_to_voxel": raw_to_voxel.astype(np.int64),
        "grid_coord": grid_shifted[rep_idx],
        "voxel_raw_count": counts.astype(np.float32)[:, None],
        "voxel_raw_centroid": raw_centroid,
        "voxel_raw_std": raw_std,
        "voxel_intensity_stats": np.stack((str_mean, str_std), axis=-1),
        "voxel_mixed_5cm": vox_mixed_5cm,
    }


class FastNuScenesDataset(Dataset):
    """High-throughput nuScenes multimodal & multi-sweep dataset with rich physical metadata."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        *,
        with_images: bool = True,
        image_hw: Tuple[int, int] = (378, 672),
        patch_size: int = 14,
        base_grid: float = 0.05,
        active_cameras: Sequence[str] = RING_CAMERAS,
        sam2_cache_dir: Optional[str | Path] = None,
        require_sam2: bool = False,
        num_sweeps: int = 1,
        intra_spin_sync: bool = False,
        perturb_projection: bool = False,
        camera_failure_aug: str = "none",  # "none" | "single_drop" | "structured_hard_soft"
        scene_subset_fraction: float = 1.0,
        subset_seed: int = 24549500,
        samples_json_path: Optional[str | Path] = None,
        ipc_uint8_images: bool = False,
        keep_raw_in_train: bool = True,
        lidar_ram_cache: str = "off",  # "off" | "auto" | "on"
    ):
        super().__init__()
        self.data_root = Path(data_root).resolve()
        self.seed = int(subset_seed)
        self.epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.split = str(split)
        self.is_train = self.split == "train"
        self.with_images = bool(with_images)
        self.image_hw = (int(image_hw[0]), int(image_hw[1]))
        self.patch_size = int(patch_size)
        self.grid_hw = (self.image_hw[0] // self.patch_size, self.image_hw[1] // self.patch_size)
        self.base_grid = float(base_grid)
        self.active_cameras = tuple(active_cameras)
        self.sam2_cache_dir = Path(sam2_cache_dir).resolve() if sam2_cache_dir else None
        self.require_sam2 = bool(require_sam2)
        self.num_sweeps = max(1, int(num_sweeps))
        self.intra_spin_sync = bool(intra_spin_sync)
        self.perturb_projection = bool(perturb_projection) and self.is_train
        self.camera_failure_aug = str(camera_failure_aug) if self.is_train else "none"
        self.ipc_uint8_images = bool(ipc_uint8_images)
        self.keep_raw_in_train = bool(keep_raw_in_train)
        self.lidar_ram_cache_mode = str(lidar_ram_cache).lower()
        self._shared_lidar_pack: Optional[Dict[str, torch.Tensor]] = None

        info_file = self.data_root / "info" / f"nuscenes_infos_10sweeps_{self.split}.pkl"
        if not info_file.is_file():
            raise FileNotFoundError(f"找不到 nuScenes 索引文件：{info_file}")
        with info_file.open("rb") as f:
            loaded = pickle.load(f)
        full_list = list(loaded.values()) if isinstance(loaded, dict) else list(loaded)

        self.scene_tokens, self.frame_scene_ids, self.frame_env_tags, filtered_list = self._bind_scenes(
            full_list, samples_json_path, scene_subset_fraction, subset_seed
        )
        self.data_list = filtered_list
        if require_sam2 and self.is_train:
            if not self.sam2_cache_dir:
                raise ValueError("缺少训练轮廓目录")
            cached = {p.stem for p in (self.sam2_cache_dir / self.split).glob("*.npz")}
            missing = {row["lidar_token"] for row in filtered_list} - cached
            if missing:
                raise ValueError(f"SAM2 训练缓存缺少 {len(missing)} 帧")
        if not self.data_list:
            raise RuntimeError(f"数据集为空：{info_file}")
        if self.num_sweeps == 1 and self.lidar_ram_cache_mode in ("auto", "on"):
            self._maybe_build_shared_lidar_cache()

    @staticmethod
    def _available_ram_gib() -> float:
        if os.name == "posix" and os.path.isfile("/proc/meminfo"):
            try:
                for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                    if line.startswith("MemAvailable:"):
                        kb = int(line.split()[1])
                        available = kb * 1024
                        # /proc/meminfo may describe the host rather than this job.
                        cgroup = Path("/sys/fs/cgroup")
                        if (cgroup / "memory.max").is_file():
                            limit = (cgroup / "memory.max").read_text().strip()
                            if limit.isdigit():
                                used = int((cgroup / "memory.current").read_text())
                                available = min(available, max(0, int(limit) - used))
                        return available / 1024 ** 3
            except Exception:
                return 0.0
        return 0.0

    def _maybe_build_shared_lidar_cache(self) -> None:
        """Pre-pack single-sweep keyframe LiDAR & labels into ONE `share_memory_()` tensor buffer.

        Share unquantized intensity as well as XYZ so the cache cannot change inputs.
        """
        avail_gib = self._available_ram_gib()
        if self.lidar_ram_cache_mode == "auto" and avail_gib < 96.0:
            return
        if self.lidar_ram_cache_mode == "auto" and Path("/dev/shm").is_dir():
            # 17 bytes per point, about 33k points per frame. Leave room for
            # prefetched camera and point batches, even with 16 loader workers.
            if shutil.disk_usage("/dev/shm").free < len(self) * 40000 * 17 + 12 * 1024 ** 3:
                return
        offsets = [0]
        xyz_parts: List[np.ndarray] = []
        str_parts: List[np.ndarray] = []
        seg_parts: List[np.ndarray] = []
        for entry in self.data_list:
            lp = self.data_root / "raw" / entry["lidar_path"]
            sp = self.data_root / "raw" / entry["gt_segment_path"]
            if not lp.is_file() or not sp.is_file():
                return
            pts = np.fromfile(lp, dtype=np.float32).reshape(-1, 5)
            raw_lbl = np.fromfile(sp, dtype=np.uint8).reshape(-1)
            if len(pts) != len(raw_lbl):
                return
            xyz_parts.append(pts[:, :3].astype(np.float32, copy=False))
            str_parts.append(pts[:, 3].copy())
            seg_parts.append(LEARNING_LUT[raw_lbl].astype(np.int8))
            offsets.append(offsets[-1] + len(pts))
        if self.lidar_ram_cache_mode == "auto" and Path("/dev/shm").is_dir():
            if shutil.disk_usage("/dev/shm").free < offsets[-1] * 17 + 12 * 1024 ** 3:
                return
        self._shared_lidar_pack = {
            "offsets": torch.tensor(offsets, dtype=torch.int64).share_memory_(),
            "xyz": torch.from_numpy(np.concatenate(xyz_parts, axis=0)).share_memory_(),
            "strength": torch.from_numpy(np.concatenate(str_parts, axis=0)).share_memory_(),
            "segment_i8": torch.from_numpy(np.concatenate(seg_parts, axis=0)).share_memory_(),
        }

    def _bind_scenes(
        self,
        entries: List[Dict[str, Any]],
        samples_json_path: Optional[str | Path],
        fraction: float,
        seed: int,
    ) -> Tuple[List[str], np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """Resolve scene_token & Day/Night/Rain tags, applying stratified 1%/10% scene subsampling if requested."""
        sample_to_scene: Dict[str, str] = {}
        scene_desc: Dict[str, str] = {}

        candidates = []
        if samples_json_path:
            candidates.append(Path(samples_json_path))
        candidates.extend([
            self.data_root / "v1.0-trainval" / "sample.json",
            self.data_root / "raw" / "v1.0-trainval" / "sample.json",
        ])
        for cand in candidates:
            if cand.is_file():
                samples = json.loads(cand.read_text(encoding="utf-8"))
                sample_to_scene = {str(r["token"]): str(r["scene_token"]) for r in samples}
                scene_file = cand.parent / "scene.json"
                if scene_file.is_file():
                    scenes = json.loads(scene_file.read_text(encoding="utf-8"))
                    scene_desc = {str(r["token"]): str(r.get("description", "")).lower() for r in scenes}
                break

        raw_scenes = []
        for row in entries:
            tok = str(row.get("token", ""))
            sc = row.get("scene_token") or sample_to_scene.get(tok)
            if not sc:
                raise ValueError(f"缺失真实场景映射，请核对 nuscenes_samples / sample.json: {tok}")
            raw_scenes.append(sc)

        def weather(scene):
            if scene not in scene_desc:
                return -1
            desc = scene_desc[scene]
            return 1 if "night" in desc else 2 if "rain" in desc or "wet" in desc else 0

        unique_scenes = sorted(set(raw_scenes))
        if self.is_train and 0.0 < float(fraction) < 0.999:
            target_count = max(1, round(len(unique_scenes) * float(fraction)))
            rng = np.random.default_rng(int(seed))
            # Allocate exactly the requested scene count by largest remainders.
            strata = [[s for s in unique_scenes if weather(s) == tag] for tag in (0, 1, 2)]
            if sum(map(len, strata)) != len(unique_scenes):
                raise ValueError("分层少标注实验需要完整的 scene.json")
            quotas = np.array(list(map(len, strata))) * target_count / len(unique_scenes)
            counts = np.floor(quotas).astype(int)
            counts[np.argsort(counts - quotas)[:target_count - counts.sum()]] += 1
            chosen = {s for group, count in zip(strata, counts) if count
                      for s in rng.choice(group, size=count, replace=False)}
            kept_entries, kept_scenes = [], []
            for row, sc in zip(entries, raw_scenes):
                if sc in chosen:
                    kept_entries.append(row)
                    kept_scenes.append(sc)
            entries = kept_entries
            raw_scenes = kept_scenes
            unique_scenes = sorted(set(raw_scenes))

        scene_to_id = {sc: i for i, sc in enumerate(unique_scenes)}
        scene_ids = np.array([scene_to_id[sc] for sc in raw_scenes], dtype=np.int64)
        # env_tag: 0=day_clear, 1=night, 2=rain
        env_tags = np.array([weather(sc) for sc in raw_scenes], dtype=np.int64)
        return unique_scenes, scene_ids, env_tags, entries

    def __len__(self) -> int:
        return len(self.data_list)

    def _load_lidar_and_sweeps(
        self, entry: Dict[str, Any], *, idx: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Load keyframe LiDAR + optional 9 historical sweeps with timestamps `delta_t` & `is_keyframe`."""
        lidar_path = self.data_root / "raw" / entry["lidar_path"]
        if self._shared_lidar_pack is not None and idx is not None and self.num_sweeps <= 1:
            offs = self._shared_lidar_pack["offsets"]
            s_i, e_i = int(offs[idx].item()), int(offs[idx + 1].item())
            coord_kf = self._shared_lidar_pack["xyz"][s_i:e_i].numpy().copy()
            strength_kf = self._shared_lidar_pack["strength"][s_i:e_i].numpy()[:, None] / 255.0
            seg_kf = self._shared_lidar_pack["segment_i8"][s_i:e_i].numpy().astype(np.int64)
        else:
            pts = np.fromfile(str(lidar_path), dtype=np.float32).reshape(-1, 5)
            coord_kf = pts[:, :3].copy()
            strength_kf = (pts[:, 3:4] / 255.0).astype(np.float32)

            if "gt_segment_path" in entry:
                seg_path = self.data_root / "raw" / entry["gt_segment_path"]
                raw_seg = np.fromfile(str(seg_path), dtype=np.uint8)
                if not len(raw_seg) or len(raw_seg) != len(coord_kf):
                    raise ValueError(f"标签和点数不一致: {seg_path}")
                seg_kf = LEARNING_LUT[raw_seg]
            else:
                raise ValueError(f"缺少训练或验证标签: {lidar_path}")

        # Intra-spin laser firing offset: 20Hz rotating LiDAR (~50ms per 360 deg revolution)
        if self.intra_spin_sync or self.num_sweeps > 1:
            azimuth = np.arctan2(coord_kf[:, 1], coord_kf[:, 0]).astype(np.float32)
            dt_kf = (azimuth / (2.0 * math.pi) * 0.05).astype(np.float32)
        else:
            dt_kf = np.zeros((len(coord_kf),), dtype=np.float32)
        is_kf = np.ones((len(coord_kf),), dtype=np.bool_)

        if self.num_sweeps > 1 and not entry.get("sweeps"):
            raise ValueError(f"多帧任务缺少历史索引: {lidar_path}")
        if self.num_sweeps <= 1:
            return coord_kf, strength_kf, seg_kf, dt_kf[:, None], is_kf

        kf_ts = float(entry.get("timestamp", 0.0))
        coords_list = [coord_kf]
        strs_list = [strength_kf]
        segs_list = [seg_kf]
        dts_list = [dt_kf]
        iskf_list = [is_kf]

        sweeps = list(entry["sweeps"])[: self.num_sweeps - 1]
        seen = {lidar_path}
        for sw in sweeps:
            rel_path = sw.get("data_path") or sw.get("lidar_path")
            if not rel_path:
                raise ValueError(f"历史帧缺少路径: {lidar_path}")
            sw_file = self.data_root / "raw" / rel_path
            if sw_file in seen:
                continue  # DITR pads scene starts with duplicate records.
            seen.add(sw_file)
            sw_pts = np.fromfile(str(sw_file), dtype=np.float32).reshape(-1, 5)
            az = np.arctan2(sw_pts[:, 1], sw_pts[:, 0]).astype(np.float32)
            if "transform_matrix" in sw:
                tm = np.asarray(sw["transform_matrix"], dtype=np.float32)
                if tm.shape != (4, 4):
                    raise ValueError(f"历史帧变换有误: {sw_file}")
                rot, trans = tm[:3, :3], tm[:3, 3]
                dt_sec = float(sw["time_lag"])
            else:
                rot = np.asarray(sw["sensor2lidar_rotation"], dtype=np.float32)
                trans = np.asarray(sw["sensor2lidar_translation"], dtype=np.float32)
                dt_sec = kf_ts - float(sw["timestamp"])
                if abs(dt_sec) > 100.0:
                    dt_sec /= 1e6
            if not np.isfinite(dt_sec) or dt_sec < 0:
                raise ValueError(f"非法历史帧时差: {sw_file}")
            sw_xyz = sw_pts[:, :3] @ rot.T + trans
            sw_str = (sw_pts[:, 3:4] / 255.0).astype(np.float32)
            sw_seg = np.full((len(sw_xyz),), -1, dtype=np.int64)
            sw_dt = np.full((len(sw_xyz),), dt_sec, dtype=np.float32) + (az / (2.0 * math.pi) * 0.05).astype(np.float32)

            coords_list.append(sw_xyz)
            strs_list.append(sw_str)
            segs_list.append(sw_seg)
            dts_list.append(sw_dt)
            iskf_list.append(np.zeros((len(sw_xyz),), dtype=np.bool_))

        return (
            np.concatenate(coords_list, axis=0),
            np.concatenate(strs_list, axis=0),
            np.concatenate(segs_list, axis=0),
            np.concatenate(dts_list, axis=0)[:, None],
            np.concatenate(iskf_list, axis=0),
        )

    def _augment_3d(self, coord: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        """Standard DITR/LitePT 3D geometric augmentations (applied AFTER camera projection!)."""
        rot = np.eye(3, dtype=np.float32)
        if rng.random() < 0.5:
            theta = float(rng.uniform(-math.pi, math.pi))
            c, s = math.cos(theta), math.sin(theta)
            rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        scale = float(rng.uniform(0.9, 1.1))
        rot *= scale
        if rng.random() < 0.5:
            rot[0] *= -1
        if rng.random() < 0.5:
            rot[1] *= -1
        out = coord @ rot.T
        jitter = np.clip(rng.normal(0.0, 0.005, size=out.shape).astype(np.float32), -0.02, 0.02)
        out += jitter
        return out, rot

    def _apply_soft_or_hard_camera_faults(
        self,
        idx: int,
        images_u8: List[np.ndarray],
        cam_alive: np.ndarray,
        cam_healthy_gt: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        """Inject training-time hard camera drops or realistic unflagged soft sensor faults."""
        v = len(images_u8)
        if self.camera_failure_aug == "single_drop":
            if rng.random() < 0.25:
                drop_cam = int(rng.integers(0, v))
                cam_alive[drop_cam] = False
                cam_healthy_gt[drop_cam] = 0.0
            return

        if self.camera_failure_aug != "structured_hard_soft":
            return

        roll = float(rng.random())
        if roll < 0.20:
            # Hard 0-Cam
            cam_alive[:] = False
            cam_healthy_gt[:] = 0.0
            return
        if roll < 0.55:
            # Contiguous sector hard drop (1..5 cameras)
            n_drop = int(rng.integers(1, v))
            start_c = int(rng.integers(0, v))
            for step in range(n_drop):
                c_idx = (start_c + step) % v
                cam_alive[c_idx] = False
                cam_healthy_gt[c_idx] = 0.0

        # With 45% probability inject unflagged soft faults on 1..3 remaining active cameras
        if rng.random() < 0.45:
            alive_ids = np.flatnonzero(cam_alive)
            if len(alive_ids) > 0:
                n_soft = min(len(alive_ids), int(rng.integers(1, 4)))
                chosen = rng.choice(alive_ids, size=n_soft, replace=False)
                for c_idx in chosen:
                    fault_kind = int(rng.integers(0, 5))
                    im = images_u8[c_idx]
                    h, w, _ = im.shape
                    if fault_kind == 0:
                        # Severe underexposure / dead black sensor
                        images_u8[c_idx] = (im.astype(np.float32) * float(rng.uniform(0.0, 0.04))).astype(np.uint8)
                    elif fault_kind == 1:
                        # Tunnel glare / 255 saturation whiteout
                        glare = im.astype(np.float32) * 2.5 + 190.0
                        images_u8[c_idx] = np.clip(glare, 0.0, 255.0).astype(np.uint8)
                    elif fault_kind == 2:
                        # Heavy defocus / motion blur
                        try:
                            import cv2
                            images_u8[c_idx] = cv2.GaussianBlur(im, (25, 25), sigmaX=9.0)
                        except ImportError:
                            small = im[::8, ::8]
                            images_u8[c_idx] = np.repeat(np.repeat(small, 8, axis=0), 8, axis=1)[:h, :w]
                    elif fault_kind == 3:
                        # 70% mud/rain-drop occlusion
                        cy, cx = int(rng.integers(h // 4, 3 * h // 4)), int(rng.integers(w // 4, 3 * w // 4))
                        ry, rx = int(h * 0.42), int(w * 0.42)
                        y0, y1 = max(0, cy - ry), min(h, cy + ry)
                        x0, x1 = max(0, cx - rx), min(w, cx + rx)
                        mud = im.copy()
                        mud[y0:y1, x0:x1] = np.uint8(38)
                        images_u8[c_idx] = mud
                    else:
                        # Unflagged stale frozen asynchronous camera frame from a distant scene!
                        other_idx = (idx + int(rng.integers(50, max(51, len(self.data_list) - 1)))) % len(self.data_list)
                        other_cams = self.data_list[other_idx].get("cams", {})
                        cam_name = RING_CAMERAS[c_idx]
                        if cam_name in other_cams:
                            stale_path = str(self.data_root / "raw" / other_cams[cam_name]["data_path"])
                            if os.path.isfile(stale_path):
                                stale_im, _ = _fast_imread_and_resize(stale_path, self.image_hw)
                                images_u8[c_idx] = stale_im
                    cam_healthy_gt[c_idx] = 0.0

    def _load_sam2_frame_cache(
        self, lidar_token: str, num_cams: int
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Load offline SAM2 contour grid `(V, Ht, Wt)` region IDs & confidence in `[0, 1]`."""
        if self.sam2_cache_dir is None:
            if self.require_sam2 and self.is_train:
                raise RuntimeError("严格要求 SAM2 离线轮廓缓存，但未提供 sam2_cache_dir")
            return None
        npz_path = self.sam2_cache_dir / self.split / f"{lidar_token}.npz"
        if not npz_path.is_file():
            npz_path = self.sam2_cache_dir / f"{lidar_token}.npz"
        if not npz_path.is_file():
            if self.require_sam2 and self.is_train:
                raise FileNotFoundError(f"缺少帧 {lidar_token} 的离线 SAM2 轮廓文件：{npz_path}")
            return None
        with np.load(npz_path, allow_pickle=False) as pack:
            reg_id = pack["region_id"].astype(np.int32)      # (V, Hr, Wr)
            reg_conf = pack["region_conf"].astype(np.float32) / 255.0
        if reg_id.shape[0] != num_cams:
            raise ValueError(f"SAM2 缓存相机数 {reg_id.shape[0]} != {num_cams}：{npz_path}")
        return reg_id, reg_conf

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        entry = self.data_list[idx]
        lidar_token = str(entry["lidar_token"])
        rng = np.random.default_rng([self.seed, int(self.epoch), idx]) if self.is_train else None

        raw_coord_sensor, raw_strength, raw_segment, raw_dt, raw_is_kf = self._load_lidar_and_sweeps(entry, idx=idx)
        n_raw = len(raw_coord_sensor)

        # Compute 1m multi-class grid indicator ONLY when needed (validation slice attribution)
        if not self.is_train or self.keep_raw_in_train:
            if not self.is_train:
                grid_1m = np.floor((raw_coord_sensor - FIXED_GRID_ORIGIN) / 1.0).astype(np.int64)
                span1m = np.maximum(grid_1m.max(axis=0) - grid_1m.min(axis=0) + 1, 1)
                g1_shift = grid_1m - grid_1m.min(axis=0, keepdims=True)
                k1m = (g1_shift[:, 0] * span1m[1] + g1_shift[:, 1]) * span1m[2] + g1_shift[:, 2]
                _, inv1m = np.unique(k1m, return_inverse=True)
                m1 = int(inv1m.max()) + 1 if n_raw > 0 else 1
                cmin = np.full((m1,), 999, dtype=np.int64)
                cmax = np.full((m1,), -999, dtype=np.int64)
                valid_lbl = (raw_segment >= 0) & (raw_segment < NUM_CLASSES)
                if valid_lbl.any():
                    np.minimum.at(cmin, inv1m[valid_lbl], raw_segment[valid_lbl])
                    np.maximum.at(cmax, inv1m[valid_lbl], raw_segment[valid_lbl])
                raw_multiclass_1m = ((cmin < cmax) & (cmin < 999))[inv1m]
            else:
                raw_multiclass_1m = np.zeros((n_raw,), dtype=np.bool_)
        else:
            raw_multiclass_1m = np.zeros((1,), dtype=np.bool_)

        # Camera projection BEFORE 3D random rotation/flip so physical correspondence stays exact!
        v_count = len(RING_CAMERAS)
        teacher_rgb = None
        cam_to_lidar = np.repeat(np.eye(4, dtype=np.float32)[None], v_count, axis=0)
        if self.with_images:
            th, tw = self.image_hw
            images_u8: List[np.ndarray] = []
            vitality_maps: List[np.ndarray] = []
            k_scaled_list: List[np.ndarray] = []
            uv_clean_list: List[np.ndarray] = []
            mask_clean_list: List[np.ndarray] = []
            uv_input_list: List[np.ndarray] = []
            mask_input_list: List[np.ndarray] = []
            depth_list: List[np.ndarray] = []
            flipped_flags = np.zeros((v_count,), dtype=np.bool_)

            cam_alive = np.array([name in self.active_cameras for name in RING_CAMERAS], dtype=np.bool_)
            cam_healthy_gt = cam_alive.astype(np.float32).copy()

            for c_idx, cam_name in enumerate(RING_CAMERAS):
                cam_info = entry["cams"][cam_name]
                if not cam_alive[c_idx]:
                    # Do NOT even read/decode dropped permanent cameras (e.g., permanent front-only mode!)
                    im_rgb = np.zeros((th, tw, 3), dtype=np.uint8)
                    orig_h, orig_w = 900, 1600
                else:
                    img_path = str(self.data_root / "raw" / cam_info["data_path"])
                    im_rgb, (orig_h, orig_w) = _fast_imread_and_resize(img_path, (th, tw))

                sx = float(tw) / float(max(orig_w, 1))
                sy = float(th) / float(max(orig_h, 1))
                K = np.asarray(cam_info["camera_intrinsics"], dtype=np.float32).copy()
                K[0, :] *= sx
                K[1, :] *= sy

                cam2lidar = np.eye(4, dtype=np.float32)
                cam2lidar[:3, :3] = np.asarray(cam_info["sensor2lidar_rotation"], dtype=np.float32)
                cam2lidar[:3, 3] = np.asarray(cam_info["sensor2lidar_translation"], dtype=np.float32)
                points2cam = np.linalg.inv(cam2lidar)

                # Train-time horizontal image flip (vectorized O(1) image + K + uv update!)
                if self.is_train and rng is not None and cam_alive[c_idx] and rng.random() < 0.5:
                    im_rgb = np.ascontiguousarray(im_rgb[:, ::-1, :])
                    K[0, 2] = float(tw - 1) - K[0, 2]
                    points2cam_flip = points2cam.copy()
                    points2cam_flip[0, :] = -points2cam_flip[0, :]
                    points2cam = points2cam_flip
                    flipped_flags[c_idx] = True

                cam_to_lidar[c_idx] = np.linalg.inv(points2cam)
                # Train-time light color jitter on clean cameras
                if self.is_train and rng is not None and cam_alive[c_idx]:
                    gain = rng.uniform(0.75, 1.25, size=(1, 1, 3)).astype(np.float32)
                    bias = rng.uniform(-12.0, 12.0, size=(1, 1, 3)).astype(np.float32)
                    im_rgb = np.clip(im_rgb.astype(np.float32) * gain + bias, 0.0, 255.0).astype(np.uint8)

                uv_c, m_c, z_c = _project_points_to_camera(raw_coord_sensor, points2cam, K, (th, tw))


                # Optional physically-consistent training projection perturbation (50% clean, 25% K shift, 25% SE3 yaw/pitch)
                # Keeps K_scaled, cam_to_augmented, camera_depth, and image_coord 100% geometrically self-consistent,
                # while `clean_image_coord - image_coord` provides exact ground-truth alignment supervision!
                uv_in, m_in, z_in = uv_c.copy(), m_c & cam_alive[c_idx], z_c.copy()
                K_used = K
                p2c_used = points2cam
                if self.perturb_projection and rng is not None and cam_alive[c_idx]:
                    p_roll = float(rng.random())
                    if 0.50 <= p_roll < 0.75:
                        du = float(rng.uniform(-16.0, 16.0))
                        dv = float(rng.uniform(-10.0, 10.0))
                        K_pert = K.copy()
                        K_pert[0, 2] += du
                        K_pert[1, 2] += dv
                        uv_in, m_in, z_in = _project_points_to_camera(raw_coord_sensor, points2cam, K_pert, (th, tw))
                        m_in = m_in & cam_alive[c_idx]
                        K_used = K_pert
                    elif p_roll >= 0.75:
                        dyaw = math.radians(float(rng.uniform(-1.4, 1.4)))
                        dpitch = math.radians(float(rng.uniform(-0.75, 0.75)))
                        cy_r, sy_r = math.cos(dyaw), math.sin(dyaw)
                        cp_r, sp_r = math.cos(dpitch), math.sin(dpitch)
                        r_yaw = np.array([[cy_r, 0.0, sy_r], [0.0, 1.0, 0.0], [-sy_r, 0.0, cy_r]], dtype=np.float32)
                        r_pit = np.array([[1.0, 0.0, 0.0], [0.0, cp_r, -sp_r], [0.0, sp_r, cp_r]], dtype=np.float32)
                        p2c_pert = points2cam.copy()
                        p2c_pert[:3, :] = (r_pit @ r_yaw) @ p2c_pert[:3, :]
                        uv_in, m_in, z_in = _project_points_to_camera(raw_coord_sensor, p2c_pert, K, (th, tw))
                        m_in = m_in & cam_alive[c_idx]
                        p2c_used = p2c_pert
                        cam_to_lidar[c_idx] = np.linalg.inv(p2c_used)

                images_u8.append(im_rgb)
                k_scaled_list.append(K_used)
                uv_clean_list.append(uv_c)
                mask_clean_list.append(m_c)
                uv_input_list.append(uv_in)
                mask_input_list.append(m_in)
                depth_list.append(z_in)

            if self.is_train and rng is not None and self.camera_failure_aug != "none":
                if self.camera_failure_aug == "structured_hard_soft":
                    teacher_rgb = np.stack(images_u8)
                    teacher_vitality = np.stack([_compute_image_vitality_map(im, self.grid_hw) for im in images_u8])
                self._apply_soft_or_hard_camera_faults(idx, images_u8, cam_alive, cam_healthy_gt, rng)
                for c_idx in range(v_count):
                    if not cam_alive[c_idx]:
                        mask_input_list[c_idx][:] = False

            for c_idx in range(v_count):
                if cam_alive[c_idx]:
                    vitality_maps.append(_compute_image_vitality_map(images_u8[c_idx], self.grid_hw))
                else:
                    vitality_maps.append(np.zeros((4, self.grid_hw[0], self.grid_hw[1]), dtype=np.float32))

            if self.ipc_uint8_images:
                img_u8_chw = np.ascontiguousarray(np.stack(images_u8, axis=0).transpose(0, 3, 1, 2))  # (V, 3, H, W) uint8
                img_u8_chw[~cam_alive] = 0
                img_norm = None
            else:
                img_u8_chw = None
                img_stack = np.stack(images_u8, axis=0).astype(np.float32) / 255.0
                img_norm = ((img_stack - IMAGENET_MEAN) / IMAGENET_STD).transpose(0, 3, 1, 2)  # (V, 3, H, W)
                img_norm[~cam_alive] = 0.0
            vitality_arr = np.stack(vitality_maps, axis=0)  # (V, 4, Ht, Wt)
            k_arr = np.stack(k_scaled_list, axis=0)         # (V, 3, 3)
            uv_clean_arr = np.stack(uv_clean_list, axis=1)  # (N_raw, V, 2)
            mask_clean_arr = np.stack(mask_clean_list, axis=1)  # (N_raw, V)
            uv_in_arr = np.stack(uv_input_list, axis=1)     # (N_raw, V, 2)
            mask_in_arr = np.stack(mask_input_list, axis=1) # (N_raw, V)
            depth_arr = np.stack(depth_list, axis=1)        # (N_raw, V)
        else:
            img_u8_chw = None
            img_norm = None
            vitality_arr = None
            k_arr = np.repeat(np.eye(3, dtype=np.float32)[None, ...], v_count, axis=0)
            uv_clean_arr = np.zeros((n_raw, v_count, 2), dtype=np.float32)
            mask_clean_arr = np.zeros((n_raw, v_count), dtype=np.bool_)
            uv_in_arr = uv_clean_arr
            # Evaluation slices always use the original six frusta, even for 0-Cam.
            # Calibration is sufficient. Never open a JPEG in the point-only path.
            mask_in_arr = np.zeros_like(mask_clean_arr)
            if not self.is_train:
                for vi, name in enumerate(RING_CAMERAS):
                    cam = entry["cams"][name]
                    cam_to_lidar[vi, :3, :3] = cam["sensor2lidar_rotation"]
                    cam_to_lidar[vi, :3, 3] = cam["sensor2lidar_translation"]
                    _, mask_clean_arr[:, vi], _ = _project_points_to_camera(
                        raw_coord_sensor, np.linalg.inv(cam_to_lidar[vi]),
                        np.asarray(cam["camera_intrinsics"], dtype=np.float32), (900, 1600))
            depth_arr = np.zeros((n_raw, v_count), dtype=np.float32)
            cam_alive = np.zeros((v_count,), dtype=np.bool_)
            cam_healthy_gt = np.zeros((v_count,), dtype=np.float32)
            flipped_flags = np.zeros((v_count,), dtype=np.bool_)

        # 3D augmentation AFTER camera projection
        if self.is_train:
            coord_aug, transform = self._augment_3d(raw_coord_sensor, rng)
            cam_to_lidar[:, :3, :] = transform @ cam_to_lidar[:, :3, :]
        else:
            coord_aug = raw_coord_sensor.copy()

        # 5 cm voxelization with full raw-point statistics & inverse mapping
        vox = _voxelize_5cm_preserve_raw(
            coord_aug,
            raw_strength,
            raw_segment,
            base_grid=self.base_grid,
            deterministic=not self.is_train,
            rng=rng,
        )
        rep = vox["rep_idx"]
        if self.num_sweeps > 1:
            # Preserve keyframe supervision when a history echo shares its voxel.
            kf = np.flatnonzero(raw_is_kf)
            cell, first = np.unique(vox["raw_to_voxel"][kf], return_index=True)
            dropped = ~raw_is_kf[rep[cell]]
            rep[cell[dropped]] = kf[first[dropped]]

        coord_vox = coord_aug[rep]
        sensor_coord_vox = raw_coord_sensor[rep]
        str_vox = raw_strength[rep]
        seg_vox = raw_segment[rep]
        dt_vox = raw_dt[rep]
        iskf_vox = raw_is_kf[rep]
        feat_vox = np.concatenate((coord_vox, str_vox), axis=-1).astype(np.float32)

        # SAM2 offline contour assignment at voxel representative points & grid map
        sam2_pack = self._load_sam2_frame_cache(lidar_token, v_count) if (self.is_train and self.sam2_cache_dir) else None
        if sam2_pack is not None:
            reg_map, conf_map = sam2_pack
            # Apply matching horizontal flip to SAM2 grid maps!
            for c_idx in range(v_count):
                if flipped_flags[c_idx]:
                    reg_map[c_idx] = np.ascontiguousarray(reg_map[c_idx, :, ::-1])
                    conf_map[c_idx] = np.ascontiguousarray(conf_map[c_idx, :, ::-1])
            hr, wr = reg_map.shape[1], reg_map.shape[2]
            # Resize nearest to DINO token grid `(Ht, Wt)` if dimensions differ
            ht, wt = self.grid_hw
            if (hr, wr) != (ht, wt):
                yi = np.clip((np.arange(ht) * hr) // ht, 0, hr - 1)
                xi = np.clip((np.arange(wt) * wr) // wt, 0, wr - 1)
                reg_map = reg_map[:, yi[:, None], xi[None, :]]
                conf_map = conf_map[:, yi[:, None], xi[None, :]]
        else:
            reg_map = None
            conf_map = None

        include_raw = (not self.is_train) or self.keep_raw_in_train
        if include_raw:
            raw_payload = {
                "raw_coord": torch.from_numpy(coord_aug.astype(np.float32)),
                "raw_sensor_dist": torch.from_numpy(np.linalg.norm(raw_coord_sensor, axis=-1).astype(np.float32)),
                "raw_strength": torch.from_numpy(raw_strength.astype(np.float32)),
                "raw_segment": torch.from_numpy(raw_segment.astype(np.int64)),
                "raw_to_voxel": torch.from_numpy(vox["raw_to_voxel"].astype(np.int64)),
                "raw_is_keyframe": torch.from_numpy(raw_is_kf),
                "raw_multiclass_1m": torch.from_numpy(raw_multiclass_1m),
                "raw_clean_mask": torch.from_numpy(mask_clean_arr),
            }
        else:
            # Compact 1-element placeholder cuts ~4.5 MB/frame of unused IPC copy during voxel-level training!
            raw_payload = {
                "raw_coord": torch.zeros((1, 3), dtype=torch.float32),
                "raw_sensor_dist": torch.zeros((1,), dtype=torch.float32),
                "raw_strength": torch.zeros((1, 1), dtype=torch.float32),
                "raw_segment": torch.full((1,), -1, dtype=torch.int64),
                "raw_to_voxel": torch.zeros((1,), dtype=torch.int64),
                "raw_is_keyframe": torch.zeros((1,), dtype=torch.bool),
                "raw_multiclass_1m": torch.zeros((1,), dtype=torch.bool),
                "raw_clean_mask": torch.zeros((1, v_count), dtype=torch.bool),
            }

        sample: Dict[str, Any] = {
            "name": lidar_token,
            "scene_id": int(self.frame_scene_ids[idx]),
            "env_tag": int(self.frame_env_tags[idx]),
            # 5 cm voxel tensors
            "coord": torch.from_numpy(coord_vox.astype(np.float32)),
            "sensor_coord": torch.from_numpy(sensor_coord_vox.astype(np.float32)),
            "grid_coord": torch.from_numpy(vox["grid_coord"].astype(np.int32)),
            "feat": torch.from_numpy(feat_vox),
            "segment": torch.from_numpy(seg_vox.astype(np.int64)),
            "delta_t": torch.from_numpy(dt_vox.astype(np.float32)),
            "is_keyframe": torch.from_numpy(iskf_vox),
            "voxel_raw_count": torch.from_numpy(vox["voxel_raw_count"]),
            "voxel_raw_centroid": torch.from_numpy(vox["voxel_raw_centroid"]),
            "voxel_raw_std": torch.from_numpy(vox["voxel_raw_std"]),
            "voxel_intensity_stats": torch.from_numpy(vox["voxel_intensity_stats"]),
            "voxel_mixed_5cm": torch.from_numpy(vox["voxel_mixed_5cm"]),
            # Camera correspondences on 5 cm voxels
            "image_coord": torch.from_numpy(uv_in_arr[rep].astype(np.float32)),
            "image_mask": torch.from_numpy(mask_in_arr[rep]),
            "clean_image_coord": torch.from_numpy(uv_clean_arr[rep].astype(np.float32)),
            "clean_image_mask": torch.from_numpy(mask_clean_arr[rep]),
            "camera_depth": torch.from_numpy(depth_arr[rep].astype(np.float32)),
            "K_scaled": torch.from_numpy(k_arr.astype(np.float32)),
            "cam_to_augmented": torch.from_numpy(cam_to_lidar),
            "mix_draw": float(rng.random()) if rng is not None else 1.0,
            "cam_alive": torch.from_numpy(cam_alive),
            "cam_healthy_gt": torch.from_numpy(cam_healthy_gt),
            **raw_payload,
        }
        if teacher_rgb is not None:
            sample["teacher_rgb"] = torch.from_numpy(teacher_rgb)
            sample["teacher_vitality"] = torch.from_numpy(teacher_vitality)
        if img_u8_chw is not None:
            sample["image_u8"] = torch.from_numpy(img_u8_chw)
            sample["image_vitality"] = torch.from_numpy(np.ascontiguousarray(vitality_arr, dtype=np.float32))
        elif img_norm is not None:
            sample["image"] = torch.from_numpy(np.ascontiguousarray(img_norm, dtype=np.float32))
            sample["image_vitality"] = torch.from_numpy(np.ascontiguousarray(vitality_arr, dtype=np.float32))
        if reg_map is not None and conf_map is not None:
            sample["sam2_region_map"] = torch.from_numpy(np.ascontiguousarray(reg_map, dtype=np.int32))
            sample["sam2_conf_map"] = torch.from_numpy(np.ascontiguousarray(conf_map, dtype=np.float32))
        return sample


def _apply_harmonized_piemix_pair(
    item_a: Dict[str, Any],
    item_b: Dict[str, Any],
    point_keys: Tuple[str, ...],
) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """IAL-inspired `PieMix` Cross-Modal Azimuth-Synchronized Sector Mixing.

    Unlike `Mix3D` (which superimposes two 360-deg point clouds in 3D while leaving 2D images unmixed,
    creating phantom 3D car-on-empty-2D-road conflicts and wiping out coarse visual features), `PieMix`
    cuts complementary disjoint horizontal azimuth pie wedges `[theta0, theta0 + span]` with a 2-deg
    guard band:
      - Scene A' = Frame A outside wedge + Frame B inside wedge
      - Scene B' = Frame B outside wedge + Frame A inside wedge
    Every point retains its true `orig_frame_id` (`A` or `B`) and exact 2D projection into its own
    frame's 6 cameras, while 3D space stays 100% collision-free and physically harmonized!
    """
    ca = item_a["coord"]
    cb = item_b["coord"]
    if ca.shape[0] < 32 or cb.shape[0] < 32:
        return None

    u1 = (float(item_a.get("mix_draw", 0.25)) * 17.313) % 1.0
    u2 = (float(item_b.get("mix_draw", 0.37)) * 13.791) % 1.0
    theta0 = (u1 * 2.0 - 1.0) * math.pi
    span = (0.65 + 0.40 * u2) * math.pi  # ~117 to 189 deg wedge
    guard = 0.035  # ~2.0 deg guard band prevents cross-frame 5cm voxel collisions at seam

    az_a = torch.remainder(torch.atan2(ca[:, 1], ca[:, 0]) - theta0, 2.0 * math.pi)
    az_b = torch.remainder(torch.atan2(cb[:, 1], cb[:, 0]) - theta0, 2.0 * math.pi)

    a_in = (az_a >= guard) & (az_a <= span - guard)
    a_out = (az_a >= span + guard) & (az_a <= 2.0 * math.pi - guard)
    b_in = (az_b >= guard) & (az_b <= span - guard)
    b_out = (az_b >= span + guard) & (az_b <= 2.0 * math.pi - guard)

    n_s0 = int(a_out.sum().item()) + int(b_in.sum().item())
    n_s1 = int(b_out.sum().item()) + int(a_in.sum().item())
    if n_s0 < 16 or n_s1 < 16:
        return None

    def _build_scene(
        keep_first: torch.Tensor,
        src_first: Dict[str, Any],
        fid_first: int,
        keep_second: torch.Tensor,
        src_second: Dict[str, Any],
        fid_second: int,
    ) -> Dict[str, Any]:
        n1 = int(keep_first.sum().item())
        n2 = int(keep_second.sum().item())
        scene: Dict[str, Any] = {
            "orig_frame_local": torch.cat((
                torch.full((n1,), fid_first, dtype=torch.long),
                torch.full((n2,), fid_second, dtype=torch.long),
            ), dim=0),
        }
        for pk in point_keys:
            if pk == "grid_coord":
                continue
            scene[pk] = torch.cat((src_first[pk][keep_first], src_second[pk][keep_second]), dim=0)
        # Recompute unified non-negative 5cm grid_coord in the harmonized 3D scene
        g_raw = torch.floor((scene["coord"].float() - float(-51.2)) / 0.05).to(torch.int32)
        scene["grid_coord"] = g_raw - g_raw.min(dim=0, keepdim=True).values
        return scene

    s0 = _build_scene(a_out, item_a, 0, b_in, item_b, 1)
    s1 = _build_scene(b_out, item_b, 1, a_in, item_a, 0)
    return s0, s1


def fast_mix3d_collate_fn(
    batch: Sequence[Dict[str, Any]], *, mix_prob: float = 0.0, mix_mode: str = "mix3d"
) -> Dict[str, Any]:
    """Collate variable-size point frames & fixed-size camera tensors with Mix3D or Harmonized PieMix."""
    bsz = len(batch)
    point_cat_keys = (
        "coord", "sensor_coord", "grid_coord", "feat", "segment", "delta_t",
        "is_keyframe", "voxel_raw_count", "voxel_raw_centroid", "voxel_raw_std",
        "voxel_intensity_stats", "voxel_mixed_5cm", "image_coord", "image_mask",
        "clean_image_coord", "clean_image_mask", "camera_depth",
    )
    raw_cat_keys = (
        "raw_coord", "raw_sensor_dist", "raw_strength", "raw_segment",
        "raw_is_keyframe", "raw_multiclass_1m", "raw_clean_mask",
    )

    use_piemix = (
        str(mix_mode) == "pie_sync"
        and bsz >= 2
        and float(mix_prob) > 0.0
        and float(batch[0].get("mix_draw", 0.5)) < float(mix_prob)
        # Only run PieMix in training when raw validation arrays aren't needed (or placeholder raw_coord len==1)
        and all(int(item["raw_coord"].shape[0]) <= 1 for item in batch)
    )

    if use_piemix:
        scenes_pts: List[Dict[str, torch.Tensor]] = []
        orig_parts: List[torch.Tensor] = []
        idx = 0
        while idx < bsz:
            if idx + 1 < bsz:
                paired = _apply_harmonized_piemix_pair(batch[idx], batch[idx + 1], point_cat_keys)
                if paired is not None:
                    s0, s1 = paired
                    orig_parts.append(s0.pop("orig_frame_local") + idx)
                    scenes_pts.append(s0)
                    orig_parts.append(s1.pop("orig_frame_local") + idx)
                    scenes_pts.append(s1)
                    idx += 2
                    continue
            # Unpaired / fallback single scene
            single = {pk: batch[idx][pk] for pk in point_cat_keys}
            orig_parts.append(torch.full((int(single["coord"].shape[0]),), idx, dtype=torch.long))
            scenes_pts.append(single)
            idx += 1

        vox_counts = [int(s["coord"].shape[0]) for s in scenes_pts]
        raw_counts = [int(item["raw_coord"].shape[0]) for item in batch]
        offset = torch.cumsum(torch.tensor(vox_counts, dtype=torch.long), dim=0)
        raw_offset = torch.cumsum(torch.tensor(raw_counts, dtype=torch.long), dim=0)
        orig_frame_id = torch.cat(orig_parts, dim=0)
        raw_frame_id = torch.repeat_interleave(
            torch.arange(bsz, dtype=torch.long), torch.tensor(raw_counts, dtype=torch.long)
        )
        raw_to_voxel = torch.zeros((int(sum(raw_counts)),), dtype=torch.long)
        out: Dict[str, Any] = {
            "names": [item["name"] for item in batch],
            "scene_ids": torch.tensor([item["scene_id"] for item in batch], dtype=torch.long),
            "env_tags": torch.tensor([item["env_tag"] for item in batch], dtype=torch.long),
            "offset": offset,
            "unmix3d_offset": offset.clone(),
            "orig_frame_id": orig_frame_id,
            "raw_offset": raw_offset,
            "raw_frame_id": raw_frame_id,
            "raw_to_voxel": raw_to_voxel,
            "K_scaled": torch.stack([item["K_scaled"] for item in batch], dim=0),
            "cam_to_augmented": torch.stack([item["cam_to_augmented"] for item in batch]),
            "cam_alive": torch.stack([item["cam_alive"] for item in batch], dim=0),
            "cam_healthy_gt": torch.stack([item["cam_healthy_gt"] for item in batch], dim=0),
            "mix_mode_applied": "pie_sync",
        }
        for k in point_cat_keys:
            out[k] = torch.cat([s[k] for s in scenes_pts], dim=0)
        for k in raw_cat_keys:
            out[k] = torch.cat([item[k] for item in batch], dim=0)
        if "teacher_rgb" in batch[0]:
            for key in ("teacher_rgb", "teacher_vitality"):
                out[key] = torch.stack([item[key] for item in batch])
        if "image_u8" in batch[0]:
            out["image_u8"] = torch.stack([item["image_u8"] for item in batch], dim=0)
            out["image_vitality"] = torch.stack([item["image_vitality"] for item in batch], dim=0)
        elif "image" in batch[0]:
            out["image"] = torch.stack([item["image"] for item in batch], dim=0)
            out["image_vitality"] = torch.stack([item["image_vitality"] for item in batch], dim=0)
        if "sam2_region_map" in batch[0]:
            out["sam2_region_map"] = torch.stack([item["sam2_region_map"] for item in batch], dim=0)
            out["sam2_conf_map"] = torch.stack([item["sam2_conf_map"] for item in batch], dim=0)
        return out

    vox_counts = [int(item["coord"].shape[0]) for item in batch]
    raw_counts = [int(item["raw_coord"].shape[0]) for item in batch]

    offset = torch.cumsum(torch.tensor(vox_counts, dtype=torch.long), dim=0)
    raw_offset = torch.cumsum(torch.tensor(raw_counts, dtype=torch.long), dim=0)

    orig_frame_id = torch.repeat_interleave(
        torch.arange(bsz, dtype=torch.long),
        torch.tensor(vox_counts, dtype=torch.long),
    )
    raw_frame_id = torch.repeat_interleave(
        torch.arange(bsz, dtype=torch.long),
        torch.tensor(raw_counts, dtype=torch.long),
    )

    # Offset `raw_to_voxel` globally across batch so raw_logits = voxel_logits[raw_to_voxel] works in O(1)!
    vox_starts = torch.cat((torch.zeros(1, dtype=torch.long), offset[:-1]))
    raw_to_voxel_parts = [
        item["raw_to_voxel"] + vox_starts[i] for i, item in enumerate(batch)
    ]

    out: Dict[str, Any] = {
        "names": [item["name"] for item in batch],
        "scene_ids": torch.tensor([item["scene_id"] for item in batch], dtype=torch.long),
        "env_tags": torch.tensor([item["env_tag"] for item in batch], dtype=torch.long),
        "offset": offset,
        "unmix3d_offset": offset.clone(),
        "orig_frame_id": orig_frame_id,
        "raw_offset": raw_offset,
        "raw_frame_id": raw_frame_id,
        "raw_to_voxel": torch.cat(raw_to_voxel_parts, dim=0),
        "K_scaled": torch.stack([item["K_scaled"] for item in batch], dim=0),
        "cam_to_augmented": torch.stack([item["cam_to_augmented"] for item in batch]),
        "cam_alive": torch.stack([item["cam_alive"] for item in batch], dim=0),
        "cam_healthy_gt": torch.stack([item["cam_healthy_gt"] for item in batch], dim=0),
    }

    for k in point_cat_keys:
        out[k] = torch.cat([item[k] for item in batch], dim=0)
    for k in raw_cat_keys:
        out[k] = torch.cat([item[k] for item in batch], dim=0)

    if "teacher_rgb" in batch[0]:
        for key in ("teacher_rgb", "teacher_vitality"):
            out[key] = torch.stack([item[key] for item in batch])
    if "image_u8" in batch[0]:
        out["image_u8"] = torch.stack([item["image_u8"] for item in batch], dim=0)
        out["image_vitality"] = torch.stack([item["image_vitality"] for item in batch], dim=0)
    elif "image" in batch[0]:
        out["image"] = torch.stack([item["image"] for item in batch], dim=0)
        out["image_vitality"] = torch.stack([item["image_vitality"] for item in batch], dim=0)
    if "sam2_region_map" in batch[0]:
        out["sam2_region_map"] = torch.stack([item["sam2_region_map"] for item in batch], dim=0)
        out["sam2_conf_map"] = torch.stack([item["sam2_conf_map"] for item in batch], dim=0)

    # Mix3D merges adjacent frame pairs' 3D spatial neighborhoods while `orig_frame_id` & `unmix3d_offset`
    # keep every point strictly bound to its own frame's 6 cameras and SAM2 contours!
    if bsz >= 2 and mix_prob > 0.0 and batch[0].get("mix_draw", 0.5) < float(mix_prob):
        merged = offset[1::2]
        if bsz % 2 == 1:
            merged = torch.cat((merged, offset[-1:]))
        out["offset"] = merged
        # Re-normalize grid_coord min per merged Mix3D scene
        g = out["grid_coord"].clone()
        start = 0
        for end in out["offset"].tolist():
            if end > start:
                g[start:end] = g[start:end] - g[start:end].min(dim=0, keepdim=True).values
            start = end
        out["grid_coord"] = g

    return out


def _worker_init(worker_id: int) -> None:
    torch.set_num_threads(1)
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass


def build_gpu0_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    *,
    batch_size: int = 12,
    val_batch_size: int = 2,
    mix_prob: float = 0.8,
    mix_mode: str = "mix3d",
    train_workers: Optional[int] = None,
    val_workers: Optional[int] = None,
    prefetch_factor: int = 4,
    seed: int = 24549500,
) -> Tuple[DataLoader, DataLoader]:
    """Build high-throughput single-GPU DataLoaders eliminating I/O starvation & validation stalls."""
    cpu_cnt = os.cpu_count() or 8
    nw_train = int(train_workers if train_workers is not None else min(16, max(4, cpu_cnt - 2)))
    nw_val = int(val_workers if val_workers is not None else min(8, max(2, cpu_cnt // 2)))
    if os.name == "posix" and os.path.isdir("/dev/shm"):
        # Full image batches and 10-sweep tensors can exhaust small container /dev/shm.
        # Compute accurate per-frame IPC footprint (uint8 image IPC cuts image size by 4x!)
        # without double-dividing `prefetch_factor` down to 1!
        stat = os.statvfs("/dev/shm")
        usable_mb = int(stat.f_bavail * stat.f_frsize // (1024 ** 2)) * 75 // 100
        keep_raw = bool(getattr(train_dataset, "keep_raw_in_train", True))
        per_frame = 7 if keep_raw else 3
        if getattr(train_dataset, "with_images", True):
            ih, iw = getattr(train_dataset, "image_hw", (378, 672))
            bytes_per_px = 1 if getattr(train_dataset, "ipc_uint8_images", False) else 4
            img_mb = max(2, int(math.ceil(6 * 3 * ih * iw * bytes_per_px / (1024.0 ** 2)))) + 1
            per_frame += img_mb
        per_frame += 8 * (getattr(train_dataset, "num_sweeps", 1) - 1)
        total_train_batch_slots = max(2, usable_mb // max(1, batch_size * per_frame))
        # Ensure each active worker gets at least 2 prefetched batches before capping workers
        nw_train = min(nw_train, max(1, total_train_batch_slots // 2))
        prefetch_factor = max(2, min(int(prefetch_factor), total_train_batch_slots // max(1, nw_train)))
        val_per_frame = per_frame + (4 if not keep_raw else 0)
        total_val_batch_slots = max(2, usable_mb // max(1, val_batch_size * val_per_frame))
        nw_val = min(nw_val, max(1, total_val_batch_slots // 2))
    if os.name == "nt":
        # Safe local Windows execution
        mp_ctx = None
    else:
        # `forkserver` on Linux avoids CUDA fork deadlocks while having much lower IPC overhead than `spawn`
        try:
            mp_ctx = mp.get_context("forkserver")
        except ValueError:
            mp_ctx = mp.get_context("spawn")

    gen = torch.Generator().manual_seed(int(seed) + 503)
    train_collate = functools.partial(fast_mix3d_collate_fn, mix_prob=float(mix_prob), mix_mode=str(mix_mode))
    val_collate = functools.partial(fast_mix3d_collate_fn, mix_prob=0.0, mix_mode="none")

    train_kw: Dict[str, Any] = {
        "dataset": train_dataset,
        "batch_size": int(batch_size),
        "shuffle": True,
        "drop_last": True,
        "num_workers": nw_train,
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": train_collate,
        "generator": gen,
    }
    if nw_train > 0:
        train_kw.update(
            persistent_workers=True,
            prefetch_factor=int(prefetch_factor),
            worker_init_fn=_worker_init,
            multiprocessing_context=mp_ctx,
        )

    val_kw: Dict[str, Any] = {
        "dataset": val_dataset,
        "batch_size": int(val_batch_size),
        "shuffle": False,
        "drop_last": False,
        "num_workers": nw_val,
        "pin_memory": torch.cuda.is_available(),
        "collate_fn": val_collate,
    }
    if nw_val > 0:
        val_kw.update(
            persistent_workers=True,
            prefetch_factor=max(2, int(prefetch_factor) // 2),
            worker_init_fn=_worker_init,
            multiprocessing_context=mp_ctx,
        )

    # Decouple the sampler's epoch seed from persistent workers' startup draws.
    train_loader = DataLoader(**train_kw)
    train_loader.sampler.generator = torch.Generator().manual_seed(int(seed) + 503)
    return train_loader, DataLoader(**val_kw)


def make_synthetic_batch(
    *,
    batch_size: int = 2,
    raw_points_per_frame: int = 240,
    with_images: bool = True,
    image_hw: Tuple[int, int] = (84, 140),
    patch_size: int = 14,
    with_sam2: bool = True,
    with_sweeps: bool = False,
    mix_prob: float = 0.0,
    seed: int = 20261227,
) -> Dict[str, Any]:
    """Build a realistic multi-frame batch for CPU/GPU `--self-check` and automated tests."""
    rng = np.random.default_rng(int(seed))
    th, tw = int(image_hw[0]), int(image_hw[1])
    ht, wt = th // patch_size, tw // patch_size
    v_count = len(RING_CAMERAS)

    samples: List[Dict[str, Any]] = []
    for b in range(batch_size):
        n_raw = raw_points_per_frame + b * 16
        coord = rng.uniform(-35.0, 35.0, size=(n_raw, 3)).astype(np.float32)
        coord[:, 2] = rng.uniform(-2.0, 3.0, size=(n_raw,)).astype(np.float32)
        strength = rng.uniform(0.0, 1.0, size=(n_raw, 1)).astype(np.float32)
        seg = rng.integers(0, NUM_CLASSES, size=(n_raw,), dtype=np.int64)
        seg[:4] = -1  # verify ignore_index handling

        if with_sweeps:
            is_kf = np.zeros((n_raw,), dtype=np.bool_)
            is_kf[: n_raw // 2] = True
            seg[~is_kf] = -1
            dt = np.where(is_kf, rng.uniform(-0.02, 0.02, size=(n_raw,)), rng.uniform(0.06, 0.45, size=(n_raw,))).astype(np.float32)[:, None]
        else:
            is_kf = np.ones((n_raw,), dtype=np.bool_)
            dt = np.zeros((n_raw, 1), dtype=np.float32)

        vox = _voxelize_5cm_preserve_raw(coord, strength, seg, base_grid=0.05, deterministic=True)
        rep = vox["rep_idx"]

        uv = rng.uniform(0.0, 1.0, size=(n_raw, v_count, 2)).astype(np.float32)
        uv[..., 0] *= float(tw - 1)
        uv[..., 1] *= float(th - 1)
        # Keep ~75% visible across cameras, ~25% 6-cam blind zone, ~8% multi-cam overlap
        mask = np.zeros((n_raw, v_count), dtype=np.bool_)
        vis_pts = rng.random(n_raw) < 0.76
        primary_cam = rng.integers(0, v_count, size=(n_raw,))
        mask[np.arange(n_raw)[vis_pts], primary_cam[vis_pts]] = True
        overlap_pts = vis_pts & (rng.random(n_raw) < 0.12)
        mask[np.arange(n_raw)[overlap_pts], (primary_cam[overlap_pts] + 1) % v_count] = True
        depth = np.linalg.norm(coord, axis=-1, keepdims=True).repeat(v_count, axis=1).astype(np.float32) + 1.5

        K = np.repeat(np.eye(3, dtype=np.float32)[None, ...], v_count, axis=0)
        K[:, 0, 0] = 520.0 * (tw / 672.0)
        K[:, 1, 1] = 520.0 * (th / 378.0)
        K[:, 0, 2] = tw * 0.5
        K[:, 1, 2] = th * 0.5

        item: Dict[str, Any] = {
            "name": f"synth_{b:04d}",
            "scene_id": b % 3,
            "env_tag": b % 3,
            "coord": torch.from_numpy(coord[rep]),
            "sensor_coord": torch.from_numpy(coord[rep]),
            "grid_coord": torch.from_numpy(vox["grid_coord"].astype(np.int32)),
            "feat": torch.from_numpy(np.concatenate((coord[rep], strength[rep]), axis=-1)),
            "segment": torch.from_numpy(seg[rep]),
            "delta_t": torch.from_numpy(dt[rep]),
            "is_keyframe": torch.from_numpy(is_kf[rep]),
            "voxel_raw_count": torch.from_numpy(vox["voxel_raw_count"]),
            "voxel_raw_centroid": torch.from_numpy(vox["voxel_raw_centroid"]),
            "voxel_raw_std": torch.from_numpy(vox["voxel_raw_std"]),
            "voxel_intensity_stats": torch.from_numpy(vox["voxel_intensity_stats"]),
            "voxel_mixed_5cm": torch.from_numpy(vox["voxel_mixed_5cm"]),
            "image_coord": torch.from_numpy(uv[rep]),
            "image_mask": torch.from_numpy(mask[rep]),
            "clean_image_coord": torch.from_numpy(uv[rep]),
            "clean_image_mask": torch.from_numpy(mask[rep]),
            "camera_depth": torch.from_numpy(depth[rep]),
            "K_scaled": torch.from_numpy(K),
            "cam_to_augmented": torch.eye(4).repeat(v_count, 1, 1),
            "cam_alive": torch.ones((v_count,), dtype=torch.bool),
            "cam_healthy_gt": torch.ones((v_count,), dtype=torch.float32),
            "raw_coord": torch.from_numpy(coord),
            "raw_sensor_dist": torch.from_numpy(np.linalg.norm(coord, axis=-1).astype(np.float32)),
            "raw_strength": torch.from_numpy(strength),
            "raw_segment": torch.from_numpy(seg),
            "raw_to_voxel": torch.from_numpy(vox["raw_to_voxel"]),
            "raw_is_keyframe": torch.from_numpy(is_kf),
            "raw_multiclass_1m": torch.from_numpy(rng.random(n_raw) < 0.25),
            "raw_clean_mask": torch.from_numpy(mask),
        }
        if with_images:
            item["image"] = torch.from_numpy(rng.standard_normal((v_count, 3, th, tw)).astype(np.float32))
            item["image_vitality"] = torch.from_numpy(rng.uniform(0.2, 0.9, size=(v_count, 4, ht, wt)).astype(np.float32))
        if with_sam2:
            reg = rng.integers(1, 12, size=(v_count, ht, wt), dtype=np.int32)
            conf = rng.uniform(0.6, 0.98, size=(v_count, ht, wt)).astype(np.float32)
            item["sam2_region_map"] = torch.from_numpy(reg)
            item["sam2_conf_map"] = torch.from_numpy(conf)
        samples.append(item)

    return fast_mix3d_collate_fn(samples, mix_prob=mix_prob)
