"""帧遍历、每帧每轮抽相机、原标定/扰动采样、分层取点、张量化（§5.2「数据与监督」）。

固定设置（两方法**共用**，见 ``paths.py`` 常量与 ``configs/matching_40ep.json``）：

* 帧：nuScenes **官方 train / val** info 索引，不混 SemanticKITTI；
* 每帧每轮**均匀抽一台相机**（``training_episode``，由 ``(seed, epoch, frame)`` 唯一决定）；
* 以 **20%** 概率用原标定，其余在**相机系 y 轴 ±4°、x 轴 ±0.30 m** 内连续采样；
* 每帧取至多 **2,048 个按距离分层的点**（固定规则，见 :func:`stratified_indices`）。

**输入与目标在结构上分开**：``sample["inputs"]`` 只有失准投影、点云与 RGB；
``sample["targets"]`` 是名义（未扰动）投影给出的训练目标与事后误差，
模型 ``forward`` 的签名里没有 targets（:mod:`smoke` 会断言），网络读不到。

几何复用（不重写）
    * 名义相机系点：``pointcloud_lab.proposal_data.camera_geometry``（``clean`` 条件、
      ``calibration=True`` → ``lab_camera_xyz``）；
    * 内参缩放与扰动/投影：``geometry_calibration/projection.py`` 的
      ``scaled_cameras`` / ``perturb`` / ``project``（与库内 ``yaw_p3`` / ``tx_020`` 逐值一致，
      由 ``geometry_calibration/smoke.py`` 核对）；
    * 点云读取：``pointcloud_lab.sensor_profile.NUSCENES.read_points``（5 列，第 5 列线号）；
    * 路径：``pointcloud_lab.common.resolve_raw`` / ``load_infos`` / ``select_infos``。

俯仰（pitch）**只在评测泛化里出现**，训练不采样；它由 :func:`pitch_matrix` 在
``projection.perturb`` 之后复合，``pitch=0`` 时与库内口径逐位相同（smoke 核对）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
import torch

import paths as pathmod
from pointcloud_lab.common import load_infos, resolve_raw, select_infos
from pointcloud_lab.proposal_data import camera_geometry
from pointcloud_lab.sensor_profile import NUSCENES

INPUT_TENSOR_KEYS = ("q_obs", "uv_obs", "radius", "band", "intensity")
TARGET_TENSOR_KEYS = ("q_nom", "uv_ref", "target_offset", "target_coord")
MASK_KEYS = ("ref_valid", "obs_valid")


# ---------------------------------------------------------------- 确定性随机流
def sample_seed(*parts):
    """整数确定性混合（与 ``experiments/image/_rgb_base/pipeline.sample_seed`` 同一 LCG）。

    ``tag`` 用来把「抽相机/抽扰动」与「抽点」分成两条互不干扰的流：两条流都由
    ``(seed, epoch, frame)`` 唯一决定，因此两方法、两次运行拿到的都是同一批点与同分布扰动。
    """
    value = 0xA511E9B3
    for part in parts:
        value = (value * 1664525 + int(part) + 1013904223) & 0xFFFFFFFF
    return value


# ---------------------------------------------------------------- 条件 / 轮次抽样
@dataclass(frozen=True)
class Episode:
    """一帧在这一轮（或这次评测）的几何条件。"""

    camera: str
    yaw_deg: float
    tx_m: float
    pitch_deg: float
    condition: str

    def describe(self):
        return {"camera": self.camera, "yaw_deg": self.yaw_deg, "tx_m": self.tx_m,
                "pitch_deg": self.pitch_deg, "condition": self.condition}


def training_episode(seed, epoch, index):
    """训练：均匀抽一台相机；20% 原标定，其余 y 轴 ±4°、x 轴 ±0.30 m 连续采样。"""
    rng = np.random.default_rng(sample_seed(seed, epoch, index, 1))
    cameras = pathmod.RING
    camera = cameras[int(rng.integers(len(cameras)))]
    if float(rng.random()) < pathmod.CLEAN_PROBABILITY:
        return Episode(camera, 0.0, 0.0, 0.0, "clean")
    yaw = float(rng.uniform(-pathmod.YAW_MAX_DEG, pathmod.YAW_MAX_DEG))
    tx = float(rng.uniform(-pathmod.TX_MAX_M, pathmod.TX_MAX_M))
    return Episode(camera, yaw, tx, 0.0, "sampled")


def evaluation_episode(index, conditions=None):
    """验证/评测：相机按帧号轮换六路，条件按帧号平衡分配（两者都只看帧号）。"""
    conditions = tuple(conditions or pathmod.VALIDATION_CONDITIONS)
    condition = conditions[int(index) % len(conditions)]
    camera = pathmod.RING[int(index) % len(pathmod.RING)]
    yaw, tx, pitch = pathmod.CONDITION_VALUES[condition]
    return Episode(camera, float(yaw), float(tx), float(pitch), condition)


def condition_counts(frames, conditions=None):
    """帧号分配下的条件计数（smoke 核对「七种条件平衡分配」）。"""
    conditions = tuple(conditions or pathmod.VALIDATION_CONDITIONS)
    return {name: sum(1 for index in range(frames) if index % len(conditions) == position)
            for position, name in enumerate(conditions)}


# ---------------------------------------------------------------- 扰动（复用库口径）
def pitch_matrix(degrees):
    """绕相机 x 轴的俯仰旋转（与 ``projection.yaw_matrix`` 同一行向量约定 ``q @ R.T``）。"""
    angle = np.deg2rad(float(degrees))
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]])


def perturb_points(camera_xyz, yaw_deg, tx_m, pitch_deg=0.0):
    """相机系点 → 失准相机系点。偏航/横移交给 ``projection.perturb``，俯仰再复合一次。"""
    projection = pathmod.projection_module()
    moved = projection.perturb(np.asarray(camera_xyz, np.float64), yaw_deg, tx_m)
    if abs(float(pitch_deg)) > 0.0:
        moved = np.asarray(moved, np.float64) @ pitch_matrix(pitch_deg).T
    return np.asarray(moved, np.float64)


def perturbation_pose(yaw_deg, tx_m, pitch_deg=0.0):
    """(yaw, tx, pitch) → **行向量**仿射 ``q_obs = q_nom @ M + c``。"""
    projection = pathmod.projection_module()
    rotation = projection.yaw_matrix(yaw_deg).T @ pitch_matrix(pitch_deg).T
    offset = np.array([float(tx_m), 0.0, 0.0]) @ pitch_matrix(pitch_deg).T
    return rotation, offset


def true_correction(yaw_deg, tx_m, pitch_deg=0.0):
    """**列向量**口径的真值修正 ``q_nom ≈ R q_obs + t``（只用于事后误差，不进网络）。

    ``q_obs = q_nom M + c`` ⇔ ``X_obs = Mᵀ X_nom + c``，故 ``R = M⁻ᵀ``、``t = −R c``。
    """
    matrix, offset = perturbation_pose(yaw_deg, tx_m, pitch_deg)
    rotation = np.linalg.inv(matrix.T)
    return rotation, -rotation @ offset


# ---------------------------------------------------------------- 分层取点（固定规则）
def band_of(radius):
    """距离档：``[0,20) / [20,40) / [40,∞) m``；恰好 20、40 m 归更高一档（§10.3 口径）。"""
    edges = np.asarray(pathmod.DISTANCE_EDGES[1:], np.float64)
    return np.clip(np.searchsorted(edges, np.asarray(radius, np.float64), side="right"),
                   0, len(pathmod.BAND_NAMES) - 1)


def band_caps(max_points=None):
    """三档均衡配额（余数给前面的档），各档不足时**不从别档补**（固定规则）。"""
    total = int(pathmod.MAX_POINTS if max_points is None else max_points)
    base, extra = divmod(total, len(pathmod.BAND_NAMES))
    return tuple(base + (1 if position < extra else 0)
                 for position in range(len(pathmod.BAND_NAMES)))


def stratified_indices(rng, radius, max_points=None):
    """按距离分层的确定性取点：返回**升序**点号（顺序稳定，便于两方法逐点对齐）。"""
    radius = np.asarray(radius, np.float64)
    bands = band_of(radius)
    chosen = []
    for position, cap in enumerate(band_caps(max_points)):
        members = np.flatnonzero(bands == position)
        if not len(members):
            continue
        if len(members) > cap:
            picked = np.sort(rng.choice(len(members), size=int(cap), replace=False))
            members = members[picked]
        chosen.append(members.astype(np.int64))
    if not chosen:
        return np.empty(0, np.int64)
    return np.sort(np.concatenate(chosen))


# ---------------------------------------------------------------- 候选网格（方法 A 的几何）
def candidate_offsets():
    """3×7 候选的像素偏移 ``(21, 2)``：列间隔 14 px，行间隔 14 px，中心对称。"""
    rows = int(pathmod.CANDIDATE_ROWS)
    columns = int(pathmod.CANDIDATE_COLUMNS)
    stride = float(pathmod.CANDIDATE_STRIDE_PX)
    horizontal = (np.arange(columns) - (columns - 1) / 2.0) * stride
    vertical = (np.arange(rows) - (rows - 1) / 2.0) * stride
    grid = np.stack(np.meshgrid(horizontal, vertical, indexing="xy"), axis=-1)
    return grid.reshape(-1, 2).astype(np.float32)


def search_window():
    """(横向半窗, 纵向半窗) 像素：候选最外圈 + 细偏移上限。"""
    horizontal = (pathmod.CANDIDATE_COLUMNS - 1) / 2.0 * pathmod.CANDIDATE_STRIDE_PX
    vertical = (pathmod.CANDIDATE_ROWS - 1) / 2.0 * pathmod.CANDIDATE_STRIDE_PX
    return (horizontal + pathmod.FINE_RANGE_PX, vertical + pathmod.FINE_RANGE_PX)


# ---------------------------------------------------------------- 图像与几何张量
def normalize_image(array):
    """uint8 HxWx3 → float32 3xHxW（ImageNet 均值方差，与 DINOv2 输入口径一致）。"""
    data = np.asarray(array, np.float32) / 255.0
    mean = np.asarray(pathmod.IMAGENET_MEAN, np.float32)
    std = np.asarray(pathmod.IMAGENET_STD, np.float32)
    return torch.from_numpy(np.ascontiguousarray(((data - mean) / std).transpose(2, 0, 1)))


def color_jitter(array, factors):
    """亮度 → 对比度 → 饱和度 → 色调（幅度与顺序同 §4.1 的 ImageColorJitter）。

    §5.2 只允许颜色扰动，因此**没有**翻转/裁剪/几何增强：像素坐标与监督严格同步。
    """
    data = np.asarray(array, np.float32)
    if factors["brightness"]:
        data = data * (1.0 + factors["brightness"])
    if factors["contrast"]:
        mean = data.mean(axis=(0, 1), keepdims=True)
        data = (data - mean) * (1.0 + factors["contrast"]) + mean
    if factors["saturation"]:
        gray = data @ np.array([0.299, 0.587, 0.114], np.float32)
        data = gray[..., None] + (data - gray[..., None]) * (1.0 + factors["saturation"])
    data = np.clip(data, 0.0, 255.0).round().astype(np.uint8)
    if factors["hue"]:
        hsv = np.asarray(Image.fromarray(data).convert("HSV"), np.int16)
        hsv[..., 0] = (hsv[..., 0] + int(round(factors["hue"] * 255.0))) % 256
        data = np.asarray(Image.fromarray(hsv.astype(np.uint8), mode="HSV").convert("RGB"),
                          dtype=np.uint8)
    return data


def jitter_factors(rng):
    return {"brightness": float(rng.uniform(-pathmod.AUGMENTATION["brightness"],
                                            pathmod.AUGMENTATION["brightness"])),
            "contrast": float(rng.uniform(-pathmod.AUGMENTATION["contrast"],
                                           pathmod.AUGMENTATION["contrast"])),
            "saturation": float(rng.uniform(-pathmod.AUGMENTATION["saturation"],
                                             pathmod.AUGMENTATION["saturation"])),
            "hue": float(rng.uniform(-pathmod.AUGMENTATION["hue"],
                                     pathmod.AUGMENTATION["hue"]))}


def rasterize(uv, depth, intensity, inside, input_hw=None):
    """失准投影的稀疏栅格 → 3×H×W 张量（深度/80 m、强度/255、有效掩码）。

    同一像素多点时保留**最近**的点（先写远点、后写近点），与视觉上「看得见的那一层」一致。
    """
    input_hw = tuple(input_hw or pathmod.INPUT_HW)
    height, width = int(input_hw[0]), int(input_hw[1])
    depth_image = np.zeros((height, width), np.float32)
    intensity_image = np.zeros((height, width), np.float32)
    mask_image = np.zeros((height, width), np.float32)
    keep = np.asarray(inside, bool) & np.isfinite(np.asarray(uv)).all(1) \
        & (np.asarray(depth) > 0)
    if keep.any():
        u = np.clip(np.floor(np.asarray(uv)[keep, 0]).astype(np.int64), 0, width - 1)
        v = np.clip(np.floor(np.asarray(uv)[keep, 1]).astype(np.int64), 0, height - 1)
        flat = v * width + u
        values = np.asarray(depth, np.float64)[keep]
        order = np.argsort(-values, kind="stable")          # 远的先写，近的覆盖
        flat, values = flat[order], values[order]
        strength = np.asarray(intensity, np.float64)[keep][order]
        depth_image.reshape(-1)[flat] = np.clip(values / pathmod.DEPTH_SCALE_M, 0.0, 1.0)
        intensity_image.reshape(-1)[flat] = np.clip(strength / 255.0, 0.0, 1.0)
        mask_image.reshape(-1)[flat] = 1.0
    return torch.from_numpy(np.stack((depth_image, intensity_image, mask_image)))


def read_image(paths_values, camera, input_hw=None):
    """读一台相机的原图 → (网络尺寸 uint8 HxWx3, 原生 (H, W))。"""
    input_hw = tuple(input_hw or pathmod.INPUT_HW)
    path = resolve_raw(paths_values["data_root"], camera["data_path"])
    with Image.open(path) as photo:
        native_hw = (int(photo.height), int(photo.width))
        array = np.asarray(photo.convert("RGB").resize((int(input_hw[1]), int(input_hw[0])),
                                                      Image.Resampling.BILINEAR), dtype=np.uint8)
    if array.shape != (int(input_hw[0]), int(input_hw[1]), 3):
        raise ValueError(f"读到的图像形状 {array.shape} != 期望的 {input_hw} 三通道")
    return array, native_hw


def read_points(paths_values, info):
    """读一帧原始点云 5 列：XYZ + 强度(0..255) + 线号（不读标签，本任务不用语义）。"""
    points = NUSCENES.read_points(resolve_raw(paths_values["data_root"], info["lidar_path"]))
    return np.asarray(points, np.float64)


def nominal_camera_geometry(xyz, camera, native_hw, input_hw=None):
    """名义（未扰动）标定：相机系点 ``q_nom`` 与**网络输入尺寸**的内参 ``K``。

    ``q_nom`` 直接取库内 ``camera_geometry(..., calibration=True)`` 的 ``lab_camera_xyz``；
    ``K`` 由 ``projection.scaled_cameras`` 按 ``K[0] *= W_net/W_native``、``K[1] *= H_net/H_native``
    缩放（与 ``prepare_frame`` 同一口径）。
    """
    input_hw = tuple(input_hw or pathmod.INPUT_HW)
    geometry = camera_geometry(np.asarray(xyz, np.float64), {"CAMERA": dict(camera)},
                               (int(native_hw[0]), int(native_hw[1])), "clean", calibration=True)
    q_nom = np.asarray(geometry["lab_camera_xyz"], np.float64)[:, 0]
    projection = pathmod.projection_module()
    scaled = projection.scaled_cameras({"CAMERA": dict(camera)},
                                       [np.asarray(native_hw, np.float64)], input_hw)
    intrinsics = np.asarray(scaled["CAMERA"]["camera_intrinsics"], np.float64)
    return q_nom, intrinsics


def project(points, intrinsics, input_hw=None):
    """相机系点 → (像素, 深度, 是否在图内)；直接调用复用模块，不重写投影。"""
    projection = pathmod.projection_module()
    uv, depth, inside = projection.project(np.asarray(points, np.float64),
                                           np.asarray(intrinsics, np.float64),
                                           tuple(input_hw or pathmod.INPUT_HW))
    return np.asarray(uv, np.float64), np.asarray(depth, np.float64), np.asarray(inside, bool)


# ---------------------------------------------------------------- 一帧 → 一个样本
def build_sample(xyz, intensity, image, native_hw, camera, index, seed, epoch, episode,
                 input_hw=None):
    """把一帧原始点云与一张图变成「输入 / 目标 / 元信息」三段式样本。"""
    input_hw = tuple(input_hw or pathmod.INPUT_HW)
    radius = np.linalg.norm(np.asarray(xyz, np.float64)[:, :3], axis=1)
    q_nom_all, intrinsics = nominal_camera_geometry(xyz, camera, native_hw, input_hw)
    uv_ref_all, depth_ref_all, inside_ref_all = project(q_nom_all, intrinsics, input_hw)

    point_rng = np.random.default_rng(sample_seed(seed if seed is not None else 0, epoch, index, 2))
    keep = stratified_indices(point_rng, radius)
    q_nom = q_nom_all[keep]
    uv_ref = uv_ref_all[keep]
    ref_valid = inside_ref_all[keep] & (depth_ref_all[keep] > 0)

    q_obs = perturb_points(q_nom, episode.yaw_deg, episode.tx_m, episode.pitch_deg)
    uv_obs, depth_obs, obs_valid = project(q_obs, intrinsics, input_hw)

    rotation, translation = true_correction(episode.yaw_deg, episode.tx_m, episode.pitch_deg)
    sample = {
        "inputs": {
            "image": normalize_image(image),
            "raster": rasterize(uv_obs, depth_obs, intensity[keep], obs_valid, input_hw),
            "intrinsics": torch.from_numpy(np.asarray(intrinsics, np.float32)),
            "uv_obs": torch.from_numpy(uv_obs.astype(np.float32)),
            "q_obs": torch.from_numpy(q_obs.astype(np.float32)),
            "radius": torch.from_numpy(radius[keep].astype(np.float32)),
            "band": torch.from_numpy(band_of(radius[keep]).astype(np.int64)),
            "intensity": torch.from_numpy(intensity[keep].astype(np.float32)),
            "obs_valid": torch.from_numpy(obs_valid),
        },
        "targets": {
            "q_nom": torch.from_numpy(q_nom.astype(np.float32)),
            "uv_ref": torch.from_numpy(uv_ref.astype(np.float32)),
            "ref_valid": torch.from_numpy(ref_valid),
            # 拒绝目标：失准投影落到图外的点（网络只看得到投影，看不到名义标定）
            "reject_target": torch.from_numpy((~obs_valid).astype(np.float32)),
            # 以下两项只做事后误差与自检，不进任何损失或网络
            "target_offset": torch.from_numpy((uv_ref - uv_obs).astype(np.float32)),
            "target_coord": torch.from_numpy((q_nom - q_obs).astype(np.float32)),
        },
        "meta": {
            "frame_index": int(index), "token": None,
            "condition": episode.condition, "camera": episode.camera,
            "yaw_deg": float(episode.yaw_deg), "tx_m": float(episode.tx_m),
            "pitch_deg": float(episode.pitch_deg), "points": int(len(keep)),
            "r_true": rotation, "t_true": translation,
            "native_hw": tuple(int(v) for v in native_hw),
            "search_window": search_window(),
        },
    }
    if sample["inputs"]["q_obs"].shape != sample["targets"]["q_nom"].shape:
        raise ValueError("失准点与名义点数量不一致")
    return sample


class PairDataset(torch.utils.data.Dataset):
    """一帧 = 一台相机、一次扰动、一组分层点（``__getitem__`` 收 ``(index, epoch)``）。"""

    def __init__(self, infos, paths_values, *, training, seed=None, conditions=None,
                 input_hw=None, augment=None):
        self.infos = list(infos)
        self.paths_values = paths_values
        self.training = bool(training)
        self.seed = int(pathmod.SEED if seed is None else seed)
        self.conditions = tuple(conditions or pathmod.VALIDATION_CONDITIONS)
        self.input_hw = tuple(input_hw or pathmod.INPUT_HW)
        self.augment = bool(training if augment is None else augment)

    def __len__(self):
        return len(self.infos)

    def episode(self, index, epoch=0):
        if self.training:
            return training_episode(self.seed, epoch, index)
        return evaluation_episode(index, self.conditions)

    def metas(self):
        """每帧的确定性条件元信息（不读图/点云；``evaluate`` 按条件分表用它分组）。"""
        rows = []
        for index in range(len(self.infos)):
            episode = self.episode(index)
            row = episode.describe()
            row.update(frame_index=index, search_window=search_window())
            rows.append(row)
        return rows

    def __getitem__(self, item):
        index, epoch = item if isinstance(item, tuple) else (item, 0)
        info = self.infos[int(index)]
        episode = self.episode(index, epoch)
        cameras = info.get("cams") or {}
        if episode.camera not in cameras:
            raise ValueError(f"第 {index} 帧没有相机 {episode.camera}（现有 {tuple(cameras)}）")
        image, native_hw = read_image(self.paths_values, cameras[episode.camera], self.input_hw)
        if self.augment:
            rng = np.random.default_rng(sample_seed(self.seed, epoch, index, 3))
            image = color_jitter(image, jitter_factors(rng))
        points = read_points(self.paths_values, info)
        sample = build_sample(points[:, :3], points[:, 3], image, native_hw,
                              cameras[episode.camera], index, self.seed, epoch, episode,
                              self.input_hw)
        sample["meta"]["token"] = str(info.get("lidar_token", ""))
        return sample


class EpochSampler(torch.utils.data.Sampler):
    """每轮一个确定性打乱（与训练 seed 绑定），并把 ``epoch`` 一起交给 ``__getitem__``。"""

    def __init__(self, count, seed, epoch=0):
        self.count, self.seed, self.epoch = int(count), int(seed), int(epoch)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.count

    def __iter__(self):
        generator = torch.Generator().manual_seed(sample_seed(self.seed, self.epoch, 991))
        order = torch.randperm(self.count, generator=generator).tolist()
        return iter([(index, self.epoch) for index in order])


def collate(samples):
    """变长点数补零成批：mask 标明有效位置，``count`` 给出每帧真实点数。"""
    batch = len(samples)
    counts = torch.tensor([int(sample["inputs"]["uv_obs"].shape[0]) for sample in samples],
                          dtype=torch.long)
    limit = int(counts.max()) if batch else 0

    def stack(block_name, key, width=1, dtype=torch.float32):
        shape = (batch, limit) if width == 1 else (batch, limit, width)
        block = torch.zeros(shape, dtype=dtype)
        for row, sample in enumerate(samples):
            block[row, :int(counts[row])] = sample[block_name][key]
        return block

    inputs = {"image": torch.stack([sample["inputs"]["image"] for sample in samples]),
              "raster": torch.stack([sample["inputs"]["raster"] for sample in samples]),
              "intrinsics": torch.stack([sample["inputs"]["intrinsics"] for sample in samples]),
              "obs_valid": stack("inputs", "obs_valid", dtype=torch.bool)}
    for key in INPUT_TENSOR_KEYS:
        width = 3 if key == "q_obs" else 2 if key == "uv_obs" else 1
        inputs[key] = stack("inputs", key, width,
                            torch.int64 if key == "band" else torch.float32)
    targets = {"ref_valid": stack("targets", "ref_valid", dtype=torch.bool)}
    for key in TARGET_TENSOR_KEYS + ("reject_target",):
        width = 1 if key == "reject_target" else 3 if key in {"q_nom", "target_coord"} else 2
        targets[key] = stack("targets", key, width)
    return {"inputs": inputs, "targets": targets, "count": counts,
            "meta": [sample["meta"] for sample in samples]}


def load_frame_infos(paths_values, split, limit=None):
    """读官方 train / val info 索引；``limit`` 只用于调试（必须显式 ``--allow-subset``）。"""
    key = "train_info" if split == "train" else "val_info"
    infos = load_infos(paths_values[key])
    if limit is not None:
        infos = select_infos(infos, limit=int(limit), seed=pathmod.SEED)
    return infos


def point_mask(count, limit=None):
    """变长批的点掩码：``count`` [B] → bool [B, L]（补零的 padding 不算点）。"""
    count = torch.as_tensor(count)
    limit = int(count.max()) if limit is None else int(limit)
    return torch.arange(limit).unsqueeze(0) < count.unsqueeze(1)
