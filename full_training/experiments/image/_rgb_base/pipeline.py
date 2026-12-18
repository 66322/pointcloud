"""数据集 / 增强 / 批处理 / RNG 隔离（只读单张 CAM_FRONT RGB + 离线稀疏目标）。

数据来源与复用
    * 帧索引：``paths.{train,val}_info``（DITR 的 nuScenes info pickle，list-of-frame-dicts）；
      读取复用 ``pointcloud_lab.common.load_infos`` / ``resolve_raw`` / ``select_infos``。
    * 原始点与官方 lidarseg 标注：``labels.read_frame_points``（``NUSCENES.read_points``）；
      点云**只用于生成稀疏监督**，既不进网络也不做任何三维增强。
    * 投影与冲突处理：``labels.frame_targets``。
    * 图像：``cams[CAM_FRONT]["data_path"]`` → ``resolve_raw`` → PIL RGB → BILINEAR 缩到 378×672。

增强（§4.1：亮度/对比度 0.4、饱和度 0.2、色调 0.1、水平翻转 0.5）
    顺序固定：亮度 → 对比度 → 饱和度 → 色调 → 水平翻转。前四项只改图像；翻转同时把标签点的
    连续横坐标 ``u -> (W-1) - u``，所以监督与像素严格同步（不做标签插值）。
    每帧的随机流由 ``default_rng(sample_seed(seed, epoch, index))`` 单独派生，与全局 RNG、
    与 ``DataLoader`` 的 worker 数无关；``isolated_seed`` 只用于模型初始化这类需要临时占全局流的地方。

损失口径（§4.1「仅有效监督像素 CE，每图先平均再按有效图平均，空图不产生监督」）
    :func:`pixel_ce` 逐像素 CE（``ignore_index=-1``），:func:`image_mean_ce` 先按图求均值、
    再在有有效像素的图上求均值；整批都没有有效像素时返回 ``None``（该批不产生监督、不更新）。
"""
import random
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import labels as labmod                                     # noqa: E402
import paths as pathmod                                     # noqa: E402
from pointcloud_lab.common import resolve_raw               # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)        # DINOv2 / timm 的归一化口径
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- RNG 隔离
def sample_seed(*parts):
    """只对整数做确定性混合；不对数据本身做哈希。"""
    value = 0xA511E9B3
    for part in parts:
        value = (value * 1664525 + int(part) + 1013904223) & 0xFFFFFFFF
    return value


@contextmanager
def isolated_seed(seed):
    """临时占用全局随机流，退出时完整恢复（模型初始化等一次性用途）。"""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch_state = torch.get_rng_state()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)


class EpochSampler:
    """每个 epoch 一个确定性打乱顺序（与训练 seed 绑定，中断续训可复现）。"""

    def __init__(self, dataset, epoch_value, seed):
        self.dataset, self.epoch_value, self.seed = dataset, epoch_value, seed

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        generator = torch.Generator().manual_seed(
            sample_seed(self.seed, self.epoch_value.value, 991))
        return iter(torch.randperm(len(self.dataset), generator=generator).tolist())


def initialize_worker(worker_id):
    torch.set_num_threads(1)


# ---------------------------------------------------------------- 图像与增强
def read_front_image(data_root, camera, input_hw):
    """读一张 CAM_FRONT 原图并缩放到网络输入；返回 (uint8 HxWx3, 原图 (h, w))。"""
    height, width = int(input_hw[0]), int(input_hw[1])
    path = resolve_raw(data_root, camera["data_path"])
    with Image.open(path) as photo:
        native_hw = (int(photo.height), int(photo.width))
        array = np.asarray(photo.convert("RGB").resize((width, height),
                                                       Image.Resampling.BILINEAR),
                           dtype=np.uint8)
    if array.shape != (height, width, 3):
        raise ValueError(f"CAM_FRONT 读到的图像形状 {array.shape} != 期望 {(height, width, 3)}")
    return array, native_hw


def jitter_factors(config, rng):
    """按 §4.1 的幅度采样一次颜色抖动（亮度/对比度/饱和度是乘性因子，色调是 HSV 偏移）。"""
    return {"brightness": float(rng.uniform(-config["brightness"], config["brightness"])),
            "contrast": float(rng.uniform(-config["contrast"], config["contrast"])),
            "saturation": float(rng.uniform(-config["saturation"], config["saturation"])),
            "hue": float(rng.uniform(-config["hue"], config["hue"]))}


def apply_jitter(image, factors):
    """亮度 → 对比度 → 饱和度 → 色调（Hue 用 PIL 的 HSV 通道旋转）。"""
    array = np.asarray(image, dtype=np.float32)
    if factors["brightness"]:
        array = array * (1.0 + factors["brightness"])
    if factors["contrast"]:
        mean = array.mean(axis=(0, 1), keepdims=True)
        array = (array - mean) * (1.0 + factors["contrast"]) + mean
    if factors["saturation"]:
        gray = array @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        array = gray[..., None] + (array - gray[..., None]) * (1.0 + factors["saturation"])
    array = np.clip(array, 0.0, 255.0).round().astype(np.uint8)
    if factors["hue"]:
        hsv = np.asarray(Image.fromarray(array).convert("HSV"), dtype=np.int16)
        hsv[..., 0] = (hsv[..., 0] + int(round(factors["hue"] * 255.0))) % 256
        array = np.asarray(Image.fromarray(hsv.astype(np.uint8), mode="HSV").convert("RGB"),
                           dtype=np.uint8)
    return array


def augment_frame(image, uv, augmentation, rng):
    """用同一次翻转采样同步变换图像与稀疏投影，保持点的类别和深度顺序。"""
    image = apply_jitter(image, jitter_factors(augmentation, rng))
    if rng.random() < augmentation["flip"]:
        image = image[:, ::-1].copy()
        uv = labmod.augment_uv(uv, True, image.shape[:2])
    return image, uv


def normalize_image(image):
    """uint8 HxWx3 → float32 3xHxW（ImageNet 均值方差，DINOv2 口径）。"""
    array = np.asarray(image, dtype=np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    return torch.from_numpy(((array - mean) / std).transpose(2, 0, 1).copy())


# ---------------------------------------------------------------- 数据集与批处理
class FrameDataset(torch.utils.data.Dataset):
    """一帧 = 一张 CAM_FRONT 图 + 该帧离线生成的稀疏目标点（连续坐标 + 类别）。"""

    def __init__(self, infos, paths, values, *, training, epoch_value=None):
        self.infos, self.paths, self.values = infos, paths, values
        self.training, self.epoch_value = training, epoch_value
        self.input_hw = tuple(int(v) for v in values["input_hw"])
        self.augmentation = dict(values["augmentation"])
        self.seed = int(values["seed"])
        self.tie_tolerance_m = float(values["tie_tolerance_m"])

    def __len__(self):
        return len(self.infos)

    def __getitem__(self, index):
        info = self.infos[index]
        cameras = info.get("cams") or {}
        if pathmod.CAMERA not in cameras:
            raise ValueError(f"第 {index} 帧没有相机 {pathmod.CAMERA}（现有 {tuple(cameras)}）")
        camera = cameras[pathmod.CAMERA]
        image, native_hw = read_front_image(self.paths["data_root"], camera, self.input_hw)
        xyz, raw_labels = labmod.read_frame_points(self.paths, info)
        target = labmod.frame_targets(xyz, raw_labels, camera, native_hw, self.input_hw,
                                      tie_tolerance_m=self.tie_tolerance_m)
        uv, cls = target["uv"], target["cls"]
        if self.training:
            epoch = self.epoch_value.value if self.epoch_value is not None else 0
            rng = np.random.default_rng(sample_seed(self.seed, epoch, index))
            image, uv = augment_frame(image, uv, self.augmentation, rng)
        return {"image": normalize_image(image), "uv": torch.from_numpy(uv),
                "cls": torch.from_numpy(cls), "index": index, "name": str(info.get("lidar_token")),
                "native_hw": native_hw, "stats": target["stats"]}


def collate(samples):
    """变长稀疏点补零成批：``uv``/``cls`` 用 ``IGNORE`` 填充，``mask`` 标明有效位置。"""
    images = torch.stack([sample["image"] for sample in samples])
    counts = [int(len(sample["cls"])) for sample in samples]
    limit = max(counts) if counts else 0
    batch = len(samples)
    uv = torch.zeros((batch, limit, 2), dtype=torch.float32)
    cls = torch.full((batch, limit), pathmod.IGNORE, dtype=torch.long)
    mask = torch.zeros((batch, limit), dtype=torch.bool)
    for row, sample in enumerate(samples):
        count = counts[row]
        if count:
            uv[row, :count] = sample["uv"]
            cls[row, :count] = sample["cls"]
            mask[row, :count] = True
    return {"image": images, "uv": uv, "cls": cls, "mask": mask,
            "counts": torch.tensor(counts, dtype=torch.long),
            "index": torch.tensor([sample["index"] for sample in samples], dtype=torch.long),
            "names": [sample["name"] for sample in samples],
            "native_hw": [sample["native_hw"] for sample in samples],
            "stats": [sample["stats"] for sample in samples]}


def merge_stats(stats_list):
    """把一批帧的标签统计累加起来（轨迹与每轮记录用）。"""
    total = labmod.new_stats()
    for stats in stats_list:
        labmod.add_stats(total, stats)
    return total


# ---------------------------------------------------------------- 损失口径
def pixel_ce(logits, cls):
    """``logits`` [B,N,16]、``cls`` [B,N] → 逐点 CE [B,N]（忽略位不参与）。"""
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), cls.reshape(-1),
                         ignore_index=pathmod.IGNORE, reduction="none")
    return ce.reshape(cls.shape)


def image_mean_ce(per_pixel_ce, mask):
    """每图先平均，再按有效图平均；空图不产生监督。

    返回 ``(loss 或 None, info)``；``loss is None`` 表示整批没有有效像素（该批不更新）。
    """
    per_image, valid = per_image_ce(per_pixel_ce, mask)
    info = {"valid_images": int(valid.sum()), "valid_pixels": int(mask.sum()),
            "empty_images": int(len(mask) - int(valid.sum()))}
    if not info["valid_images"]:
        return None, info
    return per_image[valid].mean(), info


def per_image_ce(per_pixel_ce, mask):
    """逐图平均 CE 与「该图是否有有效像素」（验证阶段按帧累计全局均值用）。"""
    counts = mask.sum(1).clamp(min=1)
    per_image = (per_pixel_ce * mask).sum(1) / counts
    valid = mask.any(1)
    return per_image, valid
