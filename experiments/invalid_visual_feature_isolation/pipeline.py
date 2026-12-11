"""F0 真实数据管道与模型接线。

内容来源（均为逐字/等价迁移，便于对照）：

- 采样与批处理：``origin/codex/redesign-202612-implementation:pointcloud_lab/training_data.py``
  （``PairedDataset`` / ``EpochSampler`` / ``PairedCollator`` / ``isolated_seed`` / ``initialize_worker``）
- 相机条件读取：当前仓库 ``pointcloud_lab/het_coverage.py`` 的 ``selected_views`` /
  ``center_columns`` / ``NamedCameraReader``（clean / only_front / none / random_one）
- 骨干前向与权重：``training_models.py`` 的 ``run_point_backbone`` / ``freeze_dino`` / ``load_full_state``
- 有效点判定：``sampling.py`` 的 ``point_validity``

真实训练要求 ``pointcept`` 与该仓库配置存在（服务器侧）；本模块只在函数内部导入上游，
因此本机可以 import 与静态检查，但不会假装跑得起来。
"""
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
import random
from time import perf_counter
from types import MethodType, SimpleNamespace

import numpy as np
import torch
from torch import nn

RING = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
        "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")


# ---------------------------------------------------------------- 采样与批处理
def sample_seed(*parts):
    """只对整数做确定性混合；不对数据本身做哈希。"""
    value = 0xA511E9B3
    for part in parts:
        value = (value * 1664525 + int(part) + 1013904223) & 0xFFFFFFFF
    return value


@contextmanager
def isolated_seed(seed):
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    random.seed(seed)
    np.random.seed(seed)
    torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)


def seed_image_transforms(transform, seed):
    setter = getattr(transform, "set_random_seed", None)
    if setter is not None:
        setter(seed)
        return
    for name in ("transforms", "transform"):
        child = getattr(transform, name, None)
        if child is None:
            continue
        children = child if isinstance(child, (tuple, list)) else [child]
        for index, item in enumerate(children):
            seed_image_transforms(item, sample_seed(seed, index))


class PairedDataset:
    """按 (epoch, index) 派生样本种子，保证同一样本在不同 epoch 的增强可复现。"""

    def __init__(self, dataset, epoch, seed):
        self.dataset, self.epoch, self.seed = dataset, epoch, seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        epoch = self.epoch.value
        seed = sample_seed(self.seed, epoch, index)
        with isolated_seed(seed):
            seed_image_transforms(self.dataset.transform, seed)
            data = dict(self.dataset[index])
        data["_lab_sample"] = (epoch, index)
        return data


class EpochSampler:
    """每个 epoch 一个确定性打乱顺序（与训练 seed 绑定）。"""

    def __init__(self, dataset, epoch, seed):
        self.dataset, self.epoch, self.seed = dataset, epoch, seed

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        generator = torch.Generator().manual_seed(sample_seed(self.seed, self.epoch.value, 991))
        return iter(torch.randperm(len(self.dataset), generator=generator).tolist())


@dataclass
class TensorPayload:
    array: np.ndarray


def pack(value):
    if isinstance(value, torch.Tensor):
        return TensorPayload(value.detach().cpu().numpy())
    if isinstance(value, dict):
        return {key: pack(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(pack(item) for item in value)
    if isinstance(value, list):
        return [pack(item) for item in value]
    return value


def unpack(value, pin=False):
    if isinstance(value, TensorPayload):
        tensor = torch.from_numpy(value.array)
        return tensor.pin_memory() if pin else tensor
    if isinstance(value, dict):
        return {key: unpack(item, pin) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(unpack(item, pin) for item in value)
    if isinstance(value, list):
        return [unpack(item, pin) for item in value]
    return value


class PipeBatch:
    """NumPy 载荷跨进程传递，主进程 pin-memory 线程再还原成张量。"""

    def __init__(self, data):
        self.payload, self.data = pack(data), None

    def pin_memory(self):
        if self.data is None:
            self.data = unpack(self.payload, pin=True)
            self.payload = None
        return self

    def tensors(self):
        if self.data is None:
            self.data = unpack(self.payload)
            self.payload = None
        return self.data


class PairedCollator:
    def __init__(self, original, mix_probability, seed):
        self.original, self.mix_probability, self.seed = original, mix_probability, seed

    def __call__(self, batch):
        identities = [item.pop("_lab_sample") for item in batch]
        epoch = identities[0][0]
        if any(item[0] != epoch for item in identities):
            raise ValueError("同一批内出现不同 epoch 的样本")
        with isolated_seed(sample_seed(self.seed, epoch, *(item[1] for item in identities), 313)):
            result = self.original(batch, mix_prob=self.mix_probability)
        return PipeBatch(result)


def initialize_worker(worker_id):
    torch.set_num_threads(1)
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass


# ---------------------------------------------------------------- 相机条件
# 与原版 het_coverage 一致：SEED 固定 20261101；random_one 由 (seed, epoch, 完整 token) 决定，
# 相机名排序后选择 —— 不能改成按 token 后四位取模，那会改变每帧选中的相机。
SEED = 20261101
RING = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
        "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
MISSING = {
    "none": (),
    "only_front": ("CAM_FRONT",),
    "front_center_50": ("CAM_FRONT",),
}


def selected_views(names, condition, token, epoch=None):
    """按条件挑相机：clean 全开；only_front 前视；none 全关；random_one 每帧确定性随机一台。"""
    if condition == "clean":
        return tuple(names)
    if condition == "random_one":
        return (random.Random(f"{SEED}:{epoch}:{token}").choice(sorted(names)),) if names else ()
    if condition == "front_center_50":
        selected = ("CAM_FRONT",)
    else:
        selected = MISSING[condition]
    if set(selected) - set(names):
        raise ValueError(f"{token}: 该帧相机集合无法实现条件 {condition}")
    return selected


def center_columns(width):
    return width // 4, 3 * width // 4


def spawn_safe_reader(dataset, reader):
    """数据集替换 get_data 之后，原读取函数仍可调用。"""
    if getattr(reader, "__self__", None) is dataset and hasattr(reader, "__func__"):
        return partial(reader.__func__, dataset)
    return reader


class NamedCameraReader:
    """只去掉被请求的相机证据，保留相机槽位与点顺序（原版同口径）。"""

    def __init__(self, dataset, reader, condition, epoch=None):
        self.dataset, self.reader, self.condition = dataset, spawn_safe_reader(dataset, reader), condition
        self.epoch = epoch

    def __call__(self, index):
        frame = self.reader(index)
        names = tuple(self.dataset.data_list[index % len(self.dataset.data_list)]["cams"])
        epoch = self.epoch.value if self.epoch is not None else None
        chosen = selected_views(names, self.condition, str(frame["name"]), epoch)
        if frame["image_mask"].shape[1] != len(names) or set(names) != set(RING):
            raise ValueError("原始 image_mask 的列必须与 nuScenes 六个具名相机一致")
        keep = np.array([name in chosen for name in names], dtype=bool)
        result = dict(frame, image_mask=frame["image_mask"] & keep)
        if self.condition == "front_center_50":
            index = names.index("CAM_FRONT")
            images = frame["image"].copy()
            left, right = center_columns(images.shape[2])
            x = frame["image_coord"][:, index, 0]
            result["image_mask"][:, index] &= (x >= left) & (x < right)
            mean = np.asarray([124, 116, 104], dtype=images.dtype)
            images[index, :, :left] = mean
            images[index, :, right:] = mean
            result["image"] = images
        return result


# ---------------------------------------------------------------- 骨干与前向
def point_validity(data, features, patch):
    """点是否真的落在该相机的有效图像范围内（掩码 + 有限 + 边界）。"""
    uv = data["image_coord"] / patch
    height, width = features.shape[-2:]
    return (data["image_mask"].bool() & torch.isfinite(uv).all(-1)
            & (uv[..., 0] >= 0) & (uv[..., 0] < width)
            & (uv[..., 1] >= 0) & (uv[..., 1] < height))


def run_point_backbone(backbone, point_type, data):
    """按 DITR f66d1da 的点云路径跑骨干（图像赋值的边界之后）。"""
    point = point_type(data)
    point.serialization(order=backbone.order, shuffle_orders=backbone.shuffle_orders)
    point.sparsify()
    point = backbone.enc(backbone.embedding(point))
    return point if backbone.cls_mode else backbone.dec(point)


def frozen_train(self, mode=True):
    # 保持原始注册的模块名与权重名
    return nn.Module.train(self, False)


def freeze_dino(backbone):
    encoder = backbone.img_enc
    encoder.requires_grad_(False)
    encoder.eval()
    encoder.train = MethodType(frozen_train, encoder)


def load_full_state(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = {key.removeprefix("module."): value for key, value in checkpoint["state_dict"].items()}
    model.load_state_dict(state, strict=True)
    return checkpoint


class ValidityAssignment:
    """F0 赋值策略（与原版 AssignmentPolicy 对 valid_* 分支完全一致）。

    - ``valid_isolated``：用**逐点有效性掩码**替换 image_mask，并把 missing 置 None
      （无效点拿不到任何图像特征，解码侧再由 isolated_unpool_forward 跳过投影）。
    - ``valid_both``：保持**原赋值**（完整 image_mask + 上游 missing 嵌入），只额外记录
      ``lab_image_valid`` 供解码侧掩掉 —— 这就是 12 月对照臂的真实行为。

    两臂都设置 ``lab_image_valid``；差别只在 image_mask 与 missing，不能统一处理。
    """

    def __init__(self, original, treatment):
        if treatment not in {"valid_both", "valid_isolated"}:
            raise ValueError(f"未知治疗：{treatment}")
        self.original, self.treatment = original, treatment

    def __call__(self, data, features, patch, missing=None):
        valid = point_validity(data, features, patch)
        data["lab_image_valid"] = valid.any(-1)
        if self.treatment == "valid_isolated":
            return self.original(dict(data, image_mask=valid), features, patch, None)
        return self.original(data, features, patch, missing)


def install_forward(backbone, image_module, treatment):
    """安装骨干前向：图像特征 -> 有效性赋值 -> 点云骨干。"""

    def forward(self, data):
        maps, _, patch = image_module.get_image_feat(self.img_enc, data)
        inputs = dict(data)
        inputs["image_feat"] = image_module.assign_image_feat(
            inputs, maps, patch, self.missing_feature_embedding)
        return run_point_backbone(self, image_module.Point, inputs)

    backbone.forward = MethodType(forward, backbone)
    backbone.lab_treatment = treatment
    return backbone
