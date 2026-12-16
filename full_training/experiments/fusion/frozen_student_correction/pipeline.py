"""冻结学生修正头的数据管道：固定前视 frame reader、投影掩码 transform、确定性批处理。

来源与复用
----------

- RNG 隔离、按 (epoch, index) 派生样本种子、DataLoader（独立 Generator + spawn context）：
  沿用 ``experiments/point/local_structure_residual/pipeline.py`` 的做法（同一套历史实现，
  ``origin/codex/redesign-202612-implementation:training_data.py``）。
- 前视投影：直接复用 ``pointcloud_lab.proposal_data.camera_geometry``（不重写投影）。
- 中央模糊：直接复用 ``pointcloud_lab.proposal_data.corrupt_image``（31x31、sigma=8、中央半宽半高）。
- frame reader / 把 lab_* 点键穿过体素采样器：``pointcloud_lab.proposal_data.ProposalReader`` 与
  ``pointcloud_lab.phase4_data.configure_fields`` 的同一机制（``GridSample``/``Voxelize``/``Collect``
  的 ``keys`` 追加）。

协议（docs/EXPERIMENT_PROPOSALS.md §6.3 + §2.2）：相对 §2 纯点设置**关闭场景混合（Mix3D），
保留成对的点增强和原始投影**。

- **保留**作者配置里的全部图像变换与点增强步骤（RandomRotate / RandomScale / RandomFlip /
  RandomJitter），本模块**不重写、不删除**任何一步；Mix3D 在 collate 里，置 ``mix_prob=0``。
- **原始投影**：``image_coord`` / ``image_mask`` 由上游 ``get_data`` 在**未增强的原始点**上算好后，
  随 ``ImageResize`` / ``ImageRandomHorizontalFlip`` 同步（``_ImageTransform`` 用 keypoints 跟踪）。
  修正头的 ``lab_uv`` 直接取这份同步后的前视投影，而不是在增强后的坐标上重算投影（后者几何无效）。
  因此点增强改变的是冻结学生看到的点特征，图像对应始终指向该原始点的真实像素，与作者
  ``points2image`` + 图像变换跟踪的口径一致。
- 深度一致性掩码（§6.3「有效投影掩码」）仍由本模块在**目标分辨率**上按 3×3 最小原始深度参考 +
  ``0.30 + 0.01*z`` 容差计算，只用 ``lab_depth``（原始点相机深度，增强不改深度）。
"""
import random
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch

# 修正头需要的逐点键：目标分辨率像素坐标 [N,2]、合格投影掩码 [N]、相机深度 [N,1]
LAB_POINT_KEYS = ("lab_uv", "lab_project_mask", "lab_depth")
# 必须保留的图像几何步骤（原始投影随它缩放到目标分辨率 378x672）
KEEP_IMAGE_STEPS = ("ImageResize",)
# §2.2 的点增强列表：只登记与核对，**不重写、不删除**
AUGMENTATION_STEPS = ("RandomRotate", "RandomScale", "RandomFlip", "RandomJitter")


def sample_seed(*parts):
    value = 0xA511E9B3
    for part in parts:
        value = (value * 1664525 + int(part) + 1013904223) & 0xFFFFFFFF
    return value


@contextmanager
def isolated_seed(seed):
    python_state, numpy_state, torch_state = (random.getstate(), np.random.get_state(),
                                              torch.get_rng_state())
    random.seed(seed)
    np.random.seed(seed)
    torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)


def augmentation_record(steps):
    """登记作者配置里实际生效的点增强参数（只读，不改动）。"""
    record = {}
    for step in steps:
        name = step["type"]
        if name in AUGMENTATION_STEPS or name.startswith("Image"):
            record[name] = {key: value for key, value in step.items() if key != "type"}
    return record


def _add_keys(step, keys):
    step["keys"] = tuple(dict.fromkeys((*step["keys"], *keys)))


def configure_front_data(split, projection, *, test_mode=False, expect_augmentation=False):
    """固定普通前视 + 5 cm 网格采样：保留作者增强，插入投影掩码 transform，追加点键。

    §6.3 只关闭 Mix3D（它在上游 collate 里，由 ``cfg.mix_prob=0`` 与 ``FrontCollator`` 控制），
    点增强与图像变换**一步不删**。``LabFrontMask`` 插在最后一个图像步骤之后、点增强之前：
    此时 ``image_coord`` 已被上游图像变换同步到目标分辨率，而点增强只改 ``coord``、不动投影键。
    """
    from pointcept.datasets.transform import TRANSFORMS

    if "LabFrontMask" not in TRANSFORMS.module_dict:
        TRANSFORMS.register_module(name="LabFrontMask", module=LabFrontMask)
    split["with_images"] = True
    steps = list(split["transform"])
    if not any(step["type"] in KEEP_IMAGE_STEPS for step in steps):
        raise ValueError(f"split 缺少图像变换（{KEEP_IMAGE_STEPS}），无法得到 378x672 输入：{steps}")
    if expect_augmentation:
        missing = [name for name in AUGMENTATION_STEPS
                   if not any(step["type"] == name for step in steps)]
        if missing:
            raise ValueError(f"训练 split 缺少 §2.2 点增强步骤 {missing}："
                             f"§6.3 要求保留成对的点增强，不允许剔除：{steps}")
    image_positions = [i for i, step in enumerate(steps) if step["type"].startswith("Image")]
    grid_positions = [i for i, step in enumerate(steps)
                      if step["type"] in {"GridSample", "Voxelize"}]
    if grid_positions and min(grid_positions) < image_positions[-1]:
        raise ValueError("图像变换必须排在点网格采样之前：投影掩码需要全部原始点的深度")
    mask_step = {"type": "LabFrontMask",
                 "view": 0,
                 "pixel_window": int(projection["pixel_window"]),
                 "depth_tol_base_m": float(projection["depth_tol_base_m"]),
                 "depth_tol_slope": float(projection["depth_tol_slope"])}
    steps.insert(image_positions[-1] + 1, mask_step)
    split["transform"] = steps
    transforms = list(split["transform"])
    if split.get("test_mode") or test_mode:
        test = split["test_cfg"]
        if "aug_transform" in test:
            test["aug_transform"] = [[]]      # 单次恒等变换：不使用 TTA
        transforms += [test["voxelize"], *test["post_transform"]]
    for step in transforms:
        if step["type"] in {"GridSample", "Voxelize", "Collect"}:
            _add_keys(step, LAB_POINT_KEYS)
    if not any(step["type"] in {"GridSample", "Voxelize"} for step in transforms):
        raise ValueError("split 缺少 GridSample/Voxelize，无法做 5 cm 网格采样")
    split["_augmentations"] = augmentation_record(steps)
    return split


class LabFrontMask:
    """把上游前视投影变成训练/评测点键：目标分辨率 ``lab_uv`` 与合格掩码 ``lab_project_mask``。

    口径（docs/EXPERIMENT_PROPOSALS.md §6.3「有效投影掩码」；深度容差细节见
    ``configs/correction_50ep.json`` 的 ``projection`` 段）：
    正深度、有限、在图内；以**目标分辨率** ``pixel_window`` 像素窗口内的最小原始点深度为参考，
    候选深度超出 ``depth_tol_base_m + depth_tol_slope * z`` 即判为遮挡并剔除。

    ``lab_uv`` 取上游 ``image_coord`` 的前视列（原始点投影，已随 ImageResize / 图像翻转同步），
    不在增强后的坐标上重算投影；``lab_depth`` 是原始点的相机深度，不随点增强改变。
    """

    def __init__(self, pixel_window=3, depth_tol_base_m=0.30, depth_tol_slope=0.01, view=0):
        self.pixel_window = int(pixel_window)
        self.depth_tol_base_m = float(depth_tol_base_m)
        self.depth_tol_slope = float(depth_tol_slope)
        self.view = int(view)

    def __call__(self, data):
        from scipy.ndimage import minimum_filter

        image = data["image"]
        if torch.is_tensor(image):
            height, width = image.shape[-2], image.shape[-1]
        else:
            height, width = image.shape[1], image.shape[2]
        if "image_coord" not in data or "image_mask" not in data:
            raise ValueError("上游数据没有 image_coord/image_mask：无法取得原始投影（检查 with_images）")
        uv = np.asarray(data["image_coord"], np.float64)
        visible = np.asarray(data["image_mask"], np.bool_)
        if uv.ndim != 3 or visible.ndim != 2:
            raise ValueError(f"投影键形状应为 [N,V,2]/[N,V]，实际 {uv.shape}/{visible.shape}")
        if not 0 <= self.view < uv.shape[1]:
            raise ValueError(f"只有 {uv.shape[1]} 路视角，取不到第 {self.view} 路")
        uv = uv[:, self.view]
        visible = visible[:, self.view]
        depth = np.asarray(data["lab_depth"], np.float64).reshape(-1)
        if len(depth) != len(uv):
            raise ValueError(f"lab_depth 与 image_coord 点数不一致：{len(depth)} vs {len(uv)}")
        valid = (visible & np.isfinite(uv).all(1) & np.isfinite(depth) & (depth > 0)
                 & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height))
        pixels = np.floor(uv + .5).astype(np.int64)
        pixels[:, 0] = pixels[:, 0].clip(0, width - 1)
        pixels[:, 1] = pixels[:, 1].clip(0, height - 1)
        buffer = np.full((height, width), np.inf, dtype=np.float64)
        np.minimum.at(buffer, (pixels[valid, 1], pixels[valid, 0]), depth[valid])
        buffer = minimum_filter(buffer, size=self.pixel_window, mode="constant", cval=np.inf)
        reference = buffer[pixels[:, 1], pixels[:, 0]]
        tolerance = self.depth_tol_base_m + self.depth_tol_slope * depth
        keep = valid & np.isfinite(reference) & (depth <= reference + tolerance)
        data["lab_uv"] = uv.astype(np.float32)
        data["lab_project_mask"] = keep
        return data


class FrontFrameReader:
    """用上游真实 get_data 读原始帧，只保留 CAM_FRONT，并给出投影几何。

    - 点、强度、标签映射全部沿用上游 ``get_data``（不重写读盘与 32→16 类映射）。
    - 投影用 ``pointcloud_lab.proposal_data.camera_geometry``，原生分辨率下算 uv / 深度 / 可见掩码；
      uv 随后由上游 ``ImageResize`` / ``ImageRandomHorizontalFlip`` 同步到目标分辨率。
    - 推理不读标签：标签字段只是随帧携带，模型前向不接收。
    - 条件：``clean`` / ``blur`` 只改图像；``yaw_m3`` / ``yaw_p3``（±3°，可选）只改标定（偏航），
      图像保持 clean，投影与深度按扰动后的外参重算（§6.3 的偏航条件）。
    """

    IMAGE_CONDITIONS = {"clean": "clean", "blur": "blur", "yaw_m3": "clean", "yaw_p3": "clean"}
    GEOMETRY_CONDITIONS = {"yaw_m3": "yaw_m3", "yaw_p3": "yaw_p3"}

    def __init__(self, dataset, data_root, *, camera="CAM_FRONT", condition="clean"):
        self.dataset = dataset
        self.data_root = data_root
        self.camera = camera
        self.condition = None
        self.set_condition(condition)
        # 上游 get_data 稍后会被替换成本 reader，先绑定原始函数，避免递归。
        self.original = type(dataset).get_data

    def set_condition(self, condition):
        if condition not in self.IMAGE_CONDITIONS:
            raise ValueError(f"frame reader 只处理 {tuple(self.IMAGE_CONDITIONS)}"
                             f"（块置换在视觉特征上做）：{condition}")
        self.condition = condition

    def __len__(self):
        return len(self.dataset)

    def __call__(self, index):
        from pointcloud_lab.proposal_data import camera_geometry, corrupt_image

        raw = self.original(self.dataset, index)
        info = self.dataset.data_list[index % len(self.dataset.data_list)]
        cameras = info["cams"]
        if self.camera not in cameras:
            raise ValueError(f"帧 {raw.get('name')} 没有相机 {self.camera}")
        view = list(cameras).index(self.camera)
        images = raw["image"]
        front = np.asarray(images[view] if not isinstance(images, np.ndarray) else images[view])
        if front.ndim != 3 or front.shape[-1] != 3:
            raise ValueError(f"前视图像形状非法：{front.shape}")
        geometry = camera_geometry(np.asarray(raw["coord"], np.float64),
                                   {self.camera: cameras[self.camera]}, tuple(front.shape[:2]),
                                   self.GEOMETRY_CONDITIONS.get(self.condition, "clean"))
        image_condition = self.IMAGE_CONDITIONS[self.condition]
        frame = {"coord": raw["coord"], "strength": raw["strength"], "segment": raw["segment"],
                 "name": raw["name"],
                 "image": corrupt_image(np.ascontiguousarray(front[None]), image_condition),
                 "image_coord": geometry["image_coord"], "image_mask": geometry["image_mask"],
                 "lab_depth": geometry["lab_depth"]}
        return frame


class PairedDataset:
    """按 (epoch, index) 派生样本种子，保证同一帧在不同 epoch 的读取/变换可复现。"""

    def __init__(self, dataset, epoch, seed):
        self.dataset, self.epoch, self.seed = dataset, epoch, seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        epoch = self.epoch.value
        seed = sample_seed(self.seed, epoch, index)
        with isolated_seed(seed):
            data = dict(self.dataset[index])
        data["_lab_sample"] = (epoch, index)
        return data


class EpochSampler:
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


class FrontCollator:
    """固定前视批处理：Mix3D 概率必须为 0；修正头的逐点键由本类自行拼接，不依赖上游 collate。

    逐点键按 batch 顺序 ``cat``，与 ``point_collate_fn`` 拼接 ``coord`` 的顺序一致（不混合帧）。
    """

    def __init__(self, original, seed, keys=LAB_POINT_KEYS, mix_probability=0.0):
        self.original, self.seed, self.keys = original, seed, keys
        self.mix_probability = float(mix_probability)
        if self.mix_probability != 0.0:
            raise ValueError(f"§6.3 关闭场景混合（Mix3D），mix_prob 必须为 0：{self.mix_probability}")

    def __call__(self, batch):
        identities = [item.pop("_lab_sample") for item in batch]
        epoch = identities[0][0]
        if any(item[0] != epoch for item in identities):
            raise ValueError("同一批内出现不同 epoch 的样本")
        extras = {}
        for key in self.keys:
            try:
                values = [item.pop(key) for item in batch]
            except KeyError:
                raise ValueError(
                    f"批样本缺少逐点键 {key}：检查 pipeline.configure_front_data 的键注入是否生效"
                    "（GridSample / Voxelize / Collect 的 keys）") from None
            tensors = [value if torch.is_tensor(value) else torch.from_numpy(np.asarray(value))
                       for value in values]
            extras[key] = torch.cat(tensors, dim=0)
        with isolated_seed(sample_seed(self.seed, epoch, *(item[1] for item in identities), 313)):
            result = self.original(batch, mix_prob=self.mix_probability)
        if "unmix3d_offset" in result:
            raise ValueError("上游 collate 做了 Mix3D 混合：§6.3 要求关闭场景混合")
        result.update(extras)
        return PipeBatch(result)


def initialize_worker(worker_id):
    torch.set_num_threads(1)
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass


def build_train_loader(torch_module, protocol, *, dataset, sampler, context, collate_fn,
                       worker_init_fn):
    kwargs = dict(dataset=dataset, sampler=sampler, collate_fn=collate_fn,
                  batch_size=protocol["batch_size"], num_workers=protocol["workers"],
                  drop_last=True, pin_memory=True,
                  generator=torch_module.Generator().manual_seed(protocol["seed"] + 503))
    if protocol["workers"]:
        kwargs.update(multiprocessing_context=context, persistent_workers=True,
                      prefetch_factor=protocol["prefetch_factor"], worker_init_fn=worker_init_fn)
    return torch_module.utils.data.DataLoader(**kwargs)


def build_config(paths, protocol, *, evaluate):
    """上游 DITR 配置覆盖：固定前视、无 Mix3D、不联网、无额外 hooks。

    增强与图像变换**原样保留**（§6.3），只把 ``mix_prob`` 置 0（Mix3D 在上游 collate 内）。

    ``model.backbone.dinov2_frozen`` 沿用项目全部真实图像运行的值 ``False``（DITR 侧的结构开关），
    视觉编码器的冻结由 ``frozen.freeze()`` 显式完成（requires_grad=False + eval()）。
    """
    from pointcept.engines.defaults import default_config_parser

    overrides = {"resume": False, "seed": protocol["seed"], "epoch": protocol["epochs"],
                 "eval_epoch": protocol["epochs"], "batch_size": protocol["batch_size"],
                 "num_worker": protocol["workers"], "wandb_project": None,
                 "evaluate": bool(evaluate), "model.backbone.dinov2_frozen": False}
    cfg = default_config_parser(paths["config"], overrides)
    for split in ("train", "val", "test"):
        if split in cfg.data:
            cfg.data[split].data_root = paths["data_root"]
    cfg.mix_prob = 0.0
    cfg.hooks = []
    return cfg
