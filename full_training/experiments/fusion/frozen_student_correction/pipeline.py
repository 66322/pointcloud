"""冻结学生修正头的六路数据管道：相机条件、raw6 几何、逐视角深度掩码与确定性批处理。

口径（六路 FSC 包链；原单路 §6.3 管道的扩展，``views=[0]`` 时保持单路行为）：

- 六路相机统一按规范列序 ``CAMERA_ORDER``（前视、右前、右后、后、左后、左前）重排，与 info 的
  插入顺序无关；``raw6_uv/raw6_depth/raw6_mask`` 是**clean 六路原始几何**（目标分辨率像素坐标、
  相机深度、原始可见掩码），不随当前条件/keep_names 变化，用于条件无关的 front/other/outside 分区。
- ``keep_names`` 只决定哪些相机进入当前条件的有效掩码（其余列仍保留、mask 为 False）；
  相机条件集合见 ``ALLOWED_CONDITIONS``：clean、六个单相机、zero_cam（物理 0-Cam）、blur/dark/
  exposure、yaw_m1/p1/m3/p3，以及可选的 block_permute（在视觉特征上做）。
- **0-Cam 不读图像**：reader 只调用上游的点云读取路径（临时 ``with_images=False``，不打开任何
  图像文件），返回的帧没有 ``image``；评测侧用 ``configure_point_data`` 去掉全部图像变换，因此
  0-Cam 不依赖图像文件、DINO cache 或 PCA 文件。
- **逐视角深度一致性掩码**：每个视角各自在自己的目标分辨率像素栅格上做 3x3 最小原始深度参考
  （``depth <= reference + 0.30 + 0.01*z``），互不借用其它视角的深度。
- **原始投影**：投影由 ``pointcloud_lab.proposal_data.camera_geometry`` 在未增强原始点上计算；
  ``ImageResize``/``ImageRandomHorizontalFlip`` 同步 ``image_coord`` 到目标分辨率。
  点增强只改 ``coord``，不改投影键。
- **局部质量统计**：reader 在该点自己的投影位置周围的原生图像窗上算亮度/饱和率/锐度
  （``quality.camera_stats``），从不聚合同体素其它点的视觉统计。
- C5 训练相机子集：``sample_camera_subset`` 仅按 ``(seed, epoch, index)`` 从 1–6 路相机中抽样，
  P/V 用同一配置得到同一子集；transform 随机流仍由 ``PairedDataset`` 的同一 per-sample 种子隔离。
"""
import os
import random
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch

CAMERA_ORDER = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
                "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
SINGLE_CAMERA_CONDITIONS = {"only_" + name[4:].lower(): (name,) for name in CAMERA_ORDER}
ZERO_CAM_CONDITIONS = ("zero_cam", "no_camera", "0cam", "0-cam")
YAW_CONDITIONS = ("yaw_m1", "yaw_p1", "yaw_m3", "yaw_p3")
IMAGE_DEGRADATION_CONDITIONS = ("blur", "dark", "exposure")
FEATURE_CONDITIONS = ("block_permute",)
ALLOWED_CONDITIONS = ("clean", *SINGLE_CAMERA_CONDITIONS, *ZERO_CAM_CONDITIONS,
                      *IMAGE_DEGRADATION_CONDITIONS, *YAW_CONDITIONS, *FEATURE_CONDITIONS)

EXPOSURE_GAIN = 3.0
EXPOSURE_OFFSET = 20.0
# 修正头需要的逐点键：目标分辨率像素坐标 [N,V,2]、逐视角合格掩码 [N,V]、相机深度 [N,V]、局部质量统计 [N,V,3]
LAB_POINT_KEYS = ("lab_uv", "lab_project_mask", "lab_depth", "lab_quality")
KEEP_IMAGE_STEPS = ("ImageResize",)
AUGMENTATION_STEPS = ("RandomRotate", "RandomScale", "RandomFlip", "RandomJitter")

# 单进程评测/验证时，LabFrontMask 把原始点自身的 lab_* 快照留给 evaluate（不沿 inverse 复制代表点属性）
_LAST_ORIGIN = None
_ZERO_CAM_SUBSET_SALT = 0x5A17


def last_origin_snapshot():
    """返回最近一次 LabFrontMask 产生的原始点自身 lab 键（评测/验证单进程顺序调用）。"""
    if _LAST_ORIGIN is None:
        raise RuntimeError("还没有 LabFrontMask 的原始点快照：检查 test transform 是否包含 LabFrontMask")
    return _LAST_ORIGIN


def reset_origin_snapshot():
    global _LAST_ORIGIN
    _LAST_ORIGIN = None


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


@dataclass(frozen=True)
class CameraCondition:
    name: str
    keep_names: tuple
    image: str | None
    geometry: str
    read_images: bool


def condition_spec(condition, keep_names=None):
    """条件名 → (keep_names, 图像条件, 几何条件, 是否读图)。``zero_cam`` 物理不读图。"""
    name = str(condition)
    if name in ZERO_CAM_CONDITIONS:
        base = CameraCondition(name, (), None, "clean", False)
    elif name in SINGLE_CAMERA_CONDITIONS:
        base = CameraCondition(name, SINGLE_CAMERA_CONDITIONS[name], "clean", "clean", True)
    elif name == "clean":
        base = CameraCondition(name, tuple(CAMERA_ORDER), "clean", "clean", True)
    elif name in IMAGE_DEGRADATION_CONDITIONS:
        base = CameraCondition(name, tuple(CAMERA_ORDER), name, "clean", True)
    elif name in YAW_CONDITIONS:
        base = CameraCondition(name, tuple(CAMERA_ORDER), "clean", name, True)
    elif name == "block_permute":
        base = CameraCondition(name, tuple(CAMERA_ORDER), "clean", "clean", True)
    else:
        raise ValueError(f"未知条件：{condition}（允许 {ALLOWED_CONDITIONS}）")
    if keep_names is None:
        return base
    wanted = tuple(keep_names)
    unknown = [camera for camera in wanted if camera not in CAMERA_ORDER]
    if unknown:
        raise ValueError(f"keep_names 含未知相机 {unknown}（可选 {CAMERA_ORDER}）")
    ordered = tuple(camera for camera in CAMERA_ORDER if camera in set(wanted))
    read_images = bool(ordered) and base.read_images
    image = base.image if read_images else None
    return CameraCondition(name, ordered, image, base.geometry, read_images)


def normalize_views(views, camera_count=len(CAMERA_ORDER)):
    """``projection.views``：None / 'all' 表示全部活动列；否则返回规范相机列号元组。"""
    if views is None:
        return None
    if isinstance(views, str):
        if views.lower() in ("all", "*"):
            return None
        raise ValueError(f"projection.views 非法：{views!r}")
    result = tuple(int(value) for value in views)
    if any(value < 0 or value >= int(camera_count) for value in result):
        raise ValueError(f"projection.views {result} 超出相机数 {camera_count}")
    return result


def project_cameras(protocol):
    """协议的活动相机列：新版 ``cameras``（规范列序）；旧单路配置退回 ``camera``。"""
    saved = protocol.get("cameras")
    if saved is None:
        camera = protocol.get("camera", "CAM_FRONT")
        saved = (camera,)
    cameras = tuple(saved)
    unknown = [name for name in cameras if name not in CAMERA_ORDER]
    if unknown:
        raise SystemExit(f"协议相机名未知：{unknown}")
    ordered = tuple(name for name in CAMERA_ORDER if name in set(cameras))
    if not ordered:
        raise SystemExit("协议至少需要一个相机")
    return ordered


def target_hw(protocol):
    return tuple(int(value) for value in protocol.get("image", {}).get("input_hw", (378, 672)))


def native_hw(protocol):
    saved = protocol.get("projection", {}).get("native_hw")
    if saved is None:
        return (900, 1600)
    return tuple(int(value) for value in saved)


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


def _drop_image_keys(step):
    step["keys"] = tuple(key for key in step["keys"] if not str(key).startswith("image"))


def _mask_step(projection, target):
    views = normalize_views(projection.get("views"))
    return {"type": "LabFrontMask", "views": None if views is None else list(views),
            "pixel_window": int(projection["pixel_window"]),
            "depth_tol_base_m": float(projection["depth_tol_base_m"]),
            "depth_tol_slope": float(projection["depth_tol_slope"]),
            "target_hw": [int(target[0]), int(target[1])]}


def configure_front_data(split, projection, *, test_mode=False, expect_augmentation=False,
                         cameras=None, target_hw_value=None):
    """六路（或旧单路）图像 + 点配置：保留作者增强，插入逐视角深度掩码 transform，追加点键。

    ``views`` 来自 ``projection.views``：None 表示全部活动相机列；``[0]`` 即只允许前视列的
    单路回归（其余列 mask 恒 False）。``cameras`` 不参与 transform 结构，只用于校验 views 范围。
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
    target = tuple(int(value) for value in (target_hw_value or (378, 672)))
    mask_step = _mask_step(projection, target)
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


def configure_point_data(split, projection, *, test_mode=False, target_hw_value=None):
    """0-Cam 物理跳过用的纯点 split：不读图像、剔除全部 Image* 变换与 image* 键。

    仍插入 ``LabFrontMask``（此时 reader 直接给目标分辨率几何、``image_mask`` 全 False，
    逐视角深度掩码结果自然全 False），并让 lab 逐点键穿过 voxelize/Collect，使 0-Cam 帧与
    有图帧共享同一套 O/P/V 评测代码，但不打开任何图像文件、不加载 DINO/PCA。
    """
    from pointcept.datasets.transform import TRANSFORMS

    if "LabFrontMask" not in TRANSFORMS.module_dict:
        TRANSFORMS.register_module(name="LabFrontMask", module=LabFrontMask)
    split["with_images"] = False
    target = tuple(int(value) for value in (target_hw_value or (378, 672)))
    steps = [step for step in split["transform"] if not step["type"].startswith("Image")]
    steps.insert(0, _mask_step(projection, target))
    split["transform"] = steps
    transforms = list(steps)
    if split.get("test_mode") or test_mode:
        test = split["test_cfg"]
        if "aug_transform" in test:
            test["aug_transform"] = [[]]
        test["post_transform"] = [step for step in test["post_transform"]
                                  if not step["type"].startswith("Image")]
        transforms += [test["voxelize"], *test["post_transform"]]
    for step in transforms:
        if step["type"] in {"GridSample", "Voxelize", "Collect"}:
            _drop_image_keys(step)
            _add_keys(step, LAB_POINT_KEYS)
    if not any(step["type"] in {"GridSample", "Voxelize"} for step in transforms):
        raise ValueError("纯点 split 缺少 GridSample/Voxelize")
    split["_point_only"] = True
    split["_augmentations"] = augmentation_record(steps)
    return split


def depth_consistent_mask(uv, visible, depth, height, width, *, pixel_window=3,
                          depth_tol_base_m=0.30, depth_tol_slope=0.01):
    """单视角深度一致性掩码：目标分辨率 3x3 最小原始深度参考 + ``0.30 + 0.01*z`` 容差。"""
    from scipy.ndimage import minimum_filter

    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    visible = np.asarray(visible, dtype=bool).reshape(-1)
    depth = np.asarray(depth, dtype=np.float64).reshape(-1)
    if not (len(uv) == len(visible) == len(depth)):
        raise ValueError(f"uv/visible/depth 点数不一致：{len(uv)}/{len(visible)}/{len(depth)}")
    height, width = int(height), int(width)
    if height <= 0 or width <= 0:
        raise ValueError(f"图像尺寸必须为正：{(height, width)}")
    valid = (visible & np.isfinite(uv).all(1) & np.isfinite(depth) & (depth > 0)
             & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height))
    count = len(uv)
    if not bool(valid.any()):
        return np.zeros(count, dtype=bool)
    safe_uv = np.where(valid[:, None], uv, 0.0)
    pixels = np.floor(safe_uv + 0.5).astype(np.int64)
    pixels[:, 0] = pixels[:, 0].clip(0, width - 1)
    pixels[:, 1] = pixels[:, 1].clip(0, height - 1)
    buffer = np.full((height, width), np.inf, dtype=np.float64)
    np.minimum.at(buffer, (pixels[valid, 1], pixels[valid, 0]), depth[valid])
    buffer = minimum_filter(buffer, size=int(pixel_window), mode="constant", cval=np.inf)
    reference = buffer[pixels[:, 1], pixels[:, 0]]
    safe_depth = np.where(valid, depth, 0.0)
    tolerance = float(depth_tol_base_m) + float(depth_tol_slope) * safe_depth
    keep = valid & np.isfinite(reference) & (safe_depth <= reference + tolerance)
    return keep


class LabFrontMask:
    """把当前条件几何变成逐点/逐视角训练键：``lab_uv [N,V,2]``、``lab_project_mask [N,V]``。

    - 逐视角执行深度一致性掩码；``mask`` 在传入的 ``image_mask`` 为 False 的视角上必为 False。
    - 输出列与活动相机列一一对应；``views`` 只允许规范列号（``None`` 表示全部活动列），被排除列
      的掩码恒 False，因此 ``views=[0]`` 就是旧单路前视回归。
    - 同时把原始点自身的 ``lab_uv/lab_project_mask/lab_depth/lab_quality`` 快照留给评测入口
      （``last_origin_snapshot``）；评测不再沿 ``inverse`` 复制代表点属性。
    """

    def __init__(self, pixel_window=3, depth_tol_base_m=0.30, depth_tol_slope=0.01,
                 views=None, view=None, target_hw=(378, 672)):
        self.pixel_window = int(pixel_window)
        self.depth_tol_base_m = float(depth_tol_base_m)
        self.depth_tol_slope = float(depth_tol_slope)
        if view is not None and views is None:
            views = [int(view)]
        self.views = normalize_views(views)
        self.target_hw = (int(target_hw[0]), int(target_hw[1]))

    @staticmethod
    def _image_hw(image):
        if torch.is_tensor(image):
            shape = tuple(image.shape)
        else:
            shape = tuple(np.asarray(image).shape)
        if len(shape) == 4 and shape[-1] == 3:        # [V,H,W,3]
            return int(shape[1]), int(shape[2])
        if len(shape) == 4:                            # [V,C,H,W]
            return int(shape[2]), int(shape[3])
        if len(shape) == 3:
            return int(shape[0]), int(shape[1])
        raise ValueError(f"图像形状非法：{shape}")

    def __call__(self, data):
        global _LAST_ORIGIN
        coord = data["coord"]
        count = len(coord)
        if "image_coord" not in data or "image_mask" not in data:
            raise ValueError("上游数据没有 image_coord/image_mask：无法取得原始投影（检查 with_images）")
        uv = np.asarray(data["image_coord"], dtype=np.float64)
        visible = np.asarray(data["image_mask"], dtype=bool)
        depth = np.asarray(data["lab_depth"], dtype=np.float64)
        if uv.ndim == 2:
            uv = uv[:, None, :]
        if visible.ndim == 1:
            visible = visible[:, None]
        if depth.ndim == 1:
            depth = depth[:, None]
        elif depth.ndim == 2 and depth.shape[1] == 1 and uv.shape[1] != 1:
            depth = depth.reshape(-1)
        if uv.ndim != 3 or uv.shape[-1] != 2 or visible.ndim != 2 or depth.ndim != 2:
            raise ValueError(f"投影键形状应为 [N,V,2]/[N,V]/[N,V]，实际 {uv.shape}/{visible.shape}/{depth.shape}")
        if uv.shape[0] != count or visible.shape[0] != count or depth.shape[0] != count:
            raise ValueError(f"投影键点数与 coord 不一致：{count}/{uv.shape[0]}/{visible.shape[0]}/{depth.shape[0]}")
        views_count = uv.shape[1]
        if visible.shape[1] != views_count or depth.shape[1] != views_count:
            raise ValueError(f"视角列数不一致：uv{uv.shape} visible{visible.shape} depth{depth.shape}")
        active = data.get("active_cameras")
        if active is None:
            active = np.arange(views_count, dtype=np.int64)
        active = np.asarray(active, dtype=np.int64).reshape(-1)
        if len(active) != views_count:
            raise ValueError(f"active_cameras {active.tolist()} 与投影列数 {views_count} 不一致")
        if self.views is not None:
            unknown = [value for value in self.views if value not in set(int(item) for item in active)]
            # 规范列号允许超出活动列（例如旧单路 reader 只有前视列）；只需保证不越出规范相机范围
            if any(value < 0 or value >= len(CAMERA_ORDER) for value in self.views):
                raise ValueError(f"views {self.views} 超出规范相机列 0..{len(CAMERA_ORDER) - 1}")
            del unknown
        height, width = self.target_hw
        if data.get("image") is not None:
            height, width = self._image_hw(data["image"])
        keep = np.zeros((count, views_count), dtype=bool)
        for column, canonical in enumerate(active.tolist()):
            if self.views is not None and int(canonical) not in self.views:
                continue
            keep[:, column] = depth_consistent_mask(
                uv[:, column], visible[:, column], depth[:, column], height, width,
                pixel_window=self.pixel_window, depth_tol_base_m=self.depth_tol_base_m,
                depth_tol_slope=self.depth_tol_slope)
        output_uv = uv.astype(np.float32)
        data["lab_uv"] = output_uv
        data["lab_project_mask"] = keep
        quality = data.get("lab_quality")
        if quality is not None:
            quality = np.asarray(quality, dtype=np.float32)
        else:
            quality = np.zeros((count, views_count, 3), dtype=np.float32)
        _LAST_ORIGIN = {
            "name": data.get("name"),
            "lab_uv": output_uv.copy(),
            "lab_project_mask": keep.copy(),
            "visible_mask": np.asarray(visible, dtype=bool).copy(),
            "lab_depth": depth.astype(np.float32).copy(),
            "lab_quality": quality.copy(),
            "active_cameras": active.copy(),
            "views": None if self.views is None else tuple(self.views),
        }
        return data


def corrupt_cameras(images, condition):
    """逐视角图像退化：blur/dark 复用 proposal_data.corrupt_image；exposure 为过曝增益。"""
    images = np.ascontiguousarray(np.asarray(images))
    if condition in (None, "clean"):
        return images
    if condition in ("blur", "dark"):
        from pointcloud_lab.proposal_data import corrupt_image

        return corrupt_image(images, condition)
    if condition == "exposure":
        result = images.astype(np.float32) * float(EXPOSURE_GAIN) + float(EXPOSURE_OFFSET)
        return np.clip(result, 0, 255).astype(images.dtype)
    raise ValueError(f"未知图像退化条件：{condition}")


def sample_camera_subset(seed, epoch, index, cameras=CAMERA_ORDER, *, k_min=1, k_max=6,
                         salt=_ZERO_CAM_SUBSET_SALT):
    """C5 训练相机子集：只从 ``k_min..k_max``（默认 1..6）路非空子集抽样。

    子集只由 ``(seed, epoch, index)`` 决定，不依赖模型/头类型或全局 RNG 状态；P 与 V 两次训练
    用同一 seed/epoch/index 必然抽到**同一子集**（同一 transform 随机流由 PairedDataset 保证）。
    """
    cameras = tuple(cameras)
    total = len(cameras)
    low, high = max(1, int(k_min)), min(total, int(k_max))
    if low > high:
        raise ValueError(f"相机子集范围非法：k_min={k_min} k_max={k_max} cameras={total}")
    generator = np.random.default_rng(sample_seed(int(seed), int(epoch), int(index), salt))
    size = int(generator.integers(low, high + 1))
    chosen = np.sort(generator.choice(total, size=size, replace=False))
    return tuple(cameras[int(position)] for position in chosen)


class FrontFrameReader:
    """六路/单路 frame reader：点云来自上游只读点路径，图像按 keep_names 自行读取并计数。

    - 不调用上游 ``get_data`` 的图像分支（临时 ``with_images=False``），所以 0-Cam/未保留视角
      不会读任何图像文件；``image_reads`` 精确统计真正读过几张图。
    - 图像、几何、质量统计都按规范列序；条件几何（yaw）与 raw6 clean 几何分开计算。
    - 训练时可传 ``subset_seed + epoch_value``，按 ``sample_camera_subset`` 抽 1–6 路子集。
    """

    def __init__(self, dataset, data_root, *, camera=None, cameras=None, condition="clean",
                 target_hw=(378, 672), native_hw=(900, 1600), keep_names=None,
                 subset_seed=None, epoch_value=None, subset_k=(1, 6), image_loader=None,
                 quality_window=15, quality_saturation_level=250, compute_quality=True):
        self.dataset = dataset
        self.data_root = str(data_root)
        if cameras is None:
            cameras = (camera,) if camera is not None else CAMERA_ORDER
        cameras = tuple(cameras)
        unknown = [name for name in cameras if name not in CAMERA_ORDER]
        if unknown:
            raise ValueError(f"未知相机：{unknown}")
        ordered = tuple(name for name in CAMERA_ORDER if name in set(cameras))
        if not ordered:
            raise ValueError("reader 至少需要一个活动相机")
        if len(set(ordered)) != len(cameras):
            raise ValueError(f"相机重复：{cameras}")
        self.cameras = ordered
        self.target_hw = (int(target_hw[0]), int(target_hw[1]))
        self.native_hw = (int(native_hw[0]), int(native_hw[1]))
        self.subset_seed = None if subset_seed is None else int(subset_seed)
        self.epoch_value = epoch_value
        self.subset_k = (int(subset_k[0]), int(subset_k[1]))
        self.quality_window = int(quality_window)
        self.quality_saturation_level = int(quality_saturation_level)
        self.compute_quality = bool(compute_quality)
        self.image_loader = image_loader
        self.image_reads = 0
        self.last_meta = None
        self.condition = None
        self.spec = None
        self.set_condition(condition, keep_names=keep_names)
        # 上游 get_data 稍后会被替换成本 reader，先绑定原始函数，避免递归。
        self.original = type(dataset).get_data

    @property
    def views(self):
        return len(self.cameras)

    def set_condition(self, condition, keep_names=None):
        self.condition = str(condition)
        self.spec = condition_spec(self.condition, keep_names=keep_names)
        return self.spec

    def __len__(self):
        return len(self.dataset)

    def _read_points(self, index):
        dataset = self.dataset
        had = hasattr(dataset, "with_images")
        previous = getattr(dataset, "with_images", None)
        try:
            dataset.with_images = False
            return self.original(dataset, index)
        finally:
            if had:
                dataset.with_images = previous

    def _default_loader(self, path):
        if self.image_loader is not None:
            return self.image_loader(path)
        import imageio.v3 as imageio

        return imageio.imread(path)

    def _load_images(self, index, info, keep_names):
        cameras = info["cams"]
        kept = set(keep_names)
        loaded = [None] * len(self.cameras)
        shape = None
        for position, name in enumerate(self.cameras):
            if name not in kept:
                continue
            camera = cameras[name]
            if "data_path" not in camera:
                raise ValueError(f"相机 {name} 缺少 data_path，无法读取图像")
            path = os.path.join(self.data_root, "raw", str(camera["data_path"]))
            image = np.asarray(self._default_loader(path))
            if image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(f"相机 {name} 图像形状非法：{image.shape}")
            if tuple(image.shape[:2]) != self.native_hw:
                raise ValueError(f"相机 {name} 图像尺寸 {image.shape[:2]} 与协议 native_hw "
                                 f"{self.native_hw} 不一致")
            loaded[position] = image
            self.image_reads += 1
            if shape is None:
                shape = image.shape
        if shape is None:
            return None
        height, width = int(shape[0]), int(shape[1])
        stack = [image if image is not None else np.zeros((height, width, 3), dtype=np.uint8)
                 for image in loaded]
        return np.stack(stack, axis=0)

    def __call__(self, index):
        from pointcloud_lab.proposal_data import camera_geometry

        import quality

        raw = self._read_points(index)
        data_list = self.dataset.data_list
        info = data_list[index % len(data_list)]
        cameras = info["cams"]
        missing = [name for name in self.cameras if name not in cameras]
        if missing:
            raise ValueError(f"帧 {raw.get('name')} 缺少活动相机 {missing}")
        coord = np.asarray(raw["coord"], dtype=np.float64)
        count = len(coord)
        if coord.ndim != 2 or coord.shape[1] != 3:
            raise ValueError(f"点坐标形状非法：{coord.shape}")
        if self.subset_seed is not None:
            epoch = int(self.epoch_value.value) if self.epoch_value is not None else 0
            keep_names = sample_camera_subset(self.subset_seed, epoch, int(index), self.cameras,
                                              k_min=self.subset_k[0], k_max=self.subset_k[1])
            spec = condition_spec(self.condition, keep_names=keep_names)
        else:
            spec = self.spec
        keep_names = spec.keep_names
        keep_mask = np.asarray([name in set(keep_names) for name in self.cameras], dtype=bool)
        active_indices = np.asarray([CAMERA_ORDER.index(name) for name in self.cameras],
                                    dtype=np.int64)
        cams_active = {name: cameras[name] for name in self.cameras}

        image = None
        quality_stats = np.zeros((count, len(self.cameras), 3), dtype=np.float32)
        if spec.read_images and bool(keep_mask.any()):
            stack = self._load_images(index, info, keep_names)
            image = corrupt_cameras(stack, spec.image)
        geometry = camera_geometry(coord, cams_active, self.native_hw, spec.geometry)
        geometry_uv = np.asarray(geometry["image_coord"], dtype=np.float64)
        geometry_mask = np.asarray(geometry["image_mask"], dtype=bool)
        geometry_depth = np.asarray(geometry["lab_depth"], dtype=np.float64)

        raw_names = tuple(name for name in CAMERA_ORDER if name in cameras)
        if len(raw_names) != len(CAMERA_ORDER):
            raw_names = self.cameras
        raw_cams = {name: cameras[name] for name in raw_names}
        clean_geometry = camera_geometry(coord, raw_cams, self.native_hw, "clean")
        scale = np.asarray([self.target_hw[1] / float(self.native_hw[1]),
                            self.target_hw[0] / float(self.native_hw[0])], dtype=np.float64)
        raw6_uv = (np.asarray(clean_geometry["image_coord"], dtype=np.float64) * scale).astype(np.float32)
        raw6_depth = np.asarray(clean_geometry["lab_depth"], dtype=np.float32).copy()
        raw6_mask = np.asarray(clean_geometry["image_mask"], dtype=bool).copy()
        if raw6_mask.shape[1] == len(CAMERA_ORDER):
            # 目标分辨率边界（缩放后自然仍在图内；保留显式检查）
            inside = np.isfinite(raw6_uv).all(-1) & (raw6_uv[..., 0] >= 0) & \
                (raw6_uv[..., 0] < self.target_hw[1]) & (raw6_uv[..., 1] >= 0) & \
                (raw6_uv[..., 1] < self.target_hw[0])
            raw6_mask &= inside

        if spec.read_images and image is not None:
            if self.compute_quality:
                valid_for_quality = geometry_mask & keep_mask[None, :]
                quality_stats = quality.camera_stats(
                    image, geometry_uv, valid_for_quality, window=self.quality_window,
                    saturation_level=self.quality_saturation_level)
            image_coord = geometry_uv.astype(np.float32)
            image_mask = (geometry_mask & keep_mask[None, :]).astype(bool)
            geometry_visible = image_mask.copy()
            lab_depth = geometry_depth.astype(np.float32)
        else:
            # 0-Cam / 未保留任何相机：给目标分辨率几何与全 False 掩码，不返回 image 键。
            image_coord = (geometry_uv * scale).astype(np.float32)
            image_mask = np.zeros((count, len(self.cameras)), dtype=bool)
            geometry_visible = np.zeros((count, len(self.cameras)), dtype=bool)
            lab_depth = geometry_depth.astype(np.float32)
            quality_stats = np.zeros((count, len(self.cameras), 3), dtype=np.float32)

        frame = {
            "coord": raw["coord"], "strength": raw["strength"], "segment": raw["segment"],
            "name": raw["name"],
            "image_coord": image_coord, "image_mask": image_mask, "lab_depth": lab_depth,
            "raw6_uv": raw6_uv, "raw6_depth": raw6_depth, "raw6_mask": raw6_mask,
            "lab_quality": quality_stats, "active_cameras": active_indices,
        }
        if image is not None:
            frame["image"] = image
        self.last_meta = {
            "name": raw["name"],
            "condition": self.condition,
            "keep_names": tuple(keep_names),
            "active_cameras": active_indices.copy(),
            "camera_names": tuple(self.cameras),
            "raw6_names": tuple(raw_names),
            "origin_coord": np.asarray(raw["coord"], dtype=np.float32).copy(),
            "origin_segment": np.asarray(raw["segment"]).reshape(-1).copy(),
            "raw6_uv": raw6_uv.copy(), "raw6_depth": raw6_depth.copy(), "raw6_mask": raw6_mask.copy(),
            "geometry_visible": geometry_visible.copy(),
            "image": None,
        }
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
    """固定六路批处理：Mix3D 概率必须为 0；修正头逐点键由本类自行拼接，不依赖上游 collate。"""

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
    """上游 DITR 配置覆盖：无 Mix3D、不联网、无额外 hooks；图像/点增广原样保留。"""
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
