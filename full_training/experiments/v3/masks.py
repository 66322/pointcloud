"""V3 三层逐视角掩码与固定区域（协议 02 §3「三层掩码」）。

本模块只做纯张量计算，不依赖上游 pointcept / 数据 / GPU，供 ``pipeline.NamedCameraReader``、
现有 F05a/F01a/F04b 模型入口与离线统计共用同一份定义：

1. ``raw6[N,6]``：**未施加工况**的原始投影掩码副本，列序按相机名校准为 ``CAMERA_ORDER``
   （``CAM_FRONT`` 在第 0 列）。固定区 ``front/other/outside`` 只由它决定，与工况开关无关：
   ``front = raw6[:, CAM_FRONT]``、``other = any(raw6) & ~front``、``outside = ~any(raw6)``。
   三区互斥且和为全场；``overlap = sum(raw6) >= 2`` 独立统计，不是第四个互斥区。
2. ``available = raw6 & keep_camera``：设备开关（clean 全开 / only_front 只前视 / none 全关）。
3. ``legal = available & finite(u,v) & 0 <= u < W & 0 <= v < H``：在 ``coord / patch_size``
   的视觉特征网格坐标下判断；采用变换后的像素坐标与实测特征图尺寸。相机掩码关闭的列即使
   含 NaN/inf 也只在**该列**判为非法，不会连坐同点其它有效相机。
4. ``write_views = legal & accepted``（可选深度筛选）：``accepted`` 缺省表示不做深度拒绝，
   ``write_views`` 与 ``legal`` 逐位相同；仅 F05a-Z 类显式变体传 ``accepted``。

输入支持 ``torch.Tensor`` 或 ``numpy.ndarray``，输出与主要输入同类型；非法形状、非法相机名、
非法相机集合、非正 patch/网格尺寸一律 ``ValueError``，不静默改列序或退回近似。

注意：``raw6`` 列序是数据原始顺序时，调用方必须传 ``names``（``dataset.data_list[index]["cams"]``），
本模块按相机名重排到 ``CAMERA_ORDER``；只接受六路具名相机的排列，不接受缺路/多路/重名。
"""
from __future__ import annotations

import numpy as np
import torch

# 与 pipeline.RING 一致的固定相机顺序：CAM_FRONT 必须是第 0 列。
CAMERA_ORDER = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
                "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
FRONT_CAMERA = "CAM_FRONT"
FRONT_INDEX = CAMERA_ORDER.index(FRONT_CAMERA)
RAW_VIEWS = len(CAMERA_ORDER)

REGIONS = ("front", "other", "outside")
CONDITIONS = ("clean", "only_front", "none")
# 设备开关：只决定送给模型的 available 视角，不改变 raw6 与固定区。
CONDITION_CAMERAS = {
    "clean": CAMERA_ORDER,
    "only_front": (FRONT_CAMERA,),
    "none": (),
}


def _is_torch(value):
    return isinstance(value, torch.Tensor)


def _as_bool(value):
    if _is_torch(value):
        return value.bool()
    return np.asarray(value, dtype=bool)


def _as_int(value):
    if _is_torch(value):
        return value.long()
    return np.asarray(value, dtype=np.int64)


def _shape(value):
    return tuple(int(size) for size in value.shape)


def camera_permutation(names, order=CAMERA_ORDER):
    """原始列序 -> 规范列序的列索引；names 必须是六路具名相机的一个排列。"""
    names = tuple(str(name) for name in names)
    order = tuple(str(name) for name in order)
    if len(names) != len(order) or len(set(names)) != len(names) or set(names) != set(order):
        raise ValueError(f"相机列必须与协议六路具名相机一一对应：得到 {names}，要求集合 {order}")
    position = {name: index for index, name in enumerate(names)}
    return tuple(position[name] for name in order)


def canonicalize_views(views, names, order=CAMERA_ORDER):
    """把原始列序的逐视角张量按相机名重排为 ``CAMERA_ORDER`` 列序。"""
    views = _as_bool(views)
    if views.ndim < 1 or views.shape[-1] != len(names):
        raise ValueError(f"逐视角张量最后一维 {views.shape[-1] if views.ndim else None} "
                         f"与相机数 {len(names)} 不一致")
    permutation = camera_permutation(names, order)
    if tuple(permutation) == tuple(range(len(order))):
        return views
    if _is_torch(views):
        return views[..., list(permutation)]
    return views[..., list(permutation)]


def keep_camera_mask(keep_camera, names=CAMERA_ORDER):
    """设备开关 -> 规范列序的 6 维布尔掩码。

    ``keep_camera`` 可为：条件名 ``"clean"/"only_front"/"none"``；相机名集合（如
    ``("CAM_FRONT",)`` 或 ``{"CAM_FRONT", "CAM_BACK"}``）；或规范列序的 6 维布尔/0-1 向量。
    未知相机名、缺路/多路、长度不符都直接报错（非法相机集合报错）。
    """
    names = tuple(str(name) for name in names)
    if len(names) != RAW_VIEWS or set(names) != set(CAMERA_ORDER):
        raise ValueError(f"相机列必须与协议六路具名相机一一对应：得到 {names}")
    # 无论哪种写法，输出都按规范列序 CAMERA_ORDER 排列；raw6 也已校准到同一列序。
    if isinstance(keep_camera, str):
        if keep_camera not in CONDITION_CAMERAS:
            raise ValueError(f"未知设备开关 {keep_camera!r}（可选 {CONDITIONS}）")
        chosen = set(CONDITION_CAMERAS[keep_camera])
        return np.array([name in chosen for name in CAMERA_ORDER], dtype=bool)
    if isinstance(keep_camera, (torch.Tensor, np.ndarray)):
        vector = _as_int(keep_camera).reshape(-1)
        count = vector.numel() if _is_torch(vector) else vector.size
        if count != RAW_VIEWS:
            raise ValueError(f"相机开关向量长度必须为 {RAW_VIEWS}，实际 {count}")
        raw = vector.detach().cpu().tolist() if _is_torch(vector) else vector.tolist()
    elif isinstance(keep_camera, (list, tuple)):
        items = list(keep_camera)
        if len(items) == RAW_VIEWS and all(isinstance(item, (bool, int, np.bool_)) for item in items):
            raw = [int(item) for item in items]
        else:
            chosen_list = [str(item) for item in items]
            unknown = sorted(set(chosen_list) - set(CAMERA_ORDER))
            if unknown:
                raise ValueError(f"未知相机名 {unknown}（合法集合 {CAMERA_ORDER}）")
            if len(set(chosen_list)) != len(chosen_list):
                raise ValueError(f"相机名集合有重复：{chosen_list}")
            chosen = set(chosen_list)
            raw = [1 if name in chosen else 0 for name in CAMERA_ORDER]
    elif isinstance(keep_camera, (set, frozenset)):
        chosen = set(str(item) for item in keep_camera)
        unknown = sorted(chosen - set(CAMERA_ORDER))
        if unknown:
            raise ValueError(f"未知相机名 {unknown}（合法集合 {CAMERA_ORDER}）")
        raw = [1 if name in chosen else 0 for name in CAMERA_ORDER]
    else:
        raise ValueError(f"不支持的 keep_camera 类型：{type(keep_camera).__name__}")
    if any(value not in (0, 1) for value in raw):
        raise ValueError(f"相机开关向量只能是 0/1，实际 {raw}")
    return np.array([bool(value) for value in raw], dtype=bool)


def _to_device(value, reference):
    if _is_torch(reference):
        return torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
    return np.asarray(value, dtype=reference.dtype)


def available_views(raw6, keep_camera="clean", names=CAMERA_ORDER):
    """``available = canonical(raw6) & keep_camera``（规范列序输出）。"""
    raw = canonicalize_views(raw6, tuple(names))
    if raw.ndim < 1 or raw.shape[-1] != RAW_VIEWS:
        raise ValueError(f"raw6 最后一维必须为 {RAW_VIEWS}，实际 {_shape(raw)}")
    keep = keep_camera_mask(keep_camera, tuple(names))
    if _is_torch(raw):
        keep = torch.as_tensor(keep, dtype=torch.bool, device=raw.device)
    return raw & keep


def legal_views(image_coord, available, patch_size, feature_hw):
    """``legal = available & finite(u,v) & 0 <= u < W & 0 <= v < H``（``u,v = coord/patch``）。

    ``image_coord``: (..., 6, 2) 像素坐标（变换后）；``available``: (..., 6) 布尔；
    ``feature_hw``: 特征图 ``(H, W)``；``patch_size``: 正数。NaN/inf 与越界只使**该视角**非法；
    掩码关闭的视角即使坐标非有限也保持非法且不连坐其它视角。
    """
    coord = image_coord if _is_torch(image_coord) or isinstance(image_coord, np.ndarray) \
        else np.asarray(image_coord)
    if _is_torch(coord):
        coord = coord.to(torch.float64) if coord.dtype not in (torch.float32, torch.float64) else coord
    else:
        coord = np.asarray(coord, dtype=np.float64)
    if coord.ndim < 2 or coord.shape[-1] != 2:
        raise ValueError(f"image_coord 最后一维必须为 2，实际 {_shape(coord)}")
    views = _as_bool(available)
    if views.shape != coord.shape[:-1]:
        raise ValueError(f"available{_shape(views)} 与 image_coord{_shape(coord)} 的逐视角形状不一致")
    try:
        height, width = (int(feature_hw[0]), int(feature_hw[1]))
        patch = float(patch_size)
    except (TypeError, IndexError, ValueError) as error:
        raise ValueError(f"feature_hw/patch_size 非法：{feature_hw!r}/{patch_size!r}") from error
    if height <= 0 or width <= 0 or not np.isfinite(patch) or patch <= 0:
        raise ValueError(f"feature_hw/patch_size 必须为正：{feature_hw!r}/{patch_size!r}")
    if _is_torch(views) != _is_torch(coord):
        if _is_torch(views):
            coord = torch.as_tensor(coord, dtype=torch.float32, device=views.device)
        else:
            views = torch.as_tensor(views, dtype=torch.bool, device=coord.device) \
                if _is_torch(coord) else np.asarray(views, dtype=bool)
    uv = coord / patch
    finite = torch.isfinite(uv).all(-1) if _is_torch(uv) else np.isfinite(uv).all(-1)
    inside = ((uv[..., 0] >= 0) & (uv[..., 0] < width)
              & (uv[..., 1] >= 0) & (uv[..., 1] < height))
    return views & finite & inside


def regions(raw6, names=CAMERA_ORDER):
    """固定三区（互斥且和为全场）与独立 overlap。

    返回 ``dict(front, other, outside, overlap)``，逐点布尔；``raw6`` 先按 ``names`` 校准列序。
    ``overlap = sum(raw6) >= 2`` 与三区可同时为真，不参与三区划分，也不计入三区之和。
    """
    raw = canonicalize_views(raw6, tuple(names))
    if raw.ndim < 1 or raw.shape[-1] != RAW_VIEWS:
        raise ValueError(f"raw6 最后一维必须为 {RAW_VIEWS}，实际 {_shape(raw)}")
    any_view = raw.any(-1)
    front = raw[..., FRONT_INDEX]
    other = any_view & ~front
    outside = ~any_view
    if _is_torch(raw):
        overlap = raw.to(torch.int32).sum(-1) >= 2
    else:
        overlap = raw.astype(np.int32).sum(-1) >= 2
    return {"front": front, "other": other, "outside": outside, "overlap": overlap}


def write_views(legal, accepted=None):
    """``write_views = legal & accepted``；``accepted=None`` 时不做深度拒绝，与 legal 逐位相同。

    ``accepted`` 形状必须与 ``legal`` 一致（逐点逐视角，布尔；非布尔按非零解释前先要求 0/1/布尔）。
    """
    legal = _as_bool(legal)
    if legal.ndim < 1 or legal.shape[-1] != RAW_VIEWS:
        raise ValueError(f"legal 最后一维必须为 {RAW_VIEWS}，实际 {_shape(legal)}")
    if accepted is None:
        return legal.clone() if _is_torch(legal) else legal.copy()
    accepted = _as_bool(accepted)
    if _shape(accepted) != _shape(legal):
        raise ValueError(f"accepted{_shape(accepted)} 与 legal{_shape(legal)} 形状不一致")
    if _is_torch(legal) and not _is_torch(accepted):
        accepted = torch.as_tensor(accepted, dtype=torch.bool, device=legal.device)
    if _is_torch(accepted) and not _is_torch(legal):
        legal = torch.as_tensor(legal, dtype=torch.bool, device=accepted.device)
    return legal & accepted


def layer_masks(raw6, image_coord, *, names=CAMERA_ORDER, keep_camera="clean",
                patch_size=14, feature_hw=(27, 48), accepted=None):
    """一次算齐四层掩码、固定区与 overlap（列序均为 ``CAMERA_ORDER``）。"""
    names = tuple(str(name) for name in names)
    if not _is_torch(image_coord) and not isinstance(image_coord, np.ndarray):
        image_coord = np.asarray(image_coord)
    raw = canonicalize_views(raw6, names)
    if raw.ndim < 1 or raw.shape[-1] != RAW_VIEWS:
        raise ValueError(f"raw6 最后一维必须为 {RAW_VIEWS}，实际 {_shape(raw)}")
    if _is_torch(image_coord) and not _is_torch(raw):
        raw = torch.as_tensor(raw, dtype=torch.bool, device=image_coord.device)
    if not _is_torch(image_coord) and _is_torch(raw):
        image_coord = torch.as_tensor(image_coord, dtype=torch.float32, device=raw.device)
    coord = image_coord
    if _shape(coord)[:-1] != _shape(raw):
        raise ValueError(f"image_coord{_shape(coord)} 与 raw6{_shape(raw)} 逐视角形状不一致")
    available = raw & _to_device(keep_camera_mask(keep_camera, names), raw)
    legal = legal_views(coord, available, patch_size, feature_hw)
    written = write_views(legal, accepted)
    return {"raw6": raw, "available": available, "legal": legal, "write_views": written,
            "regions": regions(raw), "overlap": regions(raw)["overlap"],
            "camera_order": CAMERA_ORDER, "condition": keep_camera}


def counts_by_view(mask):
    """逐视角计数（最后一维 6，规范列序）；非法形状报错。用于统计/测试。"""
    mask = _as_bool(mask)
    if mask.ndim < 1 or mask.shape[-1] != RAW_VIEWS:
        raise ValueError(f"逐视角掩码最后一维必须为 {RAW_VIEWS}，实际 {_shape(mask)}")
    if _is_torch(mask):
        return [int(value) for value in mask.reshape(-1, RAW_VIEWS).sum(0).tolist()]
    return [int(value) for value in mask.reshape(-1, RAW_VIEWS).sum(0).tolist()]


def partition_report(raw6, names=CAMERA_ORDER):
    """固定区计数与不变量核对；返回普通 Python 数字（可直接写 JSON）。"""
    parts = regions(raw6, names)
    raw = canonicalize_views(raw6, tuple(names))
    front, other, outside, overlap = (parts["front"], parts["other"],
                                      parts["outside"], parts["overlap"])
    n = int(raw.shape[0]) if raw.ndim >= 1 else 0
    if _is_torch(raw):
        tone = lambda value: int(value.sum().item())
    else:
        tone = lambda value: int(value.sum())
    pairwise_disjoint = not bool((front & other).any()) and not bool((front & outside).any()) \
        and not bool((other & outside).any())
    exhaustive = bool((front | other | outside).all()) if n else True
    return {
        "points": n,
        "front": tone(front), "other": tone(other), "outside": tone(outside),
        "overlap": tone(overlap),
        "front_plus_other_plus_outside": tone(front) + tone(other) + tone(outside),
        "pairwise_disjoint": pairwise_disjoint,
        "exhaustive": exhaustive,
        "camera_counts": counts_by_view(raw),
    }
