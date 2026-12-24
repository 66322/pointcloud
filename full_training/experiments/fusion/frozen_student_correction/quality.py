"""修正头 V 分支的局部图像质量系数 g（逐点、逐视角，只看该点自己投影窗口内的像素）。

口径（六路 FSC 包链质量包）：

- 质量统计只用**该点自己投影位置附近**的局部图像窗：亮度、255 饱和率、Laplacian 锐度。
  不读取、不聚合同体素其它点的视觉统计，也不跨点取图像块；窗口只围绕该点自己的 ``uv``。
- 归一化参数（每个统计量的均值/标准差）**只在训练集**上拟合，随 PCA 一起在
  ``train.py --fit-pca`` 中写出；评测与训练都只读取这份训练集参数，禁止用验证集拟合。
- 质量系数在 ``CorrectionHead`` 输出 ``delta`` **之后**调制 V 的修正量：
  ``score = z + m * g * delta_V``；P 头只用点上下文，不受图像质量影响（``g_P = 1``）。
- ``g = 1`` 消融配置（``quality.enabled=false``）直接返回全 1，与关闭质量调制的路径逐位相同。

逐视角系数::

    z_k   = (s_k - mean_k) / std_k          k ∈ {brightness, saturation, sharpness}
    q_v   = mean_k z_k^2
    g_v   = exp(-0.5 * max(q_v - tail, 0))
    g_i   = mean_{v: mask[i,v]} g_v         （无合法视角的点取 1；δ 本来也不会作用到它）

归一化参数只来自训练集；``tail=1`` 表示平均标准化偏差在 1 个标准差以内时不衰减，
超过后按平方偏差指数衰减，使暗光、过曝、模糊等分布外局部图像得到更小的视觉修正量。
"""
import json
import os
from pathlib import Path

import numpy as np
import torch

STATS = ("brightness", "saturation", "sharpness")
DEFAULT_WINDOW = 15
DEFAULT_SATURATION_LEVEL = 250
DEFAULT_TAIL = 1.0
DEFAULT_LAMBDA = 1.0
DEFAULT_EPS = 1e-6


def _atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return path


def local_stats(image, uv, valid=None, *, window=DEFAULT_WINDOW,
                saturation_level=DEFAULT_SATURATION_LEVEL):
    """单张原生分辨率 RGB 图上，逐投影点的局部窗统计：返回 ``[N, 3]`` float32。

    ``image`` 为 ``[H, W, 3]`` uint8（腐蚀后的图像）；``uv`` 为 ``[N, 2]`` 该视角原始像素坐标；
    ``valid`` 为可选 ``[N]`` 布尔（默认所有点）。窗口统计只用该点周围 ``window x window`` 的像素，
    不涉及其它点的位置或标签。无效坐标返回 0（随后由合法视角掩码排除）。
    """
    from scipy.ndimage import laplace, uniform_filter

    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f"局部质量统计需要 [H,W,3] RGB 图像，实际 {rgb.shape}")
    height, width = rgb.shape[:2]
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    count = len(uv)
    output = np.zeros((count, len(STATS)), dtype=np.float32)
    if valid is None:
        valid = np.ones(count, dtype=bool)
    else:
        valid = np.asarray(valid, dtype=bool).reshape(-1)
    if len(valid) != count:
        raise ValueError(f"valid 长度 {len(valid)} 与 uv 点数 {count} 不一致")
    finite = np.isfinite(uv).all(1)
    inside = finite & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    if not bool((valid & inside).any()):
        return output
    levels = np.asarray(rgb, dtype=np.float32)
    scale = 255.0 if np.asarray(rgb).dtype == np.uint8 else 1.0
    levels = levels / scale
    gray = levels.mean(-1)
    saturated = (levels.max(-1) >= float(saturation_level) / 255.0).astype(np.float32)
    sharp = np.abs(laplace(gray))
    size = int(window)
    brightness_map = uniform_filter(gray, size=size, mode="nearest")
    saturation_map = uniform_filter(saturated, size=size, mode="nearest")
    sharpness_map = uniform_filter(sharp, size=size, mode="nearest")
    pixels = np.floor(uv + 0.5).astype(np.int64)
    pixels[:, 0] = pixels[:, 0].clip(0, width - 1)
    pixels[:, 1] = pixels[:, 1].clip(0, height - 1)
    rows = pixels[:, 1]
    columns = pixels[:, 0]
    take = valid & inside
    output[take, 0] = brightness_map[rows[take], columns[take]]
    output[take, 1] = saturation_map[rows[take], columns[take]]
    output[take, 2] = sharpness_map[rows[take], columns[take]]
    return output


def camera_stats(images, uv, mask, *, window=DEFAULT_WINDOW,
                 saturation_level=DEFAULT_SATURATION_LEVEL):
    """六路逐视角局部图像统计：``images [V,H,W,3]``、``uv [N,V,2]``、``mask [N,V]`` → ``[N,V,3]``。

    每个 ``(point, view)`` 只用自己的 ``uv[:, v]`` 在自己的视角图像上取局部窗；未使用的视角、
    非法坐标与 ``mask=False`` 的位置保持 0，不会拿别的视角或别的点的像素补位。
    """
    images = np.asarray(images)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"camera_stats 需要 [V,H,W,3] 图像，实际 {images.shape}")
    uv = np.asarray(uv, dtype=np.float64)
    if uv.ndim == 2:
        uv = uv[:, None, :]
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim == 1:
        mask = mask[:, None]
    if uv.ndim != 3 or uv.shape[-1] != 2 or mask.shape != uv.shape[:2] or images.shape[0] != uv.shape[1]:
        raise ValueError(f"camera_stats 形状不匹配：images{images.shape} uv{uv.shape} mask{mask.shape}")
    count, views = mask.shape
    output = np.zeros((count, views, len(STATS)), dtype=np.float32)
    for view in range(views):
        active = mask[:, view]
        if not bool(active.any()):
            continue
        output[:, view] = local_stats(images[view], uv[:, view], active, window=window,
                                      saturation_level=saturation_level)
    return output


def fit(vectors):
    """用训练集合法视角的局部统计拟合逐统计量均值/标准差（只允许训练集调用）。"""
    data = np.asarray(vectors, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != len(STATS):
        raise ValueError(f"质量归一化输入应为 [N,{len(STATS)}]，实际 {data.shape}")
    if len(data) == 0:
        raise ValueError("没有合法的训练集质量统计，无法拟合归一化参数")
    mean = data.mean(0)
    std = data.std(0)
    std = np.where(std > 1e-6, std, 1.0)
    return {"stats": list(STATS), "mean": [float(value) for value in mean],
            "std": [float(value) for value in std], "count": int(len(data))}


def fit_moments(total, total_sq, count):
    """流式拟合（训练集帧逐帧累加一阶/二阶矩），与 ``fit`` 的均值/标准差同口径。"""
    count = int(count)
    if count <= 0:
        raise ValueError("没有合法的训练集质量统计，无法拟合归一化参数")
    mean = np.asarray(total, dtype=np.float64) / count
    second = np.asarray(total_sq, dtype=np.float64) / count
    variance = np.clip(second - mean * mean, 0.0, None)
    std = np.sqrt(variance)
    std = np.where(std > 1e-6, std, 1.0)
    return {"stats": list(STATS), "mean": [float(value) for value in mean],
            "std": [float(value) for value in std], "count": count}


def save(path, state, *, provenance=None):
    payload = {"kind": "fsc_local_image_quality_normalization", "stats": list(STATS),
               "mean": [float(value) for value in state["mean"]],
               "std": [float(value) for value in state["std"]],
               "count": int(state.get("count", 0)),
               "fit_split": "train",
               "provenance": dict(provenance or {})}
    return _atomic_json(path, payload)


def load(path):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"找不到质量归一化文件：{path}（先跑一次 train.py --fit-pca；或用 g=1 消融配置）")
    state = json.loads(path.read_text(encoding="utf-8"))
    if list(state.get("stats", [])) != list(STATS):
        raise SystemExit(f"质量归一化统计量不符：{state.get('stats')} != {list(STATS)}")
    if state.get("fit_split") != "train":
        raise SystemExit(f"质量归一化必须只在训练集拟合：{path} fit_split={state.get('fit_split')!r}")
    mean, std = state.get("mean"), state.get("std")
    if not isinstance(mean, list) or not isinstance(std, list) or len(mean) != len(STATS) \
            or len(std) != len(STATS):
        raise SystemExit(f"质量归一化文件缺少 mean/std：{path}")
    std = [float(value) if float(value) > 1e-6 else 1.0 for value in std]
    state["mean"], state["std"] = [float(value) for value in mean], std
    return state


def coefficients(stats, mask, norm=None, *, enabled=True, tail=DEFAULT_TAIL,
                 lam=DEFAULT_LAMBDA, eps=DEFAULT_EPS):
    """逐点质量系数 g：[N,V,3] 局部统计 + [N,V] 合法视角掩码 → [N] float32，值域 (0,1]。

    ``enabled=False``（g=1 消融）直接返回全 1；``norm`` 缺失时若要启用质量调制必须报错，
    不允许在评测/训练时用当前批次统计量偷偷归一化。
    """
    if torch.is_tensor(mask):
        valid = mask.bool()
    else:
        valid = torch.as_tensor(mask, dtype=torch.bool)
    if valid.ndim == 1:
        valid = valid[:, None]
    count = valid.sum(-1)
    if not enabled:
        return torch.ones(len(valid), dtype=torch.float32, device=valid.device)
    if norm is None:
        raise ValueError("启用质量调制需要训练集拟合的 quality_norm（禁止用当前批次/验证集统计量）")
    if torch.is_tensor(stats):
        values = stats.float()
        device = values.device
    else:
        values = torch.as_tensor(stats, dtype=torch.float32)
        device = valid.device
        values = values.to(device)
    valid = valid.to(device)
    if values.ndim != 3 or values.shape[:2] != valid.shape or values.shape[-1] != len(STATS):
        raise ValueError(f"质量统计形状应为 [N,V,{len(STATS)}] 且与 mask{tuple(valid.shape)} 对齐，"
                         f"实际 {tuple(values.shape)}")
    mean = torch.as_tensor(norm["mean"], dtype=torch.float32, device=device)
    std = torch.as_tensor(norm["std"], dtype=torch.float32, device=device)
    z = (values - mean) / std.clamp_min(1e-6)
    q = z.pow(2).mean(-1)
    g_view = torch.exp(-0.5 * float(lam) * torch.clamp(q - float(tail), min=0.0))
    total = (g_view * valid.to(g_view.dtype)).sum(-1)
    g = total / count.to(g_view.dtype).clamp_min(1.0)
    g = torch.where(count > 0, g, torch.ones_like(g))
    return g.clamp(min=float(eps), max=1.0)


def summary(state):
    if state is None:
        return {"enabled": False, "mode": "g1", "g": 1.0}
    return {"enabled": True, "stats": list(state.get("stats", STATS)),
            "mean": [round(float(value), 8) for value in state["mean"]],
            "std": [round(float(value), 8) for value in state["std"]],
            "count": int(state.get("count", 0)), "fit_split": state.get("fit_split", "train")}
