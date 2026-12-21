"""V3 深度投影风险（协议 02 §3「深度与同块」；v3_protocol.json projection 段）。

口径（全部单位米；默认 378×672 像素网格与 3×3 邻域）：

- **深度图**：同帧同相机、变换后 378×672 网格，用**所有可投影原始回波（含无标签点）**建图：
  仅取有限正深度 ``z > 0`` 的回波，在 ``(floor(v), floor(u))`` 落格取**最小**，再做裁边
  （clipped）的 3×3 最小值滤波。图像 block 仍以 ``floor(像素 / 14)`` 定位（见 02；本文件只做深度）。
- **gap**：``gap = max(0, z - zmin)``；查询点 z 非有限/非正或所在处无深度支持记 unknown。
- **tau**：``tau = 0.30 + 0.01 * z``。
- **unknown**：独立状态，**不按 0 填**：``gap/tau/zmin`` 在 unknown 处为 NaN（写 JSON/CSV 前由
  ``safe_number``/``residual_summary`` 转 null/空），``known=False``、``reject=False``。
- **拒绝**：仅对已知深度且 ``gap > tau`` 的视角拒绝（严格大于；``gap == tau`` 保留）。
  unknown 保留并单列（``accepted=True``、``unknown=True``），供 F05a-Z 显式变体使用。
- **无标签回波**：``depth_map`` / ``depth_residuals`` 只吃 ``z/u/v``，**不接受标签**，因此标签
  -1/255 的回波与有标签点平等参与深度竞争；``labelled_mask`` 只用于计分侧（不参与建图/竞争）。
- 默认只诊断不丢点：``write_views = legal & accepted`` 仅在显式变体里把 ``accepted`` 传入
  ``masks.write_views``；本文件 ``depth_filter`` 返回过滤结果与计数，不自行改模型行为。

所有函数为纯 CPU/GPU 可用的 torch 计算（numpy 输入会转 torch），不依赖上游 pointcept / 数据。
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import masks as v3_masks

IMAGE_H = 378
IMAGE_W = 672
DEPTH_WINDOW = 3
PATCH_SIZE = 14
TAU_INTERCEPT = 0.30      # 米
TAU_SLOPE = 0.01          # 米/米
NEAR_MAX_M = 0.30
JUMP_MIN_M = 1.00
IGNORE_LABELS = (-1, 255)
UNKNOWN_POLICY = "retain_and_flag"


def _float(value, dtype=torch.float64):
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    if value.is_floating_point() and value.dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        return value.to(torch.float64 if dtype == torch.float64 else dtype)
    return value.to(dtype)


def tau(z):
    """``tau = 0.30 + 0.01 * z``（米）；非有限 z 返回 NaN，不静默替换。"""
    z = _float(z)
    return TAU_INTERCEPT + TAU_SLOPE * z


def gap(z, zmin):
    """``gap = max(0, z - zmin)``；任一项非有限时返回 NaN（unknown 不当 0）。"""
    z, zmin = _float(z), _float(zmin)
    raw = z - zmin
    return torch.where(torch.isfinite(raw), torch.clamp(raw, min=0.0), torch.full_like(raw, float("nan")))


def positive_depth(z):
    """有限正深度回波（z>0 且有限）；NaN/inf/0/负值都不是有效深度证据。"""
    z = _float(z)
    return torch.isfinite(z) & (z > 0)


def labelled_mask(labels, ignore=IGNORE_LABELS):
    """计分侧：0..15 视为有标签；-1/255（及 ignore 集合）不计分。仅计数用，**不参与深度建图**。"""
    labels = torch.as_tensor(labels)
    mask = torch.ones_like(labels, dtype=torch.bool)
    for value in ignore:
        mask &= labels != int(value)
    return mask


def echo_geometry(z, u, v, height=IMAGE_H, width=IMAGE_W):
    """回波/查询点可落格条件：有限正 z、有限 u/v、``0 <= floor(u) < W``、``0 <= floor(v) < H``。"""
    z, u, v = _float(z), _float(u), _float(v)
    if z.reshape(-1).shape != u.reshape(-1).shape or z.reshape(-1).shape != v.reshape(-1).shape:
        raise ValueError(f"z/u/v 长度不一致：{tuple(z.shape)}/{tuple(u.shape)}/{tuple(v.shape)}")
    z, u, v = z.reshape(-1), u.reshape(-1), v.reshape(-1)
    if int(height) <= 0 or int(width) <= 0:
        raise ValueError(f"height/width 必须为正：{height}/{width}")
    finite = torch.isfinite(z) & torch.isfinite(u) & torch.isfinite(v) & (z > 0)
    col = torch.floor(torch.where(torch.isfinite(u), u, torch.zeros_like(u))).long()
    row = torch.floor(torch.where(torch.isfinite(v), v, torch.zeros_like(v))).long()
    in_bounds = (col >= 0) & (col < int(width)) & (row >= 0) & (row < int(height))
    return {"valid": finite & in_bounds, "row": row, "col": col,
            "positive": finite, "in_bounds": in_bounds}


def depth_map(z, u, v, height=IMAGE_H, width=IMAGE_W, window=DEPTH_WINDOW, *, echo_mask=None):
    """由回波建 3×3 最小正深度图，返回 ``(zmin, support)``。

    - ``zmin``: (H, W) float64；无支持格为 **NaN**（不是 0/inf 泄露到报表）。
    - ``support``: (H, W) bool；``zmin`` 有限处为真。
    - ``echo_mask``: 可选额外回波掩码（如"全部原始回波"或某相机筛选）；**仍不接收标签**。
    - ``window``: 奇数正数（裁边，不跨边界借值）；1 表示不做邻域最小。
    """
    window = int(window)
    if window < 1 or window % 2 == 0:
        raise ValueError(f"深度窗口必须为正奇数，实际 {window}")
    height, width = int(height), int(width)
    geometry = echo_geometry(z, u, v, height, width)
    valid = geometry["valid"]
    if echo_mask is not None:
        echo_mask = torch.as_tensor(echo_mask).reshape(-1).bool().to(valid.device)
        if echo_mask.numel() != valid.numel():
            raise ValueError(f"echo_mask 长度 {echo_mask.numel()} 与回波数 {valid.numel()} 不一致")
        valid = valid & echo_mask
    z_values = _float(z).reshape(-1)
    buffer = torch.full((height * width,), float("inf"), dtype=torch.float64, device=z_values.device)
    if bool(valid.any()):
        flat = geometry["row"][valid] * width + geometry["col"][valid]
        buffer.scatter_reduce_(0, flat, z_values[valid], reduce="amin", include_self=True)
    buffered = buffer.reshape(1, 1, height, width)
    if window > 1:
        radius = window // 2
        padded = F.pad(buffered, (radius, radius, radius, radius), mode="constant", value=float("inf"))
        # max_pool2d(-x) 取反即最小；inf 填充在取负后为 -inf，不会伪造支持。
        smoothed = -F.max_pool2d(-padded, kernel_size=window, stride=1)
    else:
        smoothed = buffered
    zmin_raw = smoothed.reshape(height, width)
    support = torch.isfinite(zmin_raw)
    zmin = torch.where(support, zmin_raw, torch.full_like(zmin_raw, float("nan")))
    return zmin, support


def sample_depth(zmin, support, u, v, height=IMAGE_H, width=IMAGE_W):
    """在深度图上按 ``floor(u), floor(v)`` 采样查询点的 zmin；无支持/越界为 NaN。"""
    zmin = _float(zmin).reshape(int(height), int(width))
    support = torch.as_tensor(support).reshape(int(height), int(width)).bool().to(zmin.device)
    u, v = _float(u).reshape(-1), _float(v).reshape(-1)
    if u.numel() != v.numel():
        raise ValueError(f"u/v 长度不一致：{u.numel()}/{v.numel()}")
    result = torch.full((u.numel(),), float("nan"), dtype=torch.float64, device=zmin.device)
    valid = torch.isfinite(u) & torch.isfinite(v)
    col = torch.floor(torch.where(valid, u, torch.zeros_like(u))).long()
    row = torch.floor(torch.where(valid, v, torch.zeros_like(v))).long()
    inside = valid & (col >= 0) & (col < int(width)) & (row >= 0) & (row < int(height))
    if bool(inside.any()):
        rows, cols = row[inside], col[inside]
        observed = support[rows, cols]
        keep = observed
        if bool(keep.any()):
            indices = inside.nonzero(as_tuple=True)[0][keep]
            result[indices] = zmin[rows[keep], cols[keep]]
    return result


def depth_residuals(z, u, v, height=IMAGE_H, width=IMAGE_W, window=DEPTH_WINDOW,
                    *, zmin_map=None, support_map=None, echo_mask=None,
                    tau_intercept=TAU_INTERCEPT, tau_slope=TAU_SLOPE):
    """逐回波/逐视角查询的深度风险：返回 ``zmin, known, gap, tau, reject, accepted, unknown``。

    ``zmin_map/support_map`` 给定时复用已建好的深度图（同帧同相机只建一次）；否则由同一批
    回波 ``z/u/v`` 建图后按各自 ``floor(u),floor(v)`` 采样。查询点自身 ``z`` 非有限/非正也记
    unknown（即使该像素有别的回波深度）。``reject = known & (gap > tau)``（严格大于）；
    ``accepted = ~reject``（unknown 保留）；``unknown = ~known``。所有数组与输入同形（展平后
    还原为 ``z`` 的原形状）。
    """
    z_t = _float(z)
    original_shape = tuple(z_t.shape)
    z_flat, u_flat, v_flat = z_t.reshape(-1), _float(u).reshape(-1), _float(v).reshape(-1)
    if not (z_flat.numel() == u_flat.numel() == v_flat.numel()):
        raise ValueError(f"z/u/v 长度不一致：{z_flat.numel()}/{u_flat.numel()}/{v_flat.numel()}")
    if zmin_map is None or support_map is None:
        zmin_map, support_map = depth_map(z, u, v, height, width, window, echo_mask=echo_mask)
    else:
        zmin_map = _float(zmin_map).reshape(int(height), int(width))
        support_map = torch.as_tensor(support_map).reshape(int(height), int(width)).bool().to(zmin_map.device)
        if zmin_map.shape != support_map.shape:
            raise ValueError(f"zmin_map/support_map 形状不一致：{tuple(zmin_map.shape)}/{tuple(support_map.shape)}")
    zmin_at = sample_depth(zmin_map, support_map, u, v, height, width)
    own_positive = torch.isfinite(z_flat) & (z_flat > 0)
    known = torch.isfinite(zmin_at) & own_positive
    zmin_known = torch.where(known, zmin_at, torch.full_like(zmin_at, float("nan")))
    raw_gap = z_flat - zmin_known
    gap_value = torch.where(torch.isfinite(raw_gap), torch.clamp(raw_gap, min=0.0),
                            torch.full_like(raw_gap, float("nan")))
    tau_value = tau_intercept + tau_slope * z_flat
    tau_value = torch.where(known, tau_value, torch.full_like(tau_value, float("nan")))
    reject = known & torch.isfinite(gap_value) & torch.isfinite(tau_value) & (gap_value > tau_value)
    accepted = ~reject
    unknown = ~known
    restore = lambda value: value.reshape(original_shape)
    return {
        "zmin": restore(zmin_known),
        "known": restore(known),
        "unknown": restore(unknown),
        "gap": restore(gap_value),
        "tau": restore(tau_value),
        "reject": restore(reject),
        "accepted": restore(accepted),
        "z": restore(z_flat),
    }


def depth_filter(legal, z, u, v, *, names=v3_masks.CAMERA_ORDER, height=IMAGE_H, width=IMAGE_W,
                 window=DEPTH_WINDOW, depth_height=None, depth_width=None, echo_mask=None):
    """F05a-Z 显式变体的逐视角深度筛选（默认不启用；调用方仅在显式开关下使用）。

    ``legal``: (..., 6) 逐视角合法掩码（规范列序）；``z/u/v``: (..., 6) 各视角的回波/查询深度与
    像素坐标（同帧同相机、变换后坐标）。**每个相机列单独建深度图**（不跨相机借用深度），
    同一列内用所有回波（推荐传全部原始回波，含无标签点）取 3×3 最小正深度，再按查询点自身
    ``floor(u),floor(v)`` 采样。返回 ``write_views``（legal & accepted）与诊断计数：
    ``unknown_views`` 保留在 write_views 中并单列，``rejected_views`` 被剔除，
    ``known_views``/``legal_views`` 为分母。unknown 不是 reject。
    """
    legal = v3_masks._as_bool(legal)
    if legal.ndim < 1 or legal.shape[-1] != v3_masks.RAW_VIEWS:
        raise ValueError(f"legal 最后一维必须为 {v3_masks.RAW_VIEWS}，实际 {tuple(legal.shape)}")
    z_t, u_t, v_t = _float(z), _float(u), _float(v)
    if tuple(z_t.shape) != tuple(legal.shape) or tuple(u_t.shape) != tuple(legal.shape) \
            or tuple(v_t.shape) != tuple(legal.shape):
        raise ValueError(f"z/u/v 形状必须与 legal{tuple(legal.shape)} 一致："
                         f"{tuple(z_t.shape)}/{tuple(u_t.shape)}/{tuple(v_t.shape)}")
    if echo_mask is not None:
        echo_mask = torch.as_tensor(echo_mask).bool()
        if tuple(echo_mask.shape) != tuple(legal.shape):
            raise ValueError(f"echo_mask 形状必须与 legal{tuple(legal.shape)} 一致：{tuple(echo_mask.shape)}")
    d_h = int(height if depth_height is None else depth_height)
    d_w = int(width if depth_width is None else depth_width)
    accepted = torch.zeros_like(legal, dtype=torch.bool)
    rejected = torch.zeros_like(legal, dtype=torch.bool)
    unknown = torch.zeros_like(legal, dtype=torch.bool)
    known = torch.zeros_like(legal, dtype=torch.bool)
    for view in range(v3_masks.RAW_VIEWS):
        mask_view = None if echo_mask is None else echo_mask[..., view]
        residuals = depth_residuals(z_t[..., view], u_t[..., view], v_t[..., view],
                                    d_h, d_w, window, echo_mask=mask_view)
        accepted[..., view] = residuals["accepted"]
        rejected[..., view] = residuals["reject"]
        unknown[..., view] = residuals["unknown"]
        known[..., view] = residuals["known"]
    if legal.is_cuda and not accepted.is_cuda:
        legal = legal.to(accepted.device)
    rejected_views = legal & rejected
    unknown_legal = legal & unknown
    known_legal = legal & known
    written = legal & accepted
    count = lambda value: int(value.sum().item()) if isinstance(value, torch.Tensor) else int(value.sum())
    legal_count = count(legal)
    rejected_count = count(rejected_views)
    unknown_count = count(unknown_legal)
    return {
        "write_views": written,
        "accepted": accepted,
        "rejected_views": rejected_views,
        "unknown_views": unknown_legal,
        "counts": {
            "legal_views": legal_count,
            "known_legal_views": count(known_legal),
            "unknown_legal_views": unknown_count,
            "rejected_views": rejected_count,
            "accepted_legal_views": count(written),
            "rejected_ratio": (rejected_count / legal_count) if legal_count else None,
            "unknown_ratio": (unknown_count / legal_count) if legal_count else None,
        },
    }


def safe_number(value, *, digits=6):
    """把 tensor 标量/float 转成 JSON 安全的有限 float 或 None；NaN/inf -> None（不写 NaN）。"""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"safe_number 需要标量，实际形状 {tuple(value.shape)}")
        value = value.detach().double().item()
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, digits) if digits is not None else number


def residual_summary(residuals):
    """把逐元素 residual 字典压成 JSON 安全计数与分位（unknown 独立，不按 0 填）。"""
    known = residuals["known"].reshape(-1)
    unknown = residuals["unknown"].reshape(-1)
    reject = residuals["reject"].reshape(-1)
    accepted = residuals["accepted"].reshape(-1)
    gap = residuals["gap"].reshape(-1)
    tau_v = residuals["tau"].reshape(-1)
    total = int(known.numel())
    known_gap = gap[known]
    known_tau = tau_v[known]

    def percentile(values, q):
        if values.numel() == 0:
            return None
        return safe_number(torch.quantile(values.double(), q))

    return {
        "total": total,
        "known": int(known.sum()),
        "unknown": int(unknown.sum()),
        "rejected": int(reject.sum()),
        "accepted": int(accepted.sum()),
        "unknown_ratio": (int(unknown.sum()) / total) if total else None,
        "reject_ratio": (int(reject.sum()) / total) if total else None,
        "gap_median_m": percentile(known_gap, 0.5),
        "gap_p95_m": percentile(known_gap, 0.95),
        "tau_median_m": percentile(known_tau, 0.5),
        # unknown 的 gap 不进分位；known 全为空时以上为 None（JSON null），不为 0。
    }


def depth_stats(zmin, support):
    """深度图支持统计：support 为 0 时比值写 None，不写 NaN。"""
    support = torch.as_tensor(support).bool()
    total = int(support.numel())
    observed = int(support.sum())
    zmin = _float(zmin).reshape(-1)
    observed_values = zmin[support.reshape(-1)]
    return {
        "cells": total,
        "supported_cells": observed,
        "empty_cells": total - observed,
        "support_ratio": (observed / total) if total else None,
        "zmin_median_m": safe_number(torch.quantile(observed_values.double(), 0.5))
        if observed else None,
        "zmin_min_m": safe_number(observed_values.min()) if observed else None,
        "zmin_max_m": safe_number(observed_values.max()) if observed else None,
    }
