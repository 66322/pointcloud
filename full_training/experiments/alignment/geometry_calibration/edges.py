"""Canny 边缘 + 距离变换 + 沿扫描线的量程断点提取（§5.1）。

参数出处 ``docs/EXPERIMENT_PROPOSALS.md`` §5.1 原文：
    灰度图用 Canny 50/150 的距离变换；
    沿扫描线找量程断点，方位间隔 ≤1°、跳变大于 0.5 m 或较近量程的 3% 中较大者，取近端点；
    超过 8 px 或移出图外记 8；
    有真线号用线号（nuScenes 点云第 5 列，32 线），否则用预先分好的不相邻图像区并注明近似。

像素空间：Canny 在 378×672 网络输入像素上做（与 README 的指标口径一致）。
"""
from __future__ import annotations

import cv2
import numpy as np


def read_gray(path, hw, interpolation=cv2.INTER_AREA):
    """读图 → 缩放到网络输入尺寸 → 灰度。缺图/不可读返回 None。

    用 ``np.fromfile + cv2.imdecode`` 而不是 ``cv2.imread``：后者在 Windows 上不支持
    非 ASCII 路径，而本仓库路径可能含中文。
    """
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if image is None:
        return None
    height, width = int(hw[0]), int(hw[1])
    if image.shape[:2] != (height, width):
        image = cv2.resize(image, (width, height), interpolation=interpolation)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def edge_distance(gray, config):
    """灰度图 → (边缘掩码, 距离变换)。距离 = 每个像素到最近边缘像素的 L2 距离（px）。"""
    edges = cv2.Canny(gray, int(config["canny_low"]), int(config["canny_high"]),
                      apertureSize=int(config["canny_aperture"]),
                      L2gradient=bool(config["canny_l2_gradient"]))
    # distanceTransform 给"到最近 0 像素"的距离 → 把边缘当 0、其它当 255。
    source = np.where(edges > 0, 0, 255).astype(np.uint8)
    distance = cv2.distanceTransform(source, cv2.DIST_L2, 5)
    return edges > 0, distance


def sample(distance, uv):
    """距离变换的双线性采样；图外/无效返回 inf。支持 (..., 2) 的任意前导维。"""
    distance = np.asarray(distance, dtype=np.float64)
    height, width = distance.shape
    uv = np.asarray(uv, dtype=np.float64)
    x, y = uv[..., 0], uv[..., 1]
    inside = np.isfinite(uv).all(-1) & (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
    x = np.clip(x, 0, width - 1)
    y = np.clip(y, 0, height - 1)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx, fy = x - x0, y - y0
    top = distance[y0, x0] * (1 - fx) + distance[y0, x1] * fx
    bottom = distance[y1, x0] * (1 - fx) + distance[y1, x1] * fx
    return np.where(inside, top * (1 - fy) + bottom * fy, np.inf)


def truncated_sample(distance, uv, limit):
    """采样并截断：超过 ``limit`` 或移出图外一律记 ``limit``（§5.1 的 8 px 口径）。"""
    values = sample(distance, uv)
    return np.minimum(np.where(np.isfinite(values), values, limit), limit)


def scanline_ids(uv, ring, hw, stripe_count):
    """返回 (扫描线号, approx)。

    ``ring`` 非空：用真实线号（nuScenes 点云第 5 列，**不随扰动变化**）。
    ``ring`` 为空：用预先分好的竖条分区（``approx=True``；fit 取 id%2==1，留出取 id%2==0）。
    """
    if ring is not None:
        return np.asarray(ring, dtype=np.int64), False
    width = int(hw[1])
    ids = np.floor(np.asarray(uv)[:, 0] / (width / float(stripe_count))).astype(np.int64)
    return np.clip(ids, 0, int(stripe_count) - 1), True


def range_breaks(camera_xyz, ids, uv, mask, config):
    """沿扫描线找量程断点，返回**近端点**的点下标（升序、去重）。

    相邻点：同一扫描线内按方位角 ``atan2(x, z)`` 排序后的相邻点，且只在图内点上做。
    断点：方位间隔 ∈ (0, gap]、量程跳变 > max(jump_m, ratio × 较近量程)。
    """
    inside = np.flatnonzero(np.asarray(mask, dtype=bool))
    if inside.size < 2:
        return np.empty(0, dtype=np.int64)
    points = np.asarray(camera_xyz, dtype=np.float64)[inside]
    azimuth = np.arctan2(points[:, 0], points[:, 2])
    ranges = np.linalg.norm(points, axis=1)
    scan = np.asarray(ids, dtype=np.int64)[inside]
    order = np.lexsort((azimuth, scan))
    ordered_scan, ordered_azimuth, ordered_range = scan[order], azimuth[order], ranges[order]
    same = ordered_scan[1:] == ordered_scan[:-1]
    gap = np.diff(ordered_azimuth)
    jump = np.abs(np.diff(ordered_range))
    closer = np.minimum(ordered_range[:-1], ordered_range[1:])
    threshold = np.maximum(float(config["range_jump_m"]), float(config["range_jump_ratio"]) * closer)
    flagged = (same & (gap > 0) & (gap <= np.deg2rad(float(config["azimuth_gap_deg"])))
               & (jump > threshold))
    original = inside[order]
    nearer = np.where(ordered_range[:-1] <= ordered_range[1:], original[:-1], original[1:])
    return np.unique(nearer[flagged])


def octants(uv, hw, count):
    """横向八分区下标（0..count-1），用于"跨 ≥3 个分区"的留出核对。"""
    width = int(hw[1])
    values = np.asarray(uv, dtype=np.float64).reshape(-1, 2)[:, 0]
    return np.clip(np.floor(values / (width / float(count))).astype(np.int64), 0, int(count) - 1)
