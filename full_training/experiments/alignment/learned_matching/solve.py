"""共享求解器：由预测对应/预测坐标做**刚体最小二乘 SVD（Kabsch）**，返回 R、t 与残差。

两种方法用**同一个**求解器（§5.2「若只研究匹配，固定同一个末端求解器」）：

* 方法 A：每个点给出预测像素 → 用观测深度反投成相机系点（"在我的深度上，我该出现在那个像素"），
  于是 A 与 B 的输入都是同一组 ``(q_obs, q_pred)`` 三维对应；
* 方法 B：直接预测相机系三维坐标 ``q_pred``；
* 求解器把两组点拟合成共同姿态 ``q_nom ≈ R q_obs + t``（列向量口径），再把 (R, t)
  作用到**这一帧全部抽样点**上重新投影，得到帧级修正后的像素误差。

拒绝点处理
    方法 A 的拒绝头把点判为「不可匹配」时，该点不进入拟合（``valid=False``）；
    方法 B 没有拒绝头，全部有效坐标进入拟合。两者都再经过 :func:`robust_fit` 的
    截断重加权（每轮保留残差最小的 ``trim`` 比例）。少于 3 个点时返回单位变换并标
    ``ok=False``（不猜姿态）。

口径
    列向量：``x`` 为 (3,) 或 (N,3)，``R @ x``。与 ``data.true_correction`` 的真值 (R, t) 同口径，
    因此可以直接算旋转/平移误差（度 / 米）。
"""
from __future__ import annotations

import numpy as np
import torch

import paths as pathmod

EPS = 1e-8
IDENTITY = (np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))


# ---------------------------------------------------------------- 投影 / 反投影（可微 & numpy）
def project_points(points, intrinsics, eps=EPS):
    """相机系点 (N,3) → 像素 (N,2)、深度 (N,)（torch 或 numpy，保持输入类型）。"""
    if isinstance(points, torch.Tensor):
        matrix = intrinsics if isinstance(intrinsics, torch.Tensor) else torch.as_tensor(
            intrinsics, dtype=points.dtype, device=points.device)
        homogeneous = points @ matrix.transpose(-1, -2)
        depth = homogeneous[..., 2]
        safe = torch.where(depth.abs() > eps, depth, torch.ones_like(depth))
        return homogeneous[..., :2] / safe[..., None], depth
    points = np.asarray(points, np.float64)
    matrix = np.asarray(intrinsics, np.float64)
    homogeneous = points @ matrix.T
    depth = homogeneous[:, 2]
    safe = np.where(np.abs(depth) > eps, depth, 1.0)
    return homogeneous[:, :2] / safe[:, None], depth


def unproject(uv, depth, intrinsics):
    """像素 (N,2) + 该点深度 (N,) → 相机系点 (N,3)（与方法 A 的对应解释一致）。

    torch / numpy 均可（保持输入类型）：方法 A 的 ``q_pred`` 由它从预测像素得到。
    """
    if isinstance(uv, torch.Tensor):
        matrix = intrinsics if isinstance(intrinsics, torch.Tensor) else torch.as_tensor(
            intrinsics, dtype=uv.dtype, device=uv.device)
        z = depth if isinstance(depth, torch.Tensor) else torch.as_tensor(
            depth, dtype=uv.dtype, device=uv.device)
        # 内参可以是 (3,3) 或 (B,3,3)：逐元素取，末维补 1 让批维与点维自动广播
        # （collate 给的是 (B,3,3)，uv 是 (B,N,2)）
        cx, cy = matrix[..., 0, 2].unsqueeze(-1), matrix[..., 1, 2].unsqueeze(-1)
        fx, fy = matrix[..., 0, 0].unsqueeze(-1), matrix[..., 1, 1].unsqueeze(-1)
        x = (uv[..., 0] - cx) / fx * z
        y = (uv[..., 1] - cy) / fy * z
        return torch.stack((x, y, z), dim=-1)
    matrix = np.asarray(intrinsics, np.float64)
    uv = np.asarray(uv, np.float64)
    z = np.asarray(depth, np.float64)
    x = (uv[:, 0] - matrix[0, 2]) / matrix[0, 0] * z
    y = (uv[:, 1] - matrix[1, 2]) / matrix[1, 1] * z
    return np.stack((x, y, z), axis=-1)


def apply_pose(points, rotation, translation):
    """``R x + t``（列向量口径）。"""
    points = np.asarray(points, np.float64)
    return points @ np.asarray(rotation, np.float64).T + np.asarray(translation, np.float64)


# ---------------------------------------------------------------- Kabsch
def kabsch(source, target, weights=None):
    """最小化 ``Σ w‖R s + t − g‖²`` 的刚体变换（SVD，右手系）。"""
    source = np.asarray(source, np.float64)
    target = np.asarray(target, np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError(f"Kabsch 需要同形状 (N,3)，实际 {source.shape} / {target.shape}")
    if len(source) < 3:
        raise ValueError("少于 3 个点无法确定刚体变换")
    weight = np.ones(len(source), np.float64) if weights is None \
        else np.asarray(weights, np.float64).reshape(-1)
    total = float(weight.sum())
    if total <= 0:
        raise ValueError("权值之和必须为正")
    center_source = (weight[:, None] * source).sum(0) / total
    center_target = (weight[:, None] * target).sum(0) / total
    centered_source = (source - center_source) * weight[:, None]
    covariance = centered_source.T @ (target - center_target)
    left, _, right = np.linalg.svd(covariance)
    rotation = right.T @ left.T
    if np.linalg.det(rotation) < 0:                      # 反射修正：保持右手系
        right = right.copy()
        right[-1] *= -1.0
        rotation = right.T @ left.T
    translation = center_target - rotation @ center_source
    return rotation, translation


def residuals(source, target, rotation, translation):
    """逐点三维修正残差 (N,)（米）。"""
    predicted = apply_pose(source, rotation, translation)
    return np.linalg.norm(predicted - np.asarray(target, np.float64), axis=1)


def robust_fit(source, target, weights=None, iterations=None, trim=None, min_points=None):
    """截断重加权的刚体拟合；返回 dict（``R`` / ``t`` / ``inliers`` / ``ok`` / 诊断量）。

    每轮：在当前内点上 Kabsch → 按三维修正残差保留最小的 ``trim`` 比例 → 再拟合。
    ``ok=False`` 时 ``R, t`` 是单位变换（不猜姿态），调用方必须把它当「无输出」记失败。
    """
    iterations = int(pathmod.ROBUST_ITERATIONS if iterations is None else iterations)
    trim = float(pathmod.ROBUST_TRIM if trim is None else trim)
    min_points = int(pathmod.MIN_FIT_POINTS if min_points is None else min_points)
    source = np.asarray(source, np.float64)
    target = np.asarray(target, np.float64)
    weight = np.ones(len(source), np.float64) if weights is None \
        else np.asarray(weights, np.float64).reshape(-1)
    usable = (np.isfinite(source).all(1) & np.isfinite(target).all(1) & (weight > 0))
    index = np.flatnonzero(usable)
    if len(index) < min_points:
        return {"R": IDENTITY[0].copy(), "t": IDENTITY[1].copy(), "ok": False,
                "inliers": np.zeros(len(source), bool), "fit_points": int(len(index)),
                "inlier_fraction": 0.0, "residual_median_m": None, "iterations": 0,
                "reason": "too_few_points"}
    keep = index
    rotation, translation = IDENTITY[0].copy(), IDENTITY[1].copy()
    for _ in range(max(iterations, 1)):
        rotation, translation = kabsch(source[keep], target[keep], weight[keep])
        current = residuals(source[index], target[index], rotation, translation)
        threshold = float(np.quantile(current, trim)) if trim < 1.0 else float(current.max())
        keep = index[current <= threshold]
        if len(keep) < min_points:
            keep = index
            break
    inliers = np.zeros(len(source), bool)
    inliers[keep] = True
    current = residuals(source[index], target[index], rotation, translation)
    return {"R": rotation, "t": translation, "ok": True, "inliers": inliers,
            "fit_points": int(len(keep)), "inlier_fraction": float(len(keep) / max(len(index), 1)),
            "residual_median_m": float(np.median(current)) if len(current) else None,
            "iterations": int(iterations), "reason": None}


# ---------------------------------------------------------------- 误差口径
def rotation_error_deg(rotation, reference):
    """两旋转之差的角度（度）。"""
    relative = np.asarray(rotation, np.float64) @ np.asarray(reference, np.float64).T
    cosine = (np.trace(relative) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def translation_error_m(translation, reference):
    return float(np.linalg.norm(np.asarray(translation, np.float64)
                                - np.asarray(reference, np.float64)))


def corrected_pixels(source, rotation, translation, intrinsics, input_hw=None):
    """把 (R, t) 作用到源点后重新投影 → (像素 (N,2), 是否在图内 (N,))。"""
    height, width = tuple(input_hw or pathmod.INPUT_HW)
    points = apply_pose(source, rotation, translation)
    uv, depth = project_points(points, intrinsics)
    inside = (depth > EPS) & np.isfinite(uv).all(1) \
        & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    return uv, inside
