"""扰动标定 → 投影 → 像素/深度/mask 的薄封装（复用 ``camera_geometry``）。

投影与扰动约定完全沿用 ``pointcloud_lab/proposal_data.py::camera_geometry``：

    行向量：``q = (xyz - center) @ sensor2lidar_rotation``；``uv = q @ K.T / z``
    偏航  ：``Ry(θ) = [[c,0,s],[0,1,0],[-s,0,c]]``，``q_obs = q @ Ry(θ).T``（库内 ``yaw_p3``/``yaw_m3``）
    横移  ：``q_obs = q + [tx,0,0]``（相机 x 轴 = 图像右方向，库内 ``tx_020`` 的 +0.20 m）

本模块只补库函数没有的三件事，主投影一次都没有重写：

1. ``scaled_cameras``：原生内参 → 网络输入尺寸（缩放口径同 ``prepare_frame``：
   ``K[0] *= W_net/W_native``、``K[1] *= H_net/H_native``）。
2. ``perturb``：对相机系点施加任意 (yaw, tx) 扰动。
3. ``project`` / ``rotate_y`` / ``yaw_candidates`` / ``shift_candidates`` / ``joint_candidates``：
   把相机系点重新投影成像素、深度、有效性掩码（候选向量化，供搜索使用）。

逐值一致性由 ``smoke.py`` 核对：本模块的 (yaw, tx) 对 ``yaw_p3`` / ``yaw_m3`` / ``tx_020``
与库输出逐点相同（< 1e-4 px）。
"""
from __future__ import annotations

import numpy as np

from pointcloud_lab.proposal_data import camera_geometry

EPS = 1e-8
LIBRARY_TX_M = 0.20  # 库内 error_trans 的 tx_020 常量，仅用于口径核对与条件命名


def condition_name(yaw_deg, tx_m):
    """(yaw, tx) → 与 ``eval_conditions`` 同风格的条件名（只覆盖单一扰动）。"""
    if abs(yaw_deg) > 1e-9 and abs(tx_m) > 1e-9:
        raise ValueError("联合扰动没有单一条件名，请直接用数值")
    if abs(yaw_deg) > 1e-9:
        return f"yaw_{'p' if yaw_deg > 0 else 'm'}{abs(yaw_deg):g}"
    if abs(tx_m) > 1e-9:
        return f"tx_{'p' if tx_m > 0 else 'm'}{abs(tx_m) * 100:03.0f}"
    return "clean"


def library_perturbation(condition):
    """库内 ALIGN 条件 → (yaw_deg, tx_m)。**仅用于 smoke 的口径核对**。"""
    from pointcloud_lab.eval_conditions import ALIGN

    if condition not in ALIGN:
        raise ValueError(f"不是库内 ALIGN 条件：{condition}")
    return float(ALIGN[condition]), (LIBRARY_TX_M if condition == "tx_020" else 0.0)


def scaled_cameras(cameras, native_sizes, hw):
    """按网络输入尺寸缩放内参，返回浅拷贝的相机字典（顺序不变）。"""
    height, width = int(hw[0]), int(hw[1])
    sizes = np.asarray(native_sizes, dtype=np.float64).reshape(-1, 2)
    if len(sizes) != len(cameras):
        raise ValueError("原生尺寸数量与相机数量不一致")
    result = {}
    for (name, camera), (native_h, native_w) in zip(cameras.items(), sizes):
        if min(native_h, native_w, height, width) <= 0:
            raise ValueError("要求原生与网络图像尺寸均为正")
        scale = np.array([width / native_w, height / native_h], dtype=np.float64)
        intrinsic = np.asarray(camera["camera_intrinsics"], dtype=np.float64).copy()
        intrinsic[:2, :] *= scale[:, None]
        result[name] = dict(camera, camera_intrinsics=intrinsic.astype(np.float32))
    return result


def reference_geometry(xyz, cameras, hw):
    """未扰动标定的基准投影：直接调用库函数（clean 条件，等价于无扰动）。"""
    geometry = camera_geometry(xyz, cameras, hw, "clean", calibration=True, neighbors=())
    return {"camera_xyz": np.asarray(geometry["lab_camera_xyz"], dtype=np.float64),
            "uv": np.asarray(geometry["image_coord"], dtype=np.float64),
            "depth": np.asarray(geometry["lab_depth"], dtype=np.float64),
            "mask": np.asarray(geometry["image_mask"], dtype=bool),
            "primary": np.asarray(geometry["lab_primary"])}


def intrinsics(cameras):
    """(C, 3, 3) 内参栈，顺序与 ``cameras`` 一致。"""
    return np.stack([np.asarray(camera["camera_intrinsics"], dtype=np.float64)
                     for camera in cameras.values()])


def yaw_matrix(degrees):
    angle = np.deg2rad(float(degrees))
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])


def perturb(camera_xyz, yaw_deg, tx_m):
    """相机系点施加与库内 ALIGN 同约定的误差：(..., 3) → 同形状。"""
    rotated = np.asarray(camera_xyz, dtype=np.float64) @ yaw_matrix(yaw_deg).T
    if abs(float(tx_m)) > 0:
        rotated = rotated + np.array([float(tx_m), 0.0, 0.0])
    return rotated


def rotate_y(camera_xyz, degrees):
    """(N,3) 相机系点 × (C,) 偏航 → (C,N,3)；与 ``perturb`` 同一公式。"""
    points = np.asarray(camera_xyz, dtype=np.float64)
    angles = np.deg2rad(np.asarray(degrees, dtype=np.float64).reshape(-1))
    cosine, sine = np.cos(angles)[:, None], np.sin(angles)[:, None]
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    rotated = np.empty((len(angles), len(points), 3), dtype=np.float64)
    rotated[..., 0] = cosine * x + sine * z
    rotated[..., 1] = y
    rotated[..., 2] = -sine * x + cosine * z
    return rotated


def project(points, matrix, hw):
    """相机系点 → (像素, 深度, 是否在图内)。

    ``matrix`` 为 (3,3) 时对最后一个轴做投影；为 (C,3,3) 时按倒数第二个轴选择内参
    （即 ``points`` 形状为 ``(N,C,3)``）。前导维任意。
    """
    height, width = int(hw[0]), int(hw[1])
    matrix = np.asarray(matrix, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    if matrix.ndim == 2:
        uvw = points @ matrix.T
    elif matrix.ndim == 3:
        uvw = np.einsum("ncj,cjk->nck", points, np.transpose(matrix, (0, 2, 1)))
    else:
        raise ValueError("内参必须是 (3,3) 或 (C,3,3)")
    depth = uvw[..., 2]
    uv = np.divide(uvw[..., :2], depth[..., None], out=np.zeros_like(uvw[..., :2]),
                   where=np.abs(depth)[..., None] > EPS)
    valid = ((depth > EPS) & np.isfinite(uv).all(-1)
             & (uv[..., 0] >= 0) & (uv[..., 0] < width)
             & (uv[..., 1] >= 0) & (uv[..., 1] < height))
    return uv.astype(np.float32), depth.astype(np.float32), valid


def yaw_candidates(camera_xyz, degrees, matrix, hw):
    """(N,3) × 候选偏航 → 像素 (C,N,2)、有效性 (C,N)。"""
    return project(rotate_y(camera_xyz, degrees), matrix, hw)


def shift_candidates(camera_xyz, shifts, matrix, hw):
    """(N,3) × 沿相机 x 轴平移 → 像素 (C,N,2)、有效性 (C,N)。"""
    points = np.asarray(camera_xyz, dtype=np.float64)
    shifted = np.repeat(points[None], len(np.asarray(shifts).reshape(-1)), axis=0)
    shifted[..., 0] += np.asarray(shifts, dtype=np.float64).reshape(-1)[:, None]
    return project(shifted, matrix, hw)


def joint_candidates(camera_xyz, yaw_degrees, shifts, matrix, hw):
    """(N,3) × (偏航, 沿 x 平移) 网格 → 像素 (Y,T,N,2)、有效性 (Y,T,N)。"""
    rotated = rotate_y(camera_xyz, yaw_degrees)
    offsets = np.asarray(shifts, dtype=np.float64).reshape(-1)
    shifted = rotated[:, None] + np.array([1.0, 0.0, 0.0]) * offsets[None, :, None, None]
    return project(shifted, matrix, hw)


def pixel_index(uv, hw):
    """连续像素坐标 → 展平像素下标（越界钳到边界）。"""
    height, width = int(hw[0]), int(hw[1])
    u = np.clip(np.floor(np.asarray(uv)[..., 0]).astype(np.int64), 0, width - 1)
    v = np.clip(np.floor(np.asarray(uv)[..., 1]).astype(np.int64), 0, height - 1)
    return v * width + u
