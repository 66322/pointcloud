"""GSRC geometry primitives: independent depth support, camera rays and perturbations.

Only NumPy is required.  The functions are deliberately independent of pointcept so
they can be unit-tested on the CPU and reused by the dataset wrapper, the model and
the zero-training probe.

Coordinate conventions
----------------------
* ``sensor2lidar_rotation`` (R) and ``sensor2lidar_translation`` (t) are the
  camera-to-ego pose used by the project's V3 stress tool: ``x_ego = R @ x_cam + t``.
* Clean model inputs keep the upstream DITR ``get_data`` UV/mask verbatim.  For a
  non-zero stress/J perturbation we start from the rigid camera coordinates
  ``q_rigid = (p - t) @ R`` and add the fixed per-camera offset
  ``delta = q_upstream_clean - q_rigid``.  This makes the 0-degree pose reproduce the
  upstream clean projection exactly (bitwise at the UV/mask level) while a yaw is a
  true rotation around the ego z (up) axis with the camera centre fixed.
* Translation conditions shift the camera along its camera-x axis (image right), the
  same convention as the project's historical ``tx_020`` perturbation.
* All image-pixel operations are in the 378x672 network input pixel space.  A feature
  cell ``(i, j)`` covers input pixels ``[14*i, 14*(i+1)) x [14*j, 14*(j+1))``.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from .protocol import (IMAGE_CHANNELS, IMAGE_H, IMAGE_W, PATCH_SIZE, VIEWS)

EPS = 1e-8
DEPTH_WINDOW = 3
TAU_INTERCEPT = 0.30
TAU_SLOPE = 0.01


def rotate_ego_z(degrees):
    """Rotation matrix around the ego z (up) axis; ``degrees == 0`` is identity."""
    angle = math.radians(float(degrees))
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def upstream_camera_xyz(points, rotation, translation):
    """Reproduce DITR ``NuScenesDataset.get_data`` camera coordinates.

    It intentionally mirrors the upstream inverse-homogeneous formula rather than
    "fixing" it: clean GSRC/B0 inputs must remain comparable with F05a-V3/E02.
    """
    points = np.asarray(points, dtype=np.float64)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.asarray(rotation, dtype=np.float64)
    matrix[:3, 3] = np.asarray(translation, dtype=np.float64)
    inverse = np.linalg.inv(matrix)
    return points @ inverse[:3, :3].T + inverse[:3, 3]


def perturb_camera_xyz(points, rotation, translation, stress):
    """Camera-frame coordinates under a geometry stress (``None``/zero -> clean)."""
    if not stress:
        return upstream_camera_xyz(points, rotation, translation)
    kind = stress.get("kind")
    points = np.asarray(points, dtype=np.float64)
    rot = np.asarray(rotation, dtype=np.float64)
    trans = np.asarray(translation, dtype=np.float64)
    q0 = upstream_camera_xyz(points, rot, trans)
    rigid = (points - trans) @ rot
    delta = q0 - rigid
    if kind == "yaw":
        degrees = float(stress.get("degrees", 0.0))
        if degrees == 0.0:
            return q0.copy()
        pose = rotate_ego_z(degrees) @ rot
        return (points - trans) @ pose + delta
    if kind == "translation":
        dx = float(stress.get("camera_x_m", 0.0))
        if dx == 0.0:
            return q0.copy()
        return rigid + np.array([dx, 0.0, 0.0], dtype=np.float64) + delta
    raise ValueError(f"unsupported geometry stress: {stress!r}")


def project_camera_xyz(camera_xyz, intrinsic, image_hw):
    """Project camera coordinates to pixels.  Returns ``(uv, z, valid)``."""
    q = np.asarray(camera_xyz, dtype=np.float64)
    k = np.asarray(intrinsic, dtype=np.float64)
    height, width = int(image_hw[0]), int(image_hw[1])
    uvw = q @ k.T
    z = uvw[:, 2].copy()
    uv = np.zeros((len(q), 2), dtype=np.float64)
    positive = z > EPS
    uv[positive] = uvw[positive, :2] / z[positive, None]
    finite = np.isfinite(uv).all(axis=1)
    valid = (positive & finite & (uv[:, 0] >= 0.0) & (uv[:, 0] < float(width))
             & (uv[:, 1] >= 0.0) & (uv[:, 1] < float(height)))
    return uv, z, valid


def perturb_project(points, rotation, translation, intrinsic, native_hw, stress):
    """Recompute native-resolution UV, positive depth and validity under ``stress``."""
    q = perturb_camera_xyz(points, rotation, translation, stress)
    uv, z, valid = project_camera_xyz(q, intrinsic, native_hw)
    return {"camera_xyz": q, "uv": uv, "z": z, "valid": valid}


def resize_uv(uv_native, native_hw, network_hw=(IMAGE_H, IMAGE_W)):
    """Albumentations 1.4.21 keypoint resize: x' = x * W'/W, y' = y * H'/H."""
    uv = np.asarray(uv_native, dtype=np.float64)
    native_h, native_w = float(native_hw[0]), float(native_hw[1])
    net_h, net_w = float(network_hw[0]), float(network_hw[1])
    out = uv * np.array([net_w / native_w, net_h / native_h], dtype=np.float64)
    return out


def network_intrinsics(intrinsic, native_hw, network_hw=(IMAGE_H, IMAGE_W), flip=False):
    """Scale native K to network pixels; horizontal flip mirrors the principal point."""
    k = np.asarray(intrinsic, dtype=np.float64)
    native_h, native_w = float(native_hw[0]), float(native_hw[1])
    net_h, net_w = float(network_hw[0]), float(network_hw[1])
    sx, sy = net_w / native_w, net_h / native_h
    fx, fy = float(k[0, 0]) * sx, float(k[1, 1]) * sy
    cx, cy = float(k[0, 2]) * sx, float(k[1, 2]) * sy
    if flip:
        cx = (net_w - 1.0) - cx
    return np.array([fx, fy, cx, cy], dtype=np.float32)


def ray_angles(u, v, intrinsics):
    """Off-axis ray angle ``atan(|(u-cx)/fx, (v-cy)/fy|)`` in FP32; safe for non-finite."""
    u = np.asarray(u, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    intr = np.asarray(intrinsics, dtype=np.float32)
    if intr.shape[-1] != 4:
        raise ValueError(f"intrinsics must end with [fx,fy,cx,cy], got {intr.shape}")
    fx, fy, cx, cy = (intr[..., i] for i in range(4))
    fx = np.where(np.isfinite(fx) & (np.abs(fx) > 1e-6), fx, np.float32(1.0))
    fy = np.where(np.isfinite(fy) & (np.abs(fy) > 1e-6), fy, np.float32(1.0))
    x = (u - cx) / fx
    y = (v - cy) / fy
    angle = np.arctan(np.sqrt(x * x + y * y))
    return np.where(np.isfinite(angle), angle, np.float32(0.0)).astype(np.float32)


# ------------------------------------------------------------------ deterministic J perturbation
def _uniform(seed, epoch, frame_key, camera, stream):
    raw = f"{int(seed)}|{int(epoch)}|{frame_key}|{camera}|{stream}".encode("utf-8")
    digest = hashlib.blake2b(raw, digest_size=32).digest()
    words = [int.from_bytes(digest[i:i + 8], "little") for i in range(0, 32, 8)]
    generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence(words)))
    return float(generator.random())


def j_perturbation(seed, epoch, frame_key, camera):
    """Deterministic per-(seed, epoch, frame, camera) J perturbation.

    50% clean; 35% yaw uniform in [-1, 1] degrees around ego z (camera centre
    fixed); 15% camera-x lateral translation uniform in [-0.10, 0.10] m.
    Independent streams are keyed by the raw frame identity and camera name, so
    B0-J and D5-J see exactly the same perturbation.
    """
    draw = _uniform(seed, epoch, frame_key, camera, "mode")
    if draw < 0.50:
        return {"kind": "clean"}
    if draw < 0.85:
        magnitude = 2.0 * _uniform(seed, epoch, frame_key, camera, "yaw") - 1.0
        return {"kind": "yaw", "degrees": float(magnitude * 1.0)}
    magnitude = 2.0 * _uniform(seed, epoch, frame_key, camera, "trans") - 1.0
    return {"kind": "translation", "camera_x_m": float(magnitude * 0.10)}


# ------------------------------------------------------------------ Top-2 independent depth
def build_top2_depth(cam_z, uv, valid, *, height=IMAGE_H, width=IMAGE_W, original_id=None):
    """Per-pixel two smallest positive depths from **distinct** raw returns.

    Parameters
    ----------
    cam_z : (N,) camera-frame optical depth for every raw return, including
        unlabelled points.  Non-positive / non-finite values are ignored.
    uv : (N, 2) network-input pixel coordinates (after resize/flip).
    valid : (N,) bool mask (usually the transformed ``image_mask``).
    original_id : (N,) integer raw-return ids; duplicated (pixel, id) pairs are
        de-duplicated keeping the smallest depth so the two stored depths never
        come from the same return.

    Returns dict of ``(height,width)`` arrays: ``min1,min2`` float32 (``inf`` for
    missing) and ``src1,src2`` int32 (``-1`` for missing).  Ties between distinct
    returns are allowed and deterministically broken by original id.
    """
    z = np.asarray(cam_z, dtype=np.float64).reshape(-1)
    uv = np.asarray(uv, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    if uv.shape != (len(z), 2) or valid.shape != (len(z),):
        raise ValueError(f"depth inputs disagree: z={z.shape} uv={uv.shape} valid={valid.shape}")
    if original_id is None:
        ids = np.arange(len(z), dtype=np.int64)
    else:
        ids = np.asarray(original_id, dtype=np.int64).reshape(-1)
        if len(ids) != len(z):
            raise ValueError("original_id length must match camera depth")
    height, width = int(height), int(width)
    min1 = np.full((height, width), np.inf, dtype=np.float32)
    min2 = np.full((height, width), np.inf, dtype=np.float32)
    src1 = np.full((height, width), -1, dtype=np.int32)
    src2 = np.full((height, width), -1, dtype=np.int32)
    finite = np.isfinite(z) & (z > EPS) & np.isfinite(uv).all(axis=1) & valid
    finite &= (uv[:, 0] >= 0.0) & (uv[:, 0] < width) & (uv[:, 1] >= 0.0) & (uv[:, 1] < height)
    if not finite.any():
        return {"min1": min1, "min2": min2, "src1": src1, "src2": src2}
    z = z[finite]
    u = uv[finite, 0]
    v = uv[finite, 1]
    ids = ids[finite]
    # Upstream assign_image_feat uses .int() truncation towards zero; all finite
    # coordinates are non-negative here, so this is floor.
    ix = np.floor(u).astype(np.int64)
    iy = np.floor(v).astype(np.int64)
    flat = iy * width + ix
    # de-duplicate identical (pixel, return) entries, keeping the smallest depth
    pair = flat * (int(ids.max()) + 2) + ids
    order = np.lexsort((ids, z, flat))
    flat_s, z_s, id_s, pair_s = flat[order], z[order], ids[order], pair[order]
    keep = np.ones(len(order), dtype=bool)
    if len(order) > 1:
        _, first = np.unique(pair_s, return_index=True)
        keep[:] = False
        keep[first] = True
    flat_s, z_s, id_s = flat_s[keep], z_s[keep], id_s[keep]
    # the remaining entries are sorted by (flat, z, id); two entries per pixel
    # are necessarily from distinct return ids.
    starts = np.r_[0, np.nonzero(flat_s[1:] != flat_s[:-1])[0] + 1]
    pixels = flat_s[starts]
    ys, xs = np.divmod(pixels, width)
    min1[ys, xs] = z_s[starts].astype(np.float32)
    src1[ys, xs] = id_s[starts].astype(np.int32)
    has_second = starts + 1 < len(flat_s)
    second_starts = starts[has_second] + 1
    second_pixels = flat_s[second_starts]
    same_pixel = second_pixels == pixels[has_second]
    ys2, xs2 = np.divmod(second_pixels[same_pixel], width)
    chosen = second_starts[same_pixel]
    min2[ys2, xs2] = z_s[chosen].astype(np.float32)
    src2[ys2, xs2] = id_s[chosen].astype(np.int32)
    return {"min1": min1, "min2": min2, "src1": src1, "src2": src2}


def tau(z):
    """Independent-depth tolerance ``0.30 + 0.01*z`` metres."""
    return TAU_INTERCEPT + TAU_SLOPE * np.asarray(z, dtype=np.float32)


def _window_offsets(window):
    radius = int(window) // 2
    if window <= 0 or radius * 2 + 1 != int(window):
        raise ValueError(f"depth window must be positive odd, got {window}")
    return [(dy, dx) for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1)]


def independent_depth_window(z_query, original_id, candidate_uv, maps, *, window=3,
                             candidate_valid=None, batch_index=None, view_index=None):
    """Nearest depth from *other* returns in each candidate's 3x3 input-pixel window.

    Parameters
    ----------
    z_query : (M,) camera-frame depth of the query points for their used view.
    original_id : (M,) raw-return id of each query point.
    candidate_uv : (M, C, 2) candidate pixel positions ``(u+du, v+dv)``.
    maps : dict with ``min1,min2,src1,src2`` shaped ``(B,V,H,W)`` or ``(H,W)``.
    candidate_valid : optional (M,C) bool; invalid candidates still return ``inf``.
    batch_index/view_index : (M,) int map selectors; required for 4-D maps.

    Returns ``(z_independent, known)`` each shaped ``(M,C)``; ``known`` is False
    when the window has no independent support.  No value is ever inferred from
    the query itself or from a second copy of the same return.
    """
    z_query = np.asarray(z_query, dtype=np.float32).reshape(-1)
    oid = np.asarray(original_id, dtype=np.int64).reshape(-1)
    uv = np.asarray(candidate_uv, dtype=np.float32)
    if uv.ndim != 3 or uv.shape[-1] != 2 or uv.shape[0] != len(z_query):
        raise ValueError(f"candidate_uv must be [M,C,2], got {uv.shape}")
    m, candidates = uv.shape[:2]
    if len(oid) != m:
        raise ValueError("original_id length mismatch")
    min1 = np.asarray(maps["min1"])
    min2 = np.asarray(maps["min2"])
    src1 = np.asarray(maps["src1"])
    src2 = np.asarray(maps["src2"])
    if min1.ndim == 2:
        batch_index = np.zeros(m, dtype=np.int64)
        view_index = np.zeros(m, dtype=np.int64)
        expanded = False
    elif min1.ndim == 4:
        if batch_index is None or view_index is None:
            raise ValueError("4-D depth maps require batch_index and view_index")
        batch_index = np.asarray(batch_index, dtype=np.int64).reshape(-1)
        view_index = np.asarray(view_index, dtype=np.int64).reshape(-1)
        if len(batch_index) != m or len(view_index) != m:
            raise ValueError("batch/view index length mismatch")
        expanded = True
    else:
        raise ValueError(f"depth maps must be [H,W] or [B,V,H,W], got {min1.shape}")
    height, width = min1.shape[-2], min1.shape[-1]
    if min2.shape != min1.shape or src1.shape != min1.shape or src2.shape != min1.shape:
        raise ValueError("depth map channels must share one shape")
    result = np.full((m, candidates), np.inf, dtype=np.float32)
    valid_c = np.ones((m, candidates), dtype=bool) if candidate_valid is None else np.asarray(candidate_valid, bool)
    if valid_c.shape != (m, candidates):
        raise ValueError("candidate_valid shape mismatch")
    offsets = _window_offsets(window)
    for c in range(candidates):
        u = uv[:, c, 0].astype(np.float64)
        v = uv[:, c, 1].astype(np.float64)
        finite_uv = np.isfinite(u) & np.isfinite(v)
        base_x = np.floor(np.where(finite_uv, u, 0.0)).astype(np.int64)
        base_y = np.floor(np.where(finite_uv, v, 0.0)).astype(np.int64)
        best = np.full(m, np.inf, dtype=np.float32)
        for dy, dx in offsets:
            yy = np.clip(base_y + dy, 0, height - 1)
            xx = np.clip(base_x + dx, 0, width - 1)
            if expanded:
                d1 = min1[batch_index, view_index, yy, xx]
                d2 = min2[batch_index, view_index, yy, xx]
                s1 = src1[batch_index, view_index, yy, xx]
                s2 = src2[batch_index, view_index, yy, xx]
            else:
                d1, d2 = min1[yy, xx], min2[yy, xx]
                s1, s2 = src1[yy, xx], src2[yy, xx]
            # Prefer top-1 unless it is the query itself; otherwise use top-2 if
            # that too is not the query; never accept the query's own return.
            choose = np.where((s1 != oid) & np.isfinite(d1), d1,
                              np.where((s2 != oid) & np.isfinite(d2), d2, np.inf))
            best = np.minimum(best, choose.astype(np.float32))
        result[:, c] = np.where(valid_c[:, c] & finite_uv, best, np.inf)
    known = np.isfinite(result) & (result > 0)
    result = np.where(known, result, np.inf).astype(np.float32)
    return result, known


def depth_geometry_terms(z_query, z_independent, known):
    """Compute ``d=(z_query-z_excl)/tau`` with missing support mapped to finite 0.

    Returns ``(d, abs_d, depth_known_float)`` in float32.  ``known`` is returned as
    an explicit 0/1 channel so unknown is never silently treated as agreement.
    """
    z = np.asarray(z_query, dtype=np.float32)
    z_ind = np.asarray(z_independent, dtype=np.float32)
    known = np.asarray(known, dtype=bool)
    safe_z = np.where(np.isfinite(z) & (z > 0), z, np.float32(0.0))
    safe_ind = np.where(known & np.isfinite(z_ind), z_ind, safe_z)
    tau_value = TAU_INTERCEPT + TAU_SLOPE * safe_z
    raw = (safe_z - safe_ind) / np.maximum(tau_value, 1e-6)
    raw = np.where(known & np.isfinite(raw), raw, np.float32(0.0)).astype(np.float32)
    return raw, np.abs(raw).astype(np.float32), known.astype(np.float32)


def geometry_features(z_query, candidate_offsets, candidate_uv, ray_intr, d, abs_d, known):
    """Assemble the 7-D geometry MLP input.

    Channels (all float32): ``[du/14, dv/14, log(1+z), d, |d|, known, ray_angle]``.
    ``candidate_offsets`` is (M,C,2) in input pixels; ``ray_intr`` is (M,4)
    network-input intrinsics for the used view; ray angle is evaluated at each
    shifted candidate pixel using FP32.
    """
    z = np.asarray(z_query, dtype=np.float32)
    off = np.asarray(candidate_offsets, dtype=np.float32)
    uv = np.asarray(candidate_uv, dtype=np.float32)
    intr = np.asarray(ray_intr, dtype=np.float32)
    d = np.asarray(d, dtype=np.float32)
    ad = np.asarray(abs_d, dtype=np.float32)
    kn = np.asarray(known, dtype=np.float32)
    if off.ndim != 3 or uv.shape != off.shape or off.shape[-1] != 2:
        raise ValueError(f"offset/uv shape mismatch: {off.shape} vs {uv.shape}")
    m, c = off.shape[:2]
    safe_z = np.where(np.isfinite(z) & (z >= 0), z, np.float32(0.0))
    log_z = np.log1p(safe_z).astype(np.float32)
    ray = ray_angles(uv[..., 0], uv[..., 1], intr[:, None, :])
    feats = np.empty((m, c, 7), dtype=np.float32)
    feats[..., 0] = off[..., 0] / float(PATCH_SIZE)
    feats[..., 1] = off[..., 1] / float(PATCH_SIZE)
    feats[..., 2] = log_z[:, None]
    feats[..., 3] = d
    feats[..., 4] = ad
    feats[..., 5] = kn
    feats[..., 6] = ray
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return feats
