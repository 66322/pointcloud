"""§5.1 大图输入构造：B（378×672 后再双三次放大）与 C（原图直接到 518×924）。

两条路径都在**归一化之前**完成重采样，都从同一原图视野映射：横纵坐标分别按实际宽高比例
（924/原宽、518/原高）变换，因此最终 patch 网格同为 37×66（518/14、924/14）。

纯 CPU 数组操作，不 import torch / pointcept：`evaluate.py` 的 `LabBicubicUpsample` 与
`LargeImageReader` 复用它，`smoke.py` 用它做无数据自检，`python preprocess.py` 也能单独跑自检。

注意：本文件不是对旧特征图做上采样。B 的第二步是对**普通分辨率 RGB 图**做双三次放大，
C 是对**原始 RGB 图**做一次重采样；两者都在 ImageNorm 之前。
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for entry in (str(ROOT), str(HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import paths as experiment_paths


def image_hw(image):
    """返回 (H, W)，兼容 NHWC / NCHW / HWC / CHW 四种排布。"""
    array = np.asarray(image)
    if array.ndim == 4:
        if array.shape[-1] == 3:
            return int(array.shape[1]), int(array.shape[2])
        if array.shape[1] == 3:
            return int(array.shape[2]), int(array.shape[3])
    elif array.ndim == 3:
        if array.shape[-1] == 3:
            return int(array.shape[0]), int(array.shape[1])
        if array.shape[0] == 3:
            return int(array.shape[1]), int(array.shape[2])
    raise ValueError(f"无法判断图像尺寸：shape={array.shape}")


def resize(images, hw, resample):
    """逐相机重采样到 hw=(H, W)。输入 (N,H,W,3) 或 (H,W,3)，输出同排布。"""
    array = np.asarray(images)
    single = array.ndim == 3
    stack = array[None] if single else array
    if stack.ndim != 4 or stack.shape[-1] != 3:
        raise ValueError(f"期望 NHWC 图像，实际 shape={array.shape}")
    target = (int(hw[1]), int(hw[0]))  # PIL 用 (宽, 高)
    resized = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(frame)).resize(
        target, resample)) for frame in stack])
    return resized[0] if single else resized


def direct_resize(images, hw=experiment_paths.TARGET_HW):
    """原图一次重采样到目标尺寸，双线性（与上游 ImageResize 同一核，变体 C）。"""
    return resize(images, hw, Image.Resampling.BILINEAR)


def bicubic_resize(images, hw=experiment_paths.TARGET_HW):
    """双三次放大，只用于变体 B 的第二步。"""
    return resize(images, hw, Image.Resampling.BICUBIC)


def baseline_then_bicubic(images, target_hw=experiment_paths.TARGET_HW,
                          baseline_hw=experiment_paths.BASELINE_HW):
    """变体 B：先落到普通分辨率，再双三次放大到目标分辨率。"""
    return bicubic_resize(direct_resize(images, baseline_hw), target_hw)


def variant_images(images, variant):
    """按变体返回图像；两次插值都在归一化之前，视野由同一比例变换确定。"""
    if variant == "a_baseline":
        return direct_resize(images, experiment_paths.BASELINE_HW)
    if variant == "b_upsampled":
        return baseline_then_bicubic(images)
    if variant == "c_direct":
        return direct_resize(images, experiment_paths.TARGET_HW)
    raise ValueError(f"未知变体：{variant}")


def scale_intrinsics(cameras, from_hw, to_hw):
    """把相机内参从 from_hw 比例换算到 to_hw，供 camera_geometry 在目标分辨率直接投影。

    等价于先按原分辨率投影再把 uv 乘以同一比例（已自检：比值精确等于 to/from）。
    """
    sx = float(to_hw[1]) / float(from_hw[1])
    sy = float(to_hw[0]) / float(from_hw[0])
    scale = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    scaled = {}
    for name, camera in cameras.items():
        intrinsic = np.asarray(camera["camera_intrinsics"], dtype=np.float64)
        updated = dict(camera)
        updated["camera_intrinsics"] = (scale @ intrinsic).astype(np.float32)
        scaled[name] = updated
    return scaled


def scale_coords(coords, from_hw, to_hw):
    """像素坐标按实际宽高比例变换（x 按宽、y 按高）。"""
    scale = np.asarray([to_hw[1] / from_hw[1], to_hw[0] / from_hw[0]], dtype=np.float32)
    return (np.asarray(coords, dtype=np.float32) * scale).astype(np.float32)


def patch_grid(hw, patch=experiment_paths.PATCH):
    """(行数, 列数)，并要求尺寸能被 patch 整除。"""
    height, width = int(hw[0]), int(hw[1])
    if height % patch or width % patch:
        raise ValueError(f"尺寸 {hw} 不能被 patch={patch} 整除")
    return height // patch, width // patch


def mixed_patch_stats(xyz, cameras, label, native_hw, hw=experiment_paths.BASELINE_HW,
                      patch=experiment_paths.PATCH, condition="clean", camera_names=None):
    """离线诊断：按**普通分辨率**的 14×14 块统计「同一块内出现多个类别」。

    只在有标签且投影有效的 (点, 相机) 上统计，每帧返回计数，调用方累加。
    仅作诊断，不进主指标，也不改变模型输入。
    """
    from pointcloud_lab.proposal_data import camera_geometry

    if camera_names is not None:
        cameras = {key: value for key, value in cameras.items() if key in camera_names}
    geometry = camera_geometry(np.asarray(xyz, dtype=np.float64).reshape(-1, 3),
                               scale_intrinsics(cameras, native_hw, hw), hw, condition)
    uv = np.asarray(geometry["image_coord"], dtype=np.float64)
    mask = np.asarray(geometry["image_mask"], dtype=bool)
    label = np.asarray(label).reshape(-1)
    rows, cols = patch_grid(hw, patch)
    labelled = (label >= 0) & (label < experiment_paths.CLASSES)
    nonempty = mixed = visible = in_mixed = 0
    for camera in range(mask.shape[1]):
        u = np.floor(uv[:, camera, 0] / patch).astype(np.int64)
        v = np.floor(uv[:, camera, 1] / patch).astype(np.int64)
        keep = (mask[:, camera] & labelled & (u >= 0) & (u < cols) & (v >= 0) & (v < rows))
        if not keep.any():
            continue
        keys = camera * rows * cols + v[keep] * cols + u[keep]
        pair = np.unique(keys * (experiment_paths.CLASSES + 1) + label[keep])
        cell, counts = np.unique(pair // (experiment_paths.CLASSES + 1), return_counts=True)
        mixed_cells = cell[counts > 1]
        nonempty += int(len(cell))
        mixed += int(len(mixed_cells))
        visible += int(keep.sum())
        in_mixed += int(np.isin(keys, mixed_cells).sum())
    return {"patches_nonempty": nonempty, "patches_mixed": mixed,
            "labelled_point_camera_pairs": visible, "pairs_in_mixed_patch": in_mixed}


def _marker_centroid(image, background=120.0):
    """亮块重心：先减去背景阈值（背景是 0..40 的随机噪声，亮块为 255）。"""
    array = np.asarray(image, dtype=np.float64)
    if array.ndim == 4:
        array = array[0]
    if array.ndim == 3:
        array = array.mean(-1)
    weight = np.clip(array - background, 0.0, None)
    total = weight.sum()
    if total <= 0:
        raise ValueError("图像中没有高于背景阈值的亮块")
    y = np.arange(array.shape[0], dtype=np.float64)
    x = np.arange(array.shape[1], dtype=np.float64)
    return float((weight.sum(0) * x).sum() / total), float((weight.sum(1) * y).sum() / total)


def self_check(verbose=True):
    """像素尺寸、坐标缩放比例、patch 网格、两条路径的同一视野映射。"""
    assert experiment_paths.BASELINE_HW == (378, 672)
    assert experiment_paths.TARGET_HW == (518, 924)
    native_hw = (900, 1600)
    rng = np.random.default_rng(experiment_paths.SEED)
    image = rng.integers(0, 40, size=(1, native_hw[0], native_hw[1], 3), dtype=np.uint8)
    image[0, 300 - 4:300 + 5, 1200 - 4:1200 + 5] = 255  # 原生 (1200, 300) 处的亮块
    outputs = {variant: variant_images(image, variant) for variant in experiment_paths.VARIANTS}
    sizes = {name: outputs[name].shape[1:3] for name in outputs}
    assert sizes["a_baseline"] == experiment_paths.BASELINE_HW, sizes
    assert sizes["b_upsampled"] == experiment_paths.TARGET_HW, sizes
    assert sizes["c_direct"] == experiment_paths.TARGET_HW, sizes
    assert outputs["b_upsampled"].dtype == np.uint8

    # 坐标缩放比例：目标分辨率投影 = 原分辨率投影 × (924/1600, 518/900)。
    from pointcloud_lab.proposal_data import camera_geometry

    rotation = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    intrinsic = np.array([[280.0, 0.0, 800.0], [0.0, 280.0, 450.0], [0.0, 0.0, 1.0]])
    camera = {"sensor2lidar_rotation": rotation,
              "sensor2lidar_translation": np.zeros(3), "camera_intrinsics": intrinsic}
    cameras = {"CAM_FRONT": camera}
    xyz = np.array([[10.0, 0.0, 0.0], [10.0, 1.5, 0.0], [20.0, -3.0, 0.5], [8.0, 0.0, 0.0]])
    native = camera_geometry(xyz, cameras, native_hw, "clean")
    target = camera_geometry(xyz, scale_intrinsics(cameras, native_hw,
                                                  experiment_paths.TARGET_HW),
                             experiment_paths.TARGET_HW, "clean")
    ratio = np.asarray(target["image_coord"], np.float64)[..., 0] / np.asarray(
        native["image_coord"], np.float64)[..., 0]
    expected = experiment_paths.TARGET_HW[1] / native_hw[1]
    assert np.allclose(ratio, expected, atol=1e-5), ratio
    ratio_y = np.asarray(target["image_coord"], np.float64)[..., 1] / np.asarray(
        native["image_coord"], np.float64)[..., 1]
    assert np.allclose(ratio_y, experiment_paths.TARGET_HW[0] / native_hw[0], atol=1e-5), ratio_y

    grid_target = patch_grid(experiment_paths.TARGET_HW)
    grid_baseline = patch_grid(experiment_paths.BASELINE_HW)
    assert grid_target == experiment_paths.TARGET_GRID == (37, 66)
    assert grid_baseline == experiment_paths.BASELINE_GRID == (27, 48)

    # 同一视野：原生 (1200, 300) 在两种大图里都落在同一比例位置。
    expected_x = 1200 * experiment_paths.TARGET_HW[1] / native_hw[1]
    expected_y = 300 * experiment_paths.TARGET_HW[0] / native_hw[0]
    centroids = {name: _marker_centroid(outputs[name])
                 for name in ("b_upsampled", "c_direct")}
    for name, (cx, cy) in centroids.items():
        assert abs(cx - expected_x) <= 1.5 and abs(cy - expected_y) <= 1.5, (name, centroids)

    report = {"sizes": {name: list(sizes[name]) for name in sizes},
              "coordinate_scale": {"x": experiment_paths.TARGET_HW[1] / native_hw[1],
                                   "y": experiment_paths.TARGET_HW[0] / native_hw[0]},
              "grid": {"baseline": list(grid_baseline), "target": list(grid_target),
                       "patch": experiment_paths.PATCH},
              "marker_centroids": {name: [round(v, 3) for v in centroids[name]]
                                   for name in centroids},
              "marker_expected": [round(expected_x, 3), round(expected_y, 3)]}
    if verbose:
        print(f"[size] a_baseline={tuple(sizes['a_baseline'])} "
              f"b_upsampled={tuple(sizes['b_upsampled'])} c_direct={tuple(sizes['c_direct'])}")
        print(f"[scale] x={report['coordinate_scale']['x']:.6f} "
              f"y={report['coordinate_scale']['y']:.6f} (=924/1600, 518/900)")
        print(f"[grid] baseline={grid_baseline} target={grid_target} patch={experiment_paths.PATCH}")
        print(f"[marker] expected={report['marker_expected']} "
              f"b={report['marker_centroids']['b_upsampled']} "
              f"c={report['marker_centroids']['c_direct']}")
    return report


if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    self_check()
