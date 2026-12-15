"""§5.1 大图推理 —— 纯 CPU 自检（不产科研结论）。

只检查四件在本机就能确定的事：

1. 两条大图路径的像素尺寸、坐标缩放比例与 patch 网格（复用 `preprocess.self_check`）。
2. 偏航 ±3° 的符号与量级：+3° 使目标分辨率横坐标变大、-3° 变小，轴上点位移约为
   `fx_目标 × tan(3°)`，且离轴点的位移与轴上点不同 —— 证明它不是固定像素平移。
3. 掩码按目标分辨率判定：用换算后的内参投影才保留靠近原始右边缘的点；
   直接拿原生内参配 (518, 924) 会错误地判为越界。
4. `evaluate.py` 的两个变换类在合成数据上的行为：B 的双三次放大（归一化之前）与
   几何覆盖步骤（写回暂存值、尺寸不符时报错）。

真实数据、DINOv2 前向、6019 帧评测都不在本机验证范围内。
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy as np

import paths as experiment_paths
import preprocess


def synthetic_camera(fx=280.0, fy=280.0, cx=800.0, cy=450.0):
    """nuScenes 相机到雷达旋转（x 前、y 左、z 上）与一组合成内参。"""
    rotation = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    intrinsic = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    return {"CAM_FRONT": {"sensor2lidar_rotation": rotation,
                          "sensor2lidar_translation": np.zeros(3),
                          "camera_intrinsics": intrinsic}}


def yaw_checks():
    from pointcloud_lab.proposal_data import camera_geometry

    native_hw = (900, 1600)
    cameras = synthetic_camera()
    target_hw = experiment_paths.TARGET_HW
    scaled = preprocess.scale_intrinsics(cameras, native_hw, target_hw)
    # 轴上点（机位正前方）与离轴点（偏右约 38.7 度），两点相机 y 均为 0。
    xyz = np.array([[10.0, 0.0, 0.0], [10.0, -8.0, 0.0]])
    clean = np.asarray(camera_geometry(xyz, scaled, target_hw, "clean")["image_coord"],
                       dtype=np.float64)[:, 0]
    plus = np.asarray(camera_geometry(xyz, scaled, target_hw, "yaw_p3")["image_coord"],
                      dtype=np.float64)[:, 0]
    minus = np.asarray(camera_geometry(xyz, scaled, target_hw, "yaw_m3")["image_coord"],
                       dtype=np.float64)[:, 0]
    delta_plus = plus[:, 0] - clean[:, 0]
    delta_minus = minus[:, 0] - clean[:, 0]
    assert (delta_plus > 0.0).all(), delta_plus
    assert (delta_minus < 0.0).all(), delta_minus
    assert np.allclose(plus[:, 1], clean[:, 1], atol=1e-4), "绕相机 y 轴旋转不应改变纵向坐标"
    focal_target = 280.0 * target_hw[1] / native_hw[1]
    centre_target = 800.0 * target_hw[1] / native_hw[1]
    expected = focal_target * np.tan(np.deg2rad(experiment_paths.ANGLE_DEGREES["yaw_p3"]))
    assert abs(delta_plus[0] - expected) < 0.05, (delta_plus[0], expected)
    assert abs(delta_plus[1] - delta_plus[0]) > 5.0, "离轴点位移与轴上点几乎相同，像固定平移"
    # 像素位移在两侧本就不对称（tan 非线性），按方位角核对才是物理量。
    azimuth = np.rad2deg(np.arctan((clean[:, 0] - centre_target) / focal_target))
    offset_plus = np.rad2deg(np.arctan((plus[:, 0] - centre_target) / focal_target)) - azimuth
    offset_minus = np.rad2deg(np.arctan((minus[:, 0] - centre_target) / focal_target)) - azimuth
    assert np.allclose(offset_plus, experiment_paths.ANGLE_DEGREES["yaw_p3"], atol=1e-3), offset_plus
    assert np.allclose(offset_minus, experiment_paths.ANGLE_DEGREES["yaw_m3"], atol=1e-3), offset_minus
    print(f"[yaw-sign] +3deg du={delta_plus.round(3).tolist()} "
          f"-3deg du={delta_minus.round(3).tolist()}")
    print(f"[yaw-angle] 反算方位角变化 {offset_plus.round(4).tolist()}deg / "
          f"{offset_minus.round(4).tolist()}deg（像素位移两侧不对称是 tan 非线性，不是符号错误）")
    print(f"[yaw-scale] 轴上点 du={delta_plus[0]:.3f} vs fx*tan(3deg)={expected:.3f}；"
          f"离轴点 du={delta_plus[1]:.3f}（差 {abs(delta_plus[1] - delta_plus[0]):.2f}px，非固定平移）")
    return {"delta_plus": delta_plus.round(4).tolist(),
            "delta_minus": delta_minus.round(4).tolist(),
            "azimuth_offset_deg": offset_plus.round(5).tolist(),
            "expected_on_axis": round(float(expected), 4)}


def mask_checks():
    from pointcloud_lab.proposal_data import camera_geometry

    native_hw = (900, 1600)
    cameras = synthetic_camera()
    target_hw = experiment_paths.TARGET_HW
    # y=-28.39 时原生 u 约 1595（图内），y=-28.6 时原生 u 约 1600.8（图外）。
    xyz = np.array([[10.0, -28.39, 0.0], [10.0, -28.6, 0.0]])
    native = camera_geometry(xyz, cameras, native_hw, "clean")
    scaled = camera_geometry(xyz, preprocess.scale_intrinsics(cameras, native_hw, target_hw),
                             target_hw, "clean")
    unscaled = camera_geometry(xyz, cameras, target_hw, "clean")
    native_mask = np.asarray(native["image_mask"])[:, 0].tolist()
    scaled_mask = np.asarray(scaled["image_mask"])[:, 0].tolist()
    unscaled_mask = np.asarray(unscaled["image_mask"])[:, 0].tolist()
    native_u = np.round(native["image_coord"][:, 0], 3).tolist()
    assert native_mask == [True, False], native_mask
    assert scaled_mask == native_mask, (scaled_mask, native_mask)
    assert unscaled_mask == [False, False], unscaled_mask
    print(f"[mask] 原生 u={native_u} 原生mask={native_mask} 目标mask={scaled_mask} "
          f"（直接用原生内参配 518x924 会错判为 {unscaled_mask}）")
    return {"native_mask": native_mask, "target_mask": scaled_mask,
            "unscaled_intrinsics_mask": unscaled_mask}


def transform_checks():
    """evaluate.py 的两个变换类：放大 + 几何覆盖（CPU 合成数据）。"""
    import evaluate

    rng = np.random.default_rng(experiment_paths.SEED)
    baseline = rng.integers(0, 255, size=(2, 378, 672, 3), dtype=np.uint8)
    coords = np.array([[[10.0, 20.0], [30.0, 40.0]], [[50.0, 60.0], [70.0, 80.0]]],
                      dtype=np.float32)
    upsampled = evaluate.LabBicubicUpsample(size=list(experiment_paths.TARGET_HW))(
        {"image": baseline, "image_coord": coords})
    assert upsampled["image"].shape == (2, 518, 924, 3), upsampled["image"].shape
    assert upsampled["image"].dtype == np.uint8
    expected = coords * np.asarray([924.0 / 672.0, 518.0 / 378.0], dtype=np.float32)
    assert np.allclose(upsampled["image_coord"], expected, atol=1e-4)
    assert preprocess.patch_grid(preprocess.image_hw(upsampled["image"])) == (
        experiment_paths.TARGET_GRID)

    stash = {"image_coord": expected, "image_mask": np.ones((2, 6), dtype=bool)}
    restored = evaluate.LabLargeImageGeometry(size=list(experiment_paths.TARGET_HW))(
        {"image": upsampled["image"], "coord": np.zeros((2, 3), dtype=np.float32),
         "image_coord": coords, "lab_geometry": stash})
    assert restored["image_coord"] is stash["image_coord"]
    assert "lab_geometry" not in restored
    try:
        evaluate.LabLargeImageGeometry(size=list(experiment_paths.TARGET_HW))(
            {"image": baseline, "coord": np.zeros((2, 3), dtype=np.float32),
             "image_coord": coords, "lab_geometry": stash})
    except ValueError:
        pass
    else:
        raise AssertionError("尺寸不符时几何覆盖步骤没有报错")
    print(f"[transform-b] 图像 {tuple(baseline.shape)} -> {tuple(upsampled['image'].shape)}，"
          f"坐标乘 ({924 / 672:.4f}, {518 / 378:.4f})，网格 {experiment_paths.TARGET_GRID}")
    print("[transform-geometry] 写回暂存 image_coord/image_mask，尺寸不符时报错")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    report = preprocess.self_check(verbose=True)
    yaw = yaw_checks()
    mask = mask_checks()
    transform_checks()
    assert experiment_paths.BASELINE_HW == (378, 672)
    assert experiment_paths.TARGET_HW == (518, 924)
    print(f"[protocol] frames={experiment_paths.VALIDATION_FRAMES} "
          f"seed={experiment_paths.SEED} patch={experiment_paths.PATCH} "
          f"conditions={experiment_paths.CONDITIONS} variants={experiment_paths.VARIANTS}")
    print("全部自检通过：尺寸/缩放比/网格/yaw 符号/非固定平移/目标分辨率掩码/两个变换类。"
          "本机无 nuScenes、DITR 源码、权重与 GPU，这些结果不代表科研结论。")
    return {"preprocess": report, "yaw": yaw, "mask": mask}


if __name__ == "__main__":
    main()
