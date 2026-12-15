"""时差：同时刻外参投影 vs 自车运动补偿（§5.1）。

§5.1 原文：按同一时刻外参投影为原始对照；候选是自车运动补偿，再加可获取的目标运动估计；
报告静态与移动目标分开；真值轨迹仅用于离线分析；另列缺少轨迹的点。

实现口径：
    时间戳    ``info["timestamp"]`` 为秒（``view_coverage.py`` 里 ×1e6 转 µs 同口径）；
              相机 ``cams[name]["timestamp"]`` 为 µs（``view_coverage.py`` 里与 µs 截止时刻直接比较）；
              两侧含义不同的换算集中在本模块 ``camera_offset_s``，属 README「待核对」项。
    位姿      ``ref_from_car @ car_from_global``（global→lidar），与 ``view_coverage.py`` 同款。
    补偿      相邻关键帧相对运动按 ``offset/dt`` 线性外推（旋转用 axis-angle 线性缩放、
              平移线性缩放）。**真值 ego_pose 插值未接**，属 README「待核对」项。
    静态/动态 tracking 导出框的类别（``tracked_motion.read_tracking`` + ``owners``）；
              无导出时全部点记为"缺失轨迹"，不按类别假装静态。
    残差      没有真值对应，因此用边缘距离（同一批断点、同一 Canny 距离变换）在补偿前后的
              均值刻画"同时刻投影 vs 补偿后"，并对静态/动态分组报告。
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

import edges
import projection
from pointcloud_lab.proposal_data import camera_geometry
from pointcloud_lab.tracked_motion import owners

DYNAMIC_CLASSES = frozenset({"bicycle", "bus", "car", "construction", "construction_vehicle",
                             "motorcycle", "pedestrian", "trailer", "truck"})
GROUPS = ("static", "dynamic", "unclassified")


def global_to_lidar(info):
    """global → lidar 的 4×4（与 ``view_coverage.py`` 同款）。"""
    return np.asarray(info["ref_from_car"], dtype=np.float64) @ np.asarray(
        info["car_from_global"], dtype=np.float64)


def lidar_timestamp_us(info):
    return round(float(info["timestamp"]) * 1e6)


def camera_offset_s(info, camera):
    """相机曝光时刻 − 激光时刻（秒）。任一时刻缺失返回 None。"""
    if "timestamp" not in camera or "timestamp" not in info:
        return None
    return (float(camera["timestamp"]) - lidar_timestamp_us(info)) / 1e6


def relative_motion(info, previous):
    """previous 关键帧 lidar 系 → current 关键帧 lidar 系（列向量 4×4）。"""
    return global_to_lidar(info) @ np.linalg.inv(global_to_lidar(previous))


def fractional_transform(matrix, fraction):
    """把刚体变换按 fraction 缩放（近似指数映射；|fraction| 远小于 1）。"""
    rotation = Rotation.from_matrix(np.asarray(matrix, dtype=np.float64)[:3, :3])
    scaled = Rotation.from_rotvec(rotation.as_rotvec() * float(fraction))
    result = np.eye(4)
    result[:3, :3] = scaled.as_matrix()
    result[:3, 3] = np.asarray(matrix, dtype=np.float64)[:3, 3] * float(fraction)
    return result


def apply_transform(xyz, matrix):
    return np.asarray(xyz, dtype=np.float64) @ np.asarray(matrix)[:3, :3].T + np.asarray(
        matrix)[:3, 3]


def compensation(frame, offset_s, config):
    """激光时刻 → 相机时刻的 lidar 系变换；缺前一关键帧/外推过长返回 None。"""
    previous = frame.previous
    if previous is None or "timestamp" not in frame.info or "timestamp" not in previous:
        return None
    elapsed = float(frame.info["timestamp"]) - float(previous["timestamp"])
    if elapsed <= 0:
        return None
    fraction = float(offset_s) / elapsed
    if abs(fraction) > 1.0:
        return None
    return fractional_transform(relative_motion(frame.info, previous), fraction)


def classify(frame):
    """逐点静态/动态分组。

    有 tracking 导出：动态类别框内 = dynamic，其余（含框外点）= static（静态世界近似，
    未跟踪的动态目标会被算进 static，属已知局限）。
    无 tracking 导出：全部记 unclassified（缺失），不按类别假装静态。

    姿态口径：nuScenes tracking 框在**全局系**，因此先把点用 ``inv(ref_from_car @ car_from_global)``
    变到全局系再判框（与 ``ordered_memory.py`` 的用法一致）。
    """
    tracks = frame.tracking()
    if tracks is None:
        return np.full(len(frame.xyz), "unclassified", dtype=object), 0
    labels = np.full(len(frame.xyz), "static", dtype=object)
    world = apply_transform(frame.xyz, np.linalg.inv(global_to_lidar(frame.info)))
    owner = owners(world, tracks)
    dynamic = np.array([track["class"] in DYNAMIC_CLASSES for track in tracks], dtype=bool)
    boxed = owner >= 0
    inside = np.flatnonzero(boxed)
    if inside.size:
        labels[inside[dynamic[owner[inside]]]] = "dynamic"
    return labels, int(boxed.sum())


def study(frame, config, acc):
    reference = frame.reference
    limit = float(config["edges"]["truncation_px"])
    section = config["timesync"]
    labels, boxed = classify(frame)
    acc.count("timesync/points", int(len(frame.xyz)))
    acc.count("timesync/boxed_points", boxed)
    acc.count("timesync/dynamic_split_available", 0 if frame.tracking() is None else 1)
    for group in GROUPS:
        acc.count(f"timesync/{group}/points", int((labels == group).sum()))
    channels = range(len(frame.names))
    for channel in channels:
        name = frame.names[channel]
        offset = camera_offset_s(frame.info, frame.cams[name])
        if offset is None:
            acc.count("timesync/missing_timestamp")
            continue
        acc.histogram("timesync/offset_ms", 400.0, 1.0, low=-400.0).add(offset * 1000.0)
        if abs(offset) > float(section["max_offset_s"]):
            acc.count("timesync/offset_exceeded")
            continue
        matrix = compensation(frame, offset, config)
        if matrix is None:
            acc.count("timesync/missing_previous_pose")
            continue
        acc.count("timesync/cameras", 1)
        compensated = apply_transform(frame.xyz, matrix)
        geometry = camera_geometry(compensated, {name: frame.cams[name]}, frame.hw, "clean",
                                   neighbors=())
        uv_comp = np.asarray(geometry["image_coord"], dtype=np.float64)[:, 0]
        mask_comp = np.asarray(geometry["image_mask"], dtype=bool)[:, 0]
        base_uv = reference["uv"][:, channel]
        base_valid = reference["mask"][:, channel]
        both = base_valid & mask_comp
        shift = np.linalg.norm(uv_comp - base_uv, axis=-1)
        distance = frame.distance_map(name)
        ids, _ = frame.scanline_ids(channel)
        breaks = edges.range_breaks(reference["camera_xyz"][:, channel], ids, base_uv, base_valid,
                                    config["scanline"])
        before = after = None
        if distance is not None and breaks.size:
            before = edges.truncated_sample(distance, base_uv[breaks], limit)
            after = edges.truncated_sample(distance, uv_comp[breaks], limit)
        for group in GROUPS:
            group_mask = labels == group
            kept = both & group_mask
            acc.count(f"timesync/{group}/projected_point_views", int(kept.sum()))
            acc.histogram(f"timesync/{group}/shift_px", 64.0, 0.05).add(shift[kept])
            if before is None:
                continue
            selected = group_mask[breaks]
            if not selected.any():
                continue
            acc.add(f"timesync/{group}/distance_before_sum", float(before[selected].sum()))
            acc.add(f"timesync/{group}/distance_after_sum", float(after[selected].sum()))
            acc.count(f"timesync/{group}/break_points", int(selected.sum()))


def summary(config, acc):
    split_available = acc.counter("timesync/dynamic_split_available") > 0
    groups = {}
    for group in GROUPS:
        points = acc.counter(f"timesync/{group}/points")
        break_points = acc.counter(f"timesync/{group}/break_points")
        before = acc.rate(acc.value(f"timesync/{group}/distance_before_sum"), break_points)
        after = acc.rate(acc.value(f"timesync/{group}/distance_after_sum"), break_points)
        groups[group] = {
            "points": points,
            "projected_point_views": acc.counter(f"timesync/{group}/projected_point_views"),
            "shift_px": acc.stats(f"timesync/{group}/shift_px"),
            "break_points": break_points,
            "edge_distance_same_time_px": before,
            "edge_distance_compensated_px": after,
            "improvement_px": (None if before is None or after is None else before - after)}
    return {"study": "timesync",
            "dynamic_split": ("tracking 导出（tracked_motion.read_tracking + owners；"
                              f"动态类别 {sorted(DYNAMIC_CLASSES)}）") if split_available else
                             "缺失（未提供 tracking 导出，全部点记 unclassified，不假装静态）",
            "pose_source": config["timesync"]["pose_source"],
            "definitions": {"shift_px": "同时刻投影与自车运动补偿后的像素位移",
                            "edge_distance_*": "同一批扫描线断点上 Canny 距离变换的截断平均距离（px）",
                            "improvement_px": "同时刻投影距离 − 补偿后距离（正数 = 补偿把边缘对齐了）"},
            "points": acc.counter("timesync/points"),
            "boxed_points": acc.counter("timesync/boxed_points"),
            "cameras_compensated": acc.counter("timesync/cameras"),
            "offset_ms": acc.stats("timesync/offset_ms"),
            "missing": {"timestamp": acc.counter("timesync/missing_timestamp"),
                        "previous_pose": acc.counter("timesync/missing_previous_pose"),
                        "offset_exceeded": acc.counter("timesync/offset_exceeded")},
            "groups": groups}
