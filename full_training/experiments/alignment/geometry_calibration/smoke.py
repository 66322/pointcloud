"""纯 CPU 自检：合成扫描线与方框图，验证断点提取、候选搜索单调性、留出回退、残差统计口径。

不需要 nuScenes、不需要 GPU、不读真实数据：

    python experiments/alignment/geometry_calibration/smoke.py

覆盖的 8 组断言（每组打印关键数值）：
  1. 投影口径    扰动+重投影与库内 ``camera_geometry`` 的 yaw_p3 / yaw_m3 / tx_020 逐点一致
  2. 断点提取    合成扫描线的量程断点被正确找到、近端点被选中、线号奇偶拆分正确
  3. 搜索单调性  方框图上 17 个候选的截断平均距离在真值附近取最小、两侧单调
  4. 偏航恢复    注入 +3° / −1.5° 后估计角回到相反数（半格内），正常输入 0 修正
  5. 留出回退    无边缘结构（常数距离图）→ 改善不足回退；点数不足 → 点数原因回退
  6. 残差口径    固定分母、移出图外记 8 px、中位数/P90 与 numpy 一致
  7. 可见性代理  两平面合成场景：最近点代理丢掉远平面、基线的近远冲突率为正
  8. 多相机/时差 身份切换计数、视角选择不变量、自车补偿矩阵的解析解、缺轨迹记缺失
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import edges  # noqa: E402
import multicam  # noqa: E402
import projection  # noqa: E402
import timesync  # noqa: E402
import visibility  # noqa: E402
import yaw  # noqa: E402
from evaluate import Accumulator, Histogram  # noqa: E402
from pointcloud_lab.common import read_json  # noqa: E402
from pointcloud_lab.eval_conditions import RING  # noqa: E402
from pointcloud_lab.proposal_data import camera_geometry  # noqa: E402

CONFIG = read_json(HERE / "configs" / "geometry_50.json")
HW = (378, 672)
FOCAL, CENTER_X, CENTER_Y = 300.0, 336.0, 189.0
INTRINSIC = np.array([[FOCAL, 0.0, CENTER_X], [0.0, FOCAL, CENTER_Y], [0.0, 0.0, 1.0]])


def expect(condition, message, detail=""):
    if not condition:
        raise AssertionError(f"{message} {detail}".strip())
    print(f"    ok: {message} {detail}".rstrip())


def synthetic_camera(intrinsic=INTRINSIC, translation=(0.0, 0.0, 0.0), rotation=None):
    return {"sensor2lidar_rotation": np.eye(3) if rotation is None else np.asarray(rotation),
            "sensor2lidar_translation": np.asarray(translation, dtype=np.float64),
            "camera_intrinsics": np.asarray(intrinsic, dtype=np.float64)}


def scene_points():
    """相机系里的随机点，保证正深度且覆盖较宽方位。"""
    generator = np.random.default_rng(20261101)
    count = 600
    xyz = np.stack((generator.uniform(-18.0, 18.0, count),
                    generator.uniform(-8.0, 8.0, count),
                    generator.uniform(6.0, 40.0, count)), axis=1)
    return xyz


def box_frame_image(columns, rows=()):
    """方框图：矩形边框 + 指定竖线（灰度）。"""
    image = np.zeros((HW[0], HW[1]), np.uint8)
    cv2.rectangle(image, (10, 10), (HW[1] - 11, HW[0] - 11), 255, 1)
    for column in columns:
        cv2.line(image, (int(column), 12), (int(column), HW[0] - 13), 255, 1)
    for row in rows:
        cv2.line(image, (12, int(row)), (HW[1] - 13, int(row)), 255, 1)
    return image


def scan_plan():
    """32 条扫描线的（近 run 起点列、近 run 终点列+4、图像行）与近/远深度。"""
    plan = []
    for index in range(1, 33):
        first = 40 + 18 * (index % 12)
        second = first + 28 + 8 * (index % 3)   # 28/36/44 都是 4 的倍数，边界落在采样格点上
        plan.append((first, second, 30 + 9 * index))
    return plan


def snap_columns(intended, distance):
    """Canny 在 1 px 竖线两侧各给一条边缘，把目标列吸附到真正的边缘列（偏差 ≤2 px）。"""
    edge_columns = np.flatnonzero(distance[120, :] == 0.0)
    return {int(column): int(edge_columns[np.abs(edge_columns - column).argmin()])
            for column in intended}


def scan_scene():
    """"每条扫描线一段近景 run"的合成点云 + 方框图的 Canny 距离图。

    每条线：远 run(30 m) → 近 run(8 m) → 远 run。近 run 的两个边界点吸附到方框图竖线上，
    它们的 u 与相邻远点相差 3~5 px，方位间隔 ≤ 0.96° ≤ 1°，量程跳变 22 m。
    """
    plan = scan_plan()
    intended = sorted({value for first, second, _ in plan for value in (first, second - 4)})
    distance = image_distance(intended)
    mapping = snap_columns(intended, distance)
    points, ids = [], []
    for index, (first, second, row) in enumerate(plan, start=1):
        near_start, near_end = mapping[first], mapping[second - 4]
        for column in range(first - 8, second + 8, 4):
            near = first <= column <= second - 4
            actual = (near_start if column == first else near_end) if near else column
            depth = 8.0 if near else 30.0
            points.append(((actual - CENTER_X) * depth / FOCAL,
                           (row - CENTER_Y) * depth / FOCAL, depth))
            ids.append(index)
    return np.asarray(points), np.asarray(ids), distance


def image_distance(columns, rows=()):
    return edges.edge_distance(box_frame_image(columns, rows), CONFIG["edges"])[1]


def check_projection():
    print("[1] 投影口径与库内 camera_geometry 逐点核对")
    xyz = scene_points()
    cameras = {"CAM_FRONT": synthetic_camera(translation=(0.3, -0.1, 0.2))}
    matrix = projection.intrinsics(cameras)[0]
    base = projection.reference_geometry(xyz, cameras, HW)
    mine_uv, mine_depth, mine_valid = projection.project(base["camera_xyz"][:, 0], matrix, HW)
    for condition in ("yaw_m3", "yaw_p3", "tx_020"):
        degrees, shift = projection.library_perturbation(condition)
        library = camera_geometry(xyz, cameras, HW, condition, calibration=True)
        fixed = projection.perturb(base["camera_xyz"][:, 0], degrees, shift)
        uv, depth, valid = projection.project(fixed, matrix, HW)
        mask = np.asarray(library["image_mask"])[:, 0]
        expect(np.array_equal(valid, mask), f"{condition}: 图内掩码与库一致",
               f"valid={int(valid.sum())}")
        error = np.abs(uv[valid] - np.asarray(library["image_coord"])[:, 0][valid]).max()
        expect(error < 1e-4, f"{condition}: 像素最大偏差 < 1e-4 px", f"max={error:.2e}")
        expect(np.abs(depth[valid] - np.asarray(library["lab_depth"])[:, 0][valid]).max() < 1e-4,
               f"{condition}: 深度与库一致")
    expect(np.abs(mine_uv - np.asarray(base["uv"])[:, 0]).max() < 1e-4, "clean 基准投影自洽")
    scaled = projection.scaled_cameras(cameras, [(900, 1600)], (378, 672))
    native = projection.reference_geometry(xyz, cameras, (900, 1600))
    network = projection.reference_geometry(xyz, scaled, (378, 672))
    factor = 672.0 / 1600.0
    inside = np.asarray(native["mask"])[:, 0] & np.asarray(network["mask"])[:, 0]
    error = np.abs(np.asarray(network["uv"])[inside, 0] - factor * np.asarray(native["uv"])[inside, 0])
    expect(error.max() < 1e-3, "原生 1600×900 → 378×672 内参缩放 = 等比例像素", f"max={error.max():.2e}")
    expect(np.asarray(scaled["CAM_FRONT"]["camera_intrinsics"])[0, 0]
           > np.asarray(cameras["CAM_FRONT"]["camera_intrinsics"])[0, 0] * 0.4, "缩放后内参变小")


def check_breaks():
    print("[2] 断点提取：量程跳变、近端点、线号奇偶")
    xyz, ids, distance = scan_scene()
    uv, _, valid = projection.project(xyz, INTRINSIC, HW)
    breaks = edges.range_breaks(xyz, ids, uv, valid, CONFIG["scanline"])
    expect(breaks.size == 64, "32 条线各 2 个量程断点", f"breaks={breaks.size}")
    ranges = np.linalg.norm(xyz, axis=1)
    expect(np.all(ranges[breaks] < 15.0), "断点取的是近端点（8 m 一侧，量程 ≤15 m）",
           f"max_range={ranges[breaks].max():.2f}")
    on_edge = edges.sample(distance, np.asarray(uv)[breaks])
    expect(np.all(on_edge < 1e-6), "断点像素都落在方框图的竖线上（距离变换为 0）",
           f"max={on_edge.max():.2e}")
    fit = ids[breaks] % 2 == 1
    expect(fit.sum() == 32 and (~fit).sum() == 32, "奇偶线各 32 点",
           f"fit={int(fit.sum())} hold={int((~fit).sum())}")
    id_list, approx = edges.scanline_ids(uv, None, HW, CONFIG["scanline"]["stripe_count"])
    expect(approx and set(np.unique(id_list)) <= set(range(CONFIG["scanline"]["stripe_count"])),
           "缺真线号时退化为预分竖条并标注 approx=True")
    expect(not edges.scanline_ids(uv, ids, HW, 8)[1], "有真线号时不标 approx")


def _candidate_curve(xyz, ids, distance, degrees, limit):
    uv, _, valid = projection.project(xyz, INTRINSIC, HW)
    breaks = edges.range_breaks(xyz, ids, uv, valid, CONFIG["scanline"])
    uv, _, _ = projection.yaw_candidates(xyz[breaks], degrees, INTRINSIC, HW)
    values = edges.truncated_sample(distance, uv, limit)
    fit = np.asarray(ids)[breaks] % 2 == 1
    return values[:, fit].mean(axis=1), values[:, ~fit].mean(axis=1), breaks


def check_search():
    print("[3] 候选搜索单调性（方框图上的截断平均距离）")
    xyz, ids, distance = scan_scene()
    limit = float(CONFIG["edges"]["truncation_px"])
    degrees = yaw.candidate_degrees(CONFIG)
    expect(degrees.size == 17, "17 个候选（−4°~+4°，步长 0.5°）", f"n={degrees.size}")
    fit_mean, hold_mean, breaks = _candidate_curve(xyz, ids, distance, degrees, limit)
    best = int(np.abs(degrees - 0.0).argmin())
    expect(int(fit_mean.argmin()) == best, "正常输入时拟合集最小值在 0°",
           f"argmin={degrees[fit_mean.argmin()]:+.2f}°")
    expect(fit_mean[best] < 1e-3, "真值附近截断平均距离为 0", f"{fit_mean[best]:.6f} px")
    for injected in (3.0, -1.5, 1.0):
        observed = projection.perturb(xyz, injected, 0.0)
        uv_obs, _, mask_obs = projection.project(observed, INTRINSIC, HW)
        breaks_obs = edges.range_breaks(observed, ids, uv_obs, mask_obs, CONFIG["scanline"])
        expect(breaks_obs.size == breaks.size, f"注入 {injected:+.1f}° 后断点集合不变")
        candidate_uv, _, _ = projection.yaw_candidates(observed[breaks_obs], degrees, INTRINSIC, HW)
        curve = edges.truncated_sample(distance, candidate_uv, limit)[
            :, np.asarray(ids)[breaks_obs] % 2 == 1].mean(axis=1)
        target = int(np.abs(degrees + injected).argmin())
        expect(int(curve.argmin()) == target, f"注入 {injected:+.1f}° → 最小值在 {degrees[target]:+.1f}°",
               f"{curve[curve.argmin()]:.4f} px")
        window = 2  # ±1.0°：越靠近真值平均截断距离越小；再远会切到相邻边缘，故只测局部单调
        descending = np.diff(curve[max(0, target - window):target + 1]) <= 1e-9
        ascending = np.diff(curve[target:target + window + 1]) >= -1e-9
        expect(descending.all() and ascending.all(),
               f"注入 {injected:+.1f}° 的曲线在真值 ±1° 内单调", f"target={target}")
        expect(curve[int(np.abs(degrees).argmin())] > 1.0,
               f"注入 {injected:+.1f}° 时 0° 候选仍有明显误差（有真实信号）",
               f"{curve[int(np.abs(degrees).argmin())]:.3f} px")


def check_recovery():
    print("[4] 偏航恢复与正常输入误修")
    xyz, ids, distance = scan_scene()
    step = float(CONFIG["yaw"]["step_deg"])
    for injected in (0.0, 1.0, -1.0, 3.0, -3.0, 1.5):
        observed = projection.perturb(xyz, injected, 0.0)
        uv_obs, _, mask_obs = projection.project(observed, INTRINSIC, HW)
        estimate = yaw.estimate_camera(observed, uv_obs, mask_obs, ids, distance, INTRINSIC, HW,
                                       CONFIG)
        residual = injected + estimate["holdout_deg"]
        if injected == 0.0:
            expect(estimate["holdout_deg"] == 0.0 and estimate["fallback"],
                   "正常输入不做修正（回退），误修为 0", f"fallback={estimate['fallback']}")
        else:
            expect(not estimate["fallback"], f"注入 {injected:+.1f}° 通过留出核对",
                   f"improvement={estimate['improvement_px']:.3f} px")
            expect(abs(residual) <= step / 2 + 1e-9, f"注入 {injected:+.1f}° 的残余角 ≤ 半格",
                   f"residual={residual:+.3f}° est={estimate['holdout_deg']:+.2f}°")


def check_fallback():
    print("[5] 留出回退判据")
    xyz, ids, distance = scan_scene()
    flat = np.full(HW, 8.0)
    uv_obs, _, mask_obs = projection.project(projection.perturb(xyz, 3.0, 0.0), INTRINSIC, HW)
    estimate = yaw.estimate_camera(projection.perturb(xyz, 3.0, 0.0), uv_obs, mask_obs, ids, flat,
                                   INTRINSIC, HW, CONFIG)
    expect(estimate["fallback"] and "holdout_improvement" in estimate["reason"],
           "无边缘结构（常数距离图）→ 改善不足回退", estimate["reason"])
    expect(estimate["holdout_deg"] == 0.0, "回退时角度为 0（保持原标定）")
    narrow = (ids <= 2) & mask_obs   # 只留两条扫描线：奇偶各 2 个断点，远低于 30
    estimate = yaw.estimate_camera(projection.perturb(xyz, 3.0, 0.0), uv_obs, narrow, ids,
                                   distance, INTRINSIC, HW, CONFIG)
    expect(estimate["fallback"] and "points" in estimate["reason"], "点数不足 → 点数原因回退",
           estimate["reason"])
    no_break = yaw.estimate_camera(xyz, uv_obs, np.zeros(len(xyz), dtype=bool), ids,
                                   distance, INTRINSIC, HW, CONFIG)
    expect(no_break["reason"] == "no_breaks", "无图内点 → no_breaks 回退")


def check_statistics():
    print("[6] 残差统计口径：固定分母、截断、分位")
    values = np.linspace(0.0, 12.0, 5001)
    histogram = Histogram(12.0, 0.02)
    histogram.add(values)
    expect(abs(histogram.quantile(0.5) - np.median(values)) <= 0.02, "中位数与 numpy 一致",
           f"{histogram.quantile(0.5):.3f} vs {np.median(values):.3f}")
    expect(abs(histogram.quantile(0.9) - np.percentile(values, 90)) <= 0.05, "P90 与 numpy 一致",
           f"{histogram.quantile(0.9):.3f} vs {np.percentile(values, 90):.3f}")
    expect(abs(histogram.mean() - values.mean()) <= 1e-6, "均值与 numpy 一致")
    reference = np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 0.0], [1.0, 1.0]])
    fixed = np.array([[0.0, 0.0], [0.0, 0.0], [12.0, 0.0], [-5.0, 0.0]])
    denominator = np.array([True, True, True, True])
    valid = np.array([True, True, True, False])
    accounted, error, kept = yaw.accounted_error(fixed, valid, reference, denominator,
                                                 float(CONFIG["edges"]["truncation_px"]))
    expect(np.allclose(accounted, [0.0, 0.0, 2.0, 8.0]), "命中保留 / 超 8 px 截断 / 移出图外记 8",
           f"accounted={accounted.tolist()}")
    expect(~kept[-1] and abs(error[2] - 2.0) < 1e-9, "未截断误差只在图内点上统计")
    empty = Histogram(8.0, 0.02)
    expect(empty.quantile(0.5) is None and empty.mean() is None, "空直方图不返回 0 分")


def check_visibility():
    print("[7] 可见性代理（两平面遮挡：近平面 10 m / 远平面 20 m）")
    generator = np.random.default_rng(7)
    near_x = generator.uniform(-2.0, 2.0, 400)
    near_y = generator.uniform(-1.0, 1.0, 400)
    near = np.stack((near_x, near_y, np.full(400, 10.0)), axis=1)
    far = near * 2.0  # 同一批像素方向、深度 20 m
    xyz = np.concatenate((near, far), axis=0)
    cameras = {"CAM_FRONT": synthetic_camera()}
    reference = projection.reference_geometry(xyz, cameras, HW)
    mask = np.asarray(reference["mask"])[:, 0]
    buffers = visibility.depth_buffers(np.asarray(reference["uv"])[:, 0],
                                      np.asarray(reference["depth"])[:, 0], mask, HW, 3)
    scores, gap = visibility.proxy_scores(np.asarray(reference["uv"])[mask, 0],
                                          np.asarray(reference["depth"])[mask, 0],
                                          buffers, HW, CONFIG)
    total = int(mask.sum())
    baseline = int(scores["positive_depth"][1].sum())
    nearest = int(scores["pixel_nearest"][1].sum())
    competition = int(scores["depth_competition_3x3"][1].sum())
    soft = int(scores["soft_confidence"][1].sum())
    expect(baseline == total, "正深度代理保留全部图内点", f"{baseline}/{total}")
    expect(nearest == 400 and competition == 400, "像素最近点 / 3×3 竞争只留近平面",
           f"nearest={nearest} competition={competition}")
    expect(soft < baseline, "软置信度严格少于基线", f"soft={soft}")
    baseline_conflict = int((scores["positive_depth"][1] & (gap > 0.5)).sum())
    expect(baseline_conflict == 400, "基线的近远冲突 = 被近平面压住的远平面点",
           f"conflict={baseline_conflict}")
    expect(int((scores["pixel_nearest"][1] & (gap > 0.5)).sum()) == 0, "最近点代理无近远冲突")
    confidence = scores["soft_confidence"][0]
    expect(np.all((confidence >= 0.0) & (confidence <= 1.0)), "软置信度落在 [0,1]")
    depth = np.asarray(reference["depth"])[mask, 0]
    expect(np.all(confidence[depth < 15.0] > 0.99), "近平面点（无更近邻点）软置信度 ≈ 1")
    expect(np.all(confidence[depth >= 15.0] <= 0.1), "远平面点（被近平面压住）软置信度 ≈ 0",
           f"max={confidence[depth >= 15.0].max():.3f}")


def check_multicam():
    print("[8a] 重叠相机：视角选择不变量与身份切换计数")
    generator = np.random.default_rng(11)
    count = 400
    xyz = np.stack((generator.uniform(-40.0, 40.0, count), generator.uniform(-6.0, 6.0, count),
                    generator.uniform(10.0, 45.0, count)), axis=1)

    class _Frame:
        pass

    frame = _Frame()
    frame.hw = HW
    frame.names = RING
    frame.xyz = xyz
    frame.config = CONFIG
    frame.tracking_rows = None
    frame.cams = {name: synthetic_camera(rotation=projection.yaw_matrix(index * 12.0))
                  for index, name in enumerate(RING)}
    frame.reference = projection.reference_geometry(xyz, frame.cams, HW)
    mask = np.asarray(frame.reference["mask"])
    choices = multicam.selections(frame, CONFIG)
    any_view = mask.any(axis=1)
    valid_index = np.where(mask, np.arange(len(RING))[None, :], -1)
    expect(np.array_equal(choices["last_valid"], valid_index.max(axis=1)), "last_valid = 最大可投影通道")
    expect(np.all(choices["mean"] == -1), "mean 不做单一选择")
    radius = ((((np.asarray(frame.reference["uv"]) + 0.5) / [HW[1], HW[0]] - 0.5) ** 2).sum(-1))
    expected_center = np.where(mask, radius, np.inf).argmin(axis=1)
    expected_center[~any_view] = -1
    expect(np.array_equal(choices["center"], expected_center), "center = 归一化中心距最小（lab_primary 口径）")
    for policy in ("last_valid", "center", "angle_depth"):
        chosen = choices[policy]
        expect(np.all((chosen == -1) == ~any_view), f"{policy}: 无可投影视角时为 −1")
        expect(np.all(mask[np.flatnonzero(chosen >= 0), chosen[chosen >= 0]]),
               f"{policy}: 选中视角一定可投影")
    overlap = np.flatnonzero(mask.sum(axis=1) >= 2)
    expect(overlap.size > 20, "存在原始重叠区", f"overlap={overlap.size}")
    chosen = choices["angle_depth"]
    count_switch, total = multicam.switches(xyz, chosen, overlap)
    distances = np.linalg.norm(xyz[overlap][:, None, :] - xyz[overlap][None, :, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    manual = int((chosen[overlap] != chosen[overlap[distances.argmin(axis=1)]]).sum())
    expect(count_switch == manual, "身份切换数 = 与 3D 最近邻选择不同的点数",
           f"switches={count_switch}/{total}")


def check_timesync():
    print("[8b] 时差：自车补偿矩阵解析解与缺轨迹口径")
    identity = np.eye(4)
    forward = np.eye(4)
    forward[:3, 3] = [-2.0, 0.0, 0.0]   # 自车 0.5 s 前进 2 m（lidar 系 x）
    info = {"ref_from_car": np.eye(4), "car_from_global": forward, "timestamp": 1000.0}
    previous = {"ref_from_car": np.eye(4), "car_from_global": identity, "timestamp": 999.5}
    offset = timesync.camera_offset_s(info, {"timestamp": 1_000_050_000.0})
    expect(abs(offset - 0.05) < 1e-9, "相机时刻 − 激光时刻 = +0.05 s（µs/秒换算）",
           f"offset={offset:.4f}s")
    expect(timesync.camera_offset_s({"timestamp": 1000.0}, {}) is None, "缺相机时间戳 → None")
    motion = timesync.relative_motion(info, previous)
    expect(np.allclose(motion[:3, 3], [-2.0, 0.0, 0.0]),
           "prev→cur 相对运动 = −2 m（自车前进 2 m，静态点在新系里后移 2 m）",
           f"t={motion[:3, 3].tolist()}")
    compensated = timesync.apply_transform(np.zeros((1, 3)), timesync.fractional_transform(motion, 0.2))
    expect(np.allclose(compensated, [[-0.4, 0.0, 0.0]]),
           "0.1 s 偏移（fraction 0.2）把激光点再推后 0.4 m", f"{compensated.ravel().tolist()}")
    expect(np.allclose(timesync.fractional_transform(motion, 0.0), np.eye(4)), "fraction 0 = 恒等")
    expect(np.allclose(timesync.fractional_transform(motion, 1.0), motion), "fraction 1 = 整段相对运动")

    class _Frame:
        def tracking(self):
            return self.tracking_rows

    frame = _Frame()
    frame.xyz = np.array([[0.0, 0.0, 5.0], [100.0, 100.0, 100.0]])
    frame.info = {"ref_from_car": np.eye(4), "car_from_global": np.eye(4)}
    frame.tracking_rows = None
    labels, boxed = timesync.classify(frame)
    expect(list(labels) == ["unclassified", "unclassified"] and boxed == 0,
           "无 tracking 导出 → 全部记缺失（unclassified），不假装静态")
    frame.tracking_rows = [{"id": "t1", "class": "car", "center": [0.0, 0.0, 5.0],
                            "extent": [2.0, 2.0, 2.0], "quaternion": [0.0, 0.0, 0.0, 1.0],
                            "score": 1.0}]
    labels, boxed = timesync.classify(frame)
    expect(list(labels) == ["dynamic", "static"] and boxed == 1,
           "有 tracking：车内点 = dynamic，框外点 = static")
    # tracking 框在全局系：把自车整体平移 10 m 后，框要按全局坐标匹配
    frame.info = {"ref_from_car": np.eye(4), "car_from_global": np.diag([1.0, 1.0, 1.0, 1.0])}
    frame.info["car_from_global"] = np.eye(4)
    frame.info["car_from_global"][:3, 3] = [-10.0, 0.0, 0.0]   # global→lidar：整体 −10 m
    frame.tracking_rows = [{"id": "t1", "class": "car", "center": [10.0, 0.0, 5.0],
                            "extent": [2.0, 2.0, 2.0], "quaternion": [0.0, 0.0, 0.0, 1.0],
                            "score": 1.0}]
    labels, boxed = timesync.classify(frame)
    expect(list(labels) == ["dynamic", "static"] and boxed == 1,
           "tracking 框按全局系匹配（点先变到全局系）")


def check_separation():
    print("[8c] 估计器结构上不读注入角/真值")
    for module, name in ((yaw, "estimate_camera"), (multicam, "selections")):
        parameters = set(inspect.signature(getattr(module, name)).parameters)
        forbidden = {value for value in parameters
                     if any(word in value for word in ("condition", "truth", "injected", "label"))}
        expect(not forbidden, f"{module.__name__}.{name} 无真值/条件参数", f"{sorted(parameters)}")


def main():
    check_projection()
    check_breaks()
    check_search()
    check_recovery()
    check_fallback()
    check_statistics()
    check_visibility()
    check_multicam()
    check_timesync()
    check_separation()
    accumulator = Accumulator()
    accumulator.histogram("smoke", 8.0, 0.02).add([0.0, 1.0, 2.0])
    expect(accumulator.stats("smoke")["count"] == 3 and accumulator.rate(1, 0) is None,
           "累计器：空分母返回 None（不把无样本当 0 分）")
    print("OK: geometry_calibration smoke passed "
          f"(projection 口径, 断点, 17 候选, 留出回退, 残差口径, 四档可见性, 多相机, 时差)")


if __name__ == "__main__":
    main()
