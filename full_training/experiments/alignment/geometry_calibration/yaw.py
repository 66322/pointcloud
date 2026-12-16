"""整幅偏航：17 候选边缘拟合 + 拟合/留出核对（§5.1）。

流程（每帧每相机独立，**只吃扰动后的观测几何与边缘距离**）：

1. 沿扫描线取量程断点（``edges.range_breaks``），按线号奇偶分成拟合集（奇）与留出集（偶）；
2. 偏航 −4°~+4°、步长 0.5°（17 个候选）逐个重投影断点，取截断 8 px 的平均距离；
3. 拟合集最小者为准（平局取 |角度| 更小）；
4. 留出集两半各 ≥30 点、各跨 ≥3 个横向八分区、留出平均距离改善 ≥0.25 px 才接受，
   否则回退到输入标定（0 修正）。

``always`` = 直接用拟合集最小者（不做留出核对）；``holdout`` = 通过留出核对才修正；
``input`` = 不修正。三个口径都在同一批固定分母点上报告像素误差。
"""
from __future__ import annotations

import numpy as np

import edges
import projection

METHODS = ("input", "always", "holdout")


def candidate_degrees(config):
    """§5.1：−4° 到 +4°、步长 0.5°，共 17 个候选。"""
    section = config["yaw"]
    count = int(round((float(section["max_deg"]) - float(section["min_deg"]))
                      / float(section["step_deg"]))) + 1
    return float(section["min_deg"]) + float(section["step_deg"]) * np.arange(count)


def empty_estimate(reason="no_breaks"):
    return {"always_deg": 0.0, "holdout_deg": 0.0, "fallback": True, "reason": reason,
            "fit": 0, "hold": 0, "fit_octants": 0, "hold_octants": 0,
            "improvement_px": None, "hold_mean_zero": None, "hold_mean_best": None}


def accounted_error(fixed_uv, fixed_valid, reference_uv, denominator, limit):
    """固定分母上的像素误差口径。

    分母**固定**为未扰动标定下图内的点；修正后移出图外的点按 §5.1 记 ``limit``（8 px），
    同时返回图内点的未截断误差供中位数/P90 使用。
    """
    error = np.linalg.norm(np.asarray(fixed_uv) - np.asarray(reference_uv), axis=-1)
    kept = np.asarray(denominator, dtype=bool) & np.asarray(fixed_valid, dtype=bool)
    accounted = np.where(kept, np.minimum(error, float(limit)), float(limit))[denominator]
    return accounted, error, kept


def estimate_camera(camera_xyz, uv, mask, ids, distance, matrix, hw, config):
    """单相机单条件偏航估计。

    签名里**没有**注入角、真值、类别或评测结果——估计器在结构上无法读取它们。
    ``camera_xyz`` / ``uv`` / ``mask`` 均为带扰动标定下的观测几何。
    """
    degrees = candidate_degrees(config)
    section = config["yaw"]
    limit = float(config["edges"]["truncation_px"])
    breaks = edges.range_breaks(camera_xyz, ids, uv, mask, config["scanline"])
    if breaks.size < 2:
        return empty_estimate()
    fit_selection = np.asarray(ids)[breaks] % 2 == 1
    hold_selection = ~fit_selection
    if not fit_selection.any() or not hold_selection.any():
        return empty_estimate("split_empty")
    candidate_uv, _, _ = projection.yaw_candidates(np.asarray(camera_xyz)[breaks], degrees,
                                                   matrix, hw)
    values = edges.truncated_sample(distance, candidate_uv, limit)
    fit_mean = values[:, fit_selection].mean(axis=1)
    hold_mean = values[:, hold_selection].mean(axis=1)
    order = np.lexsort((np.abs(degrees), fit_mean))
    best = int(order[0])
    zero = int(np.flatnonzero(np.abs(degrees) < 1e-9)[0])
    improvement = float(hold_mean[zero] - hold_mean[best])
    fit_uv = np.asarray(uv)[breaks][fit_selection]
    hold_uv = np.asarray(uv)[breaks][hold_selection]
    fit_octants = int(np.unique(edges.octants(fit_uv, hw, section["octants"])).size)
    hold_octants = int(np.unique(edges.octants(hold_uv, hw, section["octants"])).size)
    reasons = []
    if int(fit_selection.sum()) < int(section["min_points_per_split"]):
        reasons.append("fit_points")
    if int(hold_selection.sum()) < int(section["min_points_per_split"]):
        reasons.append("holdout_points")
    if fit_octants < int(section["min_octants_per_split"]):
        reasons.append("fit_octants")
    if hold_octants < int(section["min_octants_per_split"]):
        reasons.append("holdout_octants")
    if improvement < float(section["holdout_improvement_px"]):
        reasons.append("holdout_improvement")
    accepted = not reasons
    return {"always_deg": float(degrees[best]),
            "holdout_deg": float(degrees[best]) if accepted else 0.0,
            "fallback": not accepted,
            "reason": "accepted" if accepted else "+".join(reasons),
            "fit": int(fit_selection.sum()), "hold": int(hold_selection.sum()),
            "fit_octants": fit_octants, "hold_octants": hold_octants,
            "improvement_px": improvement,
            "hold_mean_zero": float(hold_mean[zero]),
            "hold_mean_best": float(hold_mean[best])}


def conditions(config):
    """yaw 研究的 7 个输入条件：正常、±1°、±3°、±0.20 m 横移。"""
    items = [(0.0, 0.0)]
    items += [(float(value), 0.0) for value in config["perturbations"]["yaw_deg"]]
    items += [(0.0, float(value)) for value in config["perturbations"]["tx_m"]]
    return [(projection.condition_name(yaw, tx), (yaw, tx)) for yaw, tx in items]


def study(frame, config, acc):
    """逐帧累计：每条件每相机的估计、回退、残余角与固定分母像素误差。"""
    reference = frame.reference
    denominator = reference["mask"]
    channels = range(len(frame.names))
    # 固定分母：每个相机在图内点的下标（像素误差只在这一批点上算，不随修正扩大）
    fixed_index = [np.flatnonzero(denominator[:, channel]) for channel in channels]
    fixed_uv = [reference["uv"][index, channel] for channel, index in enumerate(fixed_index)]
    ones = [np.ones(len(index), dtype=bool) for index in fixed_index]
    limit = float(config["edges"]["truncation_px"])
    for channel in channels:
        if frame.scanline_ids(channel)[1]:
            acc.count("yaw/scanline_approx_cameras")
    for condition, (yaw_deg, tx_m) in conditions(config):
        observed = projection.perturb(reference["camera_xyz"], yaw_deg, tx_m)
        estimates, observed_uv, observed_valid = {}, {}, {}
        for channel in channels:
            name = frame.names[channel]
            single = observed[:, channel, :]
            uv_obs, _, mask_obs = projection.project(single, frame.intrinsics[channel], frame.hw)
            observed_uv[channel], observed_valid[channel] = uv_obs, mask_obs
            distance = frame.distance_map(name)
            if distance is None:
                acc.count("yaw/frames/missing_image")
                estimates[channel] = empty_estimate("missing_image")
                continue
            ids, approx = frame.scanline_ids(channel)
            estimate = estimate_camera(single, uv_obs, mask_obs, ids, distance,
                                       frame.intrinsics[channel], frame.hw, config)
            estimates[channel] = estimate
            acc.count(f"yaw/{condition}/cameras")
            acc.count(f"yaw/{condition}/accepted", not estimate["fallback"])
            acc.count(f"yaw/{condition}/fallback", estimate["fallback"])
            if estimate["fallback"]:
                acc.count(f"yaw/{condition}/fallback_reason/{estimate['reason']}")
            if estimate["improvement_px"] is not None:
                acc.add(f"yaw/{condition}/improvement_px_sum", estimate["improvement_px"])
                acc.count(f"yaw/{condition}/improvement_px_count")
            acc.histogram(f"yaw/{condition}/input/residual_deg", 9.0, 0.05, low=-9.0).add(yaw_deg)
            for method in ("always", "holdout"):
                angle = estimate[f"{method}_deg"]
                acc.histogram(f"yaw/{condition}/{method}/residual_deg", 9.0, 0.05, low=-9.0).add(
                    yaw_deg + angle)
                if condition == "clean" and abs(angle) > 0:
                    acc.count(f"yaw/clean/{method}/false_fix")
                if abs(angle) >= 1.0:
                    acc.count(f"yaw/{condition}/{method}/false_fix_ge1deg")
        corrections = {"input": None, "always": {}, "holdout": {}}
        for channel in channels:
            corrections["always"][channel] = estimates[channel]["always_deg"]
            corrections["holdout"][channel] = estimates[channel]["holdout_deg"]
        for method in METHODS:
            accounted, inframe, out_of_frame = [], [], 0
            for channel in channels:
                angle = 0.0 if method == "input" else corrections[method][channel]
                index = fixed_index[channel]
                single = observed[index, channel, :]
                if abs(angle) > 1e-9:
                    single = projection.perturb(single, angle, 0.0)
                    uv_fix, _, valid_fix = projection.project(single, frame.intrinsics[channel],
                                                              frame.hw)
                else:
                    uv_fix, valid_fix = observed_uv[channel][index], observed_valid[channel][index]
                part, error, kept = accounted_error(uv_fix, valid_fix, fixed_uv[channel],
                                                    ones[channel], limit)
                accounted.append(part)
                inframe.append(error[kept])
                out_of_frame += int((~valid_fix).sum())
            acc.histogram(f"yaw/{condition}/{method}/pixel_truncated", limit, 0.02).add(
                np.concatenate(accounted))
            acc.histogram(f"yaw/{condition}/{method}/pixel_inframe", 64.0, 0.05).add(
                np.concatenate(inframe))
            acc.count(f"yaw/{condition}/{method}/points", int(denominator.sum()))
            acc.count(f"yaw/{condition}/{method}/out_of_frame", out_of_frame)


def summary(config, acc):
    section = {}
    for condition, _ in conditions(config):
        cameras = acc.counter(f"yaw/{condition}/cameras")
        fallback = acc.counter(f"yaw/{condition}/fallback")
        entry = {"cameras": cameras,
                 "accept_rate": acc.rate(cameras - fallback, cameras),
                 "fallback_rate": acc.rate(fallback, cameras),
                 "fallback_reasons": {key.split("/")[-1]: value for key, value in acc.counters.items()
                                      if key.startswith(f"yaw/{condition}/fallback_reason/")},
                 "mean_holdout_improvement_px": acc.rate(
                     acc.value(f"yaw/{condition}/improvement_px_sum"),
                     acc.counter(f"yaw/{condition}/improvement_px_count")),
                 "methods": {}}
        for method in METHODS:
            entry["methods"][method] = {
                "residual_deg": acc.stats(f"yaw/{condition}/{method}/residual_deg"),
                "pixel_truncated_px": acc.stats(f"yaw/{condition}/{method}/pixel_truncated"),
                "pixel_inframe_px": acc.stats(f"yaw/{condition}/{method}/pixel_inframe"),
                "points": acc.counter(f"yaw/{condition}/{method}/points"),
                "out_of_frame": acc.counter(f"yaw/{condition}/{method}/out_of_frame"),
                "out_of_frame_rate": acc.rate(acc.counter(f"yaw/{condition}/{method}/out_of_frame"),
                                              acc.counter(f"yaw/{condition}/{method}/points"))}
            if condition == "clean":
                entry["methods"][method]["false_fix_rate"] = acc.rate(
                    acc.counter(f"yaw/clean/{method}/false_fix"), cameras)
        entry["false_fix_ge1deg_rate"] = {
            method: acc.rate(acc.counter(f"yaw/{condition}/{method}/false_fix_ge1deg"), cameras)
            for method in ("always", "holdout")}
        section[condition] = entry
    return {"study": "yaw",
            "candidate_degrees": [float(value) for value in candidate_degrees(config)],
            "split": {"fit": "扫描线号奇（id%2==1）", "holdout": "扫描线号偶（id%2==0）"},
            "fallback_rule": ("拟合/留出各 ≥{min_points_per_split} 点、各跨 ≥{min_octants_per_split} 个横向"
                              "八分区、留出改善 ≥{holdout_improvement_px} px 才接受").format(**config["yaw"]),
            "normal_false_fix_expectation": "正常输入应为 0 修正；误修率 = 估计角非零的相机占比",
            "scanline_approx_cameras": acc.counter("yaw/scanline_approx_cameras"),
            "missing_image_frames": acc.counter("yaw/frames/missing_image"),
            "conditions": section}
