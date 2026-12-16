"""平移：不修正 / 仅旋转模型 / 联合，沿相机 x 轴 0.025 m 枚举（§5.1）。

§5.1 原文：输入横移 ±0.20 m，不修正；保持旋转不动，沿相机 x 轴 −0.30 到 +0.30 每 0.025 m 枚举；
与只纠偏航对比；报告近、中、远距离的横向重投影残差，识别旋转模型对平移的误补偿。

三个口径：
    ``input``    不修正（输入标定原样投影）
    ``rotation`` 只纠偏航（复用 ``yaw.estimate_camera``，因此在横移输入上会给出**虚假偏航**）
    ``joint``    偏航 × 横移 17×25 网格联合搜索（同一留出核对，不过则回退）

网格搜索在拟合集（断点，线号奇）上做，留出集（线号偶）核对，判据与 yaw 研究完全一致。
"""
from __future__ import annotations

import numpy as np

import edges
import projection
import yaw

METHODS = ("input", "rotation", "joint")


def shift_values(config):
    """§5.1：−0.30 m 到 +0.30 m、步长 0.025 m（25 个候选）。"""
    section = config["translation"]
    count = int(round((float(section["max_m"]) - float(section["min_m"]))
                      / float(section["step_m"]))) + 1
    return float(section["min_m"]) + float(section["step_m"]) * np.arange(count)


def empty_estimate(reason="no_breaks"):
    result = yaw.empty_estimate(reason)
    result.update(shift_always=0.0, shift_holdout=0.0)
    return result


def estimate_camera(camera_xyz, uv, mask, ids, distance, matrix, hw, config):
    """单相机联合 (偏航, 沿 x 平移) 网格搜索 + 留出核对。

    签名里没有注入平移量、真值、类别或评测结果。
    """
    degrees = yaw.candidate_degrees(config)
    shifts = shift_values(config)
    section = config["yaw"]
    limit = float(config["edges"]["truncation_px"])
    breaks = edges.range_breaks(camera_xyz, ids, uv, mask, config["scanline"])
    if breaks.size < 2:
        return empty_estimate()
    fit_selection = np.asarray(ids)[breaks] % 2 == 1
    hold_selection = ~fit_selection
    if not fit_selection.any() or not hold_selection.any():
        return empty_estimate("split_empty")
    candidate_uv, _, _ = projection.joint_candidates(np.asarray(camera_xyz)[breaks], degrees,
                                                     shifts, matrix, hw)
    values = edges.truncated_sample(distance, candidate_uv, limit)          # (Y,T,B)
    fit_mean = values[..., fit_selection].mean(axis=-1)                     # (Y,T)
    hold_mean = values[..., hold_selection].mean(axis=-1)
    grid = np.dstack(np.meshgrid(np.abs(degrees), np.abs(shifts), indexing="ij"))
    flat = np.lexsort((grid[..., 1].ravel(), grid[..., 0].ravel(), fit_mean.ravel()))
    best = np.unravel_index(int(flat[0]), fit_mean.shape)
    zero = (int(np.abs(degrees).argmin()), int(np.abs(shifts).argmin()))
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
    return {"always_deg": float(degrees[best[0]]),
            "holdout_deg": float(degrees[best[0]]) if accepted else 0.0,
            "shift_always": float(shifts[best[1]]),
            "shift_holdout": float(shifts[best[1]]) if accepted else 0.0,
            "fallback": not accepted,
            "reason": "accepted" if accepted else "+".join(reasons),
            "fit": int(fit_selection.sum()), "hold": int(hold_selection.sum()),
            "fit_octants": fit_octants, "hold_octants": hold_octants,
            "improvement_px": improvement,
            "hold_mean_zero": float(hold_mean[zero]),
            "hold_mean_best": float(hold_mean[best])}


def conditions(config):
    """平移研究的输入条件：正常 + 两个符号的 ±0.20 m 横移。"""
    items = [(0.0, 0.0)] + [(0.0, float(value)) for value in config["perturbations"]["tx_m"]]
    return [(projection.condition_name(yaw_deg, tx_m), (yaw_deg, tx_m)) for yaw_deg, tx_m in items]


def study(frame, config, acc):
    reference = frame.reference
    denominator = reference["mask"]
    channels = range(len(frame.names))
    fixed_index = [np.flatnonzero(denominator[:, channel]) for channel in channels]
    fixed_uv = [reference["uv"][index, channel] for channel, index in enumerate(fixed_index)]
    fixed_bands = [{band: values[index] for band, values in frame.bands.items()}
                   for index in fixed_index]
    limit = float(config["edges"]["truncation_px"])
    for channel in channels:
        if frame.scanline_ids(channel)[1]:
            acc.count("translation/scanline_approx_cameras")
    for condition, (_, tx_m) in conditions(config):
        observed = projection.perturb(reference["camera_xyz"], 0.0, tx_m)
        observed_uv, observed_valid = {}, {}
        rotation, joint = {}, {}
        for channel in channels:
            name = frame.names[channel]
            single = observed[:, channel, :]
            uv_obs, _, mask_obs = projection.project(single, frame.intrinsics[channel], frame.hw)
            observed_uv[channel], observed_valid[channel] = uv_obs, mask_obs
            distance = frame.distance_map(name)
            if distance is None:
                acc.count("translation/frames/missing_image")
                rotation[channel] = empty_estimate("missing_image")
                joint[channel] = empty_estimate("missing_image")
                continue
            ids, approx = frame.scanline_ids(channel)
            rotation[channel] = yaw.estimate_camera(single, uv_obs, mask_obs, ids, distance,
                                                    frame.intrinsics[channel], frame.hw, config)
            joint[channel] = estimate_camera(single, uv_obs, mask_obs, ids, distance,
                                             frame.intrinsics[channel], frame.hw, config)
            acc.count(f"translation/{condition}/cameras")
            for label, estimate in (("rotation", rotation[channel]), ("joint", joint[channel])):
                acc.count(f"translation/{condition}/{label}/accepted", not estimate["fallback"])
                acc.count(f"translation/{condition}/{label}/fallback", estimate["fallback"])
                if estimate["fallback"]:
                    acc.count(f"translation/{condition}/{label}/fallback_reason/{estimate['reason']}")
            acc.histogram(f"translation/{condition}/rotation/yaw_deg", 9.0, 0.05, low=-9.0).add(
                rotation[channel]["holdout_deg"])
            acc.histogram(f"translation/{condition}/joint/yaw_deg", 9.0, 0.05, low=-9.0).add(
                joint[channel]["holdout_deg"])
            acc.histogram(f"translation/{condition}/joint/shift_m", 0.6, 0.005, low=-0.6).add(
                joint[channel]["shift_holdout"])
            acc.histogram(f"translation/{condition}/joint/shift_residual_m", 0.6, 0.005,
                          low=-0.6).add(tx_m + joint[channel]["shift_holdout"])
        for method in METHODS:
            lateral, error, valid = [], [], []
            for channel in channels:
                if method == "input":
                    angle, shift = 0.0, 0.0
                elif method == "rotation":
                    angle, shift = rotation[channel]["holdout_deg"], 0.0
                else:
                    angle, shift = joint[channel]["holdout_deg"], joint[channel]["shift_holdout"]
                index = fixed_index[channel]
                single = observed[index, channel, :]
                if abs(angle) > 1e-9 or abs(shift) > 1e-9:
                    single = projection.perturb(single, angle, shift)
                    uv_fix, _, valid_fix = projection.project(single, frame.intrinsics[channel], frame.hw)
                else:
                    uv_fix = observed_uv[channel][index]
                    valid_fix = observed_valid[channel][index]
                lateral.append(uv_fix[..., 0] - fixed_uv[channel][..., 0])
                error.append(np.linalg.norm(uv_fix - fixed_uv[channel], axis=-1))
                valid.append(valid_fix)
            for band, band_mask in frame.bands.items():
                values_lateral, values_error, out_of_frame = [], [], 0
                for channel in channels:
                    inside = fixed_bands[channel][band]
                    selected = inside & valid[channel]
                    values_lateral.append(lateral[channel][selected])
                    values_error.append(error[channel][selected])
                    out_of_frame += int((inside & ~valid[channel]).sum())
                lateral_values = np.concatenate(values_lateral)
                error_values = np.concatenate(values_error)
                acc.histogram(f"translation/{condition}/{method}/{band}/lateral_abs_px",
                              64.0, 0.02).add(np.abs(lateral_values))
                acc.histogram(f"translation/{condition}/{method}/{band}/error2d_px",
                              64.0, 0.05).add(error_values)
                acc.add(f"translation/{condition}/{method}/{band}/lateral_signed_sum",
                        float(lateral_values.sum()))
                acc.count(f"translation/{condition}/{method}/{band}/points", int(lateral_values.size))
                acc.count(f"translation/{condition}/{method}/{band}/out_of_frame", out_of_frame)


def summary(config, acc):
    section = {}
    for condition, (_, tx_m) in conditions(config):
        cameras = acc.counter(f"translation/{condition}/cameras")
        entry = {"input_tx_m": tx_m, "cameras": cameras, "methods": {}, "bands": {}}
        for label in ("rotation", "joint"):
            accepted = acc.counter(f"translation/{condition}/{label}/accepted")
            entry["methods"][label] = {
                "accept_rate": acc.rate(accepted, cameras),
                "fallback_rate": acc.rate(acc.counter(f"translation/{condition}/{label}/fallback"),
                                          cameras),
                "fallback_reasons": {key.split("/")[-1]: value for key, value in acc.counters.items()
                                     if key.startswith(f"translation/{condition}/{label}/fallback_reason/")},
                "yaw_deg": acc.stats(f"translation/{condition}/{label}/yaw_deg")}
        entry["methods"]["joint"]["shift_m"] = acc.stats(f"translation/{condition}/joint/shift_m")
        entry["methods"]["joint"]["shift_residual_m"] = acc.stats(
            f"translation/{condition}/joint/shift_residual_m")
        for band in config["bands"]["names"]:
            entry["bands"][band] = {}
            for method in METHODS:
                name = f"translation/{condition}/{method}/{band}/lateral_abs_px"
                points = acc.counter(f"translation/{condition}/{method}/{band}/points")
                signed = acc.value(f"translation/{condition}/{method}/{band}/lateral_signed_sum")
                entry["bands"][band][method] = {
                    "lateral_abs_px": acc.stats(name),
                    "error2d_px": acc.stats(f"translation/{condition}/{method}/{band}/error2d_px"),
                    "lateral_signed_mean_px": acc.rate(signed, points),
                    "points": points,
                    "out_of_frame_rate": acc.rate(
                        acc.counter(f"translation/{condition}/{method}/{band}/out_of_frame"), points)}
        entry["miscompensation"] = _miscompensation(entry["bands"], config["bands"]["names"])
        section[condition] = entry
    return {"study": "translation",
            "shift_candidates_m": [float(value) for value in shift_values(config)],
            "note": ("横向残差 = 修正后 u 与未扰动参考 u 之差（图像右方向为正）；"
                     "miscompensation 给出旋转模型相对联合模型在各距离档的 |横向| 差"),
            "scanline_approx_cameras": acc.counter("translation/scanline_approx_cameras"),
            "missing_image_frames": acc.counter("translation/frames/missing_image"),
            "conditions": section}


def _miscompensation(bands, names):
    """旋转模型对平移的误补偿：各档 |横向| 相对 joint 的超出量（px）。"""
    result = {}
    for band in names:
        rotation = bands[band]["rotation"]["lateral_abs_px"].get("mean")
        joint = bands[band]["joint"]["lateral_abs_px"].get("mean")
        source = bands[band]["input"]["lateral_abs_px"].get("mean")
        result[band] = {
            "input_mean": source,
            "rotation_mean": rotation,
            "joint_mean": joint,
            "rotation_minus_joint": (None if rotation is None or joint is None else rotation - joint),
            "rotation_minus_input": (None if rotation is None or source is None else rotation - source)}
    return result
