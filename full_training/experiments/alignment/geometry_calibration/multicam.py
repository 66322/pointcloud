"""重叠相机的四种视角选择：最后有效 / 中心 / 均值 / 视角夹角+邻域深度支持（§5.1）。

§5.1 原文：原始对照"最后有效、中心、均值"；候选"结合视角夹角、邻域深度支持、跨视角语义一致性
选择"；只在原始重叠区比较；标记相机身份切换和各类样本数。

口径（全部在**未扰动标定**下的原始重叠区 = 至少两路相机可投影）：
    last_valid   六路里通道号最大且可投影的那一路
    center       归一化中心距最小（与 ``camera_geometry`` 的 ``lab_primary`` 同一公式）
    mean         不做单一选择（四路以上取全部可投影视角的等权聚合），因此无身份与切换计数
    angle_depth  先要求该视角 3×3 邻域深度支持（该点在该视角是局部最近点），再取视角夹角余弦最大；
                 无任何视角有深度支持时退回纯夹角最大
    身份切换     重叠区点与其 3D 最近邻点（cKDTree，k=2）所选相机不同的数量 / 重叠点数
    各类样本数   重叠视角数 2..6 的点数、各策略下每台相机被选中的点数
跨视角语义一致性需要图像特征，属另一条线；本包只报几何量。
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

import visibility

POLICIES = ("last_valid", "center", "mean", "angle_depth")


def depth_support(frame, config):
    """(N, C) 每路相机是否给出 3×3 邻域深度支持（该点是局部最近点）。"""
    reference = frame.reference
    section = config["visibility"]
    support = np.zeros_like(reference["mask"])
    for channel in range(len(frame.names)):
        inside = np.flatnonzero(reference["mask"][:, channel])
        if inside.size < 4:
            continue
        buffers = visibility.depth_buffers(reference["uv"][:, channel],
                                           reference["depth"][:, channel],
                                           reference["mask"][:, channel],
                                           frame.hw, section["neighborhood"])
        scores, gap = visibility.proxy_scores(reference["uv"][inside, channel],
                                              reference["depth"][inside, channel],
                                              buffers, frame.hw, config)
        support[inside[gap <= float(section["competition_tolerance_m"])], channel] = True
    return support


def selections(frame, config):
    """四种策略的逐点选择结果（-1 = 无选择 / 聚合）。"""
    reference = frame.reference
    mask, uv, camera_xyz = reference["mask"], reference["uv"], reference["camera_xyz"]
    count = len(frame.names)
    channels = np.arange(count)[None, :]
    norm = np.linalg.norm(camera_xyz, axis=-1)
    cosine = np.where(mask, reference["depth"] / np.maximum(norm, 1e-9), -np.inf)
    radius = (((uv + 0.5) / np.array([frame.hw[1], frame.hw[0]]) - 0.5) ** 2).sum(-1)
    any_view = mask.any(axis=1)
    result = {}
    result["last_valid"] = np.where(mask, channels, -1).max(axis=1).astype(np.int64)
    center = np.where(mask, radius, np.inf).argmin(axis=1).astype(np.int64)
    center[~any_view] = -1
    result["center"] = center
    result["mean"] = np.full(len(mask), -1, dtype=np.int64)
    support = depth_support(frame, config)
    supported = mask & support
    prefer = np.where(supported, cosine, -np.inf)
    chosen = prefer.argmax(axis=1).astype(np.int64)
    no_support = any_view & ~supported.any(axis=1)
    if no_support.any():
        chosen[no_support] = np.where(mask, cosine, -np.inf)[no_support].argmax(axis=1)
    chosen[~any_view] = -1
    result["angle_depth"] = chosen
    result["_cosine"] = cosine
    result["_support"] = support
    return result


def switches(xyz, chosen, index):
    """重叠区点与 3D 最近邻所选相机不同的数量与分母。"""
    if index.size < 2:
        return 0, int(index.size)
    tree = cKDTree(np.asarray(xyz, dtype=np.float64)[index])
    _, neighbor = tree.query(np.asarray(xyz, dtype=np.float64)[index], k=2)
    other = index[neighbor[:, 1]]
    differ = chosen[index] != chosen[other]
    return int(differ.sum()), int(index.size)


def study(frame, config, acc):
    reference = frame.reference
    mask = reference["mask"]
    minimum = int(config["multicam"]["min_overlap_views"])
    overlap = mask.sum(axis=1) >= minimum
    views = mask.sum(axis=1)
    index = np.flatnonzero(overlap)
    acc.count("multicam/frames", 1)
    acc.count("multicam/overlap_points", int(index.size))
    acc.add("multicam/overlap_views_sum", float(views[index].sum()))
    for size in range(minimum, len(frame.names) + 1):
        acc.count(f"multicam/overlap_views_{size}", int((views[index] == size).sum()))
    if not index.size:
        return
    choices = selections(frame, config)
    cosine, support = choices["_cosine"], choices["_support"]
    for policy in POLICIES:
        chosen = choices[policy]
        acc.count(f"multicam/{policy}/overlap_points", int(index.size))
        selected = chosen[index]
        for channel, name in enumerate(frame.names):
            acc.count(f"multicam/{policy}/camera/{name}", int((selected == channel).sum()))
        if policy != "mean":
            count, total = switches(frame.xyz, chosen, index)
            acc.count(f"multicam/{policy}/switches", count)
            acc.count(f"multicam/{policy}/switch_denominator", total)
            has_choice = selected >= 0
            rows = index[has_choice]
            pick = selected[has_choice]
            acc.count(f"multicam/{policy}/chosen", int(rows.size))
            acc.add(f"multicam/{policy}/cosine_sum", float(cosine[rows, pick].sum()))
            acc.count(f"multicam/{policy}/supported", int(support[rows, pick].sum()))
            acc.count(f"multicam/{policy}/agree_center", int((selected == choices["center"][index]).sum()))
        else:
            acc.add("multicam/mean/multiplicity_sum", float(views[index].sum()))


def summary(config, acc):
    overlap = acc.counter("multicam/overlap_points")
    policies = {}
    for policy in POLICIES:
        selected = acc.counter(f"multicam/{policy}/overlap_points")
        entry = {"overlap_points": selected,
                 "chosen_per_camera": {name.split("_", 1)[-1]: acc.counter(
                     f"multicam/{policy}/camera/{name}") for name in config["cameras"]}}
        if policy != "mean":
            chosen = acc.counter(f"multicam/{policy}/chosen")
            entry.update(switches=acc.counter(f"multicam/{policy}/switches"),
                         switch_rate=acc.rate(acc.counter(f"multicam/{policy}/switches"),
                                              acc.counter(f"multicam/{policy}/switch_denominator")),
                         chosen=chosen,
                         mean_cosine=acc.rate(acc.value(f"multicam/{policy}/cosine_sum"), chosen),
                         depth_support_rate=acc.rate(acc.counter(f"multicam/{policy}/supported"),
                                                     chosen),
                         agreement_with_center=acc.rate(
                             acc.counter(f"multicam/{policy}/agree_center"), selected))
        else:
            entry["mean_views_per_point"] = acc.rate(acc.value("multicam/mean/multiplicity_sum"),
                                                     overlap)
        policies[policy] = entry
    return {"study": "multicam",
            "definition": ("只在未扰动标定下的原始重叠区（≥2 路可投影）比较；"
                           "身份切换 = 与 3D 最近邻所选相机不同的点数"),
            "overlap_points": overlap,
            "mean_overlap_views": acc.rate(acc.value("multicam/overlap_views_sum"), overlap),
            "overlap_view_counts": {f"{size}": acc.counter(f"multicam/overlap_views_{size}")
                                    for size in range(int(config["multicam"]["min_overlap_views"]),
                                                      len(config["cameras"]) + 1)},
            "note": "跨视角语义一致性需要图像特征，不在本包范围；这里只报几何量",
            "policies": policies}
