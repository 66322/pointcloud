"""四档可见性代理：正深度在图内 / 像素最近点 / 3×3 深度竞争 / 软置信度（§5.1）。

**这些全是几何代理，不是真实遮挡标注。** 本包不构造也不伪造遮挡真值：所有判据只用到
点云自身在该相机里的稀疏深度，以及"同一像素/邻域里是否有点更近"这一个几何事实。

§5.1 原文：原始对照"正深度、在图内"；候选"像素最近点、3×3 深度竞争、按距离变化的软置信度"；
报告"保留率与近远冲突率，固定覆盖率比较"；软置信度阈值 ``0.30 m + 0.01 × 点深``。

口径：
    保留率          保留点数 / 该相机图内点数（图内 = 正深度且投影像素在图内）
    近远冲突率      保留点中，同一 3×3 像素邻域内存在比它近 > ``conflict_margin_m`` 的点的比例
                    （即"该点很可能被更近的表面挡住"的几何倾向）
    固定覆盖率      每个 (帧, 相机) 内按该代理连续分数取前 ``fixed_coverage`` 比例，
                    在完全相同的覆盖率下比较跨视角判定冲突与两两一致率
"""
from __future__ import annotations

import cv2
import numpy as np

import projection

PROXIES = ("positive_depth", "pixel_nearest", "depth_competition_3x3", "soft_confidence")
BACKGROUND = 1e9


def depth_buffers(uv, depth, mask, hw, neighborhood):
    """每相机最近深度缓冲：返回 (像素最近深度, 3×3 邻域最小深度)，均为展平数组。"""
    height, width = int(hw[0]), int(hw[1])
    flat = np.full(height * width, BACKGROUND, dtype=np.float64)
    inside = np.flatnonzero(np.asarray(mask, dtype=bool))
    if inside.size:
        pixels = projection.pixel_index(np.asarray(uv)[inside], hw)
        np.minimum.at(flat, pixels, np.asarray(depth, dtype=np.float64)[inside])
    field = flat.reshape(height, width).astype(np.float32)
    kernel = np.ones((int(neighborhood), int(neighborhood)), np.uint8)
    eroded = cv2.erode(field, kernel, borderType=cv2.BORDER_CONSTANT,
                       borderValue=float(BACKGROUND))
    return flat, eroded.astype(np.float64).ravel()


def proxy_scores(uv, depth, buffers, hw, config):
    """图内点上的 ({代理: (连续分数, 是否保留)}, 3×3 深度竞争间隙)。

    连续分数只用于"固定覆盖率"排序，越大越可信；是否保留用各代理自己的判据。
    """
    section = config["visibility"]
    nearest_min, competition_min = buffers
    pixels = projection.pixel_index(uv, hw)
    z = np.asarray(depth, dtype=np.float64)
    nearest_gap = np.maximum(z - nearest_min[pixels], 0.0)
    competition_gap = np.maximum(z - competition_min[pixels], 0.0)
    confidence = np.clip(1.0 - competition_gap
                         / (float(section["soft_threshold_m"])
                            + float(section["soft_depth_ratio"]) * z), 0.0, 1.0)
    return {"positive_depth": (np.ones_like(z), np.ones(z.shape, dtype=bool)),
            "pixel_nearest": (1.0 / (1.0 + nearest_gap),
                              nearest_gap <= float(section["pixel_nearest_tolerance_m"])),
            "depth_competition_3x3": (1.0 / (1.0 + competition_gap),
                                      competition_gap <= float(section["competition_tolerance_m"])),
            "soft_confidence": (confidence, confidence > 0.0)}, competition_gap


def _top_coverage(score, index, coverage):
    """每个 (帧, 相机) 内按分数取前 coverage 比例，平局按全局点下标（确定性）。"""
    count = int(round(float(coverage) * len(index)))
    if count <= 0:
        return np.zeros(len(index), dtype=bool)
    order = np.lexsort((index, -np.asarray(score, dtype=np.float64)))
    selected = np.zeros(len(index), dtype=bool)
    selected[order[:count]] = True
    return selected


def study(frame, config, acc):
    reference = frame.reference
    section = config["visibility"]
    coverage = float(section["fixed_coverage"])
    margin = float(section["conflict_margin_m"])
    channels = range(len(frame.names))
    points_valid = reference["mask"]
    kept_coverage = {proxy: np.zeros_like(points_valid) for proxy in PROXIES}
    for channel in channels:
        inside = np.flatnonzero(points_valid[:, channel])
        acc.count("visibility/in_image_points", int(inside.size))
        if inside.size < 4:
            continue
        uv = reference["uv"][inside, channel]
        depth = reference["depth"][inside, channel]
        buffers = depth_buffers(reference["uv"][:, channel], reference["depth"][:, channel],
                               points_valid[:, channel], frame.hw, section["neighborhood"])
        scores, competition_gap = proxy_scores(uv, depth, buffers, frame.hw, config)
        for proxy in PROXIES:
            score, retained = scores[proxy]
            acc.count(f"visibility/{proxy}/in_image_points", int(inside.size))
            acc.count(f"visibility/{proxy}/retained", int(retained.sum()))
            acc.count(f"visibility/{proxy}/conflict",
                      int((retained & (competition_gap > margin)).sum()))
            acc.histogram(f"visibility/{proxy}/score", 1.0, 0.01).add(score)
            selected = _top_coverage(score, inside, coverage)
            kept_coverage[proxy][inside[selected], channel] = True
            acc.count(f"visibility/{proxy}/coverage_points", int(inside.size))
            acc.count(f"visibility/{proxy}/coverage_kept", int(selected.sum()))
            acc.count(f"visibility/{proxy}/coverage_conflict",
                      int((selected & (competition_gap > margin)).sum()))
    overlap = points_valid.sum(axis=1) >= int(config["multicam"]["min_overlap_views"])
    acc.count("visibility/overlap_points", int(overlap.sum()))
    for proxy in PROXIES:
        kept = kept_coverage[proxy]
        views = points_valid.sum(axis=1)
        mixed = (kept.sum(axis=1) > 0) & (kept.sum(axis=1) < views)
        acc.count(f"visibility/{proxy}/coverage_cross_view_mixed", int((overlap & mixed).sum()))
    for first in range(len(PROXIES)):
        for second in range(first + 1, len(PROXIES)):
            a, b = PROXIES[first], PROXIES[second]
            left = kept_coverage[a] & points_valid
            right = kept_coverage[b] & points_valid
            acc.count(f"visibility/pair/{a}|{b}/intersection", int((left & right).sum()))
            acc.count(f"visibility/pair/{a}|{b}/union", int((left | right).sum()))


def summary(config, acc):
    section = config["visibility"]
    proxies = {}
    for proxy in PROXIES:
        points = acc.counter(f"visibility/{proxy}/in_image_points")
        retained = acc.counter(f"visibility/{proxy}/retained")
        coverage_points = acc.counter(f"visibility/{proxy}/coverage_points")
        proxies[proxy] = {
            "in_image_points": points,
            "retained": retained,
            "retention": acc.rate(retained, points),
            "conflict_rate": acc.rate(acc.counter(f"visibility/{proxy}/conflict"), retained),
            "score": acc.stats(f"visibility/{proxy}/score"),
            "fixed_coverage_kept": acc.counter(f"visibility/{proxy}/coverage_kept"),
            "fixed_coverage_points": coverage_points,
            "fixed_coverage_retention": acc.rate(
                acc.counter(f"visibility/{proxy}/coverage_kept"), coverage_points),
            "fixed_coverage_conflict_rate": acc.rate(
                acc.counter(f"visibility/{proxy}/coverage_conflict"),
                acc.counter(f"visibility/{proxy}/coverage_kept")),
            "fixed_coverage_cross_view_mixed_rate": acc.rate(
                acc.counter(f"visibility/{proxy}/coverage_cross_view_mixed"),
                acc.counter("visibility/overlap_points"))}
    pairs = {}
    for first in range(len(PROXIES)):
        for second in range(first + 1, len(PROXIES)):
            a, b = PROXIES[first], PROXIES[second]
            pairs[f"{a}|{b}"] = acc.rate(
                acc.counter(f"visibility/pair/{a}|{b}/intersection"),
                acc.counter(f"visibility/pair/{a}|{b}/union"))
    return {"study": "visibility",
            "disclaimer": ("四档全部是几何代理，不是真实遮挡标注；本包不读取也不构造遮挡真值。"
                           "拒止判据只用到点云在该相机内的稀疏深度"),
            "thresholds": {"soft_threshold_m": section["soft_threshold_m"],
                           "soft_depth_ratio": section["soft_depth_ratio"],
                           "conflict_margin_m": section["conflict_margin_m"],
                           "neighborhood": section["neighborhood"],
                           "fixed_coverage": section["fixed_coverage"]},
            "definitions": {"retention": "保留点数 / 该相机图内点数",
                            "conflict_rate": "保留点中 3×3 邻域存在更近 > conflict_margin_m 的点比例",
                            "fixed_coverage": "每 (帧, 相机) 内按连续分数取前 fixed_coverage 比例",
                            "fixed_coverage_cross_view_mixed_rate":
                                "重叠点中，固定覆盖率下各视角判定不一致（有保留也有丢弃）的比例",
                            "pairwise_jaccard": "固定覆盖率下两代理保留集合的 Jaccard"},
            "in_image_points": acc.counter("visibility/in_image_points"),
            "overlap_points": acc.counter("visibility/overlap_points"),
            "proxies": proxies,
            "pairwise_jaccard": pairs}
