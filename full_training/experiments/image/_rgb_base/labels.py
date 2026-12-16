"""稀疏标签生成：标注点 → 前视投影 → 最近正深度 → 同像素冲突 → 连续评测点固定。

协议（``docs/EXPERIMENT_PROPOSALS.md`` §4.1 第 1 段）：

    离线用 nuScenes 训练帧的标注点投影生成稀疏目标。原图同像素冲突只保留最近正深度点，
    距离并列且类别冲突则忽略。忽略无标签区域。目标随图像变换同步映射，先在连续原像素上
    定义同一批评测点，再回采不同分辨率的预测。点云只提供稀疏监督和离线评测，不输入网络。

实现口径（每条都能被 ``smoke.py`` 单独断言）：

1. **投影**复��� ``pointcloud_lab.proposal_data.camera_geometry``（``clean`` 条件、单相机），
   输入是**未做任何三维增强**的原始关键帧点与 info 里的原标定。z>0、有限、落在原图内才算可见。
2. **坐标**：原图连续像素坐标 → 输入栅格（378×672）连续坐标，用 PIL ``BILINEAR`` resize 的
   半像素逆映射 ``(u + 0.5) * s - 0.5``（``s = 672/1600 = 378/900``）；因此像素中心仍是像素中心，
   与 ``F.interpolate(align_corners=False)`` / ``grid_sample(align_corners=False)`` 同口径。
3. **同像素**：像素号由 ``round(u), round(v)`` 决定（像素中心坐标约定）。同像素多个点只保留
   最近正深度点；若最近深度的并列集合（``|z - z_min| <= depth_tie_tolerance_m``）里出现两个
   以上类别，则该像素整体忽略（记 ``pixels_tie_ignored``）。
4. **忽略**：无标签点（``LEARNING_MAP`` 的 -1）、越界、非正深度都不产生监督；一帧可以产生 0 个点
   （空图不产生监督，训练时该图不参与损失）。
5. **评测点固定**：保留下来的点用其**自己的连续坐标**作为评测点身份，类别取最近点的标注。
   这批点在验证集上是几何与标注决定的常量，不随网络分辨率变化；``model.sample_at`` 把任意
   分辨率（27×48 或以后的高分辨率）的预测在同一批评测点上双线性回采。
6. **增强同步**：只做水平翻转（亮度/对比度/饱和���/色调是图像侧变换，不改坐标），
   翻转按 ``u -> (W-1) - u`` 精确映射到像素索引，不做标签插值。

不改写 ``camera_geometry``、不重排点号、不做遮挡近似（本线的监督点只由「最近正深度」定义）。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import paths as pathmod                                       # noqa: E402  (先做 sys.path/常量)
from pointcloud_lab.common import load_infos, resolve_raw, select_infos   # noqa: E402
from pointcloud_lab.metrics import CLASS_NAMES, LEARNING_MAP              # noqa: E402
from pointcloud_lab.proposal_data import camera_geometry                  # noqa: E402
from pointcloud_lab.sensor_profile import NUSCENES                        # noqa: E402


def learning_labels(raw):
    """nuScenes 原始 lidarseg ID(0..31) → 16 类训练 ID；-1 表示忽略（同 pointcloud_lab.metrics）。"""
    raw = np.asarray(raw)
    if raw.size and (raw.min() < 0 or raw.max() >= len(LEARNING_MAP)):
        raise ValueError(f"原始 lidarseg ID 超出 0..{len(LEARNING_MAP) - 1}："
                         f"[{int(raw.min())}, {int(raw.max())}]")
    return LEARNING_MAP[raw.astype(np.int64)]


def canonical_uv(uv_native, native_hw, input_hw):
    """原图连续像素坐标 → 输入栅格连续像素坐标（PIL BILINEAR resize 的半像素逆映射）。"""
    native_h, native_w = int(native_hw[0]), int(native_hw[1])
    height, width = int(input_hw[0]), int(input_hw[1])
    scale = np.array([width / native_w, height / native_h], dtype=np.float64)
    return (np.asarray(uv_native, dtype=np.float64) + 0.5) * scale - 0.5


def pixel_index(uv, input_hw):
    """连续坐标 → 像素号（像素中心约定 ``round``）；返回 (flat, col, row, inside)。"""
    height, width = int(input_hw[0]), int(input_hw[1])
    col = np.rint(uv[:, 0]).astype(np.int64)
    row = np.rint(uv[:, 1]).astype(np.int64)
    inside = (col >= 0) & (col < width) & (row >= 0) & (row < height)
    flat = np.where(inside, row * width + col, -1)
    return flat, np.clip(col, 0, width - 1), np.clip(row, 0, height - 1), inside


def new_stats():
    """一帧/一段的标签统计（全部是整数计数，报告监督覆盖与投影冲突）。"""
    return {"frames": 0, "frames_empty": 0, "points": 0, "points_outside": 0,
            "points_ignored_label": 0, "points_labelled": 0, "pixels_occupied": 0,
            "pixels_kept": 0, "pixels_tie_ignored": 0, "points_farther": 0,
            "points_tie_dropped": 0, "points_tie_ignored": 0,
            "class_support": [0] * len(CLASS_NAMES)}


def add_stats(total, one):
    for key, value in one.items():
        if key == "class_support":
            total["class_support"] = [a + int(b) for a, b in zip(total["class_support"], value)]
        else:
            total[key] += int(value)
    return total


def frame_targets(xyz, raw_labels, camera, native_hw, input_hw, *,
                  tie_tolerance_m=pathmod.DEPTH_TIE_TOLERANCE_M):
    """一帧的稀疏目标：返回 ``uv``(N,2 连续输入栅格坐标)、``cls``(N,) 与 ``stats``。

    ``camera`` 是 info 里的单路相机字典（``sensor2lidar_rotation`` /
    ``sensor2lidar_translation`` / ``camera_intrinsics`` / ``data_path``）。
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    height, width = int(input_hw[0]), int(input_hw[1])
    stats = new_stats()
    stats["frames"] = 1
    stats["points"] = int(len(xyz))
    labels = learning_labels(raw_labels)
    if len(labels) != len(xyz):
        raise ValueError(f"点与标注数量不一致：{len(xyz)} vs {len(labels)}")
    geometry = camera_geometry(xyz, {pathmod.CAMERA: camera},
                              (int(native_hw[0]), int(native_hw[1])), "clean")
    uv_native = np.asarray(geometry["image_coord"][:, 0], dtype=np.float64)
    depth = np.asarray(geometry["lab_depth"][:, 0], dtype=np.float64)
    visible = np.asarray(geometry["image_mask"][:, 0], dtype=bool)
    positive = visible & np.isfinite(depth) & (depth > 0)
    stats["points_outside"] = int((~positive).sum())
    unlabelled = positive & (labels < 0)
    stats["points_ignored_label"] = int(unlabelled.sum())
    candidates = positive & (labels >= 0)
    stats["points_labelled"] = int(candidates.sum())
    empty = dict(uv=np.empty((0, 2), dtype=np.float32), cls=np.empty(0, dtype=np.int64))
    if not candidates.any():
        stats["frames_empty"] = 1
        return {**empty, "stats": stats}

    uv = canonical_uv(uv_native[candidates], native_hw, input_hw)
    cls = labels[candidates].astype(np.int64)
    z = depth[candidates]
    flat, _, _, inside = pixel_index(uv, input_hw)
    keep_inside = inside & (flat >= 0)
    dropped = int((~keep_inside).sum())          # 连续坐标落在栅格外（半像素边界）
    stats["points_outside"] += dropped
    stats["points_labelled"] -= dropped
    uv, cls, z, flat = uv[keep_inside], cls[keep_inside], z[keep_inside], flat[keep_inside]
    if not len(flat):
        stats["frames_empty"] = 1
        return {**empty, "stats": stats}

    # 每像素按深度升序：第一个是最近正深度点。
    order = np.lexsort((z, flat))
    flat, uv, z, cls = flat[order], uv[order], z[order], cls[order]
    starts = np.flatnonzero(np.r_[True, flat[1:] != flat[:-1]])
    nearest = z[starts]
    group_id = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(flat)]))
    counts_per_pixel = np.bincount(group_id, minlength=len(starts))
    tied = z <= nearest[group_id] + float(tie_tolerance_m)
    pairs = np.unique(np.stack((group_id[tied], cls[tied]), axis=1), axis=0)
    mixed = np.zeros(len(starts), dtype=bool)
    if len(pairs):
        mixed[np.bincount(pairs[:, 0], minlength=len(starts)) > 1] = True
    kept_pixel = ~mixed
    uv_out = uv[starts[kept_pixel]].astype(np.float32)
    cls_out = cls[starts[kept_pixel]].astype(np.int64)

    stats["pixels_occupied"] = int(len(starts))
    stats["pixels_kept"] = int(len(uv_out))
    stats["pixels_tie_ignored"] = int(mixed.sum())
    stats["points_farther"] = int(len(flat) - tied.sum())
    stats["points_tie_ignored"] = int(counts_per_pixel[mixed].sum())
    stats["points_tie_dropped"] = int(tied[kept_pixel[group_id]].sum()) - int(len(uv_out))
    total = (stats["pixels_kept"] + stats["points_tie_dropped"]
             + stats["points_tie_ignored"] + stats["points_farther"])
    if total != stats["points_labelled"]:      # 标签映射与计数自检（上限错就直接报错）
        raise ValueError(f"标签计数不自洽：{total} != {stats['points_labelled']}")
    if not len(uv_out):
        stats["frames_empty"] = 1
    for value in cls_out:
        stats["class_support"][int(value)] += 1
    return {"uv": uv_out, "cls": cls_out, "stats": stats}


def augment_uv(uv, flip, input_hw):
    """水平翻转同步映射：``u -> (W-1) - u``（像素索引精确镜像，标签不插值）。"""
    uv = np.asarray(uv, dtype=np.float32)
    if not flip or not len(uv):
        return uv
    width = int(input_hw[1])
    return np.stack(((width - 1) - uv[:, 0], uv[:, 1]), axis=1).astype(np.float32)


def read_frame_points(paths, info):
    """读一帧原始关键帧点与官方 lidarseg 标注（只用于生成监督/评测点，不进网络）。"""
    points = NUSCENES.read_points(resolve_raw(paths["data_root"], info["lidar_path"]))
    labels = np.fromfile(resolve_raw(paths["data_root"], info["gt_segment_path"]), dtype=np.uint8)
    if len(points) != len(labels):
        raise ValueError(f"{info.get('lidar_token')}: 点数 {len(points)} 与标注数 {len(labels)} 不一致")
    return points[:, :3], labels


def audit(paths, split, limit=None):
    """统计一段数据的监督覆盖与投影冲突（不训练、不建模型，只读原始帧）。"""
    infos = select_infos(load_infos(paths[f"{split}_info"]), limit=limit)
    total = new_stats()
    sizes = set()
    for info in infos:
        camera = info["cams"][pathmod.CAMERA]
        with Image.open(resolve_raw(paths["data_root"], camera["data_path"])) as photo:
            native_hw = (int(photo.height), int(photo.width))     # 以真实 JPEG 尺寸为准
        sizes.add(native_hw)
        xyz, raw = read_frame_points(paths, info)
        target = frame_targets(xyz, raw, camera, native_hw, pathmod.INPUT_HW)
        add_stats(total, target["stats"])
    frames = max(total["frames"], 1)
    total["split"] = split
    total["frames"] = int(len(infos))
    total["native_hw_actual"] = sorted(list(size) for size in sizes)
    total["native_hw_expected"] = list(pathmod.NATIVE_HW)
    total["native_hw_matches_expected"] = (len(sizes) == 1
                                           and sizes.pop() == pathmod.NATIVE_HW)
    total["points_per_frame"] = round(total["points"] / frames, 2)
    total["labelled_pixels_per_frame"] = round(total["pixels_kept"] / frames, 2)
    total["empty_frame_rate_pct"] = round(100.0 * total["frames_empty"] / frames, 4)
    total["supervision_rate_pct"] = (round(100.0 * total["pixels_kept"] / total["points_labelled"], 4)
                                     if total["points_labelled"] else None)
    total["tie_ignore_rate_pct"] = (round(100.0 * total["pixels_tie_ignored"]
                                          / max(total["pixels_occupied"], 1), 4))
    total["tie_tolerance_m"] = pathmod.DEPTH_TIE_TOLERANCE_M
    total["metric_scope"] = pathmod.METRIC_SCOPE
    total["class_support"] = dict(zip(CLASS_NAMES, (int(v) for v in total["class_support"])))
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", default="configs/paths.local.json")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--limit", type=int, help="只统计前 N 帧（调试子集）")
    parser.add_argument("--allow-subset", action="store_true", help="确认 --limit 只是调试")
    parser.add_argument("--out", help="把统计写成 JSON（缺省只打印）")
    args = parser.parse_args()
    limit = pathmod.check_subset(args.limit, args.allow_subset)
    report = audit(pathmod.load(args.paths), args.split, limit)
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
