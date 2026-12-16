"""记录层：16×16 稀疏混淆矩阵、逐类 TP/FP/FN/支持、每轮 CSV 行、场景矩阵、JSON 落盘。

指标口径（每一步都写在字段名与 README 里，不能含糊）：

    val_sparse_miou   只在 nuScenes-lidarseg 标注点投影到的稀疏像素上算的 16 类 mIoU；
                      不是密集图像 mIoU，也不是点云全场 mIoU。
    val_miou_all16    16 类等权平均（无并集的类记 0，与仓库点云底座的历史口径一致）；
                      **选模用 val_sparse_miou**（只在有真值支持的类上平均，不把无样本当 0 分）。
    val_macc / val_oa 逐类召回平均 / 对角线占全部评测点比例。

TP/FP/FN 全部由混淆矩阵推出：TP=对角线，FP=列和−TP，FN=行和−TP；support=行和，predicted=列和。
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import paths as pathmod                                     # noqa: E402  (先补 sys.path)
from pointcloud_lab.metrics import CLASS_NAMES               # noqa: E402

CLASSES = len(CLASS_NAMES)
IGNORE = pathmod.IGNORE


def new_matrix():
    return np.zeros((CLASSES, CLASSES), dtype=np.int64)


def check_labels(label):
    """稀疏目标只允许 0..15 / -1；越界直接报错（不静默丢弃）。"""
    label = np.asarray(label)
    invalid = (label < IGNORE) | (label >= CLASSES)
    if invalid.any():
        values = sorted({int(value) for value in label[invalid]})
        raise ValueError(f"类别超出合法范围（0..{CLASSES - 1} / {IGNORE}）：{values[:8]}")
    return label


def accumulate(matrix, predicted, label):
    """把一帧（或一批）稀疏点预测/标注累加进 16×16 矩阵；返回计入的评测点数。"""
    label = check_labels(np.asarray(label).reshape(-1))
    predicted = np.asarray(predicted).reshape(-1)
    if len(label) != len(predicted):
        raise ValueError(f"预测与标注数量不一致：{len(predicted)} vs {len(label)}")
    if len(predicted) and (predicted.min() < 0 or predicted.max() >= CLASSES):
        raise ValueError("预测类别越界")
    keep = label >= 0
    matrix += np.bincount(CLASSES * label[keep] + predicted[keep],
                          minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
    return int(keep.sum())


def scores(matrix):
    """由矩阵算 mIoU（有支持类 / 16 类两种口径）、mAcc、OA、逐类 IoU 与 TP/FP/FN。"""
    matrix = np.asarray(matrix, dtype=np.int64)
    support = matrix.sum(1)
    predicted = matrix.sum(0)
    tp = matrix.diagonal()
    fp = predicted - tp
    fn = support - tp
    union = tp + fp + fn
    iou = np.where(union > 0, tp / np.maximum(union, 1), 0.0)
    accuracy = np.where(support > 0, tp / np.maximum(support, 1), 0.0)
    present = support > 0
    return {
        "sparse_miou_pct": float(100.0 * iou[present].mean()) if present.any() else None,
        "miou_all16_pct": float(100.0 * iou.mean()),
        "macc_pct": float(100.0 * accuracy.mean()),
        "oa_pct": float(100.0 * tp.sum() / support.sum()) if support.sum() else None,
        "eval_points": int(support.sum()),
        "classes_scored": int(present.sum()),
        "metric_scope": pathmod.METRIC_SCOPE,
        "per_class": {
            name: {"iou_pct": (float(100.0 * iou[index]) if union[index] > 0 else None),
                   "support": int(support[index]), "predicted": int(predicted[index]),
                   "tp": int(tp[index]), "fp": int(fp[index]), "fn": int(fn[index])}
            for index, name in enumerate(CLASS_NAMES)
        },
    }


def public_metrics(metrics):
    """去掉矩阵等大对象，留下可 JSON 化、可写进最佳权重元信息的指标。"""
    return {key: value for key, value in metrics.items() if key not in ("matrix", "scenes")}


def coverage(stats, frames):
    """标签统计 → 监督覆盖/冲突报告（§10.1「监督像素占比、投影冲突」）。"""
    frames = max(int(frames), 1)
    labelled = int(stats.get("points_labelled", 0))
    occupied = int(stats.get("pixels_occupied", 0))
    kept = int(stats.get("pixels_kept", 0))
    return {
        "frames": frames,
        "empty_frames": int(stats.get("frames_empty", 0)),
        "empty_frame_rate_pct": round(100.0 * stats.get("frames_empty", 0) / frames, 4),
        "points_total": int(stats.get("points", 0)),
        "points_labelled_in_image": labelled,
        "points_outside_image": int(stats.get("points_outside", 0)),
        "points_ignored_label": int(stats.get("points_ignored_label", 0)),
        "pixels_occupied": occupied,
        "eval_points": kept,
        "eval_points_per_frame": round(kept / frames, 3),
        "supervision_rate_pct": (round(100.0 * kept / labelled, 4) if labelled else None),
        "pixel_density_pct": round(100.0 * kept / (frames * pathmod.INPUT_HW[0]
                                                   * pathmod.INPUT_HW[1]), 6),
        "points_overwritten_farther": int(stats.get("points_farther", 0)),
        "points_tie_dropped_same_class": int(stats.get("points_tie_dropped", 0)),
        "pixels_tie_ignored": int(stats.get("pixels_tie_ignored", 0)),
        "points_tie_ignored": int(stats.get("points_tie_ignored", 0)),
        "tie_ignore_rate_pct": (round(100.0 * stats.get("pixels_tie_ignored", 0)
                                      / max(occupied, 1), 4)),
        "class_support": dict(zip(CLASS_NAMES,
                                  (int(v) for v in stats.get("class_support", [0] * CLASSES)))),
    }


def epoch_columns():
    """epochs.csv 表头（单参数组：只有分类头可训练）。"""
    columns = ["epoch", "train_images", "train_valid_pixels", "train_empty_images",
               "train_batches", "train_updates", "amp_skipped", "train_loss_total",
               "lr_first", "lr_last", "lr_min", "lr_max",
               "val_images", "val_valid_pixels", "val_empty_images", "val_loss",
               "val_sparse_miou", "val_miou_all16", "val_macc", "val_oa",
               "val_eval_points", "val_classes_scored"]
    for name in CLASS_NAMES:
        columns += [f"val_iou_{name}", f"val_support_{name}", f"val_tp_{name}",
                    f"val_fp_{name}", f"val_fn_{name}", f"train_support_{name}"]
    columns += ["best_epoch", "best_val_sparse_miou", "train_seconds", "val_seconds",
                "train_peak_gpu_mb", "val_peak_gpu_mb",
                "scene_confusion", "scene_frames", "scene_source"]
    return columns


def peak_mb(value):
    return None if value is None else round(float(value) / (1024 ** 2), 1)


def epoch_row(*, epoch, training, lr, validation, best, timings):
    """把一轮的全部字段装成一行；``training``/``lr``/``validation``/``timings`` 见 train.py。"""
    values = {
        "epoch": epoch,
        "train_images": training["images"],
        "train_valid_pixels": training["valid_pixels"],
        "train_empty_images": training["empty_images"],
        "train_batches": training["batches"],
        "train_updates": training["updates"],
        "amp_skipped": training["amp_skipped"],
        "train_loss_total": training["loss"],
        "lr_first": lr["first"], "lr_last": lr["last"],
        "lr_min": lr["min"], "lr_max": lr["max"],
        "val_images": validation.get("images"),
        "val_valid_pixels": validation.get("valid_pixels"),
        "val_empty_images": validation.get("empty_images"),
        "val_loss": validation.get("loss"),
        "val_sparse_miou": validation["sparse_miou_pct"],
        "val_miou_all16": validation["miou_all16_pct"],
        "val_macc": validation["macc_pct"],
        "val_oa": validation["oa_pct"],
        "val_eval_points": validation["eval_points"],
        "val_classes_scored": validation["classes_scored"],
        "best_epoch": best["epoch"],
        "best_val_sparse_miou": (None if not best["validation"]
                                 else best["validation"]["sparse_miou_pct"]),
        "train_seconds": timings["train_seconds"],
        "val_seconds": timings["val_seconds"],
        "train_peak_gpu_mb": peak_mb(timings["train_peak_bytes"]),
        "val_peak_gpu_mb": peak_mb(timings["val_peak_bytes"]),
        "scene_confusion": timings["scene_confusion"],
        "scene_frames": timings["scene_frames"],
        "scene_source": timings["scene_source"],
    }
    per_class = validation.get("per_class") or {}
    train_support = training.get("class_support") or [0] * CLASSES
    for index, name in enumerate(CLASS_NAMES):
        entry = per_class.get(name) or {}
        values[f"val_iou_{name}"] = entry.get("iou_pct")
        values[f"val_support_{name}"] = entry.get("support", 0)
        values[f"val_tp_{name}"] = entry.get("tp", 0)
        values[f"val_fp_{name}"] = entry.get("fp", 0)
        values[f"val_fn_{name}"] = entry.get("fn", 0)
        values[f"train_support_{name}"] = int(train_support[index])
    columns = epoch_columns()
    return {column: values.get(column) for column in columns}


def write_epoch_row(path, row, columns):
    """追加一行到 epochs.csv（新文件写表头；续训沿用原表头）。"""
    path = Path(path)
    fresh = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if fresh:
            writer.writeheader()
        writer.writerow(row)


def write_json(path, payload):
    """统一写 JSON（status.json / summary.json / first_step.json / 评测结果）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
                    encoding="utf-8")


def write_config_py(path, payload):
    """把本次实际生效的配置写成可 import 的 ``config.py``（不做配置继承，只做留档）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('"""本次运行实际生效的配置（由 record.write_config_py 落盘，只读留档）。"""\n\n'
                    f"CONFIG = {json.dumps(payload, ensure_ascii=False, indent=1)}\n",
                    encoding="utf-8")


def scene_ids(infos, samples_path=None):
    """帧 → 场景标识；返回 (ids 或 None, 来源/缺失原因)。

    优先读 info 自带的 ``scene_token``（DITR info 索引字段）；缺失时退到
    ``lidar_token → sample_token → scene_token``（info + 原始 sample.json）；
    都取不到时返回 (None, 原因)，由调用方降级成单条全场矩阵并显式写缺失。
    """
    ids = [str(item.get("scene_token") or "") for item in infos]
    if all(ids):
        return ids, "info:scene_token"
    if samples_path and Path(samples_path).is_file():
        try:
            lidar_to_sample = {str(item["lidar_token"]): str(item["token"]) for item in infos}
            samples = json.loads(Path(samples_path).read_text(encoding="utf-8"))
            sample_to_scene = {str(row["token"]): str(row["scene_token"]) for row in samples}
            mapped = [sample_to_scene.get(lidar_to_sample.get(str(item.get("lidar_token")), ""), "")
                      for item in infos]
            if all(mapped):
                return mapped, "info+sample.json:lidar->sample->scene"
        except Exception as error:      # 数据格式差异按缺失处理，不静默编造场景号
            return None, f"info+sample.json 映射失败：{type(error).__name__}: {error}"
    return None, "info 无 scene_token 且缺少可用的 sample.json 映射"


def write_scene_confusion(path, scene_list, matrices, counts, epoch, source):
    """保存验证集场景×16×16 混淆矩阵：scene_id / matrix(uint64,N×16×16) / epoch / frame_count。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        scene_id=np.asarray(scene_list, dtype=str),
        matrix=np.asarray(matrices, dtype=np.uint64),
        epoch=np.int64(epoch),
        frame_count=np.asarray(counts, dtype=np.int64),
        source=np.asarray(source),
    )
    if path.name == "scene_confusion.npz" and int(epoch) > 0:
        import shutil
        archive = path.parent / "scenes"
        archive.mkdir(exist_ok=True)
        shutil.copyfile(temporary, archive / f"epoch_{int(epoch):03d}.npz")
    temporary.replace(path)
