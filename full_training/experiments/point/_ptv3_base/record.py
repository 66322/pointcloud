"""PTv3 底座的记录层：16×16 混淆矩阵、逐类 TP/FP/FN、逐轮行、场景矩阵、最佳权重元信息。

口径与项目既有 evaluator 一致：先按原始点累计 16×16 整数混淆矩阵，再算
mIoU = 16 类等权平均（nuScenes 验证集 16 类均出现）、mAcc = 逐类召回平均、OA = 对角线/总点数。
TP/FP/FN 全部由混淆矩阵推出：TP=对角线，FP=列和−TP，FN=行和−TP。

`epochs.csv` 每轮一行，字段见 `epoch_columns`；逐类字段用类名（`iou_car`/`tp_car`/…），
参数组 LR 用 `lr_g0_first/_last/_min/_max`（组号对应 optimizer.param_groups 次序）。
"""
import csv
import json
from pathlib import Path
import pickle

import numpy as np

CLASS_NAMES = ("barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
               "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
               "other_flat", "sidewalk", "terrain", "manmade", "vegetation")
CLASSES = len(CLASS_NAMES)
IGNORE_INDEX = -1
IGNORE_ALT = 255          # 部分历史导出的忽略值；与模板一致按非法点剔除


def check_labels(label):
    """标签只允许 0..15 / -1 / 255，异常类别直接报错（不静默丢弃）。"""
    label = np.asarray(label)
    invalid = (label < -1) | ((label >= CLASSES) & (label != IGNORE_ALT))
    if invalid.any():
        values = sorted({int(value) for value in label[invalid]})
        raise ValueError(f"标签超出合法范围（0..{CLASSES - 1} / -1 / {IGNORE_ALT}）：{values[:8]}")
    return label


def new_matrix():
    return np.zeros((CLASSES, CLASSES), dtype=np.int64)


def accumulate(matrix, predicted, label):
    """把一帧（或一批）的预测/标签累加进 16×16 混淆矩阵；返回计入的有效点数。"""
    label = check_labels(np.asarray(label).reshape(-1))
    predicted = np.asarray(predicted).reshape(-1)
    if len(label) != len(predicted):
        raise ValueError(f"预测与标签数量不一致：{len(predicted)} vs {len(label)}")
    keep = (label >= 0) & (label < CLASSES)
    matrix += np.bincount(CLASSES * label[keep] + predicted[keep],
                          minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
    return int(keep.sum())


def scores(matrix):
    """由混淆矩阵算 mIoU/mAcc/OA、逐类 IoU 与 TP/FP/FN/支持数/预测数（16 类全列）。"""
    matrix = np.asarray(matrix, dtype=np.int64)
    support = matrix.sum(1)
    predicted = matrix.sum(0)
    tp = matrix.diagonal()
    fp = predicted - tp
    fn = support - tp
    union = tp + fp + fn
    iou = np.where(union > 0, tp / np.maximum(union, 1), 0.0)
    accuracy = np.where(support > 0, tp / np.maximum(support, 1), 0.0)
    return {
        "miou_pct": float(100 * iou.mean()),
        "macc_pct": float(100 * accuracy.mean()),
        "oa_pct": float(100 * tp.sum() / max(int(support.sum()), 1)),
        "labelled_points": int(support.sum()),
        "classes_with_union": int((union > 0).sum()),
        "per_class": {
            name: {"iou_pct": float(100 * iou[index]), "support": int(support[index]),
                   "predicted": int(predicted[index]), "tp": int(tp[index]),
                   "fp": int(fp[index]), "fn": int(fn[index])}
            for index, name in enumerate(CLASS_NAMES)
        },
    }


def public_metrics(metrics):
    """去掉矩阵等 numpy 大对象，留下可 JSON/CSV 化、可写进最佳权重元信息的指标。"""
    return {key: value for key, value in metrics.items() if key not in ("matrix", "scenes")}


def epoch_columns(groups):
    """epochs.csv 表头；参数组数由 optimizer.param_groups 决定。"""
    columns = ["epoch", "train_steps", "updates", "amp_skipped",
               "train_loss_total", "train_loss_main", "train_loss_aux"]
    for group in range(groups):
        columns += [f"lr_g{group}_first", f"lr_g{group}_last",
                    f"lr_g{group}_min", f"lr_g{group}_max"]
    columns += ["val_loss", "val_miou", "val_macc", "val_oa", "val_frames", "val_labelled_points"]
    for name in CLASS_NAMES:
        columns += [f"iou_{name}", f"support_{name}", f"tp_{name}", f"fp_{name}", f"fn_{name}"]
    columns += ["best_epoch", "best_val_miou", "train_seconds", "val_seconds",
                "train_peak_gpu_mb", "val_peak_gpu_mb",
                "scene_confusion", "scene_frames", "scene_source"]
    return columns


def peak_mb(value):
    return None if value is None else round(float(value) / (1024 ** 2), 1)


def epoch_row(*, epoch, train_steps, updates, amp_skipped, loss_total, loss_main, loss_aux,
              lr_stats, validation, best, train_seconds, val_seconds, train_peak_bytes,
              val_peak_bytes, scene_confusion, scene_frames, scene_source):
    """把一轮的全部记录字段装成一行（字段与 epoch_columns 对齐，缺值写 None）。"""
    values = {
        "epoch": epoch, "train_steps": train_steps, "updates": updates,
        "amp_skipped": amp_skipped,
        "train_loss_total": loss_total, "train_loss_main": loss_main, "train_loss_aux": loss_aux,
        "val_loss": validation.get("loss"), "val_miou": validation["miou_pct"],
        "val_macc": validation["macc_pct"], "val_oa": validation["oa_pct"],
        "val_frames": validation.get("frames"),
        "val_labelled_points": validation.get("labelled_points"),
        "best_epoch": best["epoch"],
        "best_val_miou": None if not best["validation"] else best["validation"]["miou_pct"],
        "train_seconds": train_seconds, "val_seconds": val_seconds,
        "train_peak_gpu_mb": peak_mb(train_peak_bytes),
        "val_peak_gpu_mb": peak_mb(val_peak_bytes),
        "scene_confusion": scene_confusion, "scene_frames": scene_frames,
        "scene_source": scene_source,
    }
    for group, values_group in enumerate(zip(lr_stats["first"], lr_stats["last"],
                                             lr_stats["min"], lr_stats["max"])):
        values[f"lr_g{group}_first"] = values_group[0]
        values[f"lr_g{group}_last"] = values_group[1]
        values[f"lr_g{group}_min"] = values_group[2]
        values[f"lr_g{group}_max"] = values_group[3]
    per_class = validation.get("per_class") or {}
    for name in CLASS_NAMES:
        entry = per_class.get(name) or {}
        values[f"iou_{name}"] = entry.get("iou_pct", 0.0)
        values[f"support_{name}"] = entry.get("support", 0)
        values[f"tp_{name}"] = entry.get("tp", 0)
        values[f"fp_{name}"] = entry.get("fp", 0)
        values[f"fn_{name}"] = entry.get("fn", 0)
    columns = epoch_columns(len(lr_stats["first"]))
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
    """统一写 JSON 记录（status.json / summary.json / first_step.json）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def scene_ids(data_list, info_path=None, samples_path=None):
    """帧 → 场景标识；返回 (ids 或 None, 来源/缺失原因)。

    优先样本自带的 scene token/name；没有时退到 F0 用过的
    lidar_token→sample_token→scene_token 映射（info pkl + 原始 sample.json）。
    都取不到时返回 (None, 原因)，由调用方降级成单条全场矩阵并显式写缺失。
    """
    keys = ("scene_token", "scene_name", "scene")
    ids = [next((str(item[key]) for key in keys if item.get(key)), "") for item in data_list]
    if all(ids):
        return ids, "data_list:scene_token"
    if samples_path and Path(samples_path).is_file() and all(row.get("token") for row in data_list):
        samples = json.loads(Path(samples_path).read_text(encoding="utf-8"))
        scenes = {str(row["token"]): str(row["scene_token"]) for row in samples}
        if all(str(row["token"]) in scenes for row in data_list):
            return [scenes[str(row["token"])] for row in data_list], "data_list:token->sample.json"
    if info_path and samples_path and Path(info_path).is_file() and Path(samples_path).is_file():
        try:
            with open(info_path, "rb") as stream:
                infos = pickle.load(stream)
            rows = infos.values() if isinstance(infos, dict) else infos
            lidar_to_sample = {str(row["lidar_token"]): str(row["token"]) for row in rows}
            samples = json.loads(Path(samples_path).read_text(encoding="utf-8"))
            sample_to_scene = {str(row["token"]): str(row["scene_token"]) for row in samples}
            mapped = [sample_to_scene[lidar_to_sample[str(item.get("lidar_token") or item.get("name"))]]
                      for item in data_list]
            if all(mapped):
                return mapped, "info/sample.json:lidar->sample->scene"
        except Exception as error:      # 数据格式差异按缺失处理，不静默编造场景号
            return None, f"info/sample.json 映射失败：{type(error).__name__}: {error}"
    return None, "样本无 scene 字段且缺少可用 info/sample.json 映射"


def write_scene_confusion(path, scene_id_list, matrices, frame_counts, epoch, source):
    """保存验证/评测集场景混淆矩阵：scene_id / matrix(uint64,N×16×16) / epoch / frame_count。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        scene_id=np.asarray(scene_id_list, dtype=str),
        matrix=np.asarray(matrices, dtype=np.uint64),
        epoch=np.int64(epoch),
        frame_count=np.asarray(frame_counts, dtype=np.int64),
        source=np.asarray(source),
    )
    if path.name == "scene_confusion.npz" and int(epoch) > 0:
        import shutil
        archive = path.parent / "scenes"
        archive.mkdir(exist_ok=True)
        shutil.copyfile(temporary, archive / f"epoch_{int(epoch):03d}.npz")
    temporary.replace(path)
