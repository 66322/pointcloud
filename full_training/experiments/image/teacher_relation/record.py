"""逐轮与终态字段口径（§7「记录有效锚点数、目标熵、各损失和每类曝光」）。

为什么单独一个文件
    训练循环只负责喂数；「一行 metrics.jsonl 有哪些字段、每类曝光怎么写」集中在这里，
    便于和 `docs/EXPERIMENT_PROPOSALS.md` §7/§10.1 的字段逐项对照。

字段口径
    * 损失：`mean_train_loss`（含加权关系项）与 `main_loss` / `relation_loss` /
      `relation_weighted` 分开，关系项为 0 时说明该轮没有有效锚点（空集合只用语义损失）；
    * 关系监督量：`anchors`（有效锚点数/步）、`pairs`（锚点-候选点对数/步）、
      `anchor_ratio`（有效锚点 / 合格可见点）、`eligible_ratio`（合格可见点 / 采样点）、
      `candidates_mean`（每锚点候选块数）、`mapping_coverage`（Mix3D 后原始点号→行号
      的命中率，需 = 1.0）、`target_entropy`（目标分布熵，nats）；
    * 曝光：`class_exposure` / `anchor_class_exposure` 为该轮**累计**的逐类标签点数与
      逐类锚点数（16 类，忽略 -1），用于判断类别曝光是否在组间可比。
"""
CLASSES = 16
CLASS_NAMES = ("barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
               "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
               "other_flat", "sidewalk", "terrain", "manmade", "vegetation")

LOSS_FIELDS = ("mean_train_loss", "main_loss", "relation_loss", "relation_weighted")
RELATION_FIELDS = ("anchors", "pairs", "anchor_ratio", "eligible_ratio", "candidates_mean",
                   "mapping_coverage", "target_entropy")


def class_exposure(counts):
    """把 16 类计数写成具名 dict（缺省补 0，不会丢类）。"""
    counts = list(counts) if counts is not None else []
    return {name: int(counts[position]) if position < len(counts) else 0
            for position, name in enumerate(CLASS_NAMES)}


def epoch_row(*, epoch, averages, exposure, anchor_exposure, learning_rates, train_seconds,
              validation, val_seconds, improved, best, discard_rates=None):
    """一行 metrics.jsonl：训练始终写，验证只在真的跑了验证时写。"""
    row = {"epoch": int(epoch)}
    row.update({key: averages.get(key) for key in (*LOSS_FIELDS, *RELATION_FIELDS)})
    row["class_exposure"] = class_exposure(exposure)
    row["anchor_class_exposure"] = class_exposure(anchor_exposure)
    row.update({
        "learning_rates": learning_rates,
        "train_seconds": train_seconds,
        "validated": validation is not None,
        "val_seconds": val_seconds,
        "val_miou": None, "val_macc": None, "val_oa": None, "val_frames": None,
        "per_class_iou": None,
        "improved": improved,
        "best_epoch": best["epoch"],
        "best_val_miou": None if best["validation"] is None
        else best["validation"]["miou_pct"],
    })
    if validation is not None:
        row.update(val_miou=validation["miou_pct"], val_macc=validation["macc_pct"],
                   val_oa=validation["oa_pct"], val_frames=validation.get("frames"),
                   per_class_iou=validation.get("per_class"))
    if discard_rates is not None:
        row["discard_rates"] = discard_rates
    return row


def run_summary(*, method, protocol, plan_epochs, attempts, updates, parameters, wall_seconds,
                best, best_checkpoint, criteria, augmentation, image_audit, teacher,
                front_slot, key_registration, image_pipeline, discard_rates, paths):
    """终态 summary.json：只放可长期追溯的轻量记录。"""
    return {
        "status": "completed", "method": method,
        "epochs": protocol["epochs"], "plan_epochs": plan_epochs,
        "attempts": attempts, "updates": updates,
        "seed": protocol["seed"], "batch_size": protocol["batch_size"],
        "initialization": "随机（完整 PTv3 原生点学生，不加载 p0 最佳、不加载 DITR 图像权重）",
        "parameters": parameters, "wall_seconds": wall_seconds,
        "best_epoch": best["epoch"], "best_validation": best["validation"],
        "best_checkpoint": str(best_checkpoint),
        "criteria": criteria,
        "protocol": protocol,
        "augmentation": augmentation,
        "image_aux": image_audit,
        "teacher": teacher,
        "front_camera_slot": front_slot,
        "key_registration": key_registration,
        "image_pipeline": image_pipeline,
        "discard_rates": discard_rates,
        "paths": paths,
    }
