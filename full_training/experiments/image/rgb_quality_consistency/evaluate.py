"""§4.4 图像质量退化 —— 四条件评测 + 条件收益表（三组同批评测点）。

**评测口径（必须原样引用）**

    **这是「投影到的标注像素上的稀疏 mIoU」，不是密集图像 mIoU，也不是点云全场 mIoU。**

四个条件只改图像、**不改评测点**：同一批连续原像素坐标（底座 ``labels.frame_targets`` 固定）
在 ``clean`` / ``seen_blur`` / ``unseen_motion`` / ``unseen_dark`` 下完全一致，逐条件累加时断言
``eval_points`` 与帧数相同。评测默认在官方 val 上、单次无增强、无 TTA。

**表怎么读（§4.4 第四行 / §10.3 条件收益）**

1. 每组先报**四个绝对分**：``clean / seen_blur / unseen_motion / unseen_dark`` 的稀疏 mIoU。
2. **退化增量** = 该条件分 − 该组 clean 分（负数是退化造成的下降）；同时报绝对值形式的
   ``drop = clean − 条件``。
3. **新方法相对 blur 的条件收益** = 同一退化下 (new − blur) 减去正常输入下 (new − blur)，
   即 ``(new_D − blur_D) − (new_clean − blur_clean)``。它等价于「blur 的退化下降 − new 的退化下降」，
   数值相同、同时输出以便核对。
4. **禁止把正常输入变化当鲁棒性**：``new_clean − blur_clean`` 单列为
   ``normal_input_change_pct``，不并入条件收益。clean 组相对 clean 组的正常差为 0。

用法（服务器）::

    python experiments/image/rgb_quality_consistency/evaluate.py --paths configs/paths.local.json \\
        --config experiments/image/rgb_quality_consistency/configs/rgb_quality_50ep.json \\
        --weight clean=runs/rgb_quality_clean/model/model_best.pth \\
        --weight blur=runs/rgb_quality_blur/model/model_best.pth \\
        --weight blur_consistency=runs/rgb_quality_consistency/model/model_best.pth \\
        --out runs/image_rgb_quality_eval --gpu 0

- ``--weight`` 的标签必须是 ``clean`` / ``blur`` / ``blur_consistency`` 之一（可只给一组，
  此时不产生条件收益表，只报四条件绝对分与自身退化增量）。
- ``clean`` 标签也接受**底座** ``_rgb_base`` 的 ``model_best.pth``（同 seed/协议/分类头初值），
  用于复用底座结果；身份不匹配会明确报错。
- 调试子集：``--limit 200 --allow-subset``（不得当协议成绩）。

产物：``metrics.json``（三组×四条件绝对分 + 退化增量 + 条件收益）、``per_class.csv``、
``scene_confusion.npz``（组×条件×场景×16×16）、``summary.json``（身份、命令、耗时、固定评测点断言）。
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
IMAGE_DIR = HERE.parent                                     # full_training/experiments/image
BASE_DIR = IMAGE_DIR / "_rgb_base"
# 底座模块用平铺名互相 import；BASE_DIR 必须排在最前，本包 model 用包名导入（避免撞名）。
if str(IMAGE_DIR) not in sys.path:
    sys.path.insert(0, str(IMAGE_DIR))
if str(BASE_DIR) in sys.path:
    sys.path.remove(str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR))

import checkpoint                                            # noqa: E402  底座（不改）
import labels as labmod                                      # noqa: E402
import paths as pathmod                                      # noqa: E402
import pipeline                                              # noqa: E402
import record                                                # noqa: E402
import setup                                                 # noqa: E402
from rgb_quality_consistency import model as qmodel          # noqa: E402  本包
from pointcloud_lab.common import load_infos, select_infos    # noqa: E402

GAIN_CONDITIONS = tuple(name for name in qmodel.CONDITIONS if name != "clean")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True, help="paths.local.json")
    parser.add_argument("--config", default=str(HERE / "configs/rgb_quality_50ep.json"),
                        help="本实验协议 JSON")
    parser.add_argument("--weight", action="append", required=True, metavar="LABEL=PATH",
                        help="标签=权重路径（标签必须是 clean/blur/blur_consistency）")
    parser.add_argument("--out", required=True, help="评测输出目录（拒绝覆盖已有目录）")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--split", choices=("val", "train"), default="val",
                        help="默认官方 val；train 只用于调试（结果不是验证成绩）")
    parser.add_argument("--control", default="blur",
                        help="条件收益的对照标签（默认 blur；不需要收益表时可任意）")
    parser.add_argument("--new", default="blur_consistency",
                        help="条件收益的新方法标签（默认 blur_consistency）")
    parser.add_argument("--limit", type=int, help="只评前 N 帧（调试子集，必须配 --allow-subset）")
    parser.add_argument("--allow-subset", action="store_true", help="确认 --limit 只是调试")
    return parser.parse_args()


def parse_weights(items):
    """``LABEL=PATH`` 列表 → 有序 dict；标签限定为三组名，避免评测身份含混。"""
    weights = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--weight 需要 LABEL=PATH 形式，实际 {item!r}")
        label, path = item.split("=", 1)
        label = label.strip()
        if label not in qmodel.VARIANTS:
            raise SystemExit(f"--weight 标签必须是 {qmodel.VARIANTS} 之一，实际 {label!r}")
        if label in weights:
            raise SystemExit(f"--weight 标签重复：{label}")
        weight = Path(path.strip()).expanduser().resolve()
        if not weight.is_file():
            raise SystemExit(f"找不到权重：{weight}")
        weights[label] = weight
    order = [name for name in qmodel.VARIANTS if name in weights]
    return {label: weights[label] for label in order}


def protocol_identity(config, values, variant, limit):
    """与 train.py 完全同构的检查点身份（含 variant）。"""
    return {"config": config, "values": {**values, "variant": qmodel.verify_variant(variant)},
            "subset_limit": limit}


def base_identity(limit, values):
    """底座 ``_rgb_base`` 训练产出的身份（无 variant 字段）；先核对两边协议一致。"""
    base_config = json.loads(pathmod.PROTOCOL_CONFIG.read_text(encoding="utf-8"))
    base_values = pathmod.verify_protocol(base_config)
    if base_values != values:
        raise SystemExit("底座协议与本包 values 不一致：本包声称「协议同底座」不再成立，拒绝混用")
    return {"config": base_config, "values": base_values, "subset_limit": limit}


def load_weight(weight, label, model, config, values, limit):
    """装载一组权重：先按本包身份；clean 组再回退到底座身份（复用底座结果）。"""
    expected = protocol_identity(config, values, label, limit)
    try:
        epoch, validation, lab = checkpoint.load_best(weight, model, protocol=expected)
        return epoch, validation, lab, "rgb_quality_consistency"
    except ValueError as error:
        if label != "clean":
            raise
        fallback = base_identity(limit, values)
        try:
            epoch, validation, lab = checkpoint.load_best(weight, model, protocol=fallback)
        except ValueError:
            raise error
        return epoch, validation, lab, "rgb_base"


def new_condition_entry():
    return {"matrix": record.new_matrix(), "scenes": {},
            "frames": 0, "images": 0, "valid_pixels": 0, "empty_images": 0,
            "loss_sum": 0.0, "loss_images": 0, "batch_seconds": [], "batch_images": 0}


def evaluate_weight(model, loader, device, scene_list):
    """一个权重 × 四个条件：同一批 packed 上只换图像，逐条件累加混淆矩阵。"""
    entries = {condition: new_condition_entry() for condition in qmodel.CONDITIONS}
    labels_stats = pipeline.merge_stats([])
    with torch.no_grad():
        for packed in loader:
            image = packed["image"].to(device, non_blocking=True)
            uv = packed["uv"].to(device, non_blocking=True)
            cls = packed["cls"].to(device, non_blocking=True)
            mask = packed["mask"].to(device, non_blocking=True)
            indices = packed["index"].numpy()
            labmod.add_stats(labels_stats, pipeline.merge_stats(packed["stats"]))
            for condition in qmodel.CONDITIONS:
                started = time.perf_counter()
                conditioned = qmodel.apply_condition(image, condition)
                with setup.autocast(device="cuda"):
                    features = model.features(conditioned)
                logits = model.logits_from_features(features, uv)
                entry = entries[condition]
                per_pixel = pipeline.pixel_ce(logits, cls)
                per_image, has = pipeline.per_image_ce(per_pixel, mask)
                if bool(has.any()):
                    entry["loss_sum"] += float(per_image[has].sum())
                    entry["loss_images"] += int(has.sum())
                predicted = logits.argmax(-1).cpu().numpy()
                target = cls.cpu().numpy()
                keep = mask.cpu().numpy()
                entry["frames"] += len(indices)
                entry["images"] += len(indices)
                entry["valid_pixels"] += int(keep.sum())
                entry["empty_images"] += int((~has.cpu().numpy()).sum())
                for row, index in enumerate(indices):
                    rows = keep[row]
                    if not rows.any():
                        continue
                    record.accumulate(entry["matrix"], predicted[row][rows], target[row][rows])
                    scene = scene_list[int(index)] if scene_list else "<scene-id-missing>"
                    item = entry["scenes"].setdefault(scene, [record.new_matrix(), 0])
                    record.accumulate(item[0], predicted[row][rows], target[row][rows])
                    item[1] += 1
                elapsed = time.perf_counter() - started
                entry["batch_seconds"].append(elapsed)
                entry["batch_images"] += len(indices)
    metrics = {}
    for condition, entry in entries.items():
        scores = record.scores(entry["matrix"])
        images = max(int(entry["images"]), 1)
        scores.update(
            frames=int(entry["frames"]), images=int(entry["images"]),
            valid_pixels=int(entry["valid_pixels"]), empty_images=int(entry["empty_images"]),
            loss=(entry["loss_sum"] / entry["loss_images"]) if entry["loss_images"] else None,
            seconds=float(sum(entry["batch_seconds"])),
            per_frame_ms=(1000.0 * float(sum(entry["batch_seconds"]))
                          / max(int(entry["batch_images"]), 1)),
            coverage=record.coverage(labels_stats, images))
        metrics[condition] = scores
    # 固定评测点：四个条件的评测点数、帧数、空图数必须完全相同（只换图像）
    signature = {(int(metrics[c]["eval_points"]), int(metrics[c]["frames"]),
                  int(metrics[c]["empty_images"])) for c in qmodel.CONDITIONS}
    if len(signature) != 1:
        raise RuntimeError(f"四条件的评测点/帧数/空图数不一致，说明条件改动了评测点：{signature}")
    return metrics, entries, labels_stats


def write_scene_confusion(path, groups_scenes, epoch_by_label):
    """组×条件×场景×16×16 混淆矩阵（键含组/条件/轮次，避免互相覆盖）。"""
    payload = {}
    for (label, condition), (order, matrices, counts, source) in groups_scenes.items():
        prefix = f"{label}|{condition}"
        payload[f"{prefix}|scene_id"] = np.asarray(order, dtype=str)
        payload[f"{prefix}|matrix"] = np.asarray(matrices, dtype=np.uint64)
        payload[f"{prefix}|frame_count"] = np.asarray(counts, dtype=np.int64)
        payload[f"{prefix}|epoch"] = np.int64(epoch_by_label.get(label, -1))
        payload[f"{prefix}|source"] = np.asarray(source)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **payload)
    temporary.replace(path)


def build_analysis(groups, control, new):
    """绝对分表 + 退化增量 + 条件收益 + 正常输入变化（全部百分点，未舍入值保留在 JSON）。"""
    order = [label for label in qmodel.VARIANTS if label in groups]

    def score(label, condition):
        return float(groups[label][condition]["sparse_miou_pct"])

    table = []
    degradation = {}
    for label in order:
        clean = score(label, "clean")
        degradation[label] = {}
        for condition in qmodel.CONDITIONS:
            value = score(label, condition)
            table.append({"variant": label, "condition": condition,
                          "sparse_miou_pct": value,
                          "miou_all16_pct": float(groups[label][condition]["miou_all16_pct"]),
                          "macc_pct": float(groups[label][condition]["macc_pct"]),
                          "oa_pct": (None if groups[label][condition]["oa_pct"] is None
                                     else float(groups[label][condition]["oa_pct"])),
                          "eval_points": int(groups[label][condition]["eval_points"])})
            degradation[label][condition] = {
                "sparse_miou_pct": value,
                "increment_vs_own_clean_pct": value - clean,
                "drop_vs_own_clean_pct": clean - value,
            }
    normal_increment = {}
    if "clean" in groups:
        for label in order:
            normal_increment[label] = score(label, "clean") - score("clean", "clean")
    condition_gain = []
    if control in groups and new in groups and control != new:
        for condition in GAIN_CONDITIONS:
            new_degraded = score(new, condition)
            control_degraded = score(control, condition)
            new_clean = score(new, "clean")
            control_clean = score(control, "clean")
            relative_degraded = new_degraded - control_degraded
            relative_clean = new_clean - control_clean
            gain = relative_degraded - relative_clean
            drop_control = control_clean - control_degraded
            drop_new = new_clean - new_degraded
            if abs(gain - (drop_control - drop_new)) > 1e-9:
                raise RuntimeError("条件收益两种等价写法不一致（浮点异常）")
            condition_gain.append({
                "condition": condition,
                "control": control, "new": new,
                "control_score_pct": control_degraded, "new_score_pct": new_degraded,
                "control_clean_pct": control_clean, "new_clean_pct": new_clean,
                "relative_degraded_pct": relative_degraded,
                "normal_input_change_pct": relative_clean,
                "condition_gain_pct": gain,
                "control_degradation_drop_pct": drop_control,
                "new_degradation_drop_pct": drop_new,
            })
    return {"order": order, "table": table, "degradation": degradation,
            "normal_increment_pct": normal_increment, "condition_gain": condition_gain,
            "gain_control": control, "gain_new": new,
            "reading": ("退化增量 = 条件分 − 本组 clean 分；条件收益 = (new_D − control_D) − "
                        "(new_clean − control_clean)，等价于 control 退化下降 − new 退化下降；"
                        "normal_input_change_pct 正常输入变化单列，不当鲁棒性")}


def print_tables(analysis, groups):
    """stdout 简表：三组×四条件绝对分 + 条件收益（人读，不替代 metrics.json）。"""
    header = f"{'variant':<18}" + "".join(f"{name:>16}" for name in qmodel.CONDITIONS)
    print(header)
    for label in analysis["order"]:
        cells = "".join(f"{float(groups[label][c]['sparse_miou_pct']):>16.4f}"
                        for c in qmodel.CONDITIONS)
        print(f"{label:<18}{cells}")
    print("\n退化增量（条件分 − 本组 clean 分，单位 pp）：")
    print(header)
    for label in analysis["order"]:
        cells = "".join(f"{analysis['degradation'][label][c]['increment_vs_own_clean_pct']:>16.4f}"
                        for c in qmodel.CONDITIONS)
        print(f"{label:<18}{cells}")
    if analysis["condition_gain"]:
        print(f"\n条件收益（{analysis['gain_new']} 相对 {analysis['gain_control']}，单位 pp）：")
        print(f"{'condition':<18}{'gain':>12}{'control_drop':>14}{'new_drop':>12}"
              f"{'normal_change':>16}")
        for row in analysis["condition_gain"]:
            print(f"{row['condition']:<18}{row['condition_gain_pct']:>12.4f}"
                  f"{row['control_degradation_drop_pct']:>14.4f}"
                  f"{row['new_degradation_drop_pct']:>12.4f}"
                  f"{row['normal_input_change_pct']:>16.4f}")
    print("\n注意：这是「投影到的标注像素上的稀疏 mIoU」，不是密集图像 mIoU，也不是点云全场 mIoU；"
          "正常输入变化不是鲁棒性。")


def main():
    args = parse_args()
    limit = pathmod.check_subset(args.limit, args.allow_subset)
    weights = parse_weights(args.weight)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(config)
    quality = qmodel.quality_settings(config)
    paths = pathmod.load(args.paths)
    output = pathmod.prepare_output(args.out, resume=False)
    os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    start = time.perf_counter()
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA：评测同样跑冻结 DINOv2-L/14（CPU 结构检查请跑 smoke.py）")
    device = torch.device("cuda")

    infos = select_infos(load_infos(paths[f"{args.split}_info"]), limit=limit) if limit \
        else load_infos(paths[f"{args.split}_info"])
    scene_list, scene_source = record.scene_ids(infos, pathmod.scene_samples_path(paths))
    model = qmodel.build_model("clean", hidden=values["hidden"], classes=values["classes"])
    model.to(device)
    setup.freeze_encoder(model.encoder)
    audit = setup.audit_frozen(model)

    dataset = pipeline.FrameDataset(infos, paths, values, training=False)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=values["batch_size"], shuffle=False,
        num_workers=values["workers"], collate_fn=pipeline.collate,
        worker_init_fn=pipeline.initialize_worker, pin_memory=True,
        prefetch_factor=values["prefetch_factor"], drop_last=False)

    groups = {}
    groups_scenes = {}
    identities = {}
    epoch_by_label = {}
    for label, weight in weights.items():
        epoch, validation, lab, source = load_weight(weight, label, model, config, values, limit)
        model.eval()
        metrics, entries, _ = evaluate_weight(model, loader, device, scene_list)
        groups[label] = metrics
        identities[label] = {"weight": str(weight), "source": source,
                             "epoch": int(epoch) if epoch is not None else None,
                             "best_validation": validation, "lab": lab}
        epoch_by_label[label] = int(epoch) if epoch is not None else -1
        for condition, entry in entries.items():
            order = sorted(entry["scenes"])
            groups_scenes[(label, condition)] = (
                order, [entry["scenes"][scene][0] for scene in order],
                [entry["scenes"][scene][1] for scene in order], scene_source)
        print(f"[done] {label}: 四条件评测完成（权重 {weight}，来源 {source}）")

    analysis = build_analysis(groups, args.control, args.new)
    write_scene_confusion(output / "scene_confusion.npz", groups_scenes, epoch_by_label)
    metrics_payload = {
        "schema": "image_rgb_quality_evaluate_v1",
        "status": "completed",
        "metric_scope": pathmod.METRIC_SCOPE,
        "conditions": list(qmodel.CONDITIONS),
        "condition_definitions": quality["conditions"],
        "quality": quality,
        "evaluation_points": {
            "source": "底座 labels.frame_targets 在验证帧上固定的连续原像素坐标（§4.1）",
            "fixed_across_conditions": True,
            "assertion": "四条件的 eval_points / frames / empty_images 逐组相同（evaluate_weight 内断言）",
        },
        "groups": groups,
        "analysis": analysis,
        "identities": identities,
        "split": args.split,
        "subset_debug": ({"limit": limit, "note": "子集只用于调试，不得当作协议成绩"}
                         if limit else None),
    }
    record.write_json(output / "metrics.json", metrics_payload)
    with (output / "per_class.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["variant", "condition", "class", "iou_pct", "support",
                         "predicted", "tp", "fp", "fn"])
        for label in analysis["order"]:
            for condition in qmodel.CONDITIONS:
                for name, entry in groups[label][condition]["per_class"].items():
                    writer.writerow([label, condition, name, entry["iou_pct"], entry["support"],
                                     entry["predicted"], entry["tp"], entry["fp"], entry["fn"]])
    summary = {
        "schema": "image_rgb_quality_evaluate_v1", "status": "completed",
        "group": "§4.4 图像质量退化（clean / blur / blur_consistency × 四条件）",
        "metric_scope": pathmod.METRIC_SCOPE,
        "forbidden_controls": pathmod.FORBIDDEN_CONTROLS,
        "reads_point_cloud_at_inference": False,
        "conditions": list(qmodel.CONDITIONS),
        "condition_definitions": quality["conditions"],
        "gain_control": args.control, "gain_new": args.new,
        "subset_debug": ({"limit": limit, "note": "子集只用于调试，不得当作协议成绩"}
                         if limit else None),
        "config": config, "values": values,
        "paths": {key: paths.get(key) for key in ("data_root", "val_info", "hf_cache",
                                                  "paths_file", "val_info_source")},
        "weights": identities,
        "freeze_audit": audit, "model": model.describe(),
        "frames": len(infos), "scene_source": scene_source,
        "metrics_file": str(output / "metrics.json"),
        "per_class_file": str(output / "per_class.csv"),
        "scene_confusion": str(output / "scene_confusion.npz"),
        "wall_seconds": time.perf_counter() - start,
        "torch": torch.__version__, "gpu": args.gpu, "command": " ".join(sys.argv),
        "unverified": config.get("unverified"),
    }
    record.write_json(output / "summary.json", summary)
    print_tables(analysis, groups)
    print(json.dumps({"groups": analysis["order"],
                      "absolute": {label: {c: groups[label][c]["sparse_miou_pct"]
                                           for c in qmodel.CONDITIONS}
                                   for label in analysis["order"]},
                      "condition_gain": analysis["condition_gain"],
                      "metric_scope": pathmod.METRIC_SCOPE},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
