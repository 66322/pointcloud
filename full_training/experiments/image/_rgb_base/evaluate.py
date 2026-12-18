"""RGB 独立语义分割底座 —— 稀疏像素评测（只读单张 CAM_FRONT RGB + 离线投影评测点）。

评测口径（必须原样引用，不能写成别的指标）：

    **这是「投影到的标注像素上的稀疏 mIoU」，不是密集图像 mIoU，也不是点云全场 mIoU。**

评测点由 ``labels.frame_targets`` 在验证帧上离线固定（同像素最近正深度、并列冲突忽略、
无标签忽略），网络在**同一批连续原像素坐标**上双线性回采 27×48 粗 logits。二维任务不设 TTA：
本入口**没有** ``--tta``（单次、无增强；时间只花在一次前向）。

用法（服务器）：

    python experiments/image/_rgb_base/evaluate.py --paths configs/paths.local.json \\
        --config experiments/image/_rgb_base/configs/rgb_sparse_50ep.json \\
        --weight runs/image_rgb_base/model/model_best.pth --out runs/image_rgb_base_eval --gpu 0
    # 调试子集：--limit 200 --allow-subset（不得当协议成绩）

产物：``metrics.json``（含逐类/覆盖/场景）、``per_class.csv``、``scene_confusion.npz``、
``summary.json``（身份、命令、耗时、显存）。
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
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import checkpoint                                            # noqa: E402
import labels as labmod                                      # noqa: E402
import model as modelmod                                     # noqa: E402
import paths as pathmod                                      # noqa: E402
import pipeline                                              # noqa: E402
import record                                                # noqa: E402
import setup                                                 # noqa: E402
from pointcloud_lab.common import load_infos, select_infos    # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True, help="paths.local.json")
    parser.add_argument("--config", default=str(pathmod.PROTOCOL_CONFIG), help="本实验协议 JSON")
    parser.add_argument("--weight", required=True, help="训练产出的 model_best.pth")
    parser.add_argument("--out", required=True, help="评测输出目录（拒绝覆盖已有目录）")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--split", choices=("val", "train"), default="val",
                        help="默认官方 val；train 只用于调试（结果不是验证成绩）")
    parser.add_argument("--limit", type=int, help="只评前 N 帧（调试子集，必须配 --allow-subset）")
    parser.add_argument("--allow-subset", action="store_true", help="确认 --limit 只是调试")
    return parser.parse_args()


def main():
    args = parse_args()
    limit = pathmod.check_subset(args.limit, args.allow_subset)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(config)
    paths = pathmod.load(args.paths)
    output = pathmod.prepare_output(args.out, resume=False)
    offline_env = pathmod.configure_offline_environment(paths)
    start = time.perf_counter()
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA：评测同样跑冻结 DINOv2-L/14（CPU 结构检查请跑 smoke.py）")
    device = torch.device("cuda")
    weight = Path(args.weight).expanduser().resolve()
    if not weight.is_file():
        raise SystemExit(f"找不到权重：{weight}")

    infos = select_infos(load_infos(paths[f"{args.split}_info"]), limit=limit) if limit \
        else load_infos(paths[f"{args.split}_info"])
    scene_list, scene_source = record.scene_ids(infos, pathmod.scene_samples_path(paths))
    model = modelmod.RGBSparseSegmentor.build(hidden=values["hidden"], classes=values["classes"])
    model.to(device)
    setup.freeze_encoder(model.encoder)
    audit = setup.audit_frozen(model)
    # 与 train.py 保存的身份完全同构：只有协议本身（帧数不进身份）
    protocol_identity = {"config": config, "values": values, "subset_limit": limit}
    epoch, validation, lab = checkpoint.load_best(weight, model, protocol=protocol_identity)
    model.eval()

    dataset = pipeline.FrameDataset(infos, paths, values, training=False)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=values["batch_size"], shuffle=False,
        num_workers=values["workers"], collate_fn=pipeline.collate,
        worker_init_fn=pipeline.initialize_worker, pin_memory=True,
        prefetch_factor=values["prefetch_factor"], drop_last=False)

    matrix = record.new_matrix()
    scenes = {}
    labels_stats = pipeline.merge_stats([])
    per_frame_seconds = []
    images = valid_pixels = empty_images = loss_images = 0
    loss_sum = 0.0
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for packed in loader:
            frame_started = time.perf_counter()
            image = packed["image"].to(device, non_blocking=True)
            uv = packed["uv"].to(device, non_blocking=True)
            cls = packed["cls"].to(device, non_blocking=True)
            mask = packed["mask"].to(device, non_blocking=True)
            with setup.autocast(device="cuda"):
                features = model.features(image)
            logits = model.logits_from_features(features, uv)
            per_pixel = pipeline.pixel_ce(logits, cls)
            per_image, has = pipeline.per_image_ce(per_pixel, mask)
            if bool(has.any()):
                loss_sum += float(per_image[has].sum())
                loss_images += int(has.sum())
            predicted = logits.argmax(-1).cpu().numpy()
            target = cls.cpu().numpy()
            keep = mask.cpu().numpy()
            indices = packed["index"].numpy()
            images += len(indices)
            valid_pixels += int(keep.sum())
            empty_images += int((~has.cpu().numpy()).sum())
            per_frame_seconds.extend([(time.perf_counter() - frame_started) / len(indices)]
                                     * len(indices))
            labmod.add_stats(labels_stats, pipeline.merge_stats(packed["stats"]))
            for row, index in enumerate(indices):
                rows = keep[row]
                if not rows.any():
                    continue
                record.accumulate(matrix, predicted[row][rows], target[row][rows])
                scene = scene_list[int(index)] if scene_list else "<scene-id-missing>"
                entry = scenes.setdefault(scene, [record.new_matrix(), 0])
                record.accumulate(entry[0], predicted[row][rows], target[row][rows])
                entry[1] += 1
    peak = torch.cuda.max_memory_allocated()
    metrics = record.scores(matrix)
    frames = max(int(images), 1)
    per_frame = np.asarray(per_frame_seconds, dtype=np.float64) * 1000.0
    metrics.update(
        split=args.split, images=images, valid_pixels=valid_pixels,
        empty_images=empty_images, epoch=int(epoch) if epoch is not None else None,
        weight=str(weight), loss=(loss_sum / loss_images) if loss_images else None,
        coverage=record.coverage(labels_stats, frames),
        per_frame_ms_median=float(np.median(per_frame)) if len(per_frame) else None,
        per_frame_ms_p95=float(np.percentile(per_frame, 95)) if len(per_frame) else None,
        scene_source=scene_source, scene_ids_resolved=scene_list is not None,
        tta="无（二维任务不设 TTA；单次前向、无增强）",
        metric_scope=pathmod.METRIC_SCOPE)
    order = sorted(scenes)
    record.write_scene_confusion(output / "scene_confusion.npz", order,
                                 [scenes[scene][0] for scene in order],
                                 [scenes[scene][1] for scene in order],
                                 int(epoch) if epoch is not None else -1, scene_source)
    record.write_json(output / "metrics.json", metrics)
    with (output / "per_class.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class", "iou_pct", "support", "predicted", "tp", "fp", "fn"])
        for name, entry in metrics["per_class"].items():
            writer.writerow([name, entry["iou_pct"], entry["support"], entry["predicted"],
                             entry["tp"], entry["fp"], entry["fn"]])
    summary = {
        "schema": "image_rgb_base_evaluate_v1", "status": "completed",
        "treatment": pathmod.TREATMENT, "group": "§4.1 原块语义（RGB 独立预测）",
        "metric_scope": pathmod.METRIC_SCOPE,
        "reads_point_cloud_at_inference": False,
        "forbidden_controls": pathmod.FORBIDDEN_CONTROLS,
        "subset_debug": {"limit": limit, "note": "子集只用于调试，不得当作协议成绩"}
        if limit else None,
        "config": config, "values": values,
        "paths": {key: paths.get(key) for key in ("data_root", "val_info", "hf_cache",
                                                  "paths_file", "val_info_source")},
        "offline_environment": offline_env,
        "weight": str(weight), "best_epoch": int(epoch) if epoch is not None else None,
        "best_validation": validation, "weight_identity": lab,
        "freeze_audit": audit, "model": model.describe(),
        "images": images, "valid_pixels": valid_pixels, "empty_images": empty_images,
        "frames": len(infos), "scene_source": scene_source,
        "metrics_file": str(output / "metrics.json"),
        "per_class_file": str(output / "per_class.csv"),
        "scene_confusion": str(output / "scene_confusion.npz"),
        "wall_seconds": time.perf_counter() - start,
        "peak_gpu_mb": record.peak_mb(peak), "torch": torch.__version__,
        "gpu": args.gpu, "command": " ".join(sys.argv), "unverified": config.get("unverified"),
    }
    record.write_json(output / "summary.json", summary)
    print(json.dumps({"sparse_miou_pct": metrics["sparse_miou_pct"],
                      "miou_all16_pct": metrics["miou_all16_pct"],
                      "macc_pct": metrics["macc_pct"], "oa_pct": metrics["oa_pct"],
                      "eval_points": metrics["eval_points"],
                      "images": metrics["images"], "empty_images": metrics["empty_images"],
                      "metric_scope": pathmod.METRIC_SCOPE}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
