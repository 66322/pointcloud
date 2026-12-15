"""§4.4 图像质量退化 —— 三组真实训练入口（clean / blur / blur_consistency）。

**协议完全沿用底座** ``experiments/image/_rgb_base``（§4.1：冻结 DINOv2-L/14 + 线性头、
nuScenes-lidarseg 稀疏投影监督、50 轮全 train/全 val、单卡全局 12、seed 24549500、
AdamW 0.001/wd 0.01、5% 预热 + 余弦、AMP、按普通验证稀疏 mIoU 选模）。三组只差：

| variant | 训练图 | 额外损失 |
|---|---|---|
| ``clean`` | 原图（与底座一致，可复用底座结果） | 无 |
| ``blur`` | 每批 50% 概率对中央半宽半高区域 31×31、σ=8 高斯模糊 | 无 |
| ``blur_consistency`` | 同 ``blur`` | 模糊批再加 0.25 倍干净/模糊双前向有监督块 Smooth L1 |

三组共享同一 seed、同一数据顺序、同一颜色抖动/翻转随机流、同一分类头初值、同一选模口径；
``clean`` 组与底座训练循环结构一致，第一次跑可用来核对复现性（不预设逐位相等，CUDA 仍有非确定算子）。

用法（服务器，单卡）::

    python experiments/image/rgb_quality_consistency/train.py --paths configs/paths.local.json \\
        --config experiments/image/rgb_quality_consistency/configs/rgb_quality_50ep.json \\
        --variant blur_consistency --gpu 0 --out runs/image_rgb_quality_consistency
    # 续训：同一 --out 加 --resume（协议、变体与冻结编码器指纹必须一致）
    # 调试子集：--limit 200 --allow-subset（结果不得当协议成绩）

产物：``epochs.csv``（底座 127 列 + 本包 8 个质量字段）、``trajectory.jsonl``、
``scene_confusion.npz``、``summary.json``、``status.json``、``config.py``、``first_step.json``、
``train.log``、``model/model_best.pth``、``model/model_resume.pth``（训练期覆盖式，正常结束且
最佳权重与记录落盘后删除）。
"""
import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
IMAGE_DIR = HERE.parent                                     # full_training/experiments/image
BASE_DIR = IMAGE_DIR / "_rgb_base"
# 底座模块用平铺名互相 import（paths/labels/model...）；BASE_DIR 必须排在搜索路径最前面，
# 本包自己的 model 用包名 rgb_quality_consistency.model 导入，避免与底座 model.py 撞名。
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

TRAJECTORY_EVERY = 20
# epochs.csv 在底座 127 列之后追加的质量字段（§10.1：损失分项、退化暴露量、机制证据）
QUALITY_COLUMNS = ["variant", "train_blur_batches", "train_clean_batches",
                   "train_consistency_batches", "train_consistency_blocks",
                   "train_loss_ce", "train_loss_consistency_raw",
                   "train_loss_consistency_weighted"]


def epoch_columns():
    """底座表头 + 本包质量字段（顺序固定，续训沿用同一表头）。"""
    return record.epoch_columns() + QUALITY_COLUMNS


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True,
                        help="paths.local.json（data_root/train_info/val_info/hf_cache）")
    parser.add_argument("--config", default=str(HERE / "configs/rgb_quality_50ep.json"),
                        help="本实验协议 JSON")
    parser.add_argument("--variant", choices=qmodel.VARIANTS, default="clean",
                        help="三组之一：clean（原图）/ blur（模糊增强）/ blur_consistency（+一致性）")
    parser.add_argument("--out", required=True, help="训练输出目录（新建运行拒绝覆盖已有目录）")
    parser.add_argument("--gpu", choices=("0", "1"), default="0", help="物理 GPU（单卡一进程）")
    parser.add_argument("--resume", action="store_true", help="从本 run 自己的 model_resume.pth 续训")
    parser.add_argument("--limit", type=int, help="只取前 N 帧（调试子集，必须配 --allow-subset）")
    parser.add_argument("--allow-subset", action="store_true", help="确认 --limit 只是调试")
    return parser.parse_args()


def make_logger(path, append):
    logger = logging.getLogger("rgb_quality")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(path, mode="a" if append else "w", encoding="utf-8"),
                    logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def choose(infos, limit):
    """整段训练/评测用原始顺序；调试子集用 ``select_infos`` 的确定性抽样。"""
    return select_infos(infos, limit=limit) if limit else infos


def protocol_identity(config, values, variant, limit):
    """检查点身份：配置 + 生效值（含 variant）+ 子集闸门；编码器指纹由底座 checkpoint 追加。"""
    return {"config": config, "values": {**values, "variant": qmodel.verify_variant(variant)},
            "subset_limit": limit}


def main():
    args = parse_args()
    limit = pathmod.check_subset(args.limit, args.allow_subset)
    variant = qmodel.verify_variant(args.variant)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(config)            # 协议必须与底座逐项一致（不改协议）
    quality = qmodel.quality_settings(config)           # 退化参数必须与 model.py 常量一致
    paths = pathmod.load(args.paths)
    output = pathmod.prepare_output(args.out, args.resume)
    os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    status_path = output / "status.json"
    treatment = qmodel.treatment(variant)

    def write_status(state, **extra):
        record.write_json(status_path, {"status": state, "treatment": treatment,
                                        "variant": variant, "subset_debug": bool(limit), **extra})

    write_status("running", gpu=args.gpu, epochs=values["epochs"], limit=limit,
                 command=" ".join(sys.argv), started_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    try:
        run(config, values, quality, paths, output, args, limit, variant)
    except BaseException as error:
        write_status("failed", error=f"{type(error).__name__}: {error}",
                     ended_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        raise
    write_status("completed", ended_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))


def run(config, values, quality, paths, output, args, limit, variant):
    logger = make_logger(output / "train.log", append=args.resume)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA：本入口不提供 CPU 训练（CPU 结构检查请跑 smoke.py）")
    if torch.cuda.device_count() != 1:
        raise SystemExit(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} 未生效："
                         f"可见 {torch.cuda.device_count()} 张卡，本入口一进程只用一个")
    device = torch.device("cuda")
    protocol = protocol_identity(config, values, variant, limit)
    record.write_config_py(output / "config.py", {
        "protocol_config": config, "values": values, "variant": variant,
        "treatment": qmodel.treatment(variant), "quality": quality,
        "conditions": list(qmodel.CONDITIONS), "subset_limit": limit,
        "paths": {key: paths.get(key) for key in ("data_root", "train_info", "val_info",
                                                  "hf_cache", "ditr_root", "paths_file")},
        "metric_scope": pathmod.METRIC_SCOPE, "forbidden_controls": pathmod.FORBIDDEN_CONTROLS})

    # ---- 数据索引（官方 train/val 划分；与底座同一索引与顺序）
    train_infos = choose(load_infos(paths["train_info"]), limit)
    val_infos = choose(load_infos(paths["val_info"]), limit)
    if not train_infos or not val_infos:
        raise SystemExit("训练或验证集为空")
    if len(val_infos) != values["validation_frames"] and not limit:
        raise SystemExit(f"验证集帧数 {len(val_infos)} 与协议登记值 "
                         f"{values['validation_frames']} 不一致，拒绝按错误数据训练")
    if len(train_infos) != values["train_frames"] and not limit:
        logger.warning("训练集帧数 %d 与协议登记的 %d 不同（继续训练，已写进 summary）",
                       len(train_infos), values["train_frames"])
    scene_list, scene_source = record.scene_ids(val_infos, pathmod.scene_samples_path(paths))
    if scene_list is None:
        logger.warning("场景标识缺失：%s；scene_confusion.npz 降级为单条全场矩阵", scene_source)
    else:
        logger.info("验证集场景：%d 帧 / %d 个场景（%s）", len(scene_list),
                    len(set(scene_list)), scene_source)

    # ---- 数据加载（每帧随机流由 (seed, epoch, index) 派生；训练退化不占该随机流）
    context = mp.get_context("spawn")
    epoch_value = context.Value("q", 0)
    train_set = pipeline.FrameDataset(train_infos, paths, values, training=True,
                                      epoch_value=epoch_value)
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=values["batch_size"],
        sampler=pipeline.EpochSampler(train_set, epoch_value, values["seed"]),
        num_workers=values["workers"], collate_fn=pipeline.collate,
        worker_init_fn=pipeline.initialize_worker, pin_memory=True,
        prefetch_factor=values["prefetch_factor"], multiprocessing_context=context,
        drop_last=False)
    val_set = pipeline.FrameDataset(val_infos, paths, values, training=False)
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=values["batch_size"], shuffle=False,
        num_workers=values["workers"], collate_fn=pipeline.collate,
        worker_init_fn=pipeline.initialize_worker, pin_memory=True,
        prefetch_factor=values["prefetch_factor"], multiprocessing_context=context,
        drop_last=False)
    total_steps = values["epochs"] * len(train_loader)
    warmup_steps = max(1, int(round(total_steps * values["warmup_ratio"])))
    logger.info("数据：train=%d 帧（%d 步/轮，batch %d）val=%d 帧；50 轮总步数=%d 预热=%d",
                len(train_infos), len(train_loader), values["batch_size"], len(val_infos),
                total_steps, warmup_steps)

    # ---- 模型（底座整网；本包不改结构与参数）与冻结审计
    with pipeline.isolated_seed(values["seed"]):
        model = qmodel.build_model(variant, hidden=values["hidden"], classes=values["classes"])
    model.to(device)
    setup.freeze_encoder(model.encoder)
    audit = setup.audit_frozen(model)
    logger.info("模型就绪：%s", json.dumps(audit, ensure_ascii=False))
    optimizer = setup.build_optimizer(model, values)
    scheduler = setup.build_scheduler(optimizer, total_steps, values)
    audit = setup.audit_frozen(model, optimizer, warmup_steps=warmup_steps)
    describe = model.describe()
    logger.info("分类头：%s；可训练参数=%d；冻结参数=%d；首步 LR=%g；变体=%s",
                describe["head"], audit["trainable_parameters"],
                describe["frozen_parameters"], optimizer.param_groups[0]["lr"], variant)

    dual = None
    if variant == "blur_consistency":
        dual = qmodel.DualForward(weight=quality["consistency"]["weight"],
                                  autocast=lambda: setup.autocast(device="cuda"))

    best_path = output / "model/model_best.pth"
    resume_path = output / "model/model_resume.pth"
    epochs_csv = output / "epochs.csv"
    trajectory_path = output / "trajectory.jsonl"
    scene_path = output / "scene_confusion.npz"
    columns = epoch_columns()

    # ---- 验证（普通验证 = 原图、无增强；选模口径与底座完全一致）
    def validate():
        model.eval()
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        matrix = record.new_matrix()
        scenes = {}
        stats = {"frames": 0, "images": 0, "valid_pixels": 0, "empty_images": 0}
        labels_stats = pipeline.merge_stats([])
        loss_sum, loss_images = 0.0, 0
        with torch.no_grad():
            for packed in val_loader:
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
                stats["frames"] += len(indices)
                stats["images"] += len(indices)
                stats["valid_pixels"] += int(keep.sum())
                stats["empty_images"] += int((~has.cpu().numpy()).sum())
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
        metrics.update(
            images=stats["images"], frames=stats["frames"],
            valid_pixels=stats["valid_pixels"], empty_images=stats["empty_images"],
            loss=(loss_sum / loss_images) if loss_images else None,
            matrix=matrix, scenes={key: value[0] for key, value in scenes.items()},
            scene_frames={key: value[1] for key, value in scenes.items()},
            coverage=record.coverage(labels_stats, stats["frames"]))
        model.train()
        return metrics, time.perf_counter() - started, peak

    # ---- 续训
    start_epoch, next_batch, attempts, updates = 0, 0, 0, 0
    best = {"epoch": None, "validation": None}
    if args.resume:
        if not resume_path.is_file():
            raise SystemExit(f"--resume 但找不到 {resume_path}")
        start_epoch, next_batch, attempts, updates, restored = (
            checkpoint.restore_training_checkpoint(resume_path, model, optimizer, scheduler,
                                                   protocol=protocol))
        on_disk = checkpoint.load_best_metadata(best_path)
        candidates = [item for item in (restored, on_disk)
                      if item and item.get("validation") and item.get("epoch") is not None]
        if candidates:
            best.update(**max(candidates, key=lambda item: (
                item["validation"]["sparse_miou_pct"], -item["epoch"])))
        logger.info("续训：epoch=%d next_batch=%d attempts=%d updates=%d best=%s(%s)",
                    start_epoch, next_batch, attempts, updates, best["epoch"],
                    None if not best["validation"] else best["validation"]["sparse_miou_pct"])
    verified = bool(args.resume and (output / "first_step.json").is_file())
    peak_seen = 0

    def save_checkpoint(epoch, batch):
        checkpoint.save_training_checkpoint(resume_path, model, optimizer, scheduler,
                                            protocol=protocol, epoch=epoch,
                                            next_batch=batch, attempts=attempts,
                                            updates=updates, best=best)

    started = time.perf_counter()
    with trajectory_path.open("a", encoding="utf-8", buffering=1) as trajectory:
        for epoch in range(start_epoch, values["epochs"]):
            epoch_value.value = epoch
            epoch_started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            loss_total, loss_ce_total, loss_count = 0.0, 0.0, 0
            consistency_raw, consistency_weighted = 0.0, 0.0
            consistency_batches = consistency_blocks = 0
            batches = updates_epoch = skipped = empty_batches = 0
            blur_batches = clean_batches = 0
            images = valid_pixels = empty_images = 0
            statistics = pipeline.merge_stats([])
            lr_values = []
            model.train()
            for batch_index, packed in enumerate(train_loader):
                if epoch == start_epoch and batch_index < next_batch:
                    continue
                image = packed["image"].to(device, non_blocking=True)
                uv = packed["uv"].to(device, non_blocking=True)
                cls = packed["cls"].to(device, non_blocking=True)
                mask = packed["mask"].to(device, non_blocking=True)
                batches += 1
                images += len(packed["index"])
                valid_pixels += int(mask.sum())
                empty_images += int((~mask.any(1)).sum())
                labmod.add_stats(statistics, pipeline.merge_stats(packed["stats"]))
                optimizer.zero_grad(set_to_none=True)
                # 训练退化：clean 组不注入；blur/一致性组按批判定（确定性 RNG，不占全局流）
                blur_batch = (variant != "clean" and qmodel.batch_blur_decision(
                    values["seed"], epoch, batch_index, quality["blur"]["batch_probability"]))
                blurred = qmodel.central_gaussian_blur(image) if blur_batch else None
                if blur_batch:
                    blur_batches += 1
                else:
                    clean_batches += 1
                consistency = None
                consistency_blocks_step = 0
                if dual is not None and blur_batch:
                    result = dual(model, blurred, image, uv, mask)   # 双前向（共享冻结编码器）
                    logits = result["logits"]
                    consistency = result["consistency"]
                    if consistency is not None:
                        consistency_batches += 1
                        consistency_blocks_step = int(result["blocks"])
                        consistency_blocks += consistency_blocks_step
                        consistency_raw += float(consistency.detach())
                        consistency_weighted += float(result["weighted"].detach())
                else:
                    train_image = blurred if blurred is not None else image
                    with torch.no_grad():
                        with setup.autocast(device="cuda"):
                            features = model.features(train_image)
                    logits = model.logits_from_features(features, uv)
                per_pixel = pipeline.pixel_ce(logits, cls)
                loss, info = pipeline.image_mean_ce(per_pixel, mask)
                if loss is None:                     # 整批没有有效监督像素：不产生监督、不更新
                    empty_batches += 1
                    logger.warning("epoch=%d batch=%d 整批没有有效监督像素，跳过该批",
                                   epoch + 1, batch_index)
                    continue
                attempts += 1
                total = loss if consistency is None else (
                    loss + quality["consistency"]["weight"] * consistency)
                if not bool(torch.isfinite(total.detach())):   # AMP 口径的"跳步"
                    skipped += 1
                    logger.warning("epoch=%d batch=%d loss 非有限（%s），跳过该批",
                                   epoch + 1, batch_index, float(total.detach()))
                    if skipped > 20:
                        raise RuntimeError("单轮因 loss 非有限跳过的批次超过 20 个，停止训练")
                    continue
                total.backward()
                current_lr = optimizer.param_groups[0]["lr"]
                before = (model.head.classify.weight.detach().clone()
                          if not verified else None)
                optimizer.step()
                scheduler.step()
                updates += 1
                updates_epoch += 1
                lr_values.append(current_lr)
                loss_total += float(total.detach())
                loss_ce_total += float(loss.detach())
                loss_count += 1
                if not verified:
                    changed = not torch.equal(model.head.classify.weight.detach(), before)
                    if not changed:
                        raise RuntimeError("首次优化器更新没有改变分类头参数")
                    record.write_json(output / "first_step.json", {
                        "status": "passed", "epoch": epoch, "batch": batch_index,
                        "variant": variant, "blur_batch": bool(blur_batch),
                        "loss_total": float(total.detach()), "loss_ce": float(loss.detach()),
                        "consistency": (None if consistency is None
                                        else float(consistency.detach())),
                        "lr": current_lr, "images": int(len(packed["index"])),
                        "valid_pixels": int(info["valid_pixels"]),
                        "head_parameters_changed": True})
                    verified = True
                    logger.info("首步验证通过：loss=%g lr=%g 有效像素=%d 模糊批=%s",
                                float(total.detach()), current_lr, info["valid_pixels"],
                                blur_batch)
                    save_checkpoint(epoch, batch_index + 1)
                if batches % TRAJECTORY_EVERY == 0:
                    trajectory.write(json.dumps({
                        "epoch": epoch + 1, "batch": batch_index + 1, "batches": batches,
                        "updates": updates, "lr": current_lr,
                        "loss_total": float(total.detach()), "loss_ce": float(loss.detach()),
                        "consistency": (None if consistency is None
                                        else float(consistency.detach())),
                        "blur_batch": bool(blur_batch),
                        "consistency_blocks": consistency_blocks_step,
                        "images": int(len(packed["index"])),
                        "valid_pixels": int(info["valid_pixels"]),
                        "empty_images": int(info["empty_images"]),
                        "empty_batches": empty_batches,
                        "wall_seconds": time.perf_counter() - started,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                    }, ensure_ascii=False) + "\n")
                    logger.info("epoch %d/%d batch %d/%d updates=%d loss=%.6f lr=%.6g "
                                "blur_batch=%s consistency=%s", epoch + 1, values["epochs"],
                                batch_index + 1, len(train_loader), updates,
                                float(total.detach()), current_lr, blur_batch,
                                None if consistency is None else round(float(consistency.detach()), 6))
            train_seconds = time.perf_counter() - epoch_started
            train_peak = torch.cuda.max_memory_allocated()
            validation, val_seconds, val_peak = validate()
            peak_seen = max(peak_seen, train_peak, val_peak)
            if validation["sparse_miou_pct"] is None:
                raise RuntimeError("验证集没有任何可评测的标注像素，无法选模（检查标签生成）")
            previous = best["validation"]["sparse_miou_pct"] if best["validation"] else None
            if previous is None or validation["sparse_miou_pct"] > previous:
                best.update(epoch=epoch + 1, validation=record.public_metrics(validation))
                checkpoint.save_best(best_path, model, protocol=protocol,
                                     epoch=epoch + 1,
                                     validation=record.public_metrics(validation))
                logger.info("新最佳权重：epoch=%d 稀疏 mIoU=%.4f -> %s", epoch + 1,
                            validation["sparse_miou_pct"], best_path)
            order = sorted(validation["scenes"])
            record.write_scene_confusion(scene_path, order,
                                         [validation["scenes"][scene] for scene in order],
                                         [validation["scene_frames"][scene] for scene in order],
                                         epoch + 1, scene_source)
            row = record.epoch_row(
                epoch=epoch + 1,
                training={"images": images, "valid_pixels": valid_pixels,
                          "empty_images": empty_images, "batches": batches,
                          "updates": updates_epoch, "amp_skipped": skipped,
                          "loss": (loss_total / max(loss_count, 1)),
                          "class_support": statistics["class_support"]},
                lr={"first": (lr_values[0] if lr_values else optimizer.param_groups[0]["lr"]),
                    "last": (lr_values[-1] if lr_values else optimizer.param_groups[0]["lr"]),
                    "min": (min(lr_values) if lr_values else None),
                    "max": (max(lr_values) if lr_values else None)},
                validation=record.public_metrics(validation),
                best=best,
                timings={"train_seconds": train_seconds, "val_seconds": val_seconds,
                         "train_peak_bytes": train_peak, "val_peak_bytes": val_peak,
                         "scene_confusion": str(scene_path.relative_to(output)),
                         "scene_frames": int(validation["frames"]),
                         "scene_source": scene_source})
            updates_count = max(loss_count, 1)
            row.update({
                "variant": variant,
                "train_blur_batches": blur_batches,
                "train_clean_batches": clean_batches,
                "train_consistency_batches": consistency_batches,
                "train_consistency_blocks": consistency_blocks,
                "train_loss_ce": loss_ce_total / updates_count,
                "train_loss_consistency_raw": ((consistency_raw / consistency_batches)
                                               if consistency_batches else None),
                "train_loss_consistency_weighted": consistency_weighted / updates_count,
            })
            record.write_epoch_row(epochs_csv, row, columns)
            save_checkpoint(epoch + 1, 0)
            logger.info("epoch %d/%d 完成：loss=%.6f ce=%.6f cons=%s 模糊批=%d/%d 块=%d "
                        "lr=%s train=%.1fs val=%.1fs 稀疏 mIoU=%.4f mAcc=%.4f OA=%.4f 评测点=%d",
                        epoch + 1, values["epochs"], row["train_loss_total"],
                        row["train_loss_ce"],
                        (None if row["train_loss_consistency_raw"] is None
                         else round(row["train_loss_consistency_raw"], 6)),
                        blur_batches, batches, consistency_blocks, row["lr_last"],
                        train_seconds, val_seconds, validation["sparse_miou_pct"],
                        validation["macc_pct"], validation["oa_pct"], validation["eval_points"])

    if updates <= 0:
        raise RuntimeError("训练结束但没有任何有效参数更新，不能标记完成")
    if best["validation"] is None:
        raise RuntimeError("训练结束但没有产生任何验证结果，不能标记完成（也不删除恢复权重）")
    on_disk = checkpoint.load_best_metadata(best_path)
    if not on_disk or on_disk.get("epoch") != best["epoch"]:
        raise RuntimeError(f"最佳权重文件缺失或记录不一致：{best_path} -> {on_disk}；"
                           "保留恢复权重，不标记完成")
    summary = {
        "schema": "image_rgb_quality_train_v1", "status": "completed",
        "treatment": qmodel.treatment(variant), "variant": variant,
        "group": f"§4.4 图像质量退化（{variant}）",
        "research_question": config.get("research_question"),
        "metric_scope": pathmod.METRIC_SCOPE,
        "forbidden_controls": pathmod.FORBIDDEN_CONTROLS,
        "reads_point_cloud_at_inference": False,
        "conditions": list(qmodel.CONDITIONS),
        "quality": quality,
        "protocol": config, "values": {**values, "variant": variant},
        "subset_debug": {"limit": limit, "note": "子集只用于调试，不得当作协议成绩"}
        if limit else None,
        "paths": {key: paths.get(key) for key in ("data_root", "train_info", "val_info",
                                                  "hf_cache", "ditr_root", "paths_file",
                                                  "val_info_source")},
        "frames": {"train": len(train_infos), "val": len(val_infos)},
        "subset_frames": limit,
        "steps_per_epoch": len(train_loader), "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "attempts": attempts, "updates": updates, "amp_skipped": attempts - updates,
        "epochs": values["epochs"], "observation_epochs": list(pathmod.OBSERVATION_EPOCHS),
        "early_stop": "禁止（50 轮是完整周期；第 2/6/10/20/50 轮只是观察点）",
        "blur_exposure": {"batches": batches, "blur_batches": blur_batches,
                          "clean_batches": clean_batches,
                          "blur_batch_rate": (blur_batches / batches) if batches else None,
                          "consistency_batches": consistency_batches,
                          "consistency_blocks": consistency_blocks},
        "model": describe, "freeze_audit": audit,
        "experiment": qmodel.describe(variant, quality),
        "best_epoch": best["epoch"], "best_validation": best["validation"],
        "best_checkpoint": str(best_path),
        "epochs_csv": str(epochs_csv), "trajectory": str(trajectory_path),
        "scene_confusion": str(scene_path), "scene_source": scene_source,
        "scene_ids_resolved": scene_list is not None,
        "wall_seconds": time.perf_counter() - started,
        "peak_gpu_mb": record.peak_mb(peak_seen), "peak_gpu_bytes": peak_seen,
        "torch": torch.__version__, "gpu": args.gpu, "command": " ".join(sys.argv),
        "reuse_note": ("clean 组可直接复用底座 _rgb_base 的 model_best.pth（同 seed、同协议、"
                       "同分类头初值）；evaluate.py 兼容底座 checkpoint 身份"),
        "unverified": config.get("unverified"),
    }
    record.write_json(output / "summary.json", summary)
    if resume_path.is_file():       # 正常完成：最佳权重、记录已落盘（AGENTS §4）
        resume_path.unlink()
        logger.info("已删除本次恢复权重：%s", resume_path)
    logger.info("训练完成：variant=%s updates=%d best_epoch=%s 稀疏 mIoU=%.4f 模糊批=%d/%d",
                variant, updates, best["epoch"], best["validation"]["sparse_miou_pct"],
                blur_batches, batches)


if __name__ == "__main__":
    main()
