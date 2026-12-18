"""RGB 独立语义分割底座（§4.1 原块语义组）——真实训练入口（nuScenes-lidarseg）。

**这条线只读单张 CAM_FRONT RGB**：训练与推理都不输入点云。点云只在两处出现：
(1) 离线用训练/验证帧的标注点投影生成稀疏目标（``labels.py``）；
(2) 在投影到的标注像素上评测（稀疏 mIoU，不是密集图像 mIoU，也不是点云全场 mIoU）。

协议（``configs/rgb_sparse_50ep.json``，``docs/EXPERIMENT_PROPOSALS.md`` §4.1）：

    数据      nuScenes-lidarseg 官方 train/val；只用 CAM_FRONT 原图；输入 378×672
    标签      标注点投影 → 同像素只留最近正深度 → 深度并列且类别冲突则忽略 → 忽略无标签区
    模型      冻结 DINOv2-L/14 末层 1024 → 线性 128 → GELU → 16 类 → 双线性回原坐标（回采）
    周期      50 轮全 train、每轮全 val；单卡全局 12；seed 24549500（禁止提前结束）
    优化      AdamW 峰值 0.001、wd 0.01；前 5% 步线性预热再余弦到 1e-5；AMP（冻结编码器 bf16）
    损失      只在有效监督像素上算 CE；每图先平均再按有效图平均；空图不产生监督
    增强      亮度 0.4 / 对比度 0.4 / 饱和度 0.2 / 色调 0.1；水平翻转 0.5
    选模      每轮按验证集投影有效位置上的 16 类稀疏 mIoU 选最佳 → model/model_best.pth

用法（服务器，单卡）：

    python experiments/image/_rgb_base/train.py --paths configs/paths.local.json \\
        --config experiments/image/_rgb_base/configs/rgb_sparse_50ep.json \\
        --gpu 0 --out runs/image_rgb_base
    # 续训：同一 --out 加 --resume（协议与冻结编码器指纹必须一致）
    # 调试子集：--limit 200 --allow-subset（结果不得当协议成绩）

产物：``epochs.csv``（每轮一行）、``trajectory.jsonl``（每 20 步）、``scene_confusion.npz``、
``summary.json``、``status.json``、``config.py``、``first_step.json``、``train.log``、
``model/model_best.pth``、``model/model_resume.pth``（训练期覆盖式，正常结束且最佳权重与记录
落盘后删除）。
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

TRAJECTORY_EVERY = 20


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True, help="paths.local.json（data_root/train_info/val_info/hf_cache）")
    parser.add_argument("--config", default=str(pathmod.PROTOCOL_CONFIG), help="本实验协议 JSON")
    parser.add_argument("--out", required=True, help="训练输出目录（新建运行拒绝覆盖已有目录）")
    parser.add_argument("--gpu", choices=("0", "1"), default="0", help="物理 GPU（单卡一进程）")
    parser.add_argument("--resume", action="store_true", help="从本 run 自己的 model_resume.pth 续训")
    parser.add_argument("--limit", type=int, help="只取前 N 帧（调试子集，必须配 --allow-subset）")
    parser.add_argument("--allow-subset", action="store_true", help="确认 --limit 只是调试")
    return parser.parse_args()


def make_logger(path, append):
    logger = logging.getLogger("rgb_base")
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


def main():
    args = parse_args()
    limit = pathmod.check_subset(args.limit, args.allow_subset)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(config)
    paths = pathmod.load(args.paths)
    output = pathmod.prepare_output(args.out, args.resume)
    # DINOv2 只从 paths.hf_cache 离线读取；缓存/模型名不匹配在预检或建网时直接报错。
    offline_env = pathmod.configure_offline_environment(paths)
    status_path = output / "status.json"

    def write_status(state, **extra):
        record.write_json(status_path, {"status": state, "treatment": pathmod.TREATMENT,
                                        "subset_debug": bool(limit), **extra})

    write_status("running", gpu=args.gpu, epochs=values["epochs"], limit=limit,
                 command=" ".join(sys.argv), started_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    try:
        run(config, values, paths, output, args, limit)
    except BaseException as error:
        write_status("failed", error=f"{type(error).__name__}: {error}",
                     ended_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        raise
    write_status("completed", ended_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))


def run(config, values, paths, output, args, limit):
    logger = make_logger(output / "train.log", append=args.resume)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA：本入口不提供 CPU 训练（CPU 结构检查请跑 smoke.py）")
    if torch.cuda.device_count() != 1:
        raise SystemExit(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} 未生效："
                         f"可见 {torch.cuda.device_count()} 张卡，本入口一进程只用一个")
    device = torch.device("cuda")
    record.write_config_py(output / "config.py", {
        "protocol_config": config, "values": values, "subset_limit": limit,
        "paths": {key: paths.get(key) for key in ("data_root", "train_info", "val_info",
                                                  "hf_cache", "ditr_root", "paths_file")},
        "metric_scope": pathmod.METRIC_SCOPE, "forbidden_controls": pathmod.FORBIDDEN_CONTROLS,
        "offline_environment": offline_env})

    # ---- 数据索引（官方 train/val 划分）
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

    # ---- 数据加载（每帧随机流由 (seed, epoch, index) 派生，与 worker 数无关）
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

    # ---- 模型（冻结 DINOv2-L/14 + 线性头）与冻结审计
    with pipeline.isolated_seed(values["seed"]):
        model = modelmod.RGBSparseSegmentor.build(hidden=values["hidden"],
                                                  classes=values["classes"])
    model.to(device)
    setup.freeze_encoder(model.encoder)
    audit = setup.audit_frozen(model)
    logger.info("模型就绪：%s", json.dumps(audit, ensure_ascii=False))
    optimizer = setup.build_optimizer(model, values)
    scheduler = setup.build_scheduler(optimizer, total_steps, values)
    audit = setup.audit_frozen(model, optimizer, warmup_steps=warmup_steps)
    describe = model.describe()
    logger.info("分类头：%s；可训练参数=%d；冻结参数=%d；首步 LR=%g",
                describe["head"], audit["trainable_parameters"],
                describe["frozen_parameters"], optimizer.param_groups[0]["lr"])

    best_path = output / "model/model_best.pth"
    resume_path = output / "model/model_resume.pth"
    epochs_csv = output / "epochs.csv"
    trajectory_path = output / "trajectory.jsonl"
    scene_path = output / "scene_confusion.npz"
    # 恢复/评测的身份：只放"协议本身"（帧数写进 summary，不进身份，否则子集运行无法对应评测）
    lab_protocol = {"config": config, "values": values, "subset_limit": limit}

    # ---- 验证（投影有效像素上的稀疏 mIoU；与训练同口径的每图平均 CE）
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
                                                   protocol=lab_protocol))
        on_disk = checkpoint.load_best_metadata(best_path)
        candidates = [item for item in (restored, on_disk)
                      if item and item.get("validation") and item.get("epoch") is not None]
        if candidates:
            best.update(**max(candidates, key=lambda item: (
                item["validation"]["sparse_miou_pct"], -item["epoch"])))
        logger.info("续训：epoch=%d next_batch=%d attempts=%d updates=%d best=%s(%s)",
                    start_epoch, next_batch, attempts, updates, best["epoch"],
                    None if not best["validation"] else best["validation"]["sparse_miou_pct"])
    columns = record.epoch_columns()
    verified = bool(args.resume and (output / "first_step.json").is_file())
    peak_seen = 0

    def save_checkpoint(epoch, batch):
        checkpoint.save_training_checkpoint(resume_path, model, optimizer, scheduler,
                                            protocol=lab_protocol, epoch=epoch,
                                            next_batch=batch, attempts=attempts,
                                            updates=updates, best=best)

    started = time.perf_counter()
    with trajectory_path.open("a", encoding="utf-8", buffering=1) as trajectory:
        for epoch in range(start_epoch, values["epochs"]):
            epoch_value.value = epoch
            epoch_started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            loss_total, loss_count = 0.0, 0
            batches = updates_epoch = skipped = empty_batches = 0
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
                with torch.no_grad():
                    with setup.autocast(device="cuda"):
                        features = model.features(image)
                logits = model.logits_from_features(features, uv)
                per_pixel = pipeline.pixel_ce(logits, cls)
                loss, info = pipeline.image_mean_ce(per_pixel, mask)
                if loss is None:                     # 整批没有有效监督像素：不产生监督、不更新
                    empty_batches += 1
                    logger.warning("epoch=%d batch=%d 整批没有有效监督像素，跳过该批",
                                   epoch + 1, batch_index)
                    continue
                attempts += 1
                if not bool(torch.isfinite(loss.detach())):   # AMP 口径的"跳步"
                    skipped += 1
                    logger.warning("epoch=%d batch=%d loss 非有限（%s），跳过该批",
                                   epoch + 1, batch_index, float(loss.detach()))
                    if skipped > 20:
                        raise RuntimeError("单轮因 loss 非有限跳过的批次超过 20 个，停止训练")
                    continue
                loss.backward()
                sample_step = not verified or batches % TRAJECTORY_EVERY == 0
                if sample_step:
                    grad_norm = float(torch.stack([p.grad.detach().float().norm()
                                                   for p in model.parameters() if p.grad is not None]).norm())
                current_lr = optimizer.param_groups[0]["lr"]
                before = (model.head.classify.weight.detach().clone()
                          if sample_step else None)
                optimizer.step()
                scheduler.step()
                updates += 1
                updates_epoch += 1
                lr_values.append(current_lr)
                loss_total += float(loss.detach())
                loss_count += 1
                if not verified:
                    changed = not torch.equal(model.head.classify.weight.detach(), before)
                    if not changed:
                        raise RuntimeError("首次优化器更新没有改变分类头参数")
                    record.write_json(output / "first_step.json", {
                        "status": "passed", "epoch": epoch, "batch": batch_index,
                        "loss": float(loss.detach()), "lr": current_lr, "grad_norm": grad_norm,
                        "images": int(len(packed["index"])),
                        "valid_pixels": int(info["valid_pixels"]),
                        "head_parameters_changed": True})
                    verified = True
                    logger.info("首步验证通过：loss=%g lr=%g 有效像素=%d", float(loss.detach()),
                                current_lr, info["valid_pixels"])
                    save_checkpoint(epoch, batch_index + 1)
                if sample_step:
                    trajectory.write(json.dumps({
                        "epoch": epoch + 1, "batch": batch_index + 1, "batches": batches,
                        "updates": updates, "lr": current_lr, "loss": float(loss.detach()),
                        "grad_norm": grad_norm,
                        "classifier_update_l2": float((model.head.classify.weight.detach() - before).norm()),
                        "encoder_amp": pathmod.AMP, "skipped": skipped,
                        **getattr(model, "last_stats", {}),
                        "images": int(len(packed["index"])),
                        "valid_pixels": int(info["valid_pixels"]),
                        "empty_images": int(info["empty_images"]),
                        "empty_batches": empty_batches,
                        "wall_seconds": time.perf_counter() - started,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                    }, ensure_ascii=False) + "\n")
                    logger.info("epoch %d/%d batch %d/%d updates=%d loss=%.6f lr=%.6g",
                                epoch + 1, values["epochs"], batch_index + 1, len(train_loader),
                                updates, float(loss.detach()), current_lr)
            train_seconds = time.perf_counter() - epoch_started
            train_peak = torch.cuda.max_memory_allocated()
            validation, val_seconds, val_peak = validate()
            peak_seen = max(peak_seen, train_peak, val_peak)
            if validation["sparse_miou_pct"] is None:
                raise RuntimeError("验证集没有任何可评测的标注像素，无法选模（检查标签生成）")
            previous = best["validation"]["sparse_miou_pct"] if best["validation"] else None
            if previous is None or validation["sparse_miou_pct"] > previous:
                best.update(epoch=epoch + 1, validation=record.public_metrics(validation))
                checkpoint.save_best(best_path, model, protocol=lab_protocol,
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
            record.write_epoch_row(epochs_csv, row, columns)
            save_checkpoint(epoch + 1, 0)
            logger.info("epoch %d/%d 完成：loss=%.6f lr=%s train=%.1fs val=%.1fs "
                        "稀疏 mIoU=%.4f mAcc=%.4f OA=%.4f 评测点=%d", epoch + 1,
                        values["epochs"], row["train_loss_total"], row["lr_last"], train_seconds,
                        val_seconds, validation["sparse_miou_pct"], validation["macc_pct"],
                        validation["oa_pct"], validation["eval_points"])

    if updates <= 0:
        raise RuntimeError("训练结束但没有任何有效参数更新，不能标记完成")
    if best["validation"] is None:
        raise RuntimeError("训练结束但没有产生任何验证结果，不能标记完成（也不删除恢复权重）")
    on_disk = checkpoint.load_best_metadata(best_path)
    if not on_disk or on_disk.get("epoch") != best["epoch"]:
        raise RuntimeError(f"最佳权重文件缺失或记录不一致：{best_path} -> {on_disk}；"
                           "保留恢复权重，不标记完成")
    summary = {
        "schema": "image_rgb_base_train_v1", "status": "completed",
        "treatment": pathmod.TREATMENT, "group": "§4.1 原块语义（RGB 独立预测）",
        "research_question": config.get("research_question"),
        "metric_scope": pathmod.METRIC_SCOPE,
        "forbidden_controls": pathmod.FORBIDDEN_CONTROLS,
        "reads_point_cloud_at_inference": False,
        "protocol": config, "values": values,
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
        "model": describe, "freeze_audit": audit,
        "best_epoch": best["epoch"], "best_validation": best["validation"],
        "best_checkpoint": str(best_path),
        "epochs_csv": str(epochs_csv), "trajectory": str(trajectory_path),
        "scene_confusion": str(scene_path), "scene_source": scene_source,
        "scene_ids_resolved": scene_list is not None,
        "wall_seconds": time.perf_counter() - started,
        "peak_gpu_mb": record.peak_mb(peak_seen), "peak_gpu_bytes": peak_seen,
        "torch": torch.__version__, "gpu": args.gpu, "command": " ".join(sys.argv),
        "unverified": config.get("unverified"),
    }
    record.write_json(output / "summary.json", summary)
    if resume_path.is_file():       # 正常完成：最佳权重、记录已落盘（AGENTS §4）
        resume_path.unlink()
        logger.info("已删除本次恢复权重：%s", resume_path)
    logger.info("训练完成：updates=%d best_epoch=%s 稀疏 mIoU=%.4f", updates, best["epoch"],
                best["validation"]["sparse_miou_pct"])


if __name__ == "__main__":
    main()
