"""训练期图像教师 · 关系目标 —— 真实训练入口（T1 / T2 / T3 各一次）。

协议（`docs/EXPERIMENT_PROPOSALS.md` §7 + §2.1/§2.2）

    epochs        50（`--plan-epochs` 建 50 轮 OneCycleLR；`--epochs` 可提前正常收尾）
    batch_size    12（单卡全局）      seed 28024989
    max_lr        0.002              block 组 0.0002（=0.002×0.1）
    wd            0.005              AdamW + AMP + FlashAttention
    主损失        CE + Lovász（各 1，上游 criteria）
    关系损失      0.1 × KL（两侧温度 0.1）：T1 目标同类 1/异类 0，T2 置换块特征余弦，
                  T3 原位置冻结视觉特征余弦；三组候选集合逐点相同
    图像口径      辅助侧不用图像增强（DITR 的 ImageColorJitter/水平翻转在数据侧关闭），
                  只留 ImageResize + 预训练归一化；T1 训练期不读图像像素
    选模          每轮普通验证（6019 帧、单增强、纯点）全场 mIoU 最佳
    初始化        随机（不加载 p0 最佳、不加载 DITR 图像权重）

用法（服务器）：

    python experiments/image/teacher_relation/train.py \\
        --paths configs/paths.local.json \\
        --config experiments/image/teacher_relation/configs/teacher_50ep.json \\
        --method t3 --gpu 0 --out runs/teacher_relation/t3

    # 续训：同一 --out 加 --resume；新建运行拒绝覆盖已有目录
    # 短跑核对（仍是 50 轮调度，只训练 2 轮后正常收尾）：
    #   ... --method t1 --gpu 1 --out runs/teacher_relation/t1_dry --epochs 2
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch

CLASSES = 16


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--method", required=True, choices=("t1", "t2", "t3"),
                        help="p0 复用已有自训权重，不在这里训练")
    parser.add_argument("--epochs", type=int, help="实际训练到此轮（调度仍按 --plan-epochs）")
    parser.add_argument("--plan-epochs", type=int, help="LR 调度总轮数（默认协议 50）")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--val-interval", type=int, default=1,
                        help="每多少个 epoch 验证并更新 model_best.pth（协议=1）")
    return parser.parse_args()


def absolute_path(path):
    """相对路径以调用者目录为准解析；必须在 os.chdir(ditr_root) 之前调用。"""
    path = Path(path).expanduser()
    return (path if path.is_absolute() else Path.cwd() / path).resolve()


def prepare_output(path, resume):
    path = absolute_path(path)
    if resume:
        if not path.is_dir():
            raise SystemExit(f"--resume 但目录不存在：{path}")
        return path
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"输出目录已存在，拒绝覆盖：{path}（续训请加 --resume）") from None
    return path


def snapshot_parameters(model, limit=4):
    """在优化器更新之前记录「梯度非零」的参数快照。"""
    watched = []
    for name, param in sorted(model.named_parameters(), key=lambda item: item[1].numel()):
        if param.requires_grad and param.grad is not None and bool(param.grad.detach().ne(0).any()):
            watched.append((name, param, param.detach().clone()))
            if len(watched) == limit:
                break
    return watched


def apply_optimizer_step(scaler, optimizer, scheduler):
    """AMP 正常跳步：溢出时跳过本步并降 scale；只有成功更新才推进调度器。"""
    if scaler is None:
        optimizer.step()
        successful, before_scale, after_scale = True, None, None
    else:
        before_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        after_scale = scaler.get_scale()
        successful = before_scale <= after_scale
    if successful:
        scheduler.step()
    return successful, before_scale, after_scale


def check_finite_loss(loss, where):
    if not bool(torch.isfinite(loss.detach())):
        raise RuntimeError(f"非有限 loss：{where}")


def require_effective_updates(updates):
    if updates <= 0:
        raise RuntimeError("训练结束但没有任何有效参数更新（全部被 AMP 跳过），不能标记为完成")


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    import paths as path_lib

    protocol = json.loads(Path(args.config).read_text(encoding="utf-8"))
    paths = path_lib.load(args.paths)
    output = prepare_output(args.out, args.resume)
    path_lib.prepare(paths)                       # 环境变量 + sys.path + chdir(ditr_root)
    if args.epochs:
        protocol = dict(protocol, epochs=int(args.epochs))
    method = args.method

    status_path = output / "status.json"

    def write_status(status, **extra):
        status_path.write_text(json.dumps({"status": status, "method": method, **extra},
                                          ensure_ascii=False, indent=1) + "\n",
                               encoding="utf-8")

    write_status("running", gpu=args.gpu)
    try:
        run(protocol, paths, output, args, method)
    except BaseException as error:
        write_status("failed", error=f"{type(error).__name__}: {error}")
        raise
    write_status("completed")


def run(protocol, paths, output, args, method):
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.utils.env import set_seed
    from pointcept.utils.logger import get_root_logger

    import checkpoint
    import evaluate as evaluation
    import keys
    import model as model_lib
    import pipeline
    import reader
    import record
    import setup
    import teacher as teacher_lib

    data_cfg, point_cfg = setup.load_configs(paths, protocol)
    image_audit = setup.configure_data(data_cfg, protocol, method=method)   # §7 图像口径
    hits = keys.register(data_cfg.data.train)
    images = keys.retain_images(data_cfg.data.train, required=method in ("t2", "t3"))
    augmentation = setup.audit_augmentation(data_cfg, point_cfg, protocol)
    augmentation["data_config"] = paths["config"]
    augmentation["point_config"] = paths["ptv3_config"]
    augmentation["image_aux"] = image_audit

    set_seed(protocol["seed"])
    logger = get_root_logger(log_file=str(output / "train.log"),
                             file_mode="a" if args.resume else "w")
    data_cfg.dump(str(output / "config_data.py"))
    point_cfg.dump(str(output / "config_ptv3.py"))
    logger.info("方法=%s 图像槽=%s 点增强=%s", method, images,
                {key: augmentation["actual"].get(key) for key in augmentation["actual"]
                 if not key.startswith("image")})
    logger.info("图像口径（§7）：辅助侧增强=%s 已移除=%s 保留=%s 归一化=%s",
                image_audit.get("augmentation_applied"), image_audit.get("removed"),
                image_audit.get("kept"), image_audit.get("normalization"))

    resume_path = output / "model/model_resume.pth"
    best_path = output / "model/model_best.pth"
    metrics_path = output / "metrics.jsonl"

    context = mp.get_context("spawn")
    epoch_value = context.Value("q", 0)
    counters = reader.DiscardCounters(context)
    dataset = build_dataset(data_cfg.data.train)
    if not len(dataset):
        raise SystemExit("训练集为空")
    frame_reader = reader.FrameReader(protocol, counters).install(dataset)
    front_slot = reader.camera_slot(dataset.data_list, protocol["teacher"]["camera"])
    paired = pipeline.PairedDataset(dataset, epoch_value, protocol["seed"],
                                    pairing=protocol["pairing"], classes=CLASSES)
    loader = pipeline.build_train_loader(
        torch, protocol, dataset=paired,
        sampler=pipeline.EpochSampler(paired, epoch_value, protocol["seed"]),
        context=context,
        collate_fn=pipeline.PairedCollator(point_collate_fn, protocol["mix_prob"],
                                           protocol["seed"]),
        worker_init_fn=pipeline.initialize_worker)
    if not len(loader):
        raise SystemExit("训练集小于一个 batch")
    logger.info("数据就绪：frames=%d workers=%d batch=%d epochs=%d plan_epochs=%d",
                len(dataset), loader.num_workers, loader.batch_size, protocol["epochs"],
                args.plan_epochs or protocol["plan_epochs"])

    val_dataset = build_dataset(data_cfg.data.test)
    if not len(val_dataset):
        raise SystemExit("验证集为空")
    logger.info("验证集就绪：frames=%d（单增强，纯点）", len(val_dataset))

    model = setup.build_point_model(point_cfg, protocol)     # 随机初始化（同 seed、同顺序）
    criteria, criteria_source = setup.build_criteria(model, point_cfg, data_cfg)
    if getattr(model, "criteria", None) is None:
        model.criteria = criteria
    model_lib.install(model, method)
    model.cuda()
    parameters = sum(value.numel() for value in model.parameters())
    logger.info("学生就绪：随机初始化 method=%s params=%d criteria=%s", method, parameters,
                criteria_source)
    frozen = None
    if method in ("t2", "t3"):
        frozen = teacher_lib.BlockTeacher(protocol, device="cuda")
        logger.info("冻结教师就绪：%s", teacher_lib.describe(protocol))

    plan_epochs = int(args.plan_epochs or protocol["plan_epochs"])
    total_steps = plan_epochs * len(loader)
    optimizer = setup.build_optimizer(point_cfg, protocol, model)
    scheduler = setup.build_scheduler(point_cfg, protocol, optimizer, total_steps)
    enable_amp = setup.amp_enabled(point_cfg, protocol)
    try:
        scaler = torch.amp.GradScaler("cuda") if enable_amp else None
    except AttributeError:                                   # 旧 torch
        scaler = torch.cuda.amp.GradScaler() if enable_amp else None
    clip_grad = point_cfg.get("clip_grad")
    logger.info("优化器就绪：plan_epochs=%d steps=%d max_lr=%s block_lr_ratio=%s amp=%s "
                "groups=%d", plan_epochs, total_steps, protocol["max_lr"],
                protocol["block_lr_ratio"], enable_amp, len(optimizer.param_groups))

    blocks_per_frame = int(protocol["teacher"]["tokens"])
    best = {"epoch": None, "validation": None}

    def validate():
        started = time.perf_counter()
        metrics = evaluation.validation_miou(model, val_dataset, torch.device("cuda"))
        model.train()
        return metrics, time.perf_counter() - started

    def record_epoch(epoch, *, summary, exposure, anchor_exposure, train_seconds,
                     validation=None, val_seconds=None):
        """每轮都写训练指标；只有执行了验证才写验证指标与更新最佳权重。"""
        improved = None
        if validation is not None:
            improved = (best["validation"] is None
                        or validation["miou_pct"] > best["validation"]["miou_pct"])
            if improved:
                best.update(epoch=epoch + 1, validation=validation)
                checkpoint.save_best(best_path, model, treatment=method, protocol=protocol,
                                     epoch=epoch + 1, validation=validation)
                logger.info("新最佳权重：epoch=%d val_mIoU=%.4f -> %s", epoch + 1,
                            validation["miou_pct"], best_path)
            else:
                logger.info("epoch=%d val_mIoU=%.4f（未超过最佳 %.4f）", epoch + 1,
                            validation["miou_pct"], best["validation"]["miou_pct"])
        row = record.epoch_row(
            epoch=epoch + 1, averages=summary, exposure=exposure,
            anchor_exposure=anchor_exposure,
            learning_rates=used_lrs,
            train_seconds=train_seconds, validation=validation, val_seconds=val_seconds,
            improved=improved, best=best, discard_rates=counters.read())
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + chr(10))
        return improved

    start_epoch, next_batch, attempts, updates = 0, 0, 0, 0
    if args.resume:
        if not resume_path.is_file():
            raise SystemExit(f"--resume 但找不到 {resume_path}")
        start_epoch, next_batch, attempts, updates, restored = (
            checkpoint.restore_training_checkpoint(
                resume_path, model, optimizer, scheduler, scaler, treatment=method,
                protocol=protocol))
        on_disk = checkpoint.load_best_metadata(best_path)
        candidates = [item for item in (restored, on_disk)
                      if item and item.get("validation") and item.get("epoch") is not None]
        if candidates:
            best.update(**max(candidates,
                              key=lambda item: (item["validation"]["miou_pct"], item["epoch"])))
        logger.info("续训：epoch=%d next_batch=%d attempts=%d updates=%d 最佳=%s",
                    start_epoch, next_batch, attempts, updates, best["epoch"])

    def save_checkpoint(epoch, batch):
        checkpoint.save_training_checkpoint(
            resume_path, model, optimizer, scheduler, scaler, treatment=method,
            protocol=protocol, epoch=epoch, next_batch=batch, attempts=attempts,
            updates=updates, best=best)

    started = time.perf_counter()
    verified = bool(args.resume and (output / "first_step.json").is_file())
    torch.cuda.reset_peak_memory_stats()
    with (output / "trajectory.jsonl").open("a", encoding="utf-8", buffering=1) as trajectory:
        for epoch in range(start_epoch, protocol["epochs"]):
            epoch_value.value = epoch
            epoch_started = time.perf_counter()
            totals = {"loss": 0.0, "main_loss": 0.0, "relation_loss": 0.0,
                      "relation_weighted": 0.0, "anchors": 0, "pairs": 0,
                      "anchor_ratio": 0.0, "eligible_ratio": 0.0, "target_entropy": 0.0,
                      "candidates_mean": 0.0, "mapping_coverage": 0.0, "points": 0}
            exposure, anchor_exposure = [0] * CLASSES, [0] * CLASSES
            loss_steps = 0
            model.train()
            for batch_index, packed in enumerate(iter(loader)):
                if epoch == start_epoch and batch_index < next_batch:
                    continue
                batch = packed.tensors()
                for key, value in batch.items():
                    if not isinstance(value, torch.Tensor):
                        continue
                    if method == "t1" and key.startswith("image"):
                        continue      # 防御：T1 的数据配置已不含图像；万一出现也不搬上 GPU
                    batch[key] = value.cuda(non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=enable_amp):
                    result = model_lib.training_output(
                        model, batch, teacher=frozen, method=method, loss=protocol["loss"],
                        front_slot=front_slot, blocks_per_frame=blocks_per_frame,
                        classes=CLASSES, min_blocks=int(protocol["pairing"]["min_blocks"]))
                    loss = result["loss"]
                check_finite_loss(loss, f"epoch={epoch} batch={batch_index}")
                if scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                if clip_grad is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

                watched, finite = [], True
                if not verified:
                    grads = [param.grad for param in model.parameters()
                             if param.requires_grad and param.grad is not None]
                    finite = bool(grads) and all(bool(torch.isfinite(grad).all())
                                                 for grad in grads)
                    if finite:
                        watched = snapshot_parameters(model)      # 必须在 step 之前
                if scaler is None and not finite:
                    raise RuntimeError("非有限梯度（无 AMP 时不能安全跳步）")
                used_lrs = [group["lr"] for group in optimizer.param_groups]
                successful, before_scale, after_scale = apply_optimizer_step(
                    scaler, optimizer, scheduler)
                if successful:
                    updates += 1
                attempts += 1

                for key in ("loss", "main_loss", "relation_loss", "relation_weighted"):
                    totals[key] += float(result[key].detach())
                totals["anchors"] += int(result["anchors"])
                totals["pairs"] += int(result["pairs"])
                for key in ("anchor_ratio", "eligible_ratio", "target_entropy",
                            "candidates_mean", "mapping_coverage"):
                    totals[key] += float(result[key])
                exposure = [total + value for total, value
                            in zip(exposure, result["class_exposure"])]
                anchor_exposure = [total + value for total, value
                                   in zip(anchor_exposure, result["anchor_class_exposure"])]
                totals["points"] += int(len(batch["coord"]))
                loss_steps += 1

                if not verified and successful:
                    changed = [name for name, param, before in watched
                               if not torch.equal(param.detach(), before)]
                    if not changed:
                        raise RuntimeError("首次优化器更新没有产生任何参数变化")
                    if method in ("t2", "t3") and float(result["mapping_coverage"]) < 0.999:
                        raise RuntimeError(
                            "点对键映射覆盖率 %.4f < 0.999：Mix3D/offset 下的原始点号映射不成立，"
                            "先核对 README 待核对项 A/B" % float(result["mapping_coverage"]))
                    audit = pipeline.inspect(batch)
                    audit.update({
                        "status": "passed", "method": method, "epoch": epoch,
                        "batch": batch_index, "loss": float(loss.detach()),
                        "main_loss": float(result["main_loss"].detach()),
                        "relation_loss": float(result["relation_loss"].detach()),
                        "relation_weighted": float(result["relation_weighted"].detach()),
                        "anchors": int(result["anchors"]),
                        "pairs": int(result["pairs"]),
                        "anchor_ratio": float(result["anchor_ratio"]),
                        "eligible_ratio": float(result["eligible_ratio"]),
                        "target_entropy": float(result["target_entropy"]),
                        "mapping_coverage": float(result["mapping_coverage"]),
                        "class_exposure": record.class_exposure(result["class_exposure"]),
                        "attempts": attempts, "optimizer_updates": updates,
                        "initialization": "random（完整 PTv3 原生点学生）",
                        "parameters": parameters,
                        "amp": scaler is not None, "updated_parameters": changed,
                        "front_camera_slot": front_slot,
                        "teacher": teacher_lib.describe(protocol) if frozen else None,
                        "key_registration": hits, "image_pipeline": images,
                        "image_aux": image_audit,
                        "augmentation": augmentation, "criteria": criteria_source,
                        "feature_dims": model_lib.FEATURE_DIMS,
                        "transform_audit": keys.audit(data_cfg.data.train),
                    })
                    (output / "first_step.json").write_text(
                        json.dumps(audit, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
                    verified = True
                    logger.info("首步核对通过：loss=%g main=%g relation=%g anchors=%d "
                                "mapping=%.4f 更新参数=%s", float(loss.detach()),
                                float(result["main_loss"]), float(result["relation_loss"]),
                                int(result["anchors"]), float(result["mapping_coverage"]),
                                changed)
                    save_checkpoint(epoch, batch_index + 1)
                elif not verified and not successful:
                    logger.info("AMP 跳步：attempt=%d loss=%g scale=%g -> %g", attempts,
                                float(loss.detach()), before_scale, after_scale)

                if attempts % 20 == 0 or batch_index + 1 == len(loader):
                    trajectory.write(json.dumps({
                        "epoch": epoch + 1, "batch": batch_index + 1, "attempts": attempts,
                        "updates": updates, "loss": float(loss.detach()),
                        "main_loss": float(result["main_loss"].detach()),
                        "relation_loss": float(result["relation_loss"].detach()),
                        "anchors": int(result["anchors"]), "pairs": int(result["pairs"]),
                        "points": int(len(batch["coord"])),
                        "wall_seconds": time.perf_counter() - started,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                    }, ensure_ascii=False) + "\n")
                    logger.info("epoch %d/%d batch %d/%d attempts=%d updates=%d loss=%.6f "
                                "main=%.6f relation=%.6f anchors=%d", epoch + 1,
                                protocol["epochs"], batch_index + 1, len(loader), attempts,
                                updates, float(loss.detach()),
                                float(result["main_loss"]), float(result["relation_loss"]),
                                int(result["anchors"]))

            steps = max(loss_steps, 1)
            epoch_summary = {key: value / steps for key, value in totals.items()
                             if key not in ("anchors", "pairs", "points")}
            epoch_summary["anchors"] = totals["anchors"] / steps
            epoch_summary["pairs"] = totals["pairs"] / steps
            epoch_summary["mean_train_loss"] = totals["loss"] / steps
            train_seconds = time.perf_counter() - epoch_started
            validation = val_seconds = None
            if args.val_interval and (epoch + 1) % args.val_interval == 0:
                validation, val_seconds = validate()
            record_epoch(epoch, summary=epoch_summary, exposure=exposure,
                         anchor_exposure=anchor_exposure, train_seconds=train_seconds,
                         validation=validation, val_seconds=val_seconds)
            save_checkpoint(epoch + 1, 0)
            logger.info("epoch %d 完成：loss=%.6f relation=%.6f anchors=%.1f val=%s 已保存 %s",
                        epoch + 1, epoch_summary["mean_train_loss"],
                        epoch_summary["relation_loss"], epoch_summary["anchors"],
                        None if validation is None else round(validation["miou_pct"], 4),
                        resume_path)

    require_effective_updates(updates)
    if best["validation"] is None:
        raise RuntimeError("训练结束但没有产生任何验证结果，不能标记完成（也未删除恢复权重）")
    on_disk = checkpoint.load_best_metadata(best_path)
    if not on_disk or on_disk.get("epoch") != best["epoch"]:
        raise RuntimeError(f"最佳权重文件缺失或记录不一致：{best_path}；保留恢复权重，不标记完成")
    summary = record.run_summary(
        method=method, protocol=protocol, plan_epochs=plan_epochs, attempts=attempts,
        updates=updates, parameters=parameters, wall_seconds=time.perf_counter() - started,
        best=best, best_checkpoint=best_path, criteria=criteria_source,
        augmentation=augmentation, image_audit=image_audit,
        teacher=teacher_lib.describe(protocol) if frozen else None,
        front_slot=front_slot, key_registration=hits, image_pipeline=images,
        discard_rates=counters.read(),
        paths={"config": paths["config"], "ptv3_config": paths["ptv3_config"],
               "data_root": paths["data_root"], "ditr_root": paths["ditr_root"]})
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1)
                                         + "\n", encoding="utf-8")
    if resume_path.is_file():
        resume_path.unlink()
        logger.info("已删除本次恢复权重：%s", resume_path)
    logger.info("训练完成：attempts=%d updates=%d best_epoch=%s val_mIoU=%.4f", attempts,
                updates, best["epoch"], best["validation"]["miou_pct"])


if __name__ == "__main__":
    main()
