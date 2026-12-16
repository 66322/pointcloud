"""F0 无效视觉特征隔离 —— 真实训练入口（nuScenes + DITR + PTv3 骨干）。

协议（12 月 `REDESIGN-F0-ISOLATED`）：epochs 6 / batch 6 / seed 20261101 / max_lr 0.0002 /
block_lr_ratio 0.1 / workers 16 / prefetch 2 / training_condition random_one /
treatments valid_both（对照）与 valid_isolated（候选）/ 评测 clean、only_front、none、6019 帧。

用法（服务器）：

    python experiments/invalid_visual_feature_isolation/train.py \\
        --paths configs/paths.local.json \\
        --config experiments/invalid_visual_feature_isolation/configs/f0_6ep.json \\
        --treatment valid_isolated --gpu 0 --out runs/f0_valid_isolated
    # 续训：同一 --out 加 --resume；新建运行会拒绝覆盖已有目录

产物：model/model_resume.pth（模型+优化器+调度器+AMP+进度+RNG）、trajectory.jsonl、train.log、
config.py、first_step.json（首步数值检查）、summary.json、status.json。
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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True, help="paths.json（config/weight/data_root/ditr_root）")
    parser.add_argument("--config", required=True, help="本实验协议 JSON")
    parser.add_argument("--out", required=True)
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--treatment", choices=("valid_both", "valid_isolated"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", action="store_true", help="从本 run 自己的 model_resume.pth 续训")
    parser.add_argument("--val-interval", type=int, default=1,
                        help="每多少个 epoch 做一次验证并更新 model_best.pth（默认 1）")
    parser.add_argument("--plan-epochs", type=int,
                        help="学习率计划长度（默认=实际训练 epochs；允许 50 轮计划只跑前 10 轮）")
    return parser.parse_args()


def prepare_output(path, resume):
    """新运行不得覆盖已有目录；只有 --resume 才复用原目录（原版 fresh_dir 语义）。"""
    path = Path(path).resolve()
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
    """在优化器更新**之前**记录"梯度非零"的参数快照（用于首步更新校验）。"""
    watched = []
    for name, param in sorted(model.named_parameters(), key=lambda item: item[1].numel()):
        if param.requires_grad and param.grad is not None and bool(param.grad.detach().ne(0).any()):
            watched.append((name, param, param.detach().clone()))
            if len(watched) == limit:
                break
    return watched


def apply_optimizer_step(scaler, optimizer, scheduler):
    """AMP 正常跳步：溢出时 scaler 跳过本步并降 scale，不抛异常；只有成功更新才推进调度器。"""
    if scaler is None:
        optimizer.step()
        successful = True
        before_scale = after_scale = None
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
    """每步都检查 loss 有限（标量判断，代价可忽略；全模型梯度扫描仍只在首步做）。"""
    if not bool(torch.isfinite(loss.detach())):
        raise RuntimeError(f"非有限 loss：{where}")


def require_effective_updates(updates):
    """训练结束时至少要发生过一次有效参数更新，否则不能标记完成。"""
    if updates <= 0:
        raise RuntimeError("训练结束但没有任何有效参数更新（全部被 AMP 跳过），不能标记为完成")


def build_train_loader(protocol, *, dataset, sampler, context, collate_fn, worker_init_fn):
    """与原版 build_train_loader 一致：独立 Generator、spawn context、持久 worker。"""
    kwargs = dict(dataset=dataset, sampler=sampler, collate_fn=collate_fn,
                  batch_size=protocol["batch_size"], num_workers=protocol["workers"],
                  drop_last=True, pin_memory=True,
                  generator=torch.Generator().manual_seed(protocol["seed"] + 503))
    if protocol["workers"]:
        kwargs.update(multiprocessing_context=context, persistent_workers=True,
                      prefetch_factor=protocol["prefetch_factor"], worker_init_fn=worker_init_fn)
    return torch.utils.data.DataLoader(**kwargs)


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol = json.loads(Path(args.config).read_text(encoding="utf-8"))
    paths = {key: value for key, value in
             json.loads(Path(args.paths).read_text(encoding="utf-8")).items()}
    # 记录绝对路径后切换到作者源码目录：原实现依赖相对路径行为（DITR 内部相对引用）
    for key in ("config", "weight", "data_root", "ditr_root", "hf_cache"):
        if key in paths and isinstance(paths[key], str) and paths[key]:
            paths[key] = str(Path(paths[key]).resolve())
    if "ditr_root" not in paths:
        raise SystemExit("paths 缺少 ditr_root（DITR 源码目录）")
    # 先解析输出路径（相对路径以调用者的当前目录为准），再切换工作目录，
    # 否则 --out 会被解析到 DITR 源码目录里。
    output = prepare_output(args.out, args.resume)
    if paths.get("hf_cache"):
        os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])

    treatment = args.treatment or protocol["treatment"]
    if args.epochs:
        protocol = dict(protocol, epochs=args.epochs)

    status_path = output / "status.json"

    def write_status(status, **extra):
        status_path.write_text(json.dumps({"status": status, **extra}, ensure_ascii=False,
                                          indent=1) + "\n", encoding="utf-8")

    write_status("running", gpu=args.gpu, treatment=treatment)
    try:
        run(protocol, paths, output, args, treatment)
    except BaseException as error:
        write_status("failed", error=f"{type(error).__name__}: {error}", treatment=treatment)
        raise
    write_status("completed", treatment=treatment)


def run(protocol, paths, output, args, treatment):
    import timm
    from pointcept.engines.defaults import default_setup
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.utils.env import set_seed
    from pointcept.utils.logger import get_root_logger

    import checkpoint
    import evaluate as evaluation
    import pipeline
    import real_model
    import setup

    cfg = setup.build_config(paths, protocol, output)
    cfg.data.test.test_cfg.aug_transform = [[]]      # 验证用恒等增强（非 TTA）
    cfg = default_setup(cfg)
    set_seed(protocol["seed"])
    logger = get_root_logger(log_file=str(output / "train.log"), file_mode="a" if args.resume else "w")
    cfg.dump(str(output / "config.py"))
    resume_path = output / "model/model_resume.pth"
    best_path = output / "model/model_best.pth"
    metrics_path = output / "metrics.jsonl"

    context = mp.get_context("spawn")
    epoch_value = context.Value("q", 0)
    dataset = build_dataset(cfg.data.train)
    if not len(dataset):
        raise SystemExit("训练集为空")
    dataset.get_data = pipeline.NamedCameraReader(
        dataset, dataset.get_data, protocol["training_condition"], epoch_value)
    paired = pipeline.PairedDataset(dataset, epoch_value, protocol["seed"])
    loader = build_train_loader(
        protocol, dataset=paired,
        sampler=pipeline.EpochSampler(paired, epoch_value, protocol["seed"]),
        context=context, collate_fn=pipeline.PairedCollator(point_collate_fn, cfg.mix_prob,
                                                            protocol["seed"]),
        worker_init_fn=pipeline.initialize_worker)
    if not len(loader):
        raise SystemExit("训练集小于一个 batch")
    logger.info("数据就绪：frames=%d workers=%d batch=%d epochs=%d condition=%s spawn=%s",
                len(dataset), loader.num_workers, loader.batch_size, protocol["epochs"],
                protocol["training_condition"],
                loader.multiprocessing_context.get_start_method()
                if loader.multiprocessing_context else None)

    val_dataset = build_dataset(cfg.data.test)
    logger.info("验证集就绪：frames=%d（clean，恒等增强）", len(val_dataset))
    with setup.checkpoint_only_dino_init(timm):
        model = build_model(cfg.model)
    if cfg.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    pipeline.load_full_state(model, paths["weight"])
    image_module = __import__("pointcept.models.point_transformer_v3.point_transformer_v3m1_image",
                              fromlist=["x"])
    real_model.install(model, image_module, treatment)
    image_module.assign_image_feat = pipeline.ValidityAssignment(image_module.assign_image_feat,
                                                                 treatment)
    pipeline.install_forward(model.backbone, image_module, treatment)
    pipeline.freeze_dino(model.backbone)
    model.cuda()

    plan_epochs = args.plan_epochs or protocol["epochs"]
    total_steps = plan_epochs * len(loader)
    cfg.scheduler.total_steps = total_steps
    optimizer = setup.build_training_optimizer(cfg, model)
    scheduler = setup.build_training_scheduler(cfg.scheduler, optimizer)
    scaler = torch.amp.GradScaler("cuda") if cfg.enable_amp else None
    logger.info("优化器就绪：plan_epochs=%d steps=%d max_lr=%s block_lr_ratio=%s amp=%s",
                plan_epochs, total_steps, protocol["max_lr"], protocol["block_lr_ratio"],
                cfg.enable_amp)

    best = {"epoch": None, "validation": None}

    def validate():
        """做一次验证并返回 (指标, 验证耗时)；是否更新最佳权重由 record_epoch 决定。"""
        started = time.perf_counter()
        metrics = evaluation.validation_miou(model, val_dataset, torch.device("cuda"))
        model.train()
        return metrics, time.perf_counter() - started

    def record_epoch(epoch, *, mean_loss, learning_rates, train_seconds,
                     validation=None, val_seconds=None):
        """每轮都写训练指标；只有执行了验证才写验证指标与更新最佳权重。"""
        improved = None
        if validation is not None:
            improved = (best["validation"] is None
                        or validation["miou_pct"] > best["validation"]["miou_pct"])
            if improved:
                best.update(epoch=epoch + 1, validation=validation)
                checkpoint.save_best(best_path, model, treatment=treatment,
                                     protocol=protocol, epoch=epoch + 1, validation=validation)
                logger.info("新最佳权重：epoch=%d val_mIoU=%.4f -> %s", epoch + 1,
                            validation["miou_pct"], best_path)
            else:
                logger.info("epoch=%d val_mIoU=%.4f（未超过最佳 %.4f）", epoch + 1,
                            validation["miou_pct"], best["validation"]["miou_pct"])
        row = {"epoch": epoch + 1, "mean_train_loss": mean_loss,
               "learning_rates": learning_rates, "train_seconds": train_seconds,
               "validated": validation is not None, "val_seconds": val_seconds,
               "val_miou": None, "val_macc": None, "val_oa": None, "val_frames": None,
               "per_class_iou": None, "improved": improved,
               "best_epoch": best["epoch"],
               "best_val_miou": None if best["validation"] is None else best["validation"]["miou_pct"]}
        if validation is not None:
            row.update(val_miou=validation["miou_pct"], val_macc=validation["macc_pct"],
                       val_oa=validation["oa_pct"], val_frames=validation.get("frames"),
                       per_class_iou=validation.get("per_class"))
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + chr(10))
        return improved

    start_epoch, next_batch, attempts, updates = 0, 0, 0, 0
    if args.resume:
        if not resume_path.is_file():
            raise SystemExit(f"--resume 但找不到 {resume_path}")
        start_epoch, next_batch, attempts, updates, restored_best = checkpoint.restore_training_checkpoint(
            resume_path, model, optimizer, scheduler, scaler,
            treatment=treatment, protocol=protocol)
        on_disk = checkpoint.load_best_metadata(best_path)
        candidates = [item for item in (restored_best, on_disk)
                      if item and item.get("validation") and item.get("epoch") is not None]
        if candidates:
            best.update(**max(candidates,
                              key=lambda item: (item["validation"]["miou_pct"], item["epoch"])))
        logger.info("续训：epoch=%d next_batch=%d attempts=%d updates=%d 最佳=%s(%.4f)",
                    start_epoch, next_batch, attempts, updates, best["epoch"],
                    best["validation"]["miou_pct"] if best["validation"] else float("nan"))

    def save_checkpoint(epoch, batch):
        checkpoint.save_training_checkpoint(
            resume_path, model, optimizer, scheduler, scaler, treatment=treatment,
            protocol=protocol, epoch=epoch, next_batch=batch, attempts=attempts,
            updates=updates, best=best)

    started = time.perf_counter()
    verified = bool(args.resume and (output / "first_step.json").is_file())
    torch.cuda.reset_peak_memory_stats()
    with (output / "trajectory.jsonl").open("a", encoding="utf-8", buffering=1) as trajectory:
        for epoch in range(start_epoch, protocol["epochs"]):
            epoch_value.value = epoch
            epoch_started = time.perf_counter()
            loss_total, loss_steps = 0.0, 0
            model.train()
            for batch_index, packed in enumerate(iter(loader)):
                if epoch == start_epoch and batch_index < next_batch:
                    continue
                batch = packed.tensors()
                for key, value in batch.items():
                    if isinstance(value, torch.Tensor):
                        batch[key] = value.cuda(non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=cfg.enable_amp):
                    result = model(batch)
                    loss = result["loss"]
                check_finite_loss(loss, f"epoch={epoch} batch={batch_index}")
                if scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                if cfg.clip_grad is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)

                # 首步检查只在未验证时进行：快照必须在优化器更新**之前**（原版顺序）
                watched, finite = [], True
                if not verified:
                    finite = bool(torch.isfinite(loss.detach())) and all(
                        bool(torch.isfinite(p.grad).all()) for p in model.parameters()
                        if p.requires_grad and p.grad is not None)
                    if finite:
                        watched = snapshot_parameters(model)   # 必须在 step 之前
                    encoder = model.backbone.img_enc
                    if encoder.training or any(p.grad is not None for p in encoder.parameters()):
                        raise RuntimeError("冻结的视觉编码器被训练或产生了梯度")

                if scaler is None and not finite:
                    raise RuntimeError("非有限梯度（无 AMP 时不能安全跳步）")
                successful, before_scale, after_scale = apply_optimizer_step(scaler, optimizer, scheduler)
                if successful:
                    updates += 1
                attempts += 1
                loss_total += float(loss.detach())
                loss_steps += 1

                if not verified and successful:
                    changed = [n for n, p, before in watched if not torch.equal(p.detach(), before)]
                    if not changed:
                        raise RuntimeError("首次优化器更新没有产生任何参数变化")
                    (output / "first_step.json").write_text(json.dumps({
                        "status": "passed", "treatment": treatment, "epoch": epoch,
                        "batch": batch_index, "loss": float(loss.detach()),
                        "attempts": attempts, "optimizer_updates": updates,
                        "amp": scaler is not None, "updated_parameters": changed,
                        "points": int(len(batch["coord"])),
                    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
                    verified = True
                    logger.info("首步验证通过：loss=%g 更新参数=%s", float(loss.detach()), changed)
                    save_checkpoint(epoch, batch_index + 1)
                elif not verified and not successful:
                    logger.info("AMP 跳步：attempt=%d loss=%g scale=%g -> %g",
                                attempts, float(loss.detach()), before_scale, after_scale)

                if attempts % 20 == 0 or batch_index + 1 == len(loader):
                    elapsed = time.perf_counter() - started
                    trajectory.write(json.dumps({
                        "epoch": epoch + 1, "batch": batch_index + 1, "attempts": attempts,
                        "updates": updates, "loss": float(loss.detach()),
                        "points": int(len(batch["coord"])), "wall_seconds": elapsed,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                    }, ensure_ascii=False) + "\n")
                    logger.info("epoch %d/%d batch %d/%d attempts=%d updates=%d loss=%.6f",
                                epoch + 1, protocol["epochs"], batch_index + 1, len(loader),
                                attempts, updates, float(loss.detach()))
            mean_loss = loss_total / max(loss_steps, 1)
            learning_rates = [group["lr"] for group in optimizer.param_groups]
            train_seconds = time.perf_counter() - epoch_started
            validation = val_seconds = None
            if args.val_interval and (epoch + 1) % args.val_interval == 0:
                validation, val_seconds = validate()
            record_epoch(epoch, mean_loss=mean_loss, learning_rates=learning_rates,
                         train_seconds=train_seconds, validation=validation,
                         val_seconds=val_seconds)
            save_checkpoint(epoch + 1, 0)
            logger.info("epoch %d 完成：mean_loss=%.6f lr=%s 已保存 %s",
                        epoch + 1, mean_loss, [round(v, 8) for v in learning_rates], resume_path)

    require_effective_updates(updates)
    if best["validation"] is None:
        raise RuntimeError("训练结束但没有产生任何验证结果，不能标记完成（也未删除恢复权重）")
    on_disk = checkpoint.load_best_metadata(best_path)
    if not on_disk or on_disk.get("epoch") != best["epoch"]:
        raise RuntimeError(f"最佳权重文件缺失或记录不一致：{best_path} -> {on_disk}；"
                           "保留恢复权重，不标记完成")
    summary = {"status": "completed", "treatment": treatment, "epochs": protocol["epochs"],
               "attempts": attempts, "updates": updates,
               "wall_seconds": time.perf_counter() - started,
               "best_epoch": best["epoch"], "best_validation": best["validation"],
               "best_checkpoint": str(best_path), "resume_checkpoint": str(resume_path),
               "protocol": protocol}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
    # 正常完成：最佳权重与记录已落盘，恢复权重不再需要（规则 §4）
    if resume_path.is_file():
        resume_path.unlink()
        logger.info("已删除本次恢复权重：%s", resume_path)
    logger.info("训练完成：attempts=%d updates=%d best_epoch=%s val_mIoU=%.4f",
                attempts, updates, best["epoch"], best["validation"]["miou_pct"])


if __name__ == "__main__":
    main()
