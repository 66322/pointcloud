"""P1 纯点局部结构残差 —— 真实训练入口（nuScenes 纯激光 + PTv3/DITR 点骨干）。

协议（12 月 `REDESIGN-P1-LOCAL-STRUCTURE`，基础配置 `phase5_autonomous_training.json`）：

    epochs        10（stage 覆盖基础配置的 2）
    batch_size    6      seed 20261101
    max_lr        0.002  block_lr_ratio 0.1（img_enc|block 参数组 lr×0.1）
    workers/prefetch  16 / 2
    组别          b9_fresh_lidar（对照，随机初始化）
                  ptv3_redesign_pointwise（DITR 权重 + pointwise 局部结构残差）
                  ptv3_redesign_lss（DITR 权重 + 帧内体素中心化局部结构残差）
    评测          clean（纯点模型对相机条件不敏感，其余条件不适用）
    验证集        6019 帧

用法（服务器）：

    python experiments/point/local_structure_residual/train.py \\
        --paths configs/paths.local.json \\
        --config experiments/point/local_structure_residual/configs/local_structure_10ep.json \\
        --method ptv3_redesign_lss --gpu 0 --out runs/p1_lss
    # 续训：同一 --out 加 --resume；新建运行拒绝覆盖已有目录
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
    parser.add_argument("--paths", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--method", choices=("b9_fresh_lidar", "ptv3_redesign_pointwise",
                                             "ptv3_redesign_lss"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--val-interval", type=int, default=1,
                        help="每多少个 epoch 验证并更新 model_best.pth（默认 1）")
    parser.add_argument("--plan-epochs", type=int,
                        help="学习率计划长度（默认=实际训练 epochs；允许 50 轮计划只跑前 10 轮）")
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
    """在优化器更新之前记录"梯度非零"的参数快照。"""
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

    protocol = json.loads(Path(args.config).read_text(encoding="utf-8"))
    paths = json.loads(Path(args.paths).read_text(encoding="utf-8"))
    for key in ("config", "weight", "data_root", "ditr_root", "hf_cache"):
        if key in paths and isinstance(paths[key], str) and paths[key]:
            paths[key] = str(Path(paths[key]).resolve())
    if "ditr_root" not in paths:
        raise SystemExit("paths 缺少 ditr_root（DITR 源码目录）")
    output = prepare_output(args.out, args.resume)
    if paths.get("hf_cache"):
        os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    # 导入 pointcept 之前接入上游源码目录，并保留作者相对路径行为
    sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])
    method = args.method or protocol["method"]
    if args.epochs:
        protocol = dict(protocol, epochs=args.epochs)
    status_path = output / "status.json"

    def write_status(status, **extra):
        status_path.write_text(json.dumps({"status": status, **extra}, ensure_ascii=False,
                                          indent=1) + "\n", encoding="utf-8")

    write_status("running", gpu=args.gpu, method=method)
    try:
        run(protocol, paths, output, args, method)
    except BaseException as error:
        write_status("failed", error=f"{type(error).__name__}: {error}", method=method)
        raise
    write_status("completed", method=method)


def run(protocol, paths, output, args, method):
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
    pipeline.configure_point_only(cfg.data.train)
    pipeline.configure_point_only(cfg.data.test, test_mode=True)
    cfg.data.test.test_cfg.aug_transform = [[]]
    cfg = default_setup(cfg)
    set_seed(protocol["seed"])
    logger = get_root_logger(log_file=str(output / "train.log"),
                             file_mode="a" if args.resume else "w")
    cfg.dump(str(output / "config.py"))
    resume_path = output / "model/model_resume.pth"
    best_path = output / "model/model_best.pth"
    metrics_path = output / "metrics.jsonl"

    context = mp.get_context("spawn")
    epoch_value = context.Value("q", 0)
    dataset = build_dataset(cfg.data.train)
    if not len(dataset):
        raise SystemExit("训练集为空")
    paired = pipeline.PairedDataset(dataset, epoch_value, protocol["seed"])
    loader = pipeline.build_train_loader(
        torch, protocol, dataset=paired,
        sampler=pipeline.EpochSampler(paired, epoch_value, protocol["seed"]),
        context=context,
        collate_fn=pipeline.PairedCollator(point_collate_fn, cfg.mix_prob, protocol["seed"]),
        worker_init_fn=pipeline.initialize_worker)
    if not len(loader):
        raise SystemExit("训练集小于一个 batch")
    logger.info("数据就绪：frames=%d workers=%d batch=%d epochs=%d 纯点=%s",
                len(dataset), loader.num_workers, loader.batch_size, protocol["epochs"],
                not cfg.data.train.get("with_images", True))

    val_dataset = build_dataset(cfg.data.test)
    logger.info("验证集就绪：frames=%d（纯点 clean）", len(val_dataset))
    import importlib
    api = importlib.import_module("pointcept.models.point_transformer_v3.point_transformer_v3m1_image")
    with setup.checkpoint_only_dino_init(timm):
        model = build_model(cfg.model)
    if cfg.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    # 9c08646：PURE_DETAIL_METHODS(含 LSS) ⊂ FRESH_POINT_METHODS -> 三组都随机初始化
    random_initialization = method in real_model.FRESH_POINT_METHODS
    if random_initialization:
        logger.info("随机初始化点骨干（%s，seed=%d），不加载任何预训练权重", method, protocol["seed"])
    else:
        logger.info("严格加载 DITR 完整权重后丢弃图像分支：%s", paths["weight"])
        real_model.load_full_state(model, paths["weight"])
    real_model.install(model, api, method)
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
                checkpoint.save_best(best_path, model, treatment=method,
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
            resume_path, model, optimizer, scheduler, scaler, treatment=method, protocol=protocol)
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

                watched, finite = [], True
                if not verified:
                    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
                    finite = bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
                    if finite:
                        watched = snapshot_parameters(model)     # 必须在 step 之前
                if scaler is None and not finite:
                    raise RuntimeError("非有限梯度（无 AMP 时不能安全跳步）")
                successful, before_scale, after_scale = apply_optimizer_step(scaler, optimizer, scheduler)
                if successful:
                    updates += 1
                attempts += 1
                loss_total += float(loss.detach())
                loss_steps += 1

                if not verified and successful:
                    changed = [name for name, param, before in watched
                               if not torch.equal(param.detach(), before)]
                    if not changed:
                        raise RuntimeError("首次优化器更新没有产生任何参数变化")
                    (output / "first_step.json").write_text(json.dumps({
                        "status": "passed", "method": method, "epoch": epoch,
                        "batch": batch_index, "loss": float(loss.detach()),
                        "attempts": attempts, "optimizer_updates": updates,
                        "random_initialization": random_initialization,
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
    summary = {"status": "completed", "method": method, "epochs": protocol["epochs"],
               "attempts": attempts, "updates": updates,
               "initialization": ("random" if random_initialization
                                  else f"strict_load:{Path(paths['weight']).name}"),
               "wall_seconds": time.perf_counter() - started,
               "best_epoch": best["epoch"], "best_validation": best["validation"],
               "best_checkpoint": str(best_path), "resume_checkpoint": str(resume_path),
               "protocol": protocol}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8")
    if resume_path.is_file():
        resume_path.unlink()
        logger.info("已删除本次恢复权重：%s", resume_path)
    logger.info("训练完成：attempts=%d updates=%d best_epoch=%s val_mIoU=%.4f",
                attempts, updates, best["epoch"], best["validation"]["miou_pct"])


if __name__ == "__main__":
    main()
