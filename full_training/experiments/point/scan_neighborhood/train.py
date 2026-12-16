"""扫描稀疏与三维近邻（`scan_neighborhood`）—— 四格真实训练入口。

骨架复制自 `experiments/point/_ptv3_base/train.py`（数据/增强/优化器/OneCycleLR/AMP/每轮验证/选模/
断点/记录全部沿用底座），只改三处：

1. **数据侧接线**：`register_scan_keys` 把 `scan_raw_xyz` / `scan_raw_index` 登记进 train/val 变换链的
   `GridSample`/`Collect` keys，`RawScanFields` 包装 `dataset.get_data` 在三维增强前挂原始传感器坐标；
2. **邻接**：`ScanDataset` 在网格采样之后、Mix3D 之前按帧建邻接；`ScanCollator` 在 collate 时把局部
   邻居号加上批内起始偏移（训练期因此不需要 Mix3D 之后推断帧号）；
3. **模型**：`build_model` 之后 `install_scan` 在首个池化（`backbone.enc.enc1.down`）前插入四格之一；
   每轮验证用本目录 `evaluate.validation_miou`（它会把邻居表注入普通验证批）。

协议（docs/EXPERIMENT_PROPOSALS.md §2.1/§2.2、configs/scan_50ep.json）：

    模型 / 数据   官方 PTv3 base 配置（paths.ptv3_config）+ 32 维首阶段编码后的邻域残差
    初始化        随机，不加载任何权重（也不加载 P0 权重）
    周期          50 轮完整训练；第 2/6/10/20/50 轮只是观察点，**不允许提前结束**
    batch / seed  单卡全局 12 / 28024989
    优化          AdamW wd 0.005，CE + Lovász 各 1（模型自带 criteria）；新增层 LR 0.002
    LR            OneCycleLR 以 50 轮总步数构建：pct_start 0.04、div 10、final 100；AMP 开
    验证          每轮普通验证（官方 data.val 采样口径），按全场 mIoU 选最佳 → model/model_best.pth

用法（服务器，仓库根目录）：

    python experiments/point/scan_neighborhood/train.py --paths configs/paths.local.json \\
        --config experiments/point/scan_neighborhood/configs/scan_50ep.json \\
        --method e0 --gpu 0 --out runs/scan_neighborhood_e0_r01
    # 续训：同一 --out 加 --resume（方法与协议都必须一致）
    # CPU 结构自检（不需要数据/GPU，不代替真实训练）：
    python -m experiments.point.scan_neighborhood.train --self-check
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ptv3_base"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(HERE))

import torch

import evaluate as evaluation
import model as scan
import paths as pathmod
import record

PROTOCOL_CONFIG = HERE / "configs" / "scan_50ep.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-check", action="store_true",
                        help="CPU 结构自检（协议 + 四格登记；不代替真实训练）")
    parser.add_argument("--paths", help="paths.local.json（ditr_root/data_root/ptv3_config/hf_cache）")
    parser.add_argument("--config", default=str(PROTOCOL_CONFIG), help="本实验协议 JSON")
    parser.add_argument("--method", choices=scan.METHODS,
                        help="四格之一：e0/e1（欧氏邻接，常规残差/分路）、s0/s1（方向角距邻接）")
    parser.add_argument("--out", help="训练输出目录（新建运行拒绝覆盖已有目录）")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--epochs", type=int,
                        help="实际训练轮数（协议 50；默认禁止短训，须配合 --plan-epochs 人工提前观察）")
    parser.add_argument("--plan-epochs", type=int, default=0,
                        help="学习率计划轮数（0=与实际轮数相同；50 轮计划只跑前几轮时显式给出）")
    parser.add_argument("--resume", action="store_true", help="从本 run 自己的 model_resume.pth 续训")
    args = parser.parse_args()
    if not args.self_check:
        for name in ("paths", "out", "method"):
            if not getattr(args, name):
                parser.error(f"--{name} 是真实训练的必填参数")
    return args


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


def main():
    args = parse_args()
    if args.self_check:
        self_check()
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol_json)
    spec = scan.method_spec(protocol_json, args.method)
    if args.epochs and args.epochs != values["epochs"]:
        if not args.plan_epochs:
            raise SystemExit("提前结束默认禁止（AGENTS §3、方案 §10.2）。"
                             "只允许“50 轮计划但人工提前观察”，须显式给 --plan-epochs，"
                             "例如 --epochs 10 --plan-epochs 50；该成绩不得用于排名或筛选。")
        values = dict(values, epochs=args.epochs)
    plan_epochs = args.plan_epochs or values["epochs"]
    if plan_epochs < values["epochs"]:
        raise SystemExit(f"--plan-epochs {plan_epochs} 小于实际训练轮数 {values['epochs']}，"
                         "OneCycleLR 会在训练结束前耗尽计划步数")

    paths = pathmod.load(args.paths)
    output = pathmod.prepare_output(args.out, args.resume)
    if paths.get("hf_cache"):
        os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    # 导入 pointcept 之前接入上游源码目录，并保留作者相对路径行为（输出路径已先解析成绝对路径）
    sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])

    status_path = output / "status.json"
    treatment = scan.treatment_for(args.method)

    def write_status(status, **extra):
        record.write_json(status_path, {"status": status, "treatment": treatment, **extra})

    write_status("running", gpu=args.gpu, method=args.method, epochs=values["epochs"],
                 plan_epochs=plan_epochs)
    try:
        run(protocol_json, values, plan_epochs, paths, output, args, spec, treatment)
    except BaseException as error:
        write_status("failed", error=f"{type(error).__name__}: {error}")
        raise
    write_status("completed")


def run(protocol_json, values, plan_epochs, paths, output, args, spec, treatment):
    from pointcept.engines.defaults import default_setup
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.utils.env import set_seed
    from pointcept.utils.logger import get_root_logger
    import pointcept.models.point_transformer_v3.point_transformer_v3m1_base as api

    import checkpoint
    import pipeline
    import setup

    cfg = setup.build_config(paths, values, output)
    # 数据侧接线：把原始坐标/点号登记进 train/val 的 GridSample/Collect keys（只改 keys 元组）
    train_keys = scan.register_scan_keys(cfg.data.train)
    val_keys = scan.register_scan_keys(cfg.data.val)
    cfg = default_setup(cfg)
    set_seed(values["seed"])
    logger = get_root_logger(log_file=str(output / "train.log"),
                             file_mode="a" if args.resume else "w")
    cfg.dump(str(output / "config.py"))
    logger.info("模型配置：%s（%s）", paths["ptv3_config"], paths["ptv3_config_source"])
    logger.info("协议：method=%s epochs=%d plan_epochs=%d batch=%d seed=%d lr=%g/%g wd=%g "
                "mix_prob=%g amp=%s", args.method, values["epochs"], plan_epochs,
                values["batch_size"], values["seed"], values["max_lr"], values["block_lr"],
                values["weight_decay"], values["mix_prob"], cfg.enable_amp)
    logger.info("邻接：方式=%s 规则=%s（同帧、排除自身、原始传感器坐标）",
                spec["adjacency"], spec["rules"])
    logger.info("数据侧 keys 登记：train=%s val=%s", train_keys, val_keys)
    logger.info("随机初始化：不加载任何权重（initialization=random）")

    resume_path = output / "model/model_resume.pth"
    best_path = output / "model/model_best.pth"
    epochs_csv = output / "epochs.csv"
    trajectory_path = output / "trajectory.jsonl"
    scene_path = output / "scene_confusion.npz"
    ignore_value = setup.ignore_index(cfg)
    lab_protocol = {"config": protocol_json, "values": values, "plan_epochs": plan_epochs}

    # 数据：官方 base 配置原样 + 按 epoch 确定性 RNG 隔离；本组在网格采样后按帧建邻接
    context = mp.get_context("spawn")
    epoch_value = context.Value("q", 0)
    dataset = build_dataset(cfg.data.train)
    if not len(dataset):
        raise SystemExit("训练集为空")
    scan_fields = scan.RawScanFields()
    scan_fields.install(dataset)
    scan_data = scan.ScanDataset(dataset, mode=spec["adjacency"], rules=spec["rules"])
    paired = pipeline.PairedDataset(scan_data, epoch_value, values["seed"])
    loader = pipeline.build_train_loader(
        values, dataset=paired,
        sampler=pipeline.EpochSampler(paired, epoch_value, values["seed"]),
        context=context,
        collate_fn=scan.ScanCollator(point_collate_fn, values["mix_prob"], values["seed"]),
        worker_init_fn=pipeline.initialize_worker)
    if not len(loader):
        raise SystemExit("训练集小于一个 batch")
    logger.info("训练集就绪：frames=%d workers=%d batch=%d steps/epoch=%d",
                len(dataset), loader.num_workers, loader.batch_size, len(loader))

    val_dataset = build_dataset(cfg.data.val)
    if len(val_dataset) != values["validation_frames"]:
        raise SystemExit(f"验证集帧数 {len(val_dataset)} 与协议登记值 "
                         f"{values['validation_frames']} 不一致，拒绝按错误数据训练")
    scan.RawScanFields().install(val_dataset)
    val_scan = scan.ScanDataset(val_dataset, mode=spec["adjacency"], rules=spec["rules"])
    logger.info("验证集就绪：frames=%d（每轮普通验证）", len(val_dataset))

    scenes, scene_source = record.scene_ids(val_dataset.data_list, paths.get("info"),
                                            pathmod.scene_samples_path(paths))
    if scenes is None:
        logger.warning("场景标识缺失：%s；scene_confusion.npz 降级为单条全场矩阵", scene_source)
    else:
        logger.info("场景标识就绪：%d 帧 / %d 场景（%s）", len(scenes), len(set(scenes)),
                    scene_source)

    # 模型：官方 PTv3 base 配置照建，然后在首个池化前安装四格之一（本组唯一结构改动）
    model = setup.build_training_model(cfg.model)
    baseline_params = int(sum(parameter.numel() for parameter in model.parameters()))
    mechanism = scan.install_scan(model, api, protocol_json, args.method)
    logger.info("邻域残差安装：%s", scan.describe(mechanism))
    logger.info("参数量：P0 总 %d → 本组总 %d（%+d），新增 %d；新增层 LR 归 0.002 组",
                baseline_params, baseline_params + mechanism["capacity"]["params"],
                mechanism["capacity"]["params"], mechanism["capacity"]["params"])
    model.cuda()

    total_steps = plan_epochs * len(loader)
    cfg.scheduler.total_steps = total_steps
    optimizer = setup.build_training_optimizer(cfg, model)
    scheduler = setup.build_training_scheduler(cfg.scheduler, optimizer)
    scaler = torch.amp.GradScaler("cuda") if cfg.enable_amp else None
    columns = record.epoch_columns(len(optimizer.param_groups))
    groups = [(round(group["lr"], 8), sum(parameter.numel() for parameter in group["params"]))
              for group in optimizer.param_groups]
    logger.info("优化器就绪：groups=%d(lr,params)=%s total_steps=%d amp=%s",
                len(optimizer.param_groups), groups, total_steps, scaler is not None)

    best = {"epoch": None, "validation": None}
    peak_seen = 0

    def validate():
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        metrics = evaluation.validation_miou(model, val_scan, torch.device("cuda"), scenes=scenes)
        peak = torch.cuda.max_memory_allocated()
        model.train()
        return metrics, time.perf_counter() - started, peak

    def record_epoch(epoch_index, *, train_steps, updates_epoch, loss_total, loss_main,
                     lr_stats, train_seconds, train_peak, validation, val_seconds, val_peak):
        public = record.public_metrics(validation)
        previous = best["validation"]["miou_pct"] if best["validation"] else None
        improved = previous is None or validation["miou_pct"] > previous
        if improved:
            best.update(epoch=epoch_index + 1, validation=public)
            checkpoint.save_best(best_path, model, treatment=treatment,
                                 protocol=lab_protocol, epoch=epoch_index + 1, validation=public)
            logger.info("新最佳权重：epoch=%d val_mIoU=%.4f -> %s", epoch_index + 1,
                        validation["miou_pct"], best_path)
        else:
            logger.info("epoch=%d val_mIoU=%.4f（未超过最佳 %.4f）", epoch_index + 1,
                        validation["miou_pct"], previous)
        if scenes is not None:
            order = sorted(validation["scenes"])
            record.write_scene_confusion(
                scene_path, order, [validation["scenes"][scene] for scene in order],
                [validation["scene_frames"][scene] for scene in order],
                epoch_index + 1, scene_source)
        else:
            record.write_scene_confusion(scene_path, ["<scene-id-missing>"],
                                         [validation["matrix"]], [validation["frames"]],
                                         epoch_index + 1, scene_source)
        row = record.epoch_row(
            epoch=epoch_index + 1, train_steps=train_steps, updates=updates_epoch,
            amp_skipped=train_steps - updates_epoch,
            loss_total=loss_total, loss_main=loss_main, loss_aux=loss_total - loss_main,
            lr_stats=lr_stats, validation=public, best=best,
            train_seconds=train_seconds, val_seconds=val_seconds,
            train_peak_bytes=train_peak, val_peak_bytes=val_peak,
            scene_confusion=str(scene_path.relative_to(output)),
            scene_frames=int(validation["frames"]), scene_source=scene_source)
        record.write_epoch_row(epochs_csv, row, columns)

    start_epoch, next_batch, attempts, updates = 0, 0, 0, 0
    if args.resume:
        if not resume_path.is_file():
            raise SystemExit(f"--resume 但找不到 {resume_path}")
        start_epoch, next_batch, attempts, updates, restored_best = (
            checkpoint.restore_training_checkpoint(resume_path, model, optimizer, scheduler,
                                                   scaler, treatment=treatment,
                                                   protocol=lab_protocol))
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
            resume_path, model, optimizer, scheduler, scaler,
            treatment=treatment, protocol=lab_protocol, epoch=epoch, next_batch=batch,
            attempts=attempts, updates=updates, best=best)

    started = time.perf_counter()
    verified = bool(args.resume and (output / "first_step.json").is_file())
    with trajectory_path.open("a", encoding="utf-8", buffering=1) as trajectory:
        for epoch in range(start_epoch, values["epochs"]):
            epoch_value.value = epoch
            epoch_started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            loss_total = loss_main = 0.0
            train_steps = updates_epoch = 0
            lr_first = [group["lr"] for group in optimizer.param_groups]
            lr_last, lr_min, lr_max = list(lr_first), list(lr_first), list(lr_first)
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
                    grads = [p.grad for p in model.parameters()
                             if p.requires_grad and p.grad is not None]
                    finite = bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
                    if finite:
                        watched = snapshot_parameters(model)     # 必须在 step 之前
                if scaler is None and not finite:
                    raise RuntimeError("非有限梯度（无 AMP 时不能安全跳步）")

                used_lrs = [group["lr"] for group in optimizer.param_groups]
                successful, before_scale, after_scale = apply_optimizer_step(
                    scaler, optimizer, scheduler)
                attempts += 1
                train_steps += 1
                if successful:
                    updates += 1
                    updates_epoch += 1
                    for index, value in enumerate(used_lrs):
                        lr_last[index] = value
                        lr_min[index] = min(lr_min[index], value)
                        lr_max[index] = max(lr_max[index], value)
                loss_total += float(loss.detach())
                with torch.no_grad():       # 主损失（CE）只用于记录，优化目标仍是配置自带 criteria
                    main_loss = torch.nn.functional.cross_entropy(
                        result["seg_logits"].float().reshape(-1, record.CLASSES),
                        batch["segment"].reshape(-1), ignore_index=ignore_value)
                loss_main += float(main_loss)

                if not verified and successful:
                    changed = [name for name, param, before in watched
                               if not torch.equal(param.detach(), before)]
                    if not changed:
                        raise RuntimeError("首次优化器更新没有产生任何参数变化")
                    record.write_json(output / "first_step.json", {
                        "status": "passed", "treatment": treatment, "method": args.method,
                        "epoch": epoch, "batch": batch_index, "loss": float(loss.detach()),
                        "attempts": attempts, "optimizer_updates": updates,
                        "amp": scaler is not None, "updated_parameters": changed,
                        "points": int(len(batch["coord"])),
                        "neighbor_points": int(batch[scan.NEIGHBOR_KEY].shape[0]),
                        "neighbor_columns": int(batch[scan.NEIGHBOR_KEY].shape[1]),
                    })
                    verified = True
                    logger.info("首步验证通过：loss=%g 更新参数=%s", float(loss.detach()), changed)
                    save_checkpoint(epoch, batch_index + 1)

                if attempts % 20 == 0 or batch_index + 1 == len(loader):
                    trajectory.write(json.dumps({
                        "epoch": epoch + 1, "step": batch_index + 1, "attempts": attempts,
                        "updates": updates, "lr": used_lrs,
                        "loss": float(loss.detach()), "points": int(len(batch["coord"])),
                        "wall_seconds": time.perf_counter() - started,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                    }, ensure_ascii=False) + "\n")
                    logger.info("epoch %d/%d batch %d/%d attempts=%d updates=%d loss=%.6f",
                                epoch + 1, values["epochs"], batch_index + 1, len(loader),
                                attempts, updates, float(loss.detach()))

            train_seconds = time.perf_counter() - epoch_started
            train_peak = torch.cuda.max_memory_allocated()
            mean_total = loss_total / max(train_steps, 1)
            mean_main = loss_main / max(train_steps, 1)
            validation, val_seconds, val_peak = validate()
            peak_seen = max(peak_seen, train_peak, val_peak)
            record_epoch(epoch, train_steps=train_steps, updates_epoch=updates_epoch,
                         loss_total=mean_total, loss_main=mean_main,
                         lr_stats={"first": lr_first, "last": lr_last,
                                   "min": lr_min, "max": lr_max},
                         train_seconds=train_seconds, train_peak=train_peak,
                         validation=validation, val_seconds=val_seconds, val_peak=val_peak)
            save_checkpoint(epoch + 1, 0)
            logger.info("epoch %d 完成：loss=%.6f（主 %.6f）lr=%s train=%.1fs val=%.1fs "
                        "val_mIoU=%.4f 已保存 %s", epoch + 1, mean_total, mean_main,
                        [round(value, 8) for value in lr_last], train_seconds, val_seconds,
                        validation["miou_pct"], resume_path)

    if updates <= 0:
        raise RuntimeError("训练结束但没有任何有效参数更新（全部被 AMP 跳过），不能标记为完成")
    if best["validation"] is None:
        raise RuntimeError("训练结束但没有产生任何验证结果，不能标记完成（也未删除恢复权重）")
    on_disk = checkpoint.load_best_metadata(best_path)
    if not on_disk or on_disk.get("epoch") != best["epoch"]:
        raise RuntimeError(f"最佳权重文件缺失或记录不一致：{best_path} -> {on_disk}；"
                           "保留恢复权重，不标记完成")
    summary = {
        "schema": "scan_neighborhood_train_v1", "status": "completed",
        "baseline": protocol_json.get("baseline"), "protocol": protocol_json,
        "treatment": treatment, "method": args.method, "initialization": "random",
        "model_config": paths["ptv3_config"],
        "model_config_source": paths["ptv3_config_source"],
        "data_root": paths["data_root"], "paths_file": paths["paths_file"],
        "epochs": values["epochs"], "plan_epochs": plan_epochs,
        "steps_per_epoch": len(loader), "total_steps": total_steps,
        "attempts": attempts, "updates": updates, "amp_skipped": attempts - updates,
        "train_frames": len(dataset), "validation_frames": len(val_dataset),
        "validation_grid": setup.grid_summary(cfg),
        "observation_epochs": list(pathmod.OBSERVATION_EPOCHS),
        "early_stop": "禁止（第 2/6/10/20/50 轮只是观察点；见 README）",
        "best_epoch": best["epoch"], "best_validation": best["validation"],
        "best_checkpoint": str(best_path), "resume_checkpoint": str(resume_path),
        "epochs_csv": str(epochs_csv), "trajectory": str(trajectory_path),
        "scene_confusion": str(scene_path), "scene_source": scene_source,
        "scene_ids_resolved": scenes is not None,
        "mechanism": mechanism, "params_baseline_total": baseline_params,
        "params_total": baseline_params + mechanism["capacity"]["params"],
        "params_new": mechanism["capacity"]["params"],
        "data_keys": {"train": train_keys, "val": val_keys},
        "neighbor_source": "未做增强的传感器坐标（get_data 快照），网格采样后、Mix3D 前按帧建邻接，"
                           "collate 时局部邻居号加批内起始偏移",
        "wall_seconds": time.perf_counter() - started, "peak_gpu_bytes": peak_seen,
        "peak_gpu_mb": record.peak_mb(peak_seen),
        "torch": torch.__version__, "gpu": args.gpu, "command": " ".join(sys.argv),
    }
    record.write_json(output / "summary.json", summary)
    if resume_path.is_file():       # 正常完成：最佳权重、记录均落盘，恢复权重不再需要（AGENTS §4）
        resume_path.unlink()
        logger.info("已删除本次恢复权重：%s", resume_path)
    logger.info("训练完成：method=%s attempts=%d updates=%d best_epoch=%s val_mIoU=%.4f",
                args.method, attempts, updates, best["epoch"], best["validation"]["miou_pct"])


def self_check():
    """CPU 结构自检：协议核对 + 四格登记 + 邻接参数；不需要数据/GPU，不代替真实训练。"""
    print(f"扫描近邻入口自检（Python {sys.version.split()[0]}，torch {torch.__version__}，CPU）")
    if "pointcept" in sys.modules:
        raise SystemExit("[自检失败] 自检不应导入上游 pointcept")
    protocol_json = json.loads(PROTOCOL_CONFIG.read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol_json)
    print(f"[ok] 协议常量与 _ptv3_base/paths.py 一致 — epochs={values['epochs']} "
          f"batch={values['batch_size']} seed={values['seed']} lr={values['max_lr']}/"
          f"{values['block_lr']} wd={values['weight_decay']} frames={values['validation_frames']}")
    table = {"e0": ("euclid", "residual"), "e1": ("euclid", "split"),
             "s0": ("direction", "residual"), "s1": ("direction", "split")}
    specs = {method: scan.method_spec(protocol_json, method) for method in scan.METHODS}
    actual = {method: (spec["adjacency"], spec["merge"]) for method, spec in specs.items()}
    if actual != table:
        raise SystemExit(f"[自检失败] 四格登记与方案不一致：{actual}")
    rules = specs["e0"]["rules"]
    print(f"[ok] 四格登记 — 邻接×合并={actual}；通道={specs['e0']['channels']}；"
          f"规则 半径={rules['radius_m']} m 最多={rules['max_neighbors']} 点 "
          f"量程差≤{rules['range_base_m']}+{rules['range_slope']}×中心量程")
    if not protocol_json["mechanism"].get("zero_init_output"):
        raise SystemExit("[自检失败] 方案要求最后一层零初始化")
    print(f"[ok] 安装位置 — {protocol_json['mechanism']['insertion']}；最后一层零初始化")
    print("自检通过：3 项（只做协议/四格登记核对，不代替真实训练；邻接规则见 smoke.py）")


if __name__ == "__main__":
    main()
