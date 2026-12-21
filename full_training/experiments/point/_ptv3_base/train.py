"""PTv3 纯点底座 —— 官方 PTv3 base 配置的真实训练入口（nuScenes-lidarseg，16 类 mIoU）。

协议（docs/EXPERIMENT_PROPOSALS.md §2.1/§2.2，configs/ptv3_50ep.json）：

    模型 / 数据   Pointcept/DITR 检出里的官方 base 配置（paths.ptv3_config），数据用 paths.data_root
    初始化        随机，不加载任何权重
    周期          50 轮完整训练；第 2/6/10/20/50 轮只是观察点，**不允许提前结束**
    batch / seed  单卡全局 12 / 28024989
    优化          AdamW wd 0.005，CE + Lovász 各 1（模型自带 criteria）
    LR            OneCycleLR 以 50 轮总步数构建：pct_start 0.04、div 10、final 100；
                  block 组峰 0.0002，其余 0.002；AMP 开；Mix3D 0.8 与原增强不变
    验证          每轮普通验证（官方 data.val 采样口径），按全场 mIoU 选最佳 → model/model_best.pth

用法（服务器）：

    python experiments/point/_ptv3_base/train.py --paths configs/paths.local.json \\
        --config experiments/point/_ptv3_base/configs/ptv3_50ep.json --gpu 0 --out runs/ptv3_base
    # 续训：同一 --out 加 --resume（必须沿用同一协议与 --plan-epochs）
    # CPU 结构自检（不需要数据/GPU，不代替真实训练）：
    python -m experiments.point._ptv3_base.train --self-check

产物：epochs.csv（每轮一行）、trajectory.jsonl（每 20 步）、scene_confusion.npz、
summary.json、status.json、config.py、first_step.json、train.log、model/model_best.pth、
model/model_resume.pth（训练期覆盖式，正常结束且最佳权重与记录落盘后删除）。
"""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import random as random_module
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PROJECT_ROOT = HERE.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

import paths as pathmod
import record

PROTOCOL_CONFIG = HERE / "configs" / "ptv3_50ep.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-check", action="store_true",
                        help="CPU 结构自检（只 import 本包模块、核对协议与记录函数；不代替真实训练）")
    parser.add_argument("--paths", help="paths.local.json（ditr_root/data_root/ptv3_config/hf_cache）")
    parser.add_argument("--config", default=str(PROTOCOL_CONFIG), help="本实验协议 JSON")
    parser.add_argument("--out", help="训练输出目录（新建运行拒绝覆盖已有目录）")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--epochs", type=int,
                        help="实际训练轮数（协议 50；默认禁止短训，须配合 --plan-epochs 人工提前观察）")
    parser.add_argument("--plan-epochs", type=int, default=0,
                        help="学习率计划轮数（0=与实际轮数相同；50 轮计划只跑前几轮时显式给出）")
    parser.add_argument("--resume", action="store_true", help="从本 run 自己的 model_resume.pth 续训")
    args = parser.parse_args()
    if not args.self_check:
        for name in ("paths", "out"):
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
    """AMP 正常跳步：溢出时跳过本步并降 scale；只有成功更新才推进调度器（记录真实更新数）。"""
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
    if args.self_check:
        self_check(args.config)
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol_json)
    v3_enabled = bool((protocol_json.get("v3") or {}).get("enabled"))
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

    def write_status(status, **extra):
        record.write_json(status_path, {"status": status, **extra})

    write_status("running", gpu=args.gpu, treatment=pathmod.TREATMENT,
                 epochs=values["epochs"], plan_epochs=plan_epochs)
    try:
        run(protocol_json, values, plan_epochs, paths, output, args)
    except BaseException as error:
        write_status("failed", error=f"{type(error).__name__}: {error}",
                     treatment=pathmod.TREATMENT)
        raise
    write_status("completed", treatment=pathmod.TREATMENT, v3=v3_enabled,
                 eval_status="pending" if v3_enabled else None)


def run(protocol_json, values, plan_epochs, paths, output, args):
    from pointcept.engines.defaults import default_setup
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.utils.env import set_seed
    from pointcept.utils.logger import get_root_logger

    import checkpoint
    import evaluate as evaluation
    import pipeline
    import setup

    cfg = setup.build_config(paths, values, output)
    cfg = default_setup(cfg)
    set_seed(values["seed"])
    logger = get_root_logger(log_file=str(output / "train.log"),
                             file_mode="a" if args.resume else "w")
    cfg.dump(str(output / "config.py"))
    logger.info("模型配置：%s（%s）", paths["ptv3_config"], paths["ptv3_config_source"])
    logger.info("协议：epochs=%d plan_epochs=%d batch=%d seed=%d lr=%g/%g wd=%g mix_prob=%g amp=%s",
                values["epochs"], plan_epochs, values["batch_size"], values["seed"],
                values["max_lr"], values["block_lr"], values["weight_decay"],
                values["mix_prob"], cfg.enable_amp)
    logger.info("采样网格：%s", setup.grid_summary(cfg))
    logger.info("随机初始化：不加载任何权重（initialization=random）")

    resume_path = output / "model/model_resume.pth"
    best_path = output / "model/model_best.pth"
    epochs_csv = output / "epochs.csv"
    trajectory_path = output / "trajectory.jsonl"
    scene_path = output / "scene_confusion.npz"
    ignore_value = setup.ignore_index(cfg)
    lab_protocol = {"config": protocol_json, "values": values, "plan_epochs": plan_epochs}

    # 数据：官方 base 配置原样 + 按 epoch 确定性 RNG 隔离
    context = mp.get_context("spawn")
    epoch_value = context.Value("q", 0)
    dataset = build_dataset(cfg.data.train)
    if not len(dataset):
        raise SystemExit("训练集为空")
    paired = pipeline.PairedDataset(dataset, epoch_value, values["seed"])
    loader = pipeline.build_train_loader(
        values, dataset=paired,
        sampler=pipeline.EpochSampler(paired, epoch_value, values["seed"]),
        context=context,
        collate_fn=pipeline.PairedCollator(point_collate_fn, values["mix_prob"], values["seed"]),
        worker_init_fn=pipeline.initialize_worker)
    if not len(loader):
        raise SystemExit("训练集小于一个 batch")
    logger.info("训练集就绪：frames=%d workers=%d batch=%d steps/epoch=%d",
                len(dataset), loader.num_workers, loader.batch_size, len(loader))

    val_dataset = build_dataset(cfg.data.val)
    if len(val_dataset) != values["validation_frames"]:
        raise SystemExit(f"验证集帧数 {len(val_dataset)} 与协议登记值 "
                         f"{values['validation_frames']} 不一致，拒绝按错误数据训练")
    logger.info("验证集就绪：frames=%d（每轮普通验证）", len(val_dataset))

    scenes, scene_source = record.scene_ids(val_dataset.data_list, paths.get("info"),
                                            pathmod.scene_samples_path(paths))
    if scenes is None:
        logger.warning("场景标识缺失：%s；scene_confusion.npz 降级为单条全场矩阵", scene_source)
    else:
        logger.info("场景标识就绪：%d 帧 / %d 场景（%s）", len(scenes), len(set(scenes)),
                    scene_source)

    model = setup.build_training_model(cfg.model)
    model.cuda()

    total_steps = plan_epochs * len(loader)
    cfg.scheduler.total_steps = total_steps
    optimizer = setup.build_training_optimizer(cfg, model)
    scheduler = setup.build_training_scheduler(cfg.scheduler, optimizer)
    scaler = torch.amp.GradScaler("cuda") if cfg.enable_amp else None
    columns = record.epoch_columns(len(optimizer.param_groups))
    logger.info("优化器就绪：groups=%d total_steps=%d peaks=%s amp=%s",
                len(optimizer.param_groups), total_steps,
                [round(group["lr"], 8) for group in optimizer.param_groups],
                scaler is not None)

    v3_enabled = bool((protocol_json.get("v3") or {}).get("enabled"))
    v3_init = {"initialization": "random", "note": "T0-new 纯点从头随机初始化，不加载融合权重或旧 T0 权重"}
    lc = None
    if v3_enabled:
        from experiments.v3 import train_state as v3_train_state

        lc = v3_train_state.CheckpointLifecycle(
            output, protocol=protocol_json, total_epochs=values["epochs"])

        def write_v3_summary(manifest, *, wall_seconds=None):
            summary = dict(manifest or {})
            summary.update({
                "schema": "v3_train_summary_v1", "baseline": protocol_json.get("baseline"),
                "protocol": protocol_json, "treatment": pathmod.TREATMENT,
                "v3_treatment": "t0_new", "initialization": "random",
                "model_config": paths["ptv3_config"],
                "model_config_source": paths["ptv3_config_source"],
                "data_root": paths["data_root"], "paths_file": paths["paths_file"],
                "epochs": values["epochs"], "plan_epochs": plan_epochs,
                "steps_per_epoch": len(loader), "total_steps": total_steps,
                "amp_skipped": int(summary.get("attempts", 0)) - int(summary.get("updates", 0)),
                "train_frames": len(dataset), "validation_frames": len(val_dataset),
                "validation_grid": setup.grid_summary(cfg),
                "observation_epochs": list(pathmod.OBSERVATION_EPOCHS),
                "early_stop": "禁止（第 2/6/10/20/50 轮只是观察点）",
                "best_checkpoint": str(lc.best_path),
                "last_checkpoint": str(lc.last_path) if summary.get("last_weight") else None,
                "resume_checkpoint": str(lc.resume_path),
                "epochs_csv": str(epochs_csv), "trajectory": str(trajectory_path),
                "scene_confusion": str(scene_path), "scene_source": scene_source,
                "scene_ids_resolved": scenes is not None,
                "peak_gpu_bytes": peak_seen, "peak_gpu_mb": record.peak_mb(peak_seen),
                "torch": torch.__version__, "gpu": args.gpu, "command": " ".join(sys.argv),
                "training_status": summary.get("status"), "eval_status": "pending",
                "selection": "V3：每轮普通验证采样点全场 mIoU 严格提高更新 best（同分取早）；"
                             "last 仅真实第 50 轮；正式评测按角色/tta/none 独立进行",
            })
            if wall_seconds is not None:
                summary["wall_seconds"] = wall_seconds
            record.write_json(output / "summary.json", summary)
            logger.info("V3 训练收尾：status=%s best_epoch=%s last_epoch=%s updates=%s",
                        summary.get("status"), summary.get("best_epoch"),
                        summary.get("last_epoch"), summary.get("updates"))

    best = {"epoch": None, "validation": None}
    peak_seen = 0

    def validate():
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        metrics = evaluation.validation_miou(model, val_dataset, torch.device("cuda"), scenes=scenes)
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
            checkpoint.save_best(best_path, model, treatment=pathmod.TREATMENT,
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
            scene_written = str(scene_path.relative_to(output))
            scene_frames = int(validation["frames"])
        else:
            record.write_scene_confusion(scene_path, ["<scene-id-missing>"],
                                         [validation["matrix"]], [validation["frames"]],
                                         epoch_index + 1, scene_source)
            scene_written = str(scene_path.relative_to(output))
            scene_frames = int(validation["frames"])
        row = record.epoch_row(
            epoch=epoch_index + 1, train_steps=train_steps, updates=updates_epoch,
            amp_skipped=train_steps - updates_epoch,
            loss_total=loss_total, loss_main=loss_main, loss_aux=loss_total - loss_main,
            lr_stats=lr_stats, validation=public, best=best,
            train_seconds=train_seconds, val_seconds=val_seconds,
            train_peak_bytes=train_peak, val_peak_bytes=val_peak,
            scene_confusion=scene_written, scene_frames=scene_frames,
            scene_source=scene_source)
        record.write_epoch_row(epochs_csv, row, columns)

    def commit_epoch_v3(epoch_index, *, train_steps, updates_epoch, loss_total, loss_main,
                        lr_stats, train_seconds, train_peak, validation, val_seconds, val_peak):
        public = record.public_metrics(validation)
        new_best = lc.preview_best(public, epoch=epoch_index + 1)
        best.update(new_best)
        if new_best["epoch"] == epoch_index + 1:
            logger.info("新最佳权重：epoch=%d val_mIoU=%.4f -> %s", epoch_index + 1,
                        validation["miou_pct"], lc.best_path)
        else:
            logger.info("epoch=%d val_mIoU=%.4f（未超过最佳 %.4f）", epoch_index + 1,
                        validation["miou_pct"], new_best["validation"]["miou_pct"])
        row = record.epoch_row(
            epoch=epoch_index + 1, train_steps=train_steps, updates=updates_epoch,
            amp_skipped=train_steps - updates_epoch,
            loss_total=loss_total, loss_main=loss_main, loss_aux=loss_total - loss_main,
            lr_stats=lr_stats, validation=public, best=new_best,
            train_seconds=train_seconds, val_seconds=val_seconds,
            train_peak_bytes=train_peak, val_peak_bytes=val_peak,
            scene_confusion="scene_confusion.npz", scene_frames=int(validation["frames"]),
            scene_source=scene_source)

        def write_scene(epoch_number):
            if scenes is not None:
                order = sorted(validation["scenes"])
                record.write_scene_confusion(
                    scene_path, order, [validation["scenes"][scene] for scene in order],
                    [validation["scene_frames"][scene] for scene in order],
                    epoch_number, scene_source)
            else:
                record.write_scene_confusion(
                    scene_path, ["<scene-id-missing>"], [validation["matrix"]],
                    [validation["frames"]], epoch_number, scene_source)

        lc.commit_epoch(
            epoch=epoch_index + 1, model=model, optimizer=optimizer, scheduler=scheduler,
            scaler=scaler, validation=public, init=v3_init, attempts=attempts, updates=updates,
            stats={"epoch": epoch_index + 1, "train_steps": train_steps,
                   "updates_epoch": updates_epoch, "mean_total": loss_total,
                   "mean_main": loss_main, "peak_seen": peak_seen},
            rng=None, row=row, columns=columns, scene_writer=write_scene)

    start_epoch, next_batch, attempts, updates = 0, 0, 0, 0
    if v3_enabled:
        outcome = lc.resume_or_finalize(model=model, optimizer=optimizer,
                                        scheduler=scheduler, scaler=scaler)
        if outcome.action == "repair_needed":
            raise SystemExit("V3 恢复/收尾受阻（保留断点，不继续训练）："
                             + "；".join(outcome.problems))
        if outcome.action == "completed":
            write_v3_summary(outcome.manifest)
            return
        start_epoch = outcome.state.epoch
        next_batch = outcome.state.next_batch
        attempts, updates = outcome.state.attempts, outcome.state.updates
        if outcome.state.best and outcome.state.best.get("validation"):
            best.update(**outcome.state.best)
        logger.info("V3 %s：epoch=%d next_batch=%d attempts=%d updates=%d 最佳=%s(%.4f)",
                    outcome.action, start_epoch, next_batch, attempts, updates, best["epoch"],
                    best["validation"]["miou_pct"] if best["validation"] else float("nan"))
    elif args.resume:
        if not resume_path.is_file():
            raise SystemExit(f"--resume 但找不到 {resume_path}")
        start_epoch, next_batch, attempts, updates, restored_best = (
            checkpoint.restore_training_checkpoint(resume_path, model, optimizer, scheduler,
                                                   scaler, treatment=pathmod.TREATMENT,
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
        if v3_enabled:
            lc.save_resume(
                model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                epoch=epoch, next_batch=batch, attempts=attempts, updates=updates,
                init=v3_init,
                stats={"epoch": epoch, "next_batch": batch, "attempts": attempts,
                       "updates": updates})
            return
        checkpoint.save_training_checkpoint(
            resume_path, model, optimizer, scheduler, scaler,
            treatment=pathmod.TREATMENT, protocol=lab_protocol, epoch=epoch, next_batch=batch,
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
                        "status": "passed", "treatment": pathmod.TREATMENT, "epoch": epoch,
                        "batch": batch_index, "loss": float(loss.detach()),
                        "attempts": attempts, "optimizer_updates": updates,
                        "amp": scaler is not None, "updated_parameters": changed,
                        "points": int(len(batch["coord"])),
                    })
                    verified = True
                    logger.info("首步验证通过：loss=%g 更新参数=%s", float(loss.detach()), changed)
                    save_checkpoint(epoch, batch_index + 1)
                elif not verified and not successful:
                    logger.info("AMP 跳步：attempt=%d loss=%g scale=%g -> %g",
                                attempts, float(loss.detach()), before_scale, after_scale)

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
            if v3_enabled:
                commit_epoch_v3(
                    epoch, train_steps=train_steps, updates_epoch=updates_epoch,
                    loss_total=mean_total, loss_main=mean_main,
                    lr_stats={"first": lr_first, "last": lr_last,
                              "min": lr_min, "max": lr_max},
                    train_seconds=train_seconds, train_peak=train_peak,
                    validation=validation, val_seconds=val_seconds, val_peak=val_peak)
            else:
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

    if v3_enabled:
        require_effective_updates(updates)
        final = lc.finalize()
        if not final.ok:
            raise RuntimeError("V3 收尾核验失败（保留恢复权重，不标记完成）："
                               + "；".join(final.problems))
        write_v3_summary(final.manifest, wall_seconds=time.perf_counter() - started)
        return

    require_effective_updates(updates)
    if best["validation"] is None:
        raise RuntimeError("训练结束但没有产生任何验证结果，不能标记完成（也未删除恢复权重）")
    on_disk = checkpoint.load_best_metadata(best_path)
    if not on_disk or on_disk.get("epoch") != best["epoch"]:
        raise RuntimeError(f"最佳权重文件缺失或记录不一致：{best_path} -> {on_disk}；"
                           "保留恢复权重，不标记完成")
    wall_seconds = time.perf_counter() - started
    summary = {
        "schema": "ptv3_base_train_v1", "status": "completed",
        "baseline": protocol_json.get("baseline"), "protocol": protocol_json,
        "treatment": pathmod.TREATMENT, "initialization": "random",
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
        "wall_seconds": wall_seconds,
        "peak_gpu_bytes": peak_seen,
        "peak_gpu_mb": record.peak_mb(peak_seen),
        "torch": torch.__version__, "gpu": args.gpu, "command": " ".join(sys.argv),
    }
    record.write_json(output / "summary.json", summary)
    if resume_path.is_file():       # 正常完成：最佳权重、记录均落盘，恢复权重不再需要（AGENTS §4）
        resume_path.unlink()
        logger.info("已删除本次恢复权重：%s", resume_path)
    logger.info("训练完成：attempts=%d updates=%d best_epoch=%s val_mIoU=%.4f",
                attempts, updates, best["epoch"], best["validation"]["miou_pct"])


def self_check(config_path=None):
    """CPU 结构自检：只 import 本包模块、核对协议常量与记录函数；不需要数据/GPU。"""
    import tempfile

    import numpy as np

    import evaluate as evaluation
    import pipeline
    import record

    print(f"PTv3 底座自检（Python {sys.version.split()[0]}，torch {torch.__version__}，CPU）")
    passed = []

    def ok(name, detail=""):
        passed.append(name)
        print(f"[ok] {name}" + (f" — {detail}" if detail else ""))

    if "pointcept" in sys.modules:
        raise SystemExit("[自检失败] 自检不应导入上游 pointcept")
    ok("导入本包模块（未加载上游 pointcept）")

    selected_config = Path(config_path) if config_path else PROTOCOL_CONFIG
    protocol_json = json.loads(selected_config.read_text(encoding="utf-8"))
    if (protocol_json.get("v3") or {}).get("enabled"):
        from experiments.v3 import selfcheck

        v3_passed = selfcheck.check_training_config(
            selected_config, expected_family="ptv3_base", expected_group="P")
        for name in v3_passed:
            ok(name)
    values = pathmod.verify_protocol(protocol_json)
    ok("协议常量与 configs/ptv3_50ep.json 一致",
       f"epochs={values['epochs']} batch={values['batch_size']} seed={values['seed']} "
       f"lr={values['max_lr']}/{values['block_lr']} wd={values['weight_decay']} "
       f"pct_start={values['pct_start']} div={values['div_factor']} "
       f"final={values['final_div_factor']} mix={values['mix_prob']} "
       f"frames={values['validation_frames']} tta={values['tta']} "
       f"conditions={values['conditions']}")
    broken = json.loads(json.dumps(protocol_json))
    broken["protocol"]["epochs"] = 10
    try:
        pathmod.verify_protocol(broken)
    except SystemExit:
        pass
    else:
        raise SystemExit("[自检失败] 协议被改后 verify_protocol 未报错")

    matrix = record.new_matrix()
    label = np.array([0] * 12 + [1] * 9 + [2] * 4, dtype=np.int64)
    predicted = np.array([0] * 10 + [1] * 2 + [0] * 1 + [1] * 5 + [2] * 3 + [2] * 4,
                         dtype=np.int64)
    counted = record.accumulate(matrix, predicted, label)
    expected = np.zeros((16, 16), dtype=np.int64)
    expected[0, 0], expected[0, 1] = 10, 2
    expected[1, 0], expected[1, 1], expected[1, 2] = 1, 5, 3
    expected[2, 2] = 4
    if counted != 25 or not np.array_equal(matrix, expected):
        raise SystemExit("[自检失败] 混淆矩阵累加结果与手算不一致")
    metrics = record.scores(matrix)
    expected_iou = np.zeros(16)
    expected_iou[:3] = [10 / 13, 5 / 11, 4 / 7]
    expected_macc = np.zeros(16)
    expected_macc[:3] = [10 / 12, 5 / 9, 4 / 4]
    for name, (actual, wanted) in {
        "mIoU": (metrics["miou_pct"], float(100 * expected_iou.mean())),
        "mAcc": (metrics["macc_pct"], float(100 * expected_macc.mean())),
        "OA": (metrics["oa_pct"], float(100 * 19 / 25)),
    }.items():
        if abs(actual - wanted) > 1e-9:
            raise SystemExit(f"[自检失败] {name} 数值不一致：{actual} vs {wanted}")
    tp = [metrics["per_class"][name]["tp"] for name in record.CLASS_NAMES[:3]]
    fp = [metrics["per_class"][name]["fp"] for name in record.CLASS_NAMES[:3]]
    fn = [metrics["per_class"][name]["fn"] for name in record.CLASS_NAMES[:3]]
    if tp != [10, 5, 4] or fp != [1, 2, 3] or fn != [2, 4, 0]:
        raise SystemExit(f"[自检失败] TP/FP/FN 不一致：tp={tp} fp={fp} fn={fn}")
    try:
        record.check_labels(np.array([17]))
    except ValueError:
        pass
    else:
        raise SystemExit("[自检失败] 非法标签 17 未报错")
    ok("16×16 混淆矩阵的 TP/FP/FN 与 mIoU/mAcc/OA", "25 点合成矩阵与手算一致")

    columns = record.epoch_columns(2)
    required = ["epoch", "train_steps", "updates", "amp_skipped", "train_loss_total",
                "train_loss_main", "train_loss_aux", "val_loss", "val_miou", "val_macc",
                "val_oa", "val_frames", "val_labelled_points", "best_epoch", "best_val_miou",
                "train_seconds", "val_seconds", "train_peak_gpu_mb", "val_peak_gpu_mb",
                "scene_confusion", "scene_frames", "scene_source",
                "lr_g0_first", "lr_g0_last", "lr_g0_min", "lr_g0_max",
                "lr_g1_first", "lr_g1_last", "lr_g1_min", "lr_g1_max"]
    required += [f"{prefix}_{name}" for name in record.CLASS_NAMES
                 for prefix in ("iou", "support", "tp", "fp", "fn")]
    missing = [column for column in required if column not in columns]
    if missing:
        raise SystemExit(f"[自检失败] epochs.csv 缺少字段：{missing}")
    validation = {"frames": 25, "labelled_points": 25, "loss": 1.5, **metrics}
    row = record.epoch_row(
        epoch=1, train_steps=2, updates=2, amp_skipped=0, loss_total=2.5, loss_main=1.5,
        loss_aux=1.0,
        lr_stats={"first": [0.002, 0.0002], "last": [0.0019, 0.00019],
                  "min": [0.0019, 0.00019], "max": [0.002, 0.0002]},
        validation=validation,
        best={"epoch": 1, "validation": {"miou_pct": metrics["miou_pct"]}},
        train_seconds=1.0, val_seconds=2.0, train_peak_bytes=1024 ** 3,
        val_peak_bytes=512 * 1024 ** 2, scene_confusion="scene_confusion.npz",
        scene_frames=25, scene_source="self-check")
    if set(row) != set(columns) or row["iou_car"] != metrics["per_class"]["car"]["iou_pct"]:
        raise SystemExit("[自检失败] epoch_row 字段与表头不对齐")
    ok("epochs.csv 字段完整", f"{len(columns)} 列（含逐类 IoU/TP/FP/FN/支持数与 LR 分组首末极值）")

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "scene_confusion.npz"
        record.write_scene_confusion(path, ["scene-0001", "scene-0002"], [matrix, matrix],
                                     [10, 15], 3, "self-check")
        with np.load(path, allow_pickle=False) as data:
            if (set(data.files) < {"scene_id", "matrix", "epoch", "frame_count"}
                    or data["matrix"].dtype != np.uint64
                    or data["matrix"].shape != (2, 16, 16)
                    or int(data["epoch"]) != 3
                    or data["frame_count"].tolist() != [10, 15]):
                raise SystemExit("[自检失败] scene_confusion.npz 键/类型/形状不符")
    ok("scene_confusion.npz 键与类型", "scene_id / matrix(uint64,2×16×16) / epoch / frame_count")

    ids, _ = record.scene_ids([{"scene_token": "scene-0001"}], None, None)
    if ids != ["scene-0001"]:
        raise SystemExit("[自检失败] scene_token 未被识别")
    missing_ids, missing_source = record.scene_ids([{"name": "abc"}], None, None)
    if missing_ids is not None or "缺少" not in missing_source:
        raise SystemExit("[自检失败] 场景标识缺失时未降级")
    ok("场景标识缺失时显式降级", missing_source)

    random_module.seed(42)
    np.random.seed(42)
    before = (random_module.random(), float(np.random.rand()))
    random_module.seed(42)
    np.random.seed(42)
    with pipeline.isolated_seed(7):
        pass
    after = (random_module.random(), float(np.random.rand()))
    if before != after:
        raise SystemExit("[自检失败] isolated_seed 未恢复外层 RNG")
    ok("数据增强 RNG 隔离（结束恢复外层随机流）")

    tta10 = [[{"type": "RandomScale", "scale": [scale, scale]}] for scale in pathmod.TTA_SCALES]
    tta10 += [[{"type": "RandomScale", "scale": [scale, scale]},
               {"type": "RandomFlip", "p": 1}] for scale in pathmod.TTA_SCALES]

    class FakeTestCfg:
        pass

    fake = FakeTestCfg()
    fake.aug_transform = tta10
    applied, info = evaluation.apply_test_augments(fake, 10)
    if (info["test_aug_count"] != 10 or not info["tta_spec_verified"]
            or len(applied) != 10 or "配置" not in info["tta_source"]):
        raise SystemExit(f"[自检失败] 配置自带十组 TTA 分支未通过核对：{info}")
    fake_fallback = FakeTestCfg()
    fake_fallback.aug_transform = tta10[:1]
    applied_fallback, info_fallback = evaluation.apply_test_augments(fake_fallback, 10)
    if (info_fallback["test_aug_count"] != 10 or not info_fallback["tta_spec_verified"]
            or len(applied_fallback) != 10 or len(fake_fallback.aug_transform) != 10
            or "显式构造" not in info_fallback["tta_source"]):
        raise SystemExit(f"[自检失败] 配置缺十组时未显式构造：{info_fallback}")
    fake_single = FakeTestCfg()
    fake_single.aug_transform = tta10
    groups, info_single = evaluation.apply_test_augments(fake_single, 1)
    if info_single["test_aug_count"] != 1 or groups != [[]]:
        raise SystemExit("[自检失败] 单次恒等评测未置为 [[]]")
    ok("单次/十组 TTA 分支",
       "test_aug_count=1 → [[]]；10 → 配置十组直接用，配置缺十组时按 §2.2 显式构造并核对")

    print(f"自检通过：{len(passed)} 项（只做结构与记录函数检查，不代替真实训练/评测）")


if __name__ == "__main__":
    main()
