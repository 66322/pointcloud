"""§3.4 第一行｜原始点回填头（zero / geom）—— 真实训练入口（nuScenes-lidarseg，16 类 mIoU）。

**训练循环与协议完全沿用同组底座** `experiments/point/_ptv3_base/`（本文件只 import 它的
`paths`/`pipeline`/`setup`/`checkpoint`/`record`，不复制协议常量），实质改动只有三处：

1. `build_model` 之后安装原始点回填头（`model.install_raw_point_head`，`--method zero|geom`）：
   代表点 64 维解码特征 + 4 维附加通道 → 68→32→16 残差头 → 逐原始点 16 类修正，末层零初始化；
2. 损失换成 §3.4 的口径：**原点 CE（每格内 1/n 加权，每格总权重 1）+ 代表点 Lovász，权重各 1**
   （`loss_total` 记本组目标，`loss_main` 仍记代表点未加权 CE 以便与 P0 对照，分项见
   `backfill_stats.jsonl`）；
3. 每轮另记：原始点/代表点比例、5 cm 格内单类/多类比例、回填后各类支持、残差范数、
   两项损失的原值与加权值。

协议（docs/EXPERIMENT_PROPOSALS.md §2.1/§2.2，configs/raw_head_50ep.json）：
50 轮完整训练、单卡全局 12、seed 28024989、AdamW wd 0.005、OneCycleLR（pct_start 0.04 / div 10 /
final 100）、原增强与 Mix3D 0.8、每轮普通验证按代表点 mIoU 选最佳、AMP；第 2/6/10/20/50 轮只是
观察点，**不允许提前结束**。

两组是两次独立训练（`--method zero` / `--method geom`），不能共用权重、不能中途换组续训。

用法（服务器，仓库根目录）：

    python experiments/point/raw_point_head/train.py --paths configs/paths.local.json \\
        --config experiments/point/raw_point_head/configs/raw_head_50ep.json \\
        --method geom --gpu 0 --out runs/raw_point_head_geom_r01
    # zero 组把 --method 换成 zero（另一个 --out）
    # 续训：同一 --out 加 --resume（必须沿用同一协议与同一 --method）
    # CPU 结构自检（不需要数据/GPU，不代替真实训练）：
    python experiments/point/raw_point_head/smoke.py
"""
import argparse
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ptv3_base"
sys.path.insert(0, str(BASE))          # 底座模块（paths/pipeline/setup/checkpoint/record）
sys.path.insert(0, str(HERE))          # 本目录的 model.py

import torch

import model as modelmod
import paths as pathmod
import record

TREATMENT = modelmod.TREATMENT
PROTOCOL_CONFIG = HERE / "configs" / "raw_head_50ep.json"


def load_base_module(name, filename):
    """按文件名显式加载底座模块，避免与本目录同名文件（如 evaluate.py）混淆。"""
    spec = importlib.util.spec_from_file_location(name, BASE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base_eval = load_base_module("ptv3_base_evaluate", "evaluate.py")
sys.path.insert(0, str(HERE))     # 底座 evaluate 会把自己的目录插到最前，这里恢复本目录优先


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True,
                        help="paths.local.json（ditr_root/data_root/ptv3_config/hf_cache）")
    parser.add_argument("--config", default=str(PROTOCOL_CONFIG), help="本实验协议 JSON")
    parser.add_argument("--method", required=True, choices=modelmod.METHODS,
                        help="zero=附加通道置零（只增监督）；geom=原点相对代表点偏移+强度差")
    parser.add_argument("--out", required=True, help="训练输出目录（新建运行拒绝覆盖已有目录）")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--epochs", type=int,
                        help="实际训练轮数（协议 50；默认禁止短训，须配合 --plan-epochs 人工提前观察）")
    parser.add_argument("--plan-epochs", type=int, default=0,
                        help="学习率计划轮数（0=与实际轮数相同；50 轮计划只跑前几轮时显式给出）")
    parser.add_argument("--resume", action="store_true", help="从本 run 自己的 model_resume.pth 续训")
    return parser.parse_args()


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
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol_json)     # 协议与底座常量逐项核对
    if protocol_json.get("treatment") != TREATMENT:
        raise SystemExit(f"协议 JSON 的 treatment 应为 {TREATMENT}，"
                         f"实际 {protocol_json.get('treatment')}；拒绝用错配置训练")
    settings = modelmod.settings_from_protocol(protocol_json, args.method)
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
        record.write_json(status_path, {"status": status, "treatment": TREATMENT,
                                        "method": args.method, **extra})

    write_status("running", gpu=args.gpu, epochs=values["epochs"], plan_epochs=plan_epochs)
    try:
        run(protocol_json, values, plan_epochs, paths, output, args, settings)
    except BaseException as error:
        write_status("failed", error=f"{type(error).__name__}: {error}")
        raise
    write_status("completed")


def run(protocol_json, values, plan_epochs, paths, output, args, settings):
    from pointcept.engines.defaults import default_setup
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.utils.env import set_seed
    from pointcept.utils.logger import get_root_logger

    import checkpoint
    import pipeline
    import setup

    method = settings["method"]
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
    stats_path = output / "backfill_stats.jsonl"
    ignore_value = setup.ignore_index(cfg)
    lab_protocol = {"config": protocol_json, "values": values, "plan_epochs": plan_epochs,
                    "method": method}

    # 数据：官方 base 配置原样 + 按 epoch 确定性 RNG 隔离
    context = mp.get_context("spawn")
    epoch_value = context.Value("q", 0)
    dataset = build_dataset(cfg.data.train)
    if not len(dataset):
        raise SystemExit("训练集为空")
    dataset.transform = pipeline.OriginTransform(dataset.transform)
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
    val_dataset.transform = pipeline.OriginTransform(val_dataset.transform)
    if len(val_dataset) != values["validation_frames"]:
        raise SystemExit(f"验证集帧数 {len(val_dataset)} 与协议登记值 "
                         f"{values['validation_frames']} 不一致，拒绝按错误数据训练")
    logger.info("验证集就绪：frames=%d（每轮普通验证，代表点口径）", len(val_dataset))

    scenes, scene_source = record.scene_ids(val_dataset.data_list, paths.get("info"),
                                            pathmod.scene_samples_path(paths))
    if scenes is None:
        logger.warning("场景标识缺失：%s；scene_confusion.npz 降级为单条全场矩阵", scene_source)
    else:
        logger.info("场景标识就绪：%d 帧 / %d 场景（%s）", len(scenes), len(set(scenes)),
                    scene_source)

    model = setup.build_training_model(cfg.model)
    model.custom_loss = True
    # ↓↓↓ 本组实质改动：安装原始点回填头（zero / geom 只差附加通道） ↓↓↓
    lovasz, lovasz_name = modelmod.lovasz_criterion(model)
    install_report = modelmod.install_raw_point_head(
        model, method=method, grid=settings["grid"], hidden=settings["hidden"],
        lovasz=lambda logits, target: lovasz(logits, target))
    holder = modelmod.installed(model)
    if holder.rep_channels != settings["rep_channels"] or holder.classes != settings["classes"]:
        raise SystemExit(f"上游 seg_head 是 {holder.rep_channels}→{holder.classes}，"
                         f"协议登记 {settings['rep_channels']}→{settings['classes']}；"
                         "本组要求 64 维代表点解码特征，先核对官方 base 配置")
    logger.info("原始点回填头已安装：%s（Lovász 来自上游 criteria：%s）",
                json.dumps(install_report, ensure_ascii=False), lovasz_name)
    new_parameters = sum(parameter.numel() for name, parameter in model.named_parameters()
                         if "lab_raw_point_head" in name)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    if new_parameters != install_report["head_parameters"]:
        raise SystemExit(f"残差头参数量 {new_parameters} 与安装报告 "
                         f"{install_report['head_parameters']} 不一致")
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

    # 新层必须落在“其余参数组”（0.002），不能被 block 关键字组（0.0002）吃掉
    new_ids = {id(parameter) for name, parameter in model.named_parameters()
               if "lab_raw_point_head" in name}
    new_group_lrs = []
    for index, group in enumerate(optimizer.param_groups):
        hit = sum(1 for parameter in group["params"] if id(parameter) in new_ids)
        if hit:
            new_group_lrs.append({"group": index, "lr": float(group["lr"]),
                                  "parameters": hit})
    if not new_group_lrs or len(new_ids) != sum(item["parameters"] for item in new_group_lrs):
        raise SystemExit(f"新增回填头没有全部进入优化器：{len(new_ids)} 个参数张量，"
                         f"命中 {new_group_lrs}")
    if any(abs(item["lr"] - values["block_lr"]) < 1e-12 for item in new_group_lrs):
        raise SystemExit(f"新增层落进了 block 参数组（lr={values['block_lr']}），"
                         f"协议要求新增层取 {values['max_lr']}：{new_group_lrs}")
    logger.info("新增层参数：tensors=%d params=%d total=%d（%.4f%%） LR 组=%s",
                len(new_ids), new_parameters, total_parameters,
                100.0 * new_parameters / max(total_parameters, 1), new_group_lrs)

    best = {"epoch": None, "validation": None}
    peak_seen = 0

    def validate():
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        metrics = base_eval.validation_miou(model, val_dataset, torch.device("cuda"),
                                            scenes=scenes)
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
            checkpoint.save_best(best_path, model, treatment=TREATMENT,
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
        scene_written = str(scene_path.relative_to(output))
        row = record.epoch_row(
            epoch=epoch_index + 1, train_steps=train_steps, updates=updates_epoch,
            amp_skipped=train_steps - updates_epoch,
            loss_total=loss_total, loss_main=loss_main, loss_aux=loss_total - loss_main,
            lr_stats=lr_stats, validation=public, best=best,
            train_seconds=train_seconds, val_seconds=val_seconds,
            train_peak_bytes=train_peak, val_peak_bytes=val_peak,
            scene_confusion=scene_written, scene_frames=int(validation["frames"]),
            scene_source=scene_source)
        record.write_epoch_row(epochs_csv, row, columns)

    start_epoch, next_batch, attempts, updates = 0, 0, 0, 0
    if args.resume:
        if not resume_path.is_file():
            raise SystemExit(f"--resume 但找不到 {resume_path}")
        start_epoch, next_batch, attempts, updates, restored_best = (
            checkpoint.restore_training_checkpoint(resume_path, model, optimizer, scheduler,
                                                   scaler, treatment=TREATMENT,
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
            treatment=TREATMENT, protocol=lab_protocol, epoch=epoch, next_batch=batch,
            attempts=attempts, updates=updates, best=best)

    started = time.perf_counter()
    verified = bool(args.resume and (output / "first_step.json").is_file())
    final_stats = None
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
                with torch.no_grad():       # 代表点未加权 CE：只记录，便于与 P0 的 CE 对照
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
                        "status": "passed", "treatment": TREATMENT, "method": method,
                        "epoch": epoch, "batch": batch_index,
                        "loss": float(loss.detach()),
                        "loss_parts": result.get("loss_parts"),
                        "attempts": attempts, "optimizer_updates": updates,
                        "amp": scaler is not None, "updated_parameters": changed,
                        "points": int(len(batch["coord"])),
                        "backfill_stats": result.get("backfill_stats"),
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
                        "loss_parts": result.get("loss_parts"),
                        "backfill_stats": result.get("backfill_stats"),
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
            final_stats = modelmod.collect_backfill_stats(model, reset=True)
            with stats_path.open("a", encoding="utf-8", buffering=1) as handle:
                handle.write(json.dumps({"epoch": epoch + 1, "method": method,
                                         "backfill_stats": final_stats},
                                        ensure_ascii=False) + "\n")
            logger.info("epoch %d 回填统计：原始点/代表点=%.3f 单类格比例=%s 多类格比例=%s "
                        "CE(加权/原值)=%.4f/%.4f Lovász(原值/加权)=%.4f/%.4f 残差范数=%s",
                        epoch + 1, final_stats["origin_rep_ratio"] or 0.0,
                        _fmt(final_stats["single_class_cell_ratio"]),
                        _fmt(final_stats["multi_class_cell_ratio"]),
                        final_stats["origin_ce_weighted_mean"], final_stats["origin_ce_raw_mean"],
                        final_stats["lovasz_raw_mean"], final_stats["lovasz_weighted_mean"],
                        _fmt((final_stats.get("head") or {}).get("residual_norm_mean")))
            validation, val_seconds, val_peak = validate()
            peak_seen = max(peak_seen, train_peak, val_peak)
            record_epoch(epoch, train_steps=train_steps, updates_epoch=updates_epoch,
                         loss_total=mean_total, loss_main=mean_main,
                         lr_stats={"first": lr_first, "last": lr_last,
                                   "min": lr_min, "max": lr_max},
                         train_seconds=train_seconds, train_peak=train_peak,
                         validation=validation, val_seconds=val_seconds, val_peak=val_peak)
            save_checkpoint(epoch + 1, 0)
            logger.info("epoch %d 完成：loss=%.6f（代表点 CE %.6f）lr=%s train=%.1fs val=%.1fs "
                        "val_mIoU=%.4f 已保存 %s", epoch + 1, mean_total, mean_main,
                        [round(value, 8) for value in lr_last], train_seconds, val_seconds,
                        validation["miou_pct"], resume_path)

    require_effective_updates(updates)
    if best["validation"] is None:
        raise RuntimeError("训练结束但没有产生任何验证结果，不能标记完成（也未删除恢复权重）")
    on_disk = checkpoint.load_best_metadata(best_path)
    if not on_disk or on_disk.get("epoch") != best["epoch"]:
        raise RuntimeError(f"最佳权重文件缺失或记录不一致：{best_path} -> {on_disk}；"
                           "保留恢复权重，不标记完成")
    wall_seconds = time.perf_counter() - started
    summary = {
        "schema": "ptv3_raw_point_head_train_v1", "status": "completed",
        "baseline": protocol_json.get("baseline"), "protocol": protocol_json,
        "treatment": TREATMENT, "method": method, "initialization": "random",
        "groups": protocol_json.get("groups"),
        "raw_head": protocol_json.get("raw_head"),
        "install_report": install_report,
        "lovasz_from": lovasz_name,
        "loss": "原点 CE（每格内 1/n 加权，每格总权重 1，权重 1）+ 代表点 Lovász（权重 1）",
        "parameters": {"total": total_parameters, "new": new_parameters,
                       "new_ratio_pct": 100.0 * new_parameters / max(total_parameters, 1),
                       "new_lr_groups": new_group_lrs, "new_tensors": len(new_ids)},
        "backfill_stats_path": str(stats_path),
        "backfill_stats_final": final_stats,
        "model_config": paths["ptv3_config"],
        "model_config_source": paths["ptv3_config_source"],
        "data_root": paths["data_root"], "paths_file": paths["paths_file"],
        "epochs": values["epochs"], "plan_epochs": plan_epochs,
        "steps_per_epoch": len(loader), "total_steps": total_steps,
        "attempts": attempts, "updates": updates, "amp_skipped": attempts - updates,
        "train_frames": len(dataset), "validation_frames": len(val_dataset),
        "validation_grid": setup.grid_summary(cfg),
        "validation_point_level": "代表点（官方 data.val 采样口径，与 P0 选模口径相同）",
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
    logger.info("训练完成：method=%s attempts=%d updates=%d best_epoch=%s val_mIoU=%.4f",
                method, attempts, updates, best["epoch"], best["validation"]["miou_pct"])


def _fmt(value):
    return "n/a" if value is None else f"{float(value):.4f}"


if __name__ == "__main__":
    main()
