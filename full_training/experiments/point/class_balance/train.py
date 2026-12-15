"""类别均衡（freq）/ 背景误报监督（bgfp）—— 真实训练入口（nuScenes-lidarseg，16 类 mIoU）。

**训练循环、协议、记录全部沿用同组底座** `experiments/point/_ptv3_base/`
（只 import 它的 `paths`/`pipeline`/`setup`/`checkpoint`/`record` 与 `evaluate.validation_miou`，
不复制协议常量）。本组唯一实质改动是损失：

    freq  监督 CE 换成按训练集类别频率的平方根倒数加权（归一后截断到 [0.5,2]），Lovász 不变
    bgfp  监督 CE 仍是原 CE，另加背景误报项：每段（offset 切分）取最高前景置信的 10% 背景点
          加 0.2 倍 CE；类别对事先固定（植被→摩托车、人造物→挂车），禁用验证集动态挖例

`p0` 复用已有自训 P0，不训练（本入口没有 p0 分支，评测用 `evaluate.py --method p0`）。

网络结构、数据读取、增强（含 Mix3D）、优化器、OneCycleLR、AMP、选模、评测口径全部与 P0 相同；
作者配置的 criteria（CE 权重 1 + Lovász 权重 1）原样保留 —— 训练时只**取用**其中的 Lovász 项
（`model.py::lovasz_term` 直接调用作者构建的准则对象），CE 项由本入口自行计算，因此总损失分量
（原始 CE / 加权 CE / 额外项 / Lovász / 总损失）逐项可查、可相加核对。

用法（服务器，仓库根目录）：

    python experiments/point/class_balance/train.py --paths configs/paths.local.json \\
        --config experiments/point/class_balance/configs/class_balance_50ep.json \\
        --method freq --gpu 0 --out runs/class_balance_freq_r01
    # bgfp 用 --method bgfp；续训同一 --out 加 --resume（必须同一 --method 与同一协议）
    # CPU 结构自检（不需要数据/GPU，不代替真实训练）：
    python experiments/point/class_balance/smoke.py

产物：epochs.csv（底座每轮字段 + 损失分量/类别权重/背景误报项）、trajectory.jsonl（每 20 步，
含分量）、class_frequency.json（仅 freq）、scene_confusion.npz、summary.json、status.json、
config.py、first_step.json（含分量与作者内部损失交叉核对）、train.log、model/model_best.pth、
model/model_resume.pth（训练期覆盖式，正常结束且记录落盘后删除）。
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

PROTOCOL_CONFIG = HERE / "configs" / "class_balance_50ep.json"


def load_base_module(name, filename):
    """按文件名显式加载底座模块，避免与本目录同名文件（evaluate.py）混淆。"""
    spec = importlib.util.spec_from_file_location(name, BASE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base_eval = load_base_module("ptv3_base_evaluate", "evaluate.py")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True,
                        help="paths.local.json（ditr_root/data_root/ptv3_config/hf_cache）")
    parser.add_argument("--config", default=str(PROTOCOL_CONFIG), help="本实验协议 JSON")
    parser.add_argument("--method", required=True, choices=modelmod.METHODS,
                        help="freq=训练集类频平方根倒数加权 CE；bgfp=原 CE + 背景误报项")
    parser.add_argument("--out", required=True, help="训练输出目录（新建运行拒绝覆盖已有目录）")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--epochs", type=int,
                        help="实际训练轮数（协议 50；默认禁止短训，须配合 --plan-epochs 人工提前观察）")
    parser.add_argument("--plan-epochs", type=int, default=0,
                        help="学习率计划轮数（0=与实际轮数相同；50 轮计划只跑前几轮时显式给出）")
    parser.add_argument("--resume", action="store_true", help="从本 run 自己的 model_resume.pth 续训")
    return parser.parse_args()


def snapshot_parameters(model, limit=4):
    """在优化器更新**之前**记录“梯度非零”的参数快照（用于首步更新校验）。"""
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
    settings = modelmod.settings_from_protocol(protocol_json)   # 方法段与模块常量逐项核对
    treatment = modelmod.treatment(args.method)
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
        record.write_json(status_path, {"status": status, "treatment": treatment,
                                        "method": args.method, **extra})

    write_status("running", gpu=args.gpu, epochs=values["epochs"], plan_epochs=plan_epochs)
    try:
        run(protocol_json, values, plan_epochs, paths, output, args, settings, treatment)
    except BaseException as error:
        write_status("failed", error=f"{type(error).__name__}: {error}")
        raise
    write_status("completed")


def run(protocol_json, values, plan_epochs, paths, output, args, settings, treatment):
    from pointcept.engines.defaults import default_setup
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.utils.env import set_seed
    from pointcept.utils.logger import get_root_logger

    import checkpoint
    import pipeline
    import setup

    method = args.method
    cfg = setup.build_config(paths, values, output)     # 作者 criteria 原样（CE 1 + Lovász 1）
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
    logger.info("方法：method=%s treatment=%s", method, treatment)

    resume_path = output / "model/model_resume.pth"
    best_path = output / "model/model_best.pth"
    epochs_csv = output / "epochs.csv"
    trajectory_path = output / "trajectory.jsonl"
    scene_path = output / "scene_confusion.npz"
    frequency_path = output / "class_frequency.json"
    ignore_value = setup.ignore_index(cfg)
    lab_protocol = {"config": protocol_json, "values": values, "plan_epochs": plan_epochs,
                    "method": method}

    # 训练数据：官方便携配置原样 + 按 epoch 确定性 RNG 隔离
    context = mp.get_context("spawn")
    epoch_value = context.Value("q", 0)
    dataset = build_dataset(cfg.data.train)
    if not len(dataset):
        raise SystemExit("训练集为空")

    # 类别权重：freq 只用训练集统计（增强之前）；bgfp 不统计，权重向量全 1
    statistics = None
    if method == "freq":
        if args.resume and frequency_path.is_file():
            weights = modelmod.load_class_frequency(frequency_path, settings, len(dataset))
            statistics = json.loads(frequency_path.read_text(encoding="utf-8"))["statistics"]
            logger.info("类频统计复用落盘结果：frames=%d points=%d（续训）",
                        statistics["frames"], statistics["points"])
        else:
            statistics = modelmod.count_train_labels(dataset, settings,
                                                     log=lambda message: logger.info("%s", message))
            weights = modelmod.class_weights(statistics, settings)
            modelmod.save_class_frequency(frequency_path, statistics, weights)
            logger.info("类频统计完成：frames=%d/%d points=%d subset=%s",
                        statistics["frames"], statistics["dataset_frames"],
                        statistics["points"], statistics["subset"])
        class_weight = modelmod.weight_tensor(weights, torch.device("cuda"))
        logger.info("类别权重（截断 %s）：min=%.4f max=%.4f mean=%.4f 截断类=%s 零支持类=%s",
                    settings["class_frequency"]["clip"], weights["min_after_clip"],
                    weights["max_after_clip"], weights["mean_after_clip"],
                    weights["clipped_classes"], weights["zero_support_classes"])
        logger.info("权重向量：%s",
                    ", ".join(f"{name}={value:.4f}"
                              for name, value in zip(modelmod.CLASS_NAMES, weights["clipped"])))
    else:
        weights = modelmod.unit_weights("bgfp 组只加背景误报项，CE 不加权（Lovász 也不加权）")
        class_weight = None
        logger.info("类别权重：全 1（bgfp 组不统计训练集类频）")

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

    val_dataset = build_dataset(cfg.data.val)      # 每轮普通验证；验证集不参与类频统计/挖例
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

    model = setup.build_training_model(cfg.model)                 # 网络结构与 P0 完全相同
    model.custom_loss = True
    model.cuda()
    criteria_names = [type(module).__name__ for module in modelmod.criteria_modules(model)]
    lovasz_module = modelmod.find_criterion(model, "lovasz")
    logger.info("作者配置 criteria：%s；Lovász 项直接调用 %s（loss_weight=%s）",
                criteria_names, type(lovasz_module).__name__,
                getattr(lovasz_module, "loss_weight", "未暴露"))

    total_steps = plan_epochs * len(loader)
    cfg.scheduler.total_steps = total_steps
    optimizer = setup.build_training_optimizer(cfg, model)
    scheduler = setup.build_training_scheduler(cfg.scheduler, optimizer)
    scaler = torch.amp.GradScaler("cuda") if cfg.enable_amp else None
    columns = modelmod.epoch_columns_extended(len(optimizer.param_groups))
    logger.info("优化器就绪：groups=%d total_steps=%d peaks=%s amp=%s epochs.csv 列数=%d",
                len(optimizer.param_groups), total_steps,
                [round(group["lr"], 8) for group in optimizer.param_groups],
                scaler is not None, len(columns))

    best = {"epoch": None, "validation": None}
    peak_seen = 0
    epoch_stats = modelmod.empty_epoch_stats(settings)

    def validate():
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        metrics = base_eval.validation_miou(model, val_dataset, torch.device("cuda"), scenes=scenes)
        peak = torch.cuda.max_memory_allocated()
        model.train()
        return metrics, time.perf_counter() - started, peak

    def record_epoch(epoch_index, *, train_steps, updates_epoch, components, lr_stats,
                     train_seconds, train_peak, validation, val_seconds, val_peak):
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
        scene_written = str(scene_path.relative_to(output))
        supervised = (components["weighted_ce"] if method == "freq" else components["raw_ce"])
        expected = supervised + components["lovasz"] + components["extra"]
        if abs(expected - components["total"]) > 1e-5 * max(1.0, abs(components["total"])):
            raise RuntimeError(f"损失分量相加 {expected} 与总损失 {components['total']} 不一致"
                               "（记录口径被破坏，拒绝落盘）")
        extras = {
            "train_loss_raw_ce": components["raw_ce"],
            "train_loss_weighted_ce": (components["weighted_ce"] if method == "freq"
                                       else components["raw_ce"]),
            "train_loss_extra": components["extra"],
            "train_loss_lovasz": components["lovasz"],
            **modelmod.weight_columns(weights),
            **{key: value for key, value in
               modelmod.epoch_stats_row(epoch_index + 1, epoch_stats, settings,
                                        enabled=(method == "bgfp")).items()
               if key != "epoch"},
        }
        row = record.epoch_row(
            epoch=epoch_index + 1, train_steps=train_steps, updates=updates_epoch,
            amp_skipped=train_steps - updates_epoch,
            loss_total=components["total"], loss_main=supervised,
            loss_aux=components["total"] - supervised,
            lr_stats=lr_stats, validation=public, best=best,
            train_seconds=train_seconds, val_seconds=val_seconds,
            train_peak_bytes=train_peak, val_peak_bytes=val_peak,
            scene_confusion=scene_written, scene_frames=int(validation["frames"]),
            scene_source=scene_source)
        record.write_epoch_row(epochs_csv, modelmod.attach_extra(row, extras), columns)
        if method == "bgfp":
            logger.info("epoch %d 背景误报项：候选=%d 被选=%d (%.4f) 空步=%d 对命中="
                        "vege→moto %d / manmade→trailer %d 选中点 argmax 前景=%d",
                        epoch_index + 1, epoch_stats["eligible"], epoch_stats["selected"],
                        (epoch_stats["selected"] / epoch_stats["eligible"])
                        if epoch_stats["eligible"] else 0.0,
                        epoch_stats["empty_steps"],
                        epoch_stats["pair_hit"].get("vegetation_to_motorcycle", 0),
                        epoch_stats["pair_hit"].get("manmade_to_trailer", 0),
                        epoch_stats["selected_argmax_foreground"])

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
            sums = {"total": 0.0, "raw_ce": 0.0, "weighted_ce": 0.0, "extra": 0.0,
                    "lovasz": 0.0}
            train_steps = updates_epoch = 0
            epoch_stats = modelmod.empty_epoch_stats(settings)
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
                target = batch["segment"]      # 前向之前取出（上游可能消费这个键）
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=cfg.enable_amp):
                    result = model(batch)
                logits = result["seg_logits"].float()      # 分量统一在 fp32 上算并记录
                raw_ce = modelmod.plain_ce(logits, target, ignore_value)
                supervised_ce = (modelmod.weighted_ce(logits, target, class_weight, ignore_value)
                                 if method == "freq" else raw_ce)
                lovasz = modelmod.lovasz_term(model, logits, target)
                extra, step_stats = None, None
                if method == "bgfp":
                    extra, step_stats = modelmod.background_false_positive_term(
                        logits, target, settings, batch.get("offset"), ignore_value)
                    modelmod.accumulate_epoch_stats(epoch_stats, step_stats)
                loss = modelmod.assemble_total(supervised_ce=supervised_ce, lovasz=lovasz,
                                               extra=extra)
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
                loss_value = float(loss.detach())
                parts = {"total": loss_value, "raw_ce": float(raw_ce.detach()),
                         "weighted_ce": float(supervised_ce.detach()),
                         "lovasz": float(lovasz.detach()),
                         "extra": float(extra.detach()) if extra is not None else 0.0}
                for key, value in parts.items():
                    sums[key] += value

                if not verified and successful:
                    changed = [name for name, param, before in watched
                               if not torch.equal(param.detach(), before)]
                    if not changed:
                        raise RuntimeError("首次优化器更新没有产生任何参数变化")
                    # 交叉核对：作者 criteria 内部损失（CE+Lovász）与我们算的 原CE+Lovász 应一致；
                    # 不一致说明上游准则的权重/口径与我们取用的方式不同，必须人工核对后再训练
                    internal = result.get("loss")
                    crosscheck = None
                    if internal is not None:
                        crosscheck = {"author_internal_loss": float(internal.detach()),
                                      "our_raw_ce_plus_lovasz":
                                          parts["raw_ce"] + parts["lovasz"],
                                      "delta": float(internal.detach())
                                      - (parts["raw_ce"] + parts["lovasz"]),
                                      "in_use": False,
                                      "note": "训练总损失不使用模型内部 loss（CE 由本入口自算）"}
                    record.write_json(output / "first_step.json", {
                        "status": "passed", "treatment": treatment, "method": method,
                        "epoch": epoch, "batch": batch_index, "loss": loss_value,
                        "components": parts, "author_internal_crosscheck": crosscheck,
                        "attempts": attempts, "optimizer_updates": updates,
                        "amp": scaler is not None, "updated_parameters": changed,
                        "points": int(len(batch["coord"])),
                        "bgfp": (modelmod.epoch_stats_row(epoch + 1, step_stats, settings)
                                 if step_stats is not None else None),
                    })
                    verified = True
                    logger.info("首步验证通过：loss=%g（原CE=%.6f 加权CE=%.6f Lovász=%.6f "
                                "额外项=%.6f）更新参数=%s", loss_value, parts["raw_ce"],
                                parts["weighted_ce"], parts["lovasz"], parts["extra"], changed)
                    if crosscheck is not None:
                        logger.info("作者 criteria 内部损失=%g，与原CE+Lovász=%g 相差 %+g",
                                    crosscheck["author_internal_loss"],
                                    crosscheck["our_raw_ce_plus_lovasz"], crosscheck["delta"])
                    save_checkpoint(epoch, batch_index + 1)
                elif not verified and not successful:
                    logger.info("AMP 跳步：attempt=%d loss=%g scale=%g -> %g",
                                attempts, loss_value, before_scale, after_scale)

                if attempts % 20 == 0 or batch_index + 1 == len(loader):
                    trajectory.write(json.dumps({
                        "epoch": epoch + 1, "step": batch_index + 1, "attempts": attempts,
                        "updates": updates, "lr": used_lrs,
                        "loss": loss_value, "loss_components": parts,
                        "bgfp_selected": step_stats["selected"] if step_stats else 0,
                        "bgfp_eligible": step_stats["eligible"] if step_stats else 0,
                        "points": int(len(batch["coord"])),
                        "wall_seconds": time.perf_counter() - started,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                    }, ensure_ascii=False) + "\n")
                    logger.info("epoch %d/%d batch %d/%d attempts=%d updates=%d loss=%.6f",
                                epoch + 1, values["epochs"], batch_index + 1, len(loader),
                                attempts, updates, loss_value)

            train_seconds = time.perf_counter() - epoch_started
            train_peak = torch.cuda.max_memory_allocated()
            divisor = max(train_steps, 1)
            components = {key: value / divisor for key, value in sums.items()}
            validation, val_seconds, val_peak = validate()
            peak_seen = max(peak_seen, train_peak, val_peak)
            record_epoch(epoch, train_steps=train_steps, updates_epoch=updates_epoch,
                         components=components,
                         lr_stats={"first": lr_first, "last": lr_last,
                                   "min": lr_min, "max": lr_max},
                         train_seconds=train_seconds, train_peak=train_peak,
                         validation=validation, val_seconds=val_seconds, val_peak=val_peak)
            save_checkpoint(epoch + 1, 0)
            logger.info("epoch %d 完成：总 %.6f（原CE %.6f 加权CE %.6f 额外 %.6f Lovász %.6f）"
                        " lr=%s train=%.1fs val=%.1fs val_mIoU=%.4f 已保存 %s",
                        epoch + 1, components["total"], components["raw_ce"],
                        components["weighted_ce"], components["extra"],
                        components["lovasz"], [round(value, 8) for value in lr_last],
                        train_seconds, val_seconds, validation["miou_pct"], resume_path)

    require_effective_updates(updates)
    if best["validation"] is None:
        raise RuntimeError("训练结束但没有产生任何验证结果，不能标记完成（也未删除恢复权重）")
    on_disk = checkpoint.load_best_metadata(best_path)
    if not on_disk or on_disk.get("epoch") != best["epoch"]:
        raise RuntimeError(f"最佳权重文件缺失或记录不一致：{best_path} -> {on_disk}；"
                           "保留恢复权重，不标记完成")
    wall_seconds = time.perf_counter() - started
    summary = {
        "schema": "class_balance_train_v1", "status": "completed",
        "baseline": protocol_json.get("baseline"), "protocol": protocol_json,
        "treatment": treatment, "method": method,
        "direct_comparison": protocol_json.get("direct_comparison"),
        "initialization": "random",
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
        "loss_components": {
            "columns": modelmod.COMPONENT_COLUMNS,
            "rule": "总损失 = 监督 CE（freq 加权 / bgfp 原始）+ Lovász + 额外项（仅 bgfp）；逐项相加",
            "supervised_ce": "freq：weighted CE（训练集类频权重）；bgfp：原始 CE（权重全 1）",
            "lovasz": "作者配置 criteria 里的 LovaszLoss，权重 1，不加权（来源 %s）"
                      % type(lovasz_module).__name__,
            "extra": "bgfp：0.2 × CE(被选背景点)；freq：0（不启用）",
            "author_internal_loss": "模型前向内部的 criteria loss 只做交叉核对，不进总损失",
        },
        "class_balance": {
            "class_frequency": {
                "used": method == "freq",
                "statistics": statistics,
                "weights": weights,
                "cache": str(frequency_path) if method == "freq" else None,
                "source_rule": "只用 cfg.data.train（增强之前）；验证集不参与统计或挑例",
                "applies_to": "freq 组的 CE；Lovász 与 bgfp 组不加权",
            },
            "background_false_positive": {
                "enabled": method == "bgfp",
                "ratio": settings["ratio"], "extra_weight": settings["extra_weight"],
                "pairs": settings["method_pairs"], "pairs_only": settings["pairs_only"],
                "background_classes": list(settings["background_classes"]),
                "foreground_classes": list(settings["foreground_classes"]),
                "score_rule": settings["score_rule"],
                "per_frame_rule": settings["per_frame_rule"],
                "per_frame_source": epoch_stats.get("per_frame_source"),
                "mine_from": "当前训练 batch 的 softmax 概率与训练真值；不接收任何数据集对象",
                "forbidden": "禁用验证集动态挖例",
                "over_all_epochs": (modelmod.epoch_stats_row(values["epochs"], epoch_stats,
                                                            settings)
                                    if method == "bgfp" else None),
            },
        },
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


if __name__ == "__main__":
    main()
