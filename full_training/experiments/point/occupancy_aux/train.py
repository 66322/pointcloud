"""占据辅助任务（`occupancy_aux`）—— 真实训练入口（nuScenes-lidarseg，16 类 mIoU）。

**训练循环与协议完全沿用同组底座** `experiments/point/_ptv3_base/`（入口只 import 它的
`paths`/`pipeline`/`setup`/`checkpoint`/`record`，不复制协议常量）。本文件的实质改动只有两处：

1. **数据侧**：`register_occupancy_keys` 把未增强坐标登记进 train 变换链的 `GridSample`/`Collect`，
   `RawOccupancyFields` 在三维增强之前挂 `lab_occ_raw_xyz`，`OccupancyDataset` 在网格采样之后、
   Mix3D 之前按帧构造占据查询（`self`：本帧遮挡阴影；`history`：过去三帧配准占据），
   `OccupancyCollator` 在上游 collate 前后取出/拼回逐点查询键；
2. **模型侧**：`build_model` 之后 `install_occupancy` 加占据头（同结构、同查询数、0.1 倍占据 BCE），
   主损失仍是配置自带的 CE + Lovász；**推理不使用占据头**。

协议（docs/EXPERIMENT_PROPOSALS.md §2.1/§2.2/§3.4 第五行，configs/occupancy_50ep.json）：
50 轮完整训练、单卡全局 12、seed 28024989、AdamW wd 0.005、CE + Lovász 各 1、OneCycleLR
（pct_start 0.04 / div 10 / final 100）、原增强与 Mix3D 0.8、每轮普通验证按 mIoU 选最佳、AMP；
第 2/6/10/20/50 轮只是观察点，**不允许提前结束**。

额外记录（§3.4 第五行 / §10.1）：`epochs.csv` 追加 `occ_*` 列（占据 BCE 原值/加权值、正负样本数、
未知占比、动态/静态拆分、拖影探针占据率、历史帧读取耗时）；`occ_stats.jsonl` 每轮一行存完整统计。

用法（服务器，仓库根目录）：

    python experiments/point/occupancy_aux/train.py --method self --paths configs/paths.local.json \\
        --config experiments/point/occupancy_aux/configs/occupancy_50ep.json --gpu 0 \\
        --out runs/occupancy_self_r01
    # history 组同一条命令换 --method history（另需 paths.local.json 的 raw_root，见 README）
    # 续训：同一 --out 加 --resume（必须沿用同一协议与方法）
    # CPU 结构自检：python experiments/point/occupancy_aux/smoke.py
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
sys.path.insert(0, str(HERE.parents[3]))   # 仓库根（pointcloud_lab）

import torch

import model as modelmod
import paths as pathmod
import record

PROTOCOL_CONFIG = HERE / "configs" / "occupancy_50ep.json"


def load_base_module(name, filename):
    """按文件名显式加载底座模块，避免与本目录同名文件（如 evaluate.py）混淆。"""
    spec = importlib.util.spec_from_file_location(name, BASE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base_eval = load_base_module("ptv3_base_evaluate", "evaluate.py")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, choices=modelmod.METHODS,
                        help="self=重建本帧被遮挡体素；history=重建过去三帧配准占据")
    parser.add_argument("--paths", required=True,
                        help="paths.local.json（ditr_root/data_root/ptv3_config/hf_cache；history 另需 raw_root）")
    parser.add_argument("--config", default=str(PROTOCOL_CONFIG), help="本实验协议 JSON")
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
    values = pathmod.verify_protocol(protocol_json)     # 协议与底座常量逐项核对，改协议直接拒绝
    if protocol_json.get("treatment") != modelmod.TREATMENT:
        raise SystemExit(f"协议 JSON 的 treatment 应为 {modelmod.TREATMENT}，"
                         f"实际 {protocol_json.get('treatment')}；拒绝用错配置训练")
    treatment = modelmod.treatment_for(args.method)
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
        record.write_json(status_path, {"status": status, "treatment": treatment, **extra})

    write_status("running", gpu=args.gpu, method=args.method, epochs=values["epochs"],
                 plan_epochs=plan_epochs)
    try:
        run(protocol_json, values, plan_epochs, paths, output, args, treatment)
    except BaseException as failure:
        write_status("failed", error=f"{type(failure).__name__}: {failure}")
        raise
    write_status("completed")


def run(protocol_json, values, plan_epochs, paths, output, args, treatment):
    from pointcept.engines.defaults import default_setup
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.utils.env import set_seed
    from pointcept.utils.logger import get_root_logger

    import checkpoint
    import pipeline
    import setup

    settings = modelmod.with_class_indices(modelmod.settings_from_protocol(protocol_json),
                                           record.CLASS_NAMES)
    cfg = setup.build_config(paths, values, output)
    # 数据侧接线：把未增强坐标登记进 train 变换链的 GridSample/Collect keys（只改 keys 元组）
    train_keys = modelmod.register_occupancy_keys(cfg.data.train)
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
    logger.info("采样网格：%s", setup.grid_summary(cfg))
    logger.info("数据侧 keys 登记：train=%s", train_keys)
    logger.info("随机初始化：不加载任何权重（initialization=random）")

    resume_path = output / "model/model_resume.pth"
    best_path = output / "model/model_best.pth"
    epochs_csv = output / "epochs.csv"
    trajectory_path = output / "trajectory.jsonl"
    scene_path = output / "scene_confusion.npz"
    stats_path = output / "occ_stats.jsonl"
    ignore_value = setup.ignore_index(cfg)
    lab_protocol = {"config": protocol_json, "values": values, "plan_epochs": plan_epochs,
                    "method": args.method}

    # 数据：官方 base 配置原样 + 按 epoch 确定性 RNG 隔离；本组在网格采样后按帧构造占据目标
    context = mp.get_context("spawn")
    epoch_value = context.Value("q", 0)
    dataset = build_dataset(cfg.data.train)
    if not len(dataset):
        raise SystemExit("训练集为空")
    history_reader = None
    history_source = None
    if args.method in modelmod.HISTORY_METHODS:
        raw_root = paths.get("raw_root")
        if not raw_root:
            raise SystemExit("history 组需要 paths.local.json 的 raw_root（原始 nuScenes 根目录："
                             "含 v1.0-trainval/sample.json 与 raw/samples/... 的 lidar 文件）；"
                             "缺这个键无法读取历史帧。self 组不需要它。")
        sample_json = paths.get("nuscenes_samples")
        if not sample_json:
            candidate = Path(raw_root) / "v1.0-trainval" / "sample.json"
            sample_json = str(candidate) if candidate.is_file() else None
        history_source = {"raw_root": raw_root, "sample_json": sample_json}
        history_reader = modelmod.HistoryReader(dataset, raw_root, settings["history"], sample_json)
        logger.info("历史帧来源：raw_root=%s sample_json=%s hops=%d max_age=%.2fs max_points=%d",
                    raw_root, sample_json, settings["history"]["hops"],
                    settings["history"]["max_age_s"], settings["history"]["max_points"])
    modelmod.RawOccupancyFields().install(dataset)
    occupancy_data = modelmod.OccupancyDataset(
        dataset, method=args.method, settings=settings, seed=values["seed"],
        epoch_value=epoch_value, history_reader=history_reader)
    paired = pipeline.PairedDataset(occupancy_data, epoch_value, values["seed"])
    loader = pipeline.build_train_loader(
        values, dataset=paired,
        sampler=pipeline.EpochSampler(paired, epoch_value, values["seed"]),
        context=context,
        collate_fn=modelmod.OccupancyCollator(point_collate_fn, values["mix_prob"],
                                              values["seed"]),
        worker_init_fn=pipeline.initialize_worker)
    if not len(loader):
        raise SystemExit("训练集小于一个 batch")
    logger.info("训练集就绪：frames=%d workers=%d batch=%d steps/epoch=%d",
                len(dataset), loader.num_workers, loader.batch_size, len(loader))

    # 验证走官方 data.val 原样（不构造占据目标）：val_mIoU 与 P0 完全同口径，选模不变
    val_dataset = build_dataset(cfg.data.val)
    if len(val_dataset) != values["validation_frames"]:
        raise SystemExit(f"验证集帧数 {len(val_dataset)} 与协议登记值 "
                         f"{values['validation_frames']} 不一致，拒绝按错误数据训练")
    logger.info("验证集就绪：frames=%d（每轮普通验证，不构造占据目标）", len(val_dataset))

    scenes, scene_source = record.scene_ids(val_dataset.data_list, paths.get("info"),
                                            pathmod.scene_samples_path(paths))
    if scenes is None:
        logger.warning("场景标识缺失：%s；scene_confusion.npz 降级为单条全场矩阵", scene_source)
    else:
        logger.info("场景标识就绪：%d 帧 / %d 场景（%s）", len(scenes), len(set(scenes)),
                    scene_source)

    model = setup.build_training_model(cfg.model)
    baseline_parameters = int(sum(parameter.numel() for parameter in model.parameters()))
    install_info = modelmod.install_occupancy(model, protocol_json, args.method,
                                             class_names=record.CLASS_NAMES)
    logger.info("占据头已安装：%s", modelmod.describe(install_info))
    new_ids = {id(parameter) for name, parameter in model.named_parameters()
               if name.startswith("lab_occupancy_head.")}
    total_parameters = int(sum(parameter.numel() for parameter in model.parameters()))
    new_parameters = int(sum(parameter.numel() for parameter in model.parameters()
                             if id(parameter) in new_ids))
    model.cuda()

    total_steps = plan_epochs * len(loader)
    cfg.scheduler.total_steps = total_steps
    optimizer = setup.build_training_optimizer(cfg, model)
    scheduler = setup.build_training_scheduler(cfg.scheduler, optimizer)
    scaler = torch.amp.GradScaler("cuda") if cfg.enable_amp else None
    base_columns = record.epoch_columns(len(optimizer.param_groups))
    columns = base_columns + list(modelmod.OCC_EPOCH_COLUMNS)
    logger.info("优化器就绪：groups=%d total_steps=%d peaks=%s amp=%s",
                len(optimizer.param_groups), total_steps,
                [round(group["lr"], 8) for group in optimizer.param_groups],
                scaler is not None)

    # 新层必须落在“其余参数组”（0.002），不能被 block 关键字组（0.0002）吃掉
    new_group_lrs = []
    for index, group in enumerate(optimizer.param_groups):
        hit = sum(1 for parameter in group["params"] if id(parameter) in new_ids)
        if hit:
            new_group_lrs.append({"group": index, "lr": float(group["lr"]), "parameters": hit})
    if not new_group_lrs or len(new_ids) != sum(item["parameters"] for item in new_group_lrs):
        raise SystemExit(f"占据头没有全部进入优化器：{len(new_ids)} 个参数张量，命中 {new_group_lrs}")
    if any(abs(item["lr"] - values["block_lr"]) < 1e-12 for item in new_group_lrs):
        raise SystemExit(f"占据头落进了 block 参数组（lr={values['block_lr']}），"
                         f"协议要求新增层取 {values['max_lr']}：{new_group_lrs}")
    logger.info("参数量：P0 总 %d → 本组总 %d（+%d，head），新增层 LR 组=%s",
                baseline_parameters, total_parameters, new_parameters, new_group_lrs)

    best = {"epoch": None, "validation": None}
    peak_seen = 0

    def validate():
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        metrics = base_eval.validation_miou(model, val_dataset, torch.device("cuda"), scenes=scenes)
        peak = torch.cuda.max_memory_allocated()
        model.train()
        return metrics, time.perf_counter() - started, peak

    def record_epoch(epoch_index, *, train_steps, updates_epoch, loss_total, loss_main,
                     lr_stats, train_seconds, train_peak, validation, val_seconds, val_peak,
                     occupancy, dataset_stats):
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
        row = record.epoch_row(
            epoch=epoch_index + 1, train_steps=train_steps, updates=updates_epoch,
            amp_skipped=train_steps - updates_epoch,
            loss_total=loss_total, loss_main=loss_main, loss_aux=loss_total - loss_main,
            lr_stats=lr_stats, validation=public, best=best,
            train_seconds=train_seconds, val_seconds=val_seconds,
            train_peak_bytes=train_peak, val_peak_bytes=val_peak,
            scene_confusion=scene_written, scene_frames=int(validation["frames"]),
            scene_source=scene_source)
        row.update(modelmod.epoch_occupancy_row(occupancy, dataset_stats))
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
            epoch_stats = []
            model.train()
            for batch_index, packed in enumerate(iter(loader)):
                if epoch == start_epoch and batch_index < next_batch:
                    continue
                batch = packed.tensors()
                frame_stats = batch.pop(modelmod.STATS_KEY, [])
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
                with torch.no_grad():       # 主损失（CE）只用于记录，优化目标仍是配置自带 criteria + 占据项
                    main_loss = torch.nn.functional.cross_entropy(
                        result["seg_logits"].float().reshape(-1, record.CLASSES),
                        batch["segment"].reshape(-1), ignore_index=ignore_value)
                loss_main += float(main_loss)
                if frame_stats:
                    epoch_stats.append(modelmod.aggregate_stats(frame_stats))

                if not verified and successful:
                    changed = [name for name, param, before in watched
                               if not torch.equal(param.detach(), before)]
                    if not changed:
                        raise RuntimeError("首次优化器更新没有产生任何参数变化")
                    occupancy_report = result.get("occ") or {}
                    record.write_json(output / "first_step.json", {
                        "status": "passed", "treatment": treatment, "method": args.method,
                        "epoch": epoch, "batch": batch_index, "loss": float(loss.detach()),
                        "attempts": attempts, "optimizer_updates": updates,
                        "amp": scaler is not None, "updated_parameters": changed,
                        "points": int(len(batch["coord"])),
                        "occupancy": occupancy_report,
                        "occupancy_weighted": occupancy_report.get("bce_weighted"),
                    })
                    verified = True
                    logger.info("首步验证通过：loss=%g 更新参数=%s 占据查询=%s 占据BCE=%s",
                                float(loss.detach()), changed, occupancy_report.get("queries"),
                                occupancy_report.get("bce_raw"))
                    save_checkpoint(epoch, batch_index + 1)
                elif not verified and not successful:
                    logger.info("AMP 跳步：attempt=%d loss=%g scale=%g -> %g",
                                attempts, float(loss.detach()), before_scale, after_scale)

                if attempts % 20 == 0 or batch_index + 1 == len(loader):
                    trajectory.write(json.dumps({
                        "epoch": epoch + 1, "step": batch_index + 1, "attempts": attempts,
                        "updates": updates, "lr": used_lrs,
                        "loss": float(loss.detach()), "points": int(len(batch["coord"])),
                        "occupancy": result.get("occ"),
                        "wall_seconds": time.perf_counter() - started,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                    }, ensure_ascii=False) + "\n")
                    logger.info("epoch %d/%d batch %d/%d attempts=%d updates=%d loss=%.6f "
                                "occ_queries=%s occ_bce=%s", epoch + 1, values["epochs"],
                                batch_index + 1, len(loader), attempts, updates,
                                float(loss.detach()), (result.get("occ") or {}).get("queries"),
                                (result.get("occ") or {}).get("bce_raw"))

            train_seconds = time.perf_counter() - epoch_started
            train_peak = torch.cuda.max_memory_allocated()
            mean_total = loss_total / max(train_steps, 1)
            mean_main = loss_main / max(train_steps, 1)
            occupancy = modelmod.collect_occupancy_stats(model, reset=True)
            dataset_stats = modelmod.merge_stats(epoch_stats)
            with stats_path.open("a", encoding="utf-8", buffering=1) as handle:
                handle.write(json.dumps({"epoch": epoch + 1, "occupancy": occupancy,
                                         "dataset": dataset_stats},
                                        ensure_ascii=False) + "\n")
            logger.info("epoch %d 占据：查询/帧=%s 正负=%s/%s 正比=%.3f BCE=%s（加权 %.6f）"
                        " 未知占比=%s 动态/静态/未分类=%s/%s/%s 探针占据率=%s "
                        "历史读取=%.4fs/帧", epoch + 1, occupancy["frames_with_queries"],
                        occupancy["positive"], occupancy["negative"],
                        occupancy["positive_ratio"] or 0.0, occupancy["bce_raw"],
                        occupancy["bce_weighted"] or 0.0, dataset_stats.get("unknown_ratio"),
                        occupancy["dynamic"]["queries"], occupancy["static"]["queries"],
                        occupancy["unclassified"]["queries"],
                        occupancy["probe"]["occupied_rate"],
                        dataset_stats.get("history_seconds") or 0.0)
            validation, val_seconds, val_peak = validate()
            peak_seen = max(peak_seen, train_peak, val_peak)
            record_epoch(epoch, train_steps=train_steps, updates_epoch=updates_epoch,
                         loss_total=mean_total, loss_main=mean_main,
                         lr_stats={"first": lr_first, "last": lr_last,
                                   "min": lr_min, "max": lr_max},
                         train_seconds=train_seconds, train_peak=train_peak,
                         validation=validation, val_seconds=val_seconds, val_peak=val_peak,
                         occupancy=occupancy, dataset_stats=dataset_stats)
            save_checkpoint(epoch + 1, 0)
            logger.info("epoch %d 完成：loss=%.6f（主 %.6f）lr=%s train=%.1fs val=%.1fs "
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
        "schema": "ptv3_occupancy_aux_train_v1", "status": "completed",
        "baseline": protocol_json.get("baseline"), "protocol": protocol_json,
        "treatment": treatment, "method": args.method, "initialization": "random",
        "occupancy": install_info,
        "inference_uses_occupancy_head": False,
        "occupancy_head_in_body": False,
        "main_loss": "配置自带 CE + Lovász（1:1）；占据项 = 0.1 × 占据 BCE 只加在训练损失上",
        "history_source": history_source,
        "parameters": {"baseline_total": baseline_parameters, "total": total_parameters,
                       "new": new_parameters,
                       "new_ratio_pct": 100.0 * new_parameters / max(total_parameters, 1),
                       "new_lr_groups": new_group_lrs, "new_tensors": len(new_ids)},
        "occ_stats_path": str(stats_path),
        "occ_epoch_columns": list(modelmod.OCC_EPOCH_COLUMNS),
        "model_config": paths["ptv3_config"],
        "model_config_source": paths["ptv3_config_source"],
        "data_root": paths["data_root"], "paths_file": paths["paths_file"],
        "train_keys_registered": train_keys,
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


if __name__ == "__main__":
    main()
