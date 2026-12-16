"""PTv3 + EMA 0.999 —— 真实训练入口（nuScenes-lidarseg，16 类 mIoU）。

骨架复制自同组底座 `experiments/point/_ptv3_base/train.py`（协议核对、数据管道、优化器/
OneCycleLR、AMP 跳步、每轮普通验证、选模、断点、记录全部沿用底座，只 import 不复制协议常量），
本组（docs/EXPERIMENT_PROPOSALS.md §3.6 第二个训练问题）只改三处：

1. 模型建好后**从初始参数复制**一份 EMA 影子权重（`ema.py` 的 `ParameterEMA`）；
2. 每次**真实成功更新**（AMP `scaler` 未跳步）后按 `0.999 × 旧均值 + 0.001 × 当前值` 更新影子；
   跳步不动影子（本轮 `ema_updates` 的增量必须等于 `updates`）；
3. 每轮用**同一批验证样本**分别评原参数与 EMA 参数（两次前向，同一验证集对象），两条曲线都写
   `epochs.csv`；两套各自的最佳权重分别存 `model/model_best.pth`（主结果 = EMA）与
   `model/model_best_raw.pth`（原参数对照）。

**主结果预先指定为 EMA 参数**（配置 `ema.primary_result=ema`，训练前即固定），不采用 MixPT
附录 B.1"作者报告与自身 EMA 版取较高"的取高做法（选择性报告禁区，见 README）。BN/其它 buffer
不进入影子；用 EMA 参数验证时沿用当前模型的 buffer（§3.6 原文）。

协议（同 §2 纯点，与底座 `configs/ptv3_50ep.json` 逐项相同，`paths.verify_protocol` 核对）：
50 轮完整训练、单卡全局 12、seed 28024989、随机初始化、AdamW wd 0.005、OneCycleLR（pct_start
0.04 / div 10 / final 100 / block 0.0002 其余 0.002）、CE + Lovász 各 1、官方 base 配置原样增强
（Mix3D 0.8）、每轮普通验证选模；第 2/6/10/20/50 轮只是观察点，**禁止提前结束**。

用法（服务器，仓库根目录）：

    python experiments/point/ema_training/train.py --paths configs/paths.local.json \\
        --config experiments/point/ema_training/configs/ema_50ep.json --gpu 0 \\
        --out runs/ptv3_ema_999_r01
    # 续训：同一 --out 加 --resume（必须同一协议；续训会连同 EMA 影子与两套最佳一起恢复）
    # CPU 结构自检（不需要数据/GPU，不代替真实训练）：
    python experiments/point/ema_training/smoke.py

产物：与底座相同（epochs.csv、trajectory.jsonl、scene_confusion.npz、summary.json、status.json、
config.py、first_step.json、train.log、model/model_resume.pth 正常结束后删除），另加
model/model_best_raw.pth；epochs.csv 多出 `val_*_main` / `val_*_raw` 与 EMA 差异列。
"""
import argparse
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import random as random_module
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ptv3_base"
sys.path.insert(0, str(BASE))          # 底座模块（paths/pipeline/setup/checkpoint/record）
sys.path.insert(0, str(HERE))          # 本目录的 ema.py

import torch
import numpy as np

import ema as ema_module
import paths as pathmod
import record

PROTOCOL_CONFIG = HERE / "configs" / "ema_50ep.json"

# 主结果（EMA）与原参数（raw）在同一轮的两份验证之外的额外列；字段说明见 README。
EXTRA_COLUMNS = (
    "val_loss_main", "val_miou_main", "val_macc_main", "val_oa_main", "val_seconds_main",
    "val_miou_ema",     # = val_miou_main 的显式别名：主结果就是 EMA 参数（预先指定）
    "val_loss_raw", "val_miou_raw", "val_macc_raw", "val_oa_raw", "val_seconds_raw",
    "val_peak_gpu_mb_raw",
    "ema_updates", "ema_decay", "ema_diff_max", "ema_diff_mean",
    "best_epoch_main", "best_val_miou_main", "best_epoch_raw", "best_val_miou_raw",
)


def load_base_evaluate():
    """按文件加载底座评测模块（本目录也有 evaluate.py，显式按路径加载避免同名混淆）。"""
    spec = importlib.util.spec_from_file_location("ptv3_base_evaluate", BASE / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["ptv3_base_evaluate"] = module
    spec.loader.exec_module(module)
    return module


base_eval = load_base_evaluate()


def epoch_columns(groups):
    """epochs.csv 表头：底座列 + 本组的两份验证/EMA 额外列。"""
    return record.epoch_columns(groups) + list(EXTRA_COLUMNS)


def build_epoch_row(*, groups, epoch, train_steps, updates, amp_skipped, loss_total, loss_main,
                    lr_stats, main_metrics, raw_metrics, main_best, raw_best, ema_stats,
                    train_seconds, main_seconds, raw_seconds, train_peak, main_peak, raw_peak,
                    scene_confusion, scene_frames, scene_source):
    """把一轮的记录装成一行；底座列填**主结果（EMA）**，raw 与 EMA 差异另列。"""
    main_public = record.public_metrics(main_metrics)
    raw_public = record.public_metrics(raw_metrics)
    row = record.epoch_row(
        epoch=epoch, train_steps=train_steps, updates=updates, amp_skipped=amp_skipped,
        loss_total=loss_total, loss_main=loss_main, loss_aux=loss_total - loss_main,
        lr_stats=lr_stats, validation=main_public, best=main_best,
        train_seconds=train_seconds, val_seconds=main_seconds + raw_seconds,
        train_peak_bytes=train_peak, val_peak_bytes=max(main_peak, raw_peak),
        scene_confusion=scene_confusion, scene_frames=scene_frames, scene_source=scene_source)
    row.update({
        "val_loss_main": main_public.get("loss"),
        "val_miou_main": main_public["miou_pct"],
        "val_macc_main": main_public["macc_pct"],
        "val_oa_main": main_public["oa_pct"],
        "val_seconds_main": main_seconds,
        "val_miou_ema": main_public["miou_pct"],
        "val_loss_raw": raw_public.get("loss"),
        "val_miou_raw": raw_public["miou_pct"],
        "val_macc_raw": raw_public["macc_pct"],
        "val_oa_raw": raw_public["oa_pct"],
        "val_seconds_raw": raw_seconds,
        "val_peak_gpu_mb_raw": record.peak_mb(raw_peak),
        "ema_updates": ema_stats["updates"],
        "ema_decay": ema_stats["decay"],
        "ema_diff_max": ema_stats["max_abs_diff"],
        "ema_diff_mean": ema_stats["mean_abs_diff"],
        "best_epoch_main": main_best["epoch"],
        "best_val_miou_main": (None if not main_best["validation"]
                               else main_best["validation"]["miou_pct"]),
        "best_epoch_raw": raw_best["epoch"],
        "best_val_miou_raw": (None if not raw_best["validation"]
                              else raw_best["validation"]["miou_pct"]),
    })
    columns = epoch_columns(groups)
    return {column: row.get(column) for column in columns}


def atomic_save(payload, path):
    """`.tmp` + `os.replace` 原子写入（与底座 checkpoint 同一做法，避免中断损坏权重）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = str(path) + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def save_best(path, model, *, role, epoch, validation, ema_stats, treatment, protocol, decay):
    """保存某一角色的最佳权重：主结果存 EMA 参数（调用方负责换入影子），raw 存原参数。"""
    if role not in ema_module.ROLES:
        raise ValueError(f"未知权重角色：{role}")
    atomic_save({
        "state_dict": model.state_dict(), "epoch": epoch, "validation": validation,
        "role": role, "role_description": ema_module.ROLE_DESCRIPTIONS[role],
        "ema": {"decay": decay, "updates": ema_stats["updates"],
                "max_abs_diff": ema_stats["max_abs_diff"],
                "mean_abs_diff": ema_stats["mean_abs_diff"],
                "init": ema_module.INIT_SOURCE},
        "lab": {"treatment": treatment, "protocol": protocol},
    }, path)


def load_best_metadata(path):
    if not path.is_file():
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)
    return {"epoch": state.get("epoch"), "validation": state.get("validation"),
            "role": state.get("role")}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True,
                        help="paths.local.json（ditr_root/data_root/ptv3_config/hf_cache）")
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


def validate_pair(model, dataset, device, shadow, evaluator, *, scenes=None):
    """同一轮用**同一批验证样本**分别评原参数与 EMA 影子参数（原参数在前）。

    `evaluator` 是底座的 `validation_miou`（CPU 自检时可注入假实现）。两次都传同一个 `dataset`
    对象与同一个 `scenes`，并核对两次的帧数/有效点数一致——不一致直接报错，不假装同批。
    """
    def once():
        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        metrics = evaluator(model, dataset, device, scenes=scenes)
        peak = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
        return metrics, time.perf_counter() - started, peak

    raw_metrics, raw_seconds, raw_peak = once()
    with shadow.shadow_parameters(model):       # 只换参数，buffer（BN 统计）仍是当前模型的
        main_metrics, main_seconds, main_peak = once()
    model.train()
    for key in ("frames", "labelled_points"):
        if raw_metrics.get(key) != main_metrics.get(key):
            raise RuntimeError(f"两份验证的 {key} 不同（{raw_metrics.get(key)} vs "
                               f"{main_metrics.get(key)}），不能声称用了同一批验证样本")
    return {"main": main_metrics, "raw": raw_metrics,
            "main_seconds": main_seconds, "raw_seconds": raw_seconds,
            "main_peak": main_peak, "raw_peak": raw_peak}


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol_json)      # 与底座常量逐项核对
    ema_block = protocol_json.get("ema") or {}
    decay = float(ema_block.get("decay", -1.0))
    if decay != ema_module.EMA_DECAY:
        raise SystemExit(f"配置 EMA 衰减 {decay} 与 ema.py 常量 {ema_module.EMA_DECAY} 不一致；"
                         "改协议必须两边同时改")
    if ema_block.get("init") != ema_module.INIT_SOURCE:
        raise SystemExit(f"影子初始化方式应为 {ema_module.INIT_SOURCE}（§3.6 从初始参数复制），"
                         f"配置实际 {ema_block.get('init')}")
    if ema_block.get("primary_result") != ema_module.PRIMARY_RESULT:
        raise SystemExit(f"主结果必须在训练前预先指定为 {ema_module.PRIMARY_RESULT}"
                         f"（配置 ema.primary_result），实际 {ema_block.get('primary_result')}")
    treatment = protocol_json.get("treatment")
    if treatment != ema_module.TREATMENT:
        raise SystemExit(f"配置 treatment={treatment} 与 ema.py 常量 {ema_module.TREATMENT} 不一致")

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

    write_status("running", gpu=args.gpu, treatment=treatment, epochs=values["epochs"],
                 plan_epochs=plan_epochs, ema_decay=decay)
    try:
        run(protocol_json, values, plan_epochs, paths, output, args, decay, treatment)
    except BaseException as error:
        write_status("failed", error=f"{type(error).__name__}: {error}", treatment=treatment)
        raise
    write_status("completed", treatment=treatment)


def run(protocol_json, values, plan_epochs, paths, output, args, decay, treatment):
    from pointcept.engines.defaults import default_setup
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.utils.env import set_seed
    from pointcept.utils.logger import get_root_logger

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
    logger.info("EMA：decay=%.3f init=%s 规则=%s 主结果=%s 对照=%s", decay,
                ema_module.INIT_SOURCE, ema_module.UPDATE_RULE,
                ema_module.ROLE_DESCRIPTIONS["main"], ema_module.ROLE_DESCRIPTIONS["raw"])

    resume_path = output / "model/model_resume.pth"
    best_path = output / "model/model_best.pth"                  # 主结果：EMA 参数
    best_raw_path = output / "model/model_best_raw.pth"          # 对照：原参数
    epochs_csv = output / "epochs.csv"
    trajectory_path = output / "trajectory.jsonl"
    scene_path = output / "scene_confusion.npz"
    ignore_value = setup.ignore_index(cfg)
    lab_protocol = {"config": protocol_json, "values": values, "plan_epochs": plan_epochs}

    # 数据：官方 base 配置原样 + 按 epoch 确定性 RNG 隔离（与底座完全一致）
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
    logger.info("验证集就绪：frames=%d（每轮同一批样本评两次：原参数 + EMA 参数）", len(val_dataset))

    scenes, scene_source = record.scene_ids(val_dataset.data_list, paths.get("info"),
                                            pathmod.scene_samples_path(paths))
    if scenes is None:
        logger.warning("场景标识缺失：%s；scene_confusion.npz 降级为单条全场矩阵", scene_source)
    else:
        logger.info("场景标识就绪：%d 帧 / %d 场景（%s）", len(scenes), len(set(scenes)),
                    scene_source)

    model = setup.build_training_model(cfg.model)
    model.cuda()
    ema = ema_module.ParameterEMA(model, decay=decay)
    shadow_stats = ema.difference_stats(model)
    logger.info("EMA 影子就绪：parameters=%d elements=%d decay=%.3f（初始与原参数逐位相同，"
                "max_abs_diff=%.3g）", shadow_stats["parameters"], shadow_stats["elements"],
                decay, shadow_stats["max_abs_diff"])
    if shadow_stats["max_abs_diff"] != 0.0:
        raise RuntimeError("EMA 影子初始化后与原参数不一致（应从初始参数复制）")

    total_steps = plan_epochs * len(loader)
    cfg.scheduler.total_steps = total_steps
    optimizer = setup.build_training_optimizer(cfg, model)
    scheduler = setup.build_training_scheduler(cfg.scheduler, optimizer)
    scaler = torch.amp.GradScaler("cuda") if cfg.enable_amp else None
    columns = epoch_columns(len(optimizer.param_groups))
    logger.info("优化器就绪：groups=%d total_steps=%d peaks=%s amp=%s",
                len(optimizer.param_groups), total_steps,
                [round(group["lr"], 8) for group in optimizer.param_groups],
                scaler is not None)

    bests = {role: {"epoch": None, "validation": None} for role in ema_module.ROLES}
    peak_seen = 0

    def consider_best(role, public, epoch_number, ema_stats):
        """两套各自按自身验证 mIoU 选最佳；主结果（EMA）与 raw 互不覆盖，各存一份权重。"""
        best = bests[role]
        previous = best["validation"]["miou_pct"] if best["validation"] else None
        if previous is not None and public["miou_pct"] <= previous:
            logger.info("epoch=%d %s val_mIoU=%.4f（未超过自身最佳 %.4f）", epoch_number, role,
                        public["miou_pct"], previous)
            return False
        path = best_path if role == "main" else best_raw_path
        if role == "main":
            with ema.shadow_parameters(model):      # 主结果最佳权重 = EMA 影子参数
                save_best(path, model, role=role, epoch=epoch_number, validation=public,
                          ema_stats=ema_stats, treatment=treatment, protocol=lab_protocol,
                          decay=ema.decay)
        else:
            save_best(path, model, role=role, epoch=epoch_number, validation=public,
                      ema_stats=ema_stats, treatment=treatment, protocol=lab_protocol,
                      decay=ema.decay)
        best.update(epoch=epoch_number, validation=public)
        logger.info("新最佳权重（%s / %s）：epoch=%d val_mIoU=%.4f -> %s", role,
                    ema_module.ROLE_DESCRIPTIONS[role], epoch_number, public["miou_pct"], path)
        return True

    def record_epoch(epoch_index, *, train_steps, updates_epoch, loss_total, loss_main, lr_stats,
                     ema_stats, pair, train_seconds, train_peak):
        public_main = record.public_metrics(pair["main"])
        public_raw = record.public_metrics(pair["raw"])
        consider_best("main", public_main, epoch_index + 1, ema_stats)
        consider_best("raw", public_raw, epoch_index + 1, ema_stats)
        if scenes is not None:      # 场景矩阵存主结果（EMA），raw 的场景矩阵不重复存（README 记录）
            order = sorted(pair["main"]["scenes"])
            record.write_scene_confusion(
                scene_path, order, [pair["main"]["scenes"][scene] for scene in order],
                [pair["main"]["scene_frames"][scene] for scene in order],
                epoch_index + 1, scene_source)
            scene_frames = int(pair["main"]["frames"])
        else:
            record.write_scene_confusion(scene_path, ["<scene-id-missing>"],
                                         [pair["main"]["matrix"]], [pair["main"]["frames"]],
                                         epoch_index + 1, scene_source)
            scene_frames = int(pair["main"]["frames"])
        row = build_epoch_row(
            groups=len(optimizer.param_groups), epoch=epoch_index + 1, train_steps=train_steps,
            updates=updates_epoch, amp_skipped=train_steps - updates_epoch,
            loss_total=loss_total, loss_main=loss_main, lr_stats=lr_stats,
            main_metrics=pair["main"], raw_metrics=pair["raw"], main_best=bests["main"],
            raw_best=bests["raw"], ema_stats=ema_stats, train_seconds=train_seconds,
            main_seconds=pair["main_seconds"], raw_seconds=pair["raw_seconds"],
            train_peak=train_peak, main_peak=pair["main_peak"], raw_peak=pair["raw_peak"],
            scene_confusion=str(scene_path.relative_to(output)), scene_frames=scene_frames,
            scene_source=scene_source)
        record.write_epoch_row(epochs_csv, row, columns)
        logger.info("epoch=%d 两份验证：main(EMA)=%.4f %.1fs / raw=%.4f %.1fs "
                    "（同一验证集 frames=%d）", epoch_index + 1, public_main["miou_pct"],
                    pair["main_seconds"], public_raw["miou_pct"], pair["raw_seconds"],
                    public_main.get("frames"))

    start_epoch, next_batch, attempts, updates = 0, 0, 0, 0
    verified = False
    ema_initial = None
    pair = None

    def save_resume(epoch, batch):
        atomic_save({
            "epoch": epoch, "next_batch": batch, "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler else None,
            "attempts": attempts, "updates": updates,
            "best": {role: dict(item) for role, item in bests.items()},
            "ema": ema.state_dict(),
            "lab": {"treatment": treatment, "protocol": lab_protocol},
            "rng": {"python": random_module.getstate(), "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None},
        }, resume_path)

    def restore_resume():
        if not resume_path.is_file():
            raise SystemExit(f"--resume 但找不到 {resume_path}")
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if state["lab"] != {"treatment": treatment, "protocol": lab_protocol}:
            raise ValueError("检查点要求完全相同的实验组与训练协议（协议改动不能续训）")
        if (state["scaler"] is None) != (scaler is None):
            raise ValueError("检查点的 AMP 状态与当前协议不一致")
        model.load_state_dict({key.removeprefix("module."): value
                               for key, value in state["state_dict"].items()}, strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler:
            scaler.load_state_dict(state["scaler"])
        ema.load_state_dict(state["ema"], model)      # 影子必须在模型恢复之后装入
        rng = state["rng"]
        random_module.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(rng["cuda"])
        return state["epoch"], state["next_batch"], state["attempts"], state["updates"], state["best"]

    if args.resume:
        start_epoch, next_batch, attempts, updates, restored_best = restore_resume()
        for role in ema_module.ROLES:
            path = best_path if role == "main" else best_raw_path
            on_disk = load_best_metadata(path)
            candidates = [item for item in (restored_best.get(role), on_disk)
                          if item and item.get("validation") and item.get("epoch") is not None]
            if candidates:
                bests[role].update(**max(candidates, key=lambda item: (
                    item["validation"]["miou_pct"], item["epoch"])))
        verified = (output / "first_step.json").is_file()
        logger.info("续训：epoch=%d next_batch=%d attempts=%d updates=%d ema_updates=%d "
                    "最佳 main=%s raw=%s", start_epoch, next_batch, attempts, updates,
                    ema.updates, bests["main"]["epoch"], bests["raw"]["epoch"])
    else:
        # 首步校验用：初始影子的一份副本（首步通过后立即释放，不长驻显存）
        ema_initial = {name: value.clone() for name, value in ema.shadow.items()}

    started = time.perf_counter()
    with trajectory_path.open("a", encoding="utf-8", buffering=1) as trajectory:
        for epoch in range(start_epoch, values["epochs"]):
            epoch_value.value = epoch
            epoch_started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            loss_total = loss_main = 0.0
            train_steps = updates_epoch = 0
            ema_updates_before = ema.updates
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
                    ema.update(model)       # 只有真实成功更新才更新影子；AMP 跳步不动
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
                    if ema.updates != 1:
                        raise RuntimeError(f"首次成功更新后 EMA 更新计数应为 1，实际 {ema.updates}")
                    mismatched = None   # 逐位核对递推：shadow == 0.999×初始 + 0.001×当前
                    if ema_initial is not None:
                        mismatched = []
                        with torch.no_grad():
                            for name, param in model.named_parameters():
                                if not param.requires_grad:
                                    continue
                                expected = (ema_initial[name] * decay
                                            + param.detach() * (1.0 - decay))
                                if not torch.allclose(ema.shadow[name], expected,
                                                      rtol=1e-5, atol=1e-8):
                                    mismatched.append(name)
                    record.write_json(output / "first_step.json", {
                        "status": "passed", "treatment": treatment, "epoch": epoch,
                        "batch": batch_index, "loss": float(loss.detach()),
                        "attempts": attempts, "optimizer_updates": updates,
                        "amp": scaler is not None, "updated_parameters": changed,
                        "points": int(len(batch["coord"])),
                        "ema_updates": ema.updates,
                        "ema_decay": decay,
                        "ema_init": ema_module.INIT_SOURCE,
                        "ema_rule": "shadow = 0.999 × 初始影子 + 0.001 × 首步后参数",
                        "ema_rule_verified": (None if mismatched is None else not mismatched),
                        "ema_rule_mismatched_parameters": mismatched or [],
                        "ema_rule_note": ("续训且缺 first_step.json：没有初始影子副本，"
                                          "首步递推未逐位核对" if mismatched is None else
                                          "首步递推逐位核对通过" if not mismatched else "首步递推不一致"),
                    })
                    ema_initial = None      # 首步校验完成，释放初始影子副本
                    if mismatched:
                        raise RuntimeError(f"首步 EMA 递推与 0.999×初始 + 0.001×当前 不一致："
                                           f"{mismatched[:4]}")
                    verified = True
                    logger.info("首步验证通过：loss=%g 更新参数=%s ema_updates=%d",
                                float(loss.detach()), changed, ema.updates)
                    save_resume(epoch, batch_index + 1)
                elif not verified and not successful:
                    logger.info("AMP 跳步：attempt=%d loss=%g scale=%g -> %g（EMA 影子不动）",
                                attempts, float(loss.detach()), before_scale, after_scale)

                if attempts % 20 == 0 or batch_index + 1 == len(loader):
                    trajectory.write(json.dumps({
                        "epoch": epoch + 1, "step": batch_index + 1, "attempts": attempts,
                        "updates": updates, "ema_updates": ema.updates,
                        "lr": used_lrs,
                        "loss": float(loss.detach()), "points": int(len(batch["coord"])),
                        "wall_seconds": time.perf_counter() - started,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                    }, ensure_ascii=False) + "\n")
                    logger.info("epoch %d/%d batch %d/%d attempts=%d updates=%d ema_updates=%d "
                                "loss=%.6f", epoch + 1, values["epochs"], batch_index + 1,
                                len(loader), attempts, updates, ema.updates, float(loss.detach()))

            if ema.updates - ema_updates_before != updates_epoch:
                raise RuntimeError(f"本轮 EMA 更新数 {ema.updates - ema_updates_before} 与真实成功"
                                   f"更新数 {updates_epoch} 不同：影子更新与 AMP 跳步的交互错了")
            train_seconds = time.perf_counter() - epoch_started
            train_peak = torch.cuda.max_memory_allocated()
            ema_stats = ema.difference_stats(model)     # 影子与原参数的最大/平均差异
            mean_total = loss_total / max(train_steps, 1)
            mean_main = loss_main / max(train_steps, 1)
            pair = validate_pair(model, val_dataset, torch.device("cuda"), ema,
                                 base_eval.validation_miou, scenes=scenes)
            peak_seen = max(peak_seen, train_peak, pair["main_peak"], pair["raw_peak"])
            record_epoch(epoch, train_steps=train_steps, updates_epoch=updates_epoch,
                         loss_total=mean_total, loss_main=mean_main,
                         lr_stats={"first": lr_first, "last": lr_last,
                                   "min": lr_min, "max": lr_max},
                         ema_stats=ema_stats, pair=pair, train_seconds=train_seconds,
                         train_peak=train_peak)
            save_resume(epoch + 1, 0)
            logger.info("epoch %d 完成：loss=%.6f（主 %.6f）lr=%s train=%.1fs val=%.1fs+%.1fs "
                        "val_mIoU main=%.4f raw=%.4f ema_updates=%d diff_max=%.3g 已保存 %s",
                        epoch + 1, mean_total, mean_main,
                        [round(value, 8) for value in lr_last], train_seconds,
                        pair["raw_seconds"], pair["main_seconds"],
                        record.public_metrics(pair["main"])["miou_pct"],
                        record.public_metrics(pair["raw"])["miou_pct"], ema_stats["updates"],
                        ema_stats["max_abs_diff"], resume_path)

    require_effective_updates(updates)
    if pair is None:
        raise RuntimeError("本次运行没有跑任何训练轮（续训已到计划末尾），没有两份验证结果，"
                           "不能标记完成（也未删除恢复权重）")
    if ema.updates != updates:
        raise RuntimeError(f"EMA 更新数 {ema.updates} 与真实成功更新数 {updates} 不一致")
    for role in ema_module.ROLES:
        if bests[role]["validation"] is None:
            raise RuntimeError(f"{role} 没有任何验证结果，不能标记完成（也未删除恢复权重）")
    for role, path in (("main", best_path), ("raw", best_raw_path)):
        on_disk = load_best_metadata(path)
        if (not on_disk or on_disk.get("epoch") != bests[role]["epoch"]
                or on_disk.get("role") != role):
            raise RuntimeError(f"{role} 最佳权重文件缺失或记录不一致：{path} -> {on_disk}；"
                               "保留恢复权重，不标记完成")
    wall_seconds = time.perf_counter() - started
    summary = {
        "schema": "ptv3_ema_training_v1", "status": "completed",
        "groups": protocol_json.get("groups"),
        "baseline": protocol_json.get("baseline"), "protocol": protocol_json,
        "treatment": treatment, "initialization": "random",
        "model_config": paths["ptv3_config"],
        "model_config_source": paths["ptv3_config_source"],
        "data_root": paths["data_root"], "paths_file": paths["paths_file"],
        "epochs": values["epochs"], "plan_epochs": plan_epochs,
        "steps_per_epoch": len(loader), "total_steps": total_steps,
        "attempts": attempts, "updates": updates, "amp_skipped": attempts - updates,
        "ema": {
            "decay": decay, "init": ema_module.INIT_SOURCE, "update_rule": ema_module.UPDATE_RULE,
            "scope": "可训练参数（requires_grad=true），BN/其它 buffer 不进入影子",
            "bn_stats_during_ema_eval": "沿用当前模型（原参数）的 buffer",
            "updates": ema.updates,
            "primary_result": "ema",
            "secondary_result": "raw",
            "selection": "两套各自按自身验证 mIoU 选最佳；主结果预先指定为 EMA",
            "reporting_guard": "不采用“作者报告与自身 EMA 版取较高”（选择性报告）",
            "final_difference": ema.difference_stats(model),
        },
        "best_main": {"role": "main", "description": ema_module.ROLE_DESCRIPTIONS["main"],
                      "epoch": bests["main"]["epoch"],
                      "validation": bests["main"]["validation"],
                      "checkpoint": str(best_path)},
        "best_raw": {"role": "raw", "description": ema_module.ROLE_DESCRIPTIONS["raw"],
                     "epoch": bests["raw"]["epoch"],
                     "validation": bests["raw"]["validation"],
                     "checkpoint": str(best_raw_path)},
        "final_epoch_validation": {"main": record.public_metrics(pair["main"]),
                                   "raw": record.public_metrics(pair["raw"])},
        "train_frames": len(dataset), "validation_frames": len(val_dataset),
        "validation_runs_per_epoch": 2,
        "validation_grid": setup.grid_summary(cfg),
        "observation_epochs": list(pathmod.OBSERVATION_EPOCHS),
        "early_stop": "禁止（第 2/6/10/20/50 轮只是观察点；见 README）",
        "epochs_csv": str(epochs_csv), "trajectory": str(trajectory_path),
        "scene_confusion": str(scene_path), "scene_source": scene_source,
        "scene_confusion_role": "main（EMA）；raw 的场景矩阵未存",
        "scene_ids_resolved": scenes is not None,
        "wall_seconds": wall_seconds,
        "peak_gpu_bytes": peak_seen,
        "peak_gpu_mb": record.peak_mb(peak_seen),
        "torch": torch.__version__, "gpu": args.gpu, "command": " ".join(sys.argv),
    }
    record.write_json(output / "summary.json", summary)
    if resume_path.is_file():       # 正常完成：两套最佳权重与记录均落盘，恢复权重不再需要（AGENTS §4）
        resume_path.unlink()
        logger.info("已删除本次恢复权重：%s", resume_path)
    logger.info("训练完成：attempts=%d updates=%d ema_updates=%d best main=%s(%.4f) raw=%s(%.4f)",
                attempts, updates, ema.updates, bests["main"]["epoch"],
                bests["main"]["validation"]["miou_pct"], bests["raw"]["epoch"],
                bests["raw"]["validation"]["miou_pct"])


if __name__ == "__main__":
    main()
