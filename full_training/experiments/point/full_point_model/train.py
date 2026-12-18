"""§3.6 完整纯点整网 —— 真实训练入口（nuScenes-lidarseg 16 类 mIoU，`--ablation` 选组）。

**训练循环与协议沿用同组底座** `experiments/point/_ptv3_base/`（本文件只 import 它的
`paths`/`pipeline`/`setup`/`checkpoint`/`record`，不复制协议常量），实质改动只有四处：

1. **数据**：训练时以 0.5 概率做整束稀疏（复用 `beam_sparsify.augmentation.attach_sparsity`，
   在 `get_data` 处、几何增强/5 cm 体素化/Mix3D 之前）；`OriginDataset` 在 5 cm `GridSample`
   **之前**抓本帧未丢点，用 `model.origin_fields` 重建「原点 → 代表点」索引（稀疏化之后再建，
   推理不依赖线号）。
2. **网络**：`build_model` 之后按 `--ablation` 调对应构建函数装 E / U / 回填头（四个独立函数 +
   查表，不用 if/elif 拼模型）。
3. **损失**：由回填头组合（格内均衡原点 CE + 代表点 Lovász 各 1）；`loss_total` 记本组目标，
   `loss_main` 仍记代表点未加权 CE 以便与 P0 对照；分项写 `full_stats.jsonl`。
4. **记录**：每轮除底座全部字段外，另记主/辅损失分量、训练每帧点数（代表点/原点/比例）、
   回填头启用/关闭两套原点 mIoU（同一次骨干前向）、稀疏统计、E/U 机制统计、显存峰值。

协议（docs/EXPERIMENT_PROPOSALS.md §2.1/§2.2、§3.6；configs/full_point_50ep.json）：
50 轮完整训练、单卡全局 12、seed 28024989、随机初始化、AdamW wd 0.005、OneCycleLR
（pct_start 0.04 / div 10 / final 100）、原增强与 Mix3D 0.8、每轮普通验证按 5 cm 代表点 mIoU 选模、
AMP；第 2/6/10/20/50 轮只是观察点，**不允许提前结束**。五个消融各自独立训练、各自独立 `--out`。

用法（服务器，仓库根目录）：

    python experiments/point/full_point_model/train.py --paths configs/paths.local.json \\
        --config experiments/point/full_point_model/configs/full_point_50ep.json \\
        --ablation full --gpu 0 --out runs/full_point_model_full_r01
    # 消融：--ablation minus_beam|minus_encoder|minus_decoder|zero_geom（各自独立 --out）
    # 续训：同一 --out 加 --resume（必须沿用同一 --ablation）
    # CPU 结构自检：python experiments/point/full_point_model/smoke.py

产物：与底座相同（epochs.csv、trajectory.jsonl、scene_confusion.npz、summary.json、status.json、
config.py、first_step.json、train.log、model/model_best.pth；正常结束后删除 model_resume.pth），
另加 full_stats.jsonl（每轮损失分量/点数/回填头两套 mIoU/机制统计）。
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
sys.path.insert(0, str(BASE))       # 底座模块（paths/pipeline/setup/checkpoint/record）
sys.path.insert(0, str(HERE))       # 本目录的 model.py

import torch

import model as full
import paths as pathmod
import record

TREATMENT = full.TREATMENT
PROTOCOL_CONFIG = HERE / "configs" / "full_point_50ep.json"
ORIGIN_STATUS_KEY = full.ORIGIN_STATUS_KEY


def load_module(name, path):
    """按文件加载模块（本目录与底座都有 evaluate.py，显式按路径加载避免同名混淆）。"""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


evaluation = load_module("full_point_evaluate", HERE / "evaluate.py")
sys.path.insert(0, str(HERE))


# ------------------------------------------------------------------ 数据侧：原点逆索引
class OriginDataset:
    def __init__(self, source, owner):
        import pipeline
        self.source = source
        owner.transform = pipeline.OriginTransform(owner.transform)

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        data = self.source[index]
        count = len(data["origin_segment"])
        data[ORIGIN_STATUS_KEY] = {"origin_points": count, "rep_points": len(data["coord"]),
                                   "cell_strict": count, "cell_nearest": 0, "cell_unmatched": 0}
        return data


def merge_origin(metas):
    """一批的帧级原点统计（每帧点数与格对齐来源），写进每轮记录。"""
    frames = len(metas)
    strict = sum(int(meta.get("cell_strict") or 0) for meta in metas)
    nearest = sum(int(meta.get("cell_nearest") or 0) for meta in metas)
    return {"frames": frames,
            "origin_points": int(sum(int(meta.get("origin_points") or 0) for meta in metas)),
            "rep_points": int(sum(int(meta.get("rep_points") or 0) for meta in metas)),
            "cell_strict": strict, "cell_nearest": nearest,
            "cell_unmatched": int(sum(int(meta.get("cell_unmatched") or 0) for meta in metas))}


class FullCollator:
    """先摘掉帧级原点统计，再交给内层 collate（含稀疏统计与 Mix3D）。"""

    def __init__(self, inner):
        self.inner = inner

    def __call__(self, batch):
        metas = [item.pop(ORIGIN_STATUS_KEY) for item in batch]
        packed = self.inner(batch)
        packed.origin = merge_origin(metas)
        return packed


def empty_origin_stats():
    return {"frames": 0, "origin_points": 0, "rep_points": 0,
            "cell_strict": 0, "cell_nearest": 0, "cell_unmatched": 0}


def accumulate_origin(stats, batch_meta):
    for key in stats:
        stats[key] += int(batch_meta.get(key) or 0)
    return stats


def origin_row(epoch, stats):
    return {"epoch": int(epoch), **{key: int(value) for key, value in stats.items()},
            "origin_rep_ratio": (stats["origin_points"] / stats["rep_points"]
                                 if stats["rep_points"] else None),
            "cell_strict_fraction": (stats["cell_strict"] / stats["origin_points"]
                                     if stats["origin_points"] else None),
            "cell_nearest_fraction": (stats["cell_nearest"] / stats["origin_points"]
                                      if stats["origin_points"] else None)}


# ------------------------------------------------------------------ 参数分组核对
def verify_groups(optimizer, model, values, plan):
    """新增层（U 细节头/回填头/区域摘要）必须落 0.002 组；E 的替代编码块留在 block 组。"""
    identifiers = {}
    for name, parameter in model.named_parameters():
        for prefix in full.NEW_LAYER_PREFIXES:
            if prefix in name:
                identifiers.setdefault(prefix, set()).add(id(parameter))
    if not identifiers:
        raise SystemExit("没有任何新增层参数：消融装配错了（回填头一定会有参数）")
    group_lr = {id(parameter): float(group["lr"])
                for group in optimizer.param_groups for parameter in group["params"]}
    report = {}
    for prefix, ids in identifiers.items():
        lrs = {group_lr.get(identifier) for identifier in ids}
        if None in lrs:
            raise SystemExit(f"{prefix} 有参数不在优化器里")
        if any(abs(lr - values["max_lr"]) > 1e-12 for lr in lrs):
            raise SystemExit(f"{prefix} 应全部在 {values['max_lr']} 组（新增层取 0.002），"
                             f"实际 lr={sorted(lrs)}")
        report[prefix] = {"tensors": len(ids), "lr": sorted(lrs)}
    if plan["use_encoder"]:
        block_ids = {id(parameter) for name, parameter in model.named_parameters()
                     if name.startswith("backbone.enc.") and ".blocks." in name}
        lrs = {group_lr.get(identifier) for identifier in block_ids}
        if not block_ids or None in lrs:
            raise SystemExit("E 的替代编码块参数不在优化器里")
        if any(abs(lr - values["block_lr"]) > 1e-12 for lr in lrs):
            raise SystemExit(f"E 的替代编码块应留在 block 组（{values['block_lr']}），"
                             f"实际 lr={sorted(lrs)}")
        report["encoder_blocks"] = {"tensors": len(block_ids), "lr": sorted(lrs)}
    return report


# ------------------------------------------------------------------ 命令行
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", required=True,
                        help="paths.local.json（ditr_root/data_root/ptv3_config/hf_cache）")
    parser.add_argument("--config", default=str(PROTOCOL_CONFIG), help="本实验协议 JSON")
    parser.add_argument("--ablation", required=True, choices=full.ABLATIONS,
                        help="full|minus_beam|minus_encoder|minus_decoder|zero_geom（各自独立训练）")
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
    for name, parameter in sorted(model.named_parameters(), key=lambda item: item[1].numel()):
        if parameter.requires_grad and parameter.grad is not None and bool(
                parameter.grad.detach().ne(0).any()):
            watched.append((name, parameter, parameter.detach().clone()))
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
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol_json)
    if protocol_json.get("treatment") != TREATMENT:
        raise SystemExit(f"协议 JSON 的 treatment 应为 {TREATMENT}，"
                         f"实际 {protocol_json.get('treatment')}")
    plan = full.ablation_plan(args.ablation, protocol_json)
    settings = full.head_settings(protocol_json)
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
    sys.path.insert(0, paths["ditr_root"])
    os.chdir(paths["ditr_root"])

    status_path = output / "status.json"

    def write_status(status, **extra):
        record.write_json(status_path, {"status": status, "treatment": TREATMENT,
                                        "ablation": args.ablation, **extra})

    write_status("running", gpu=args.gpu, epochs=values["epochs"], plan_epochs=plan_epochs)
    try:
        run(protocol_json, values, plan_epochs, paths, output, args, plan, settings)
    except BaseException as error:
        write_status("failed", error=f"{type(error).__name__}: {error}")
        raise
    write_status("completed")


def run(protocol_json, values, plan_epochs, paths, output, args, plan, settings):
    from pointcept.engines.defaults import default_setup
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.utils.env import set_seed
    from pointcept.utils.logger import get_root_logger

    import checkpoint
    import pipeline
    import setup

    ablation = plan["ablation"]
    cfg = setup.build_config(paths, values, output)
    cfg = default_setup(cfg)
    set_seed(values["seed"])
    logger = get_root_logger(log_file=str(output / "train.log"),
                             file_mode="a" if args.resume else "w")

    # 整束稀疏：原点号透传只在协议要求时打开（本组默认关闭，见 configs 的 passthrough_note）
    sparsity_settings = None
    passthrough = None
    if plan["beam"]:
        sparsity_settings = full.sparsity_data_settings(protocol_json, "beam")
        if sparsity_settings["passthrough_origin_index"]:
            passthrough = full.augmentation.enable_origin_index_passthrough(
                cfg.data.train.transform)
    cfg.dump(str(output / "config.py"))
    logger.info("模型配置：%s（%s）", paths["ptv3_config"], paths["ptv3_config_source"])
    logger.info("协议：ablation=%s epochs=%d plan_epochs=%d batch=%d seed=%d lr=%g/%g wd=%g "
                "mix_prob=%g amp=%s", ablation, values["epochs"], plan_epochs,
                values["batch_size"], values["seed"], values["max_lr"], values["block_lr"],
                values["weight_decay"], values["mix_prob"], cfg.enable_amp)
    logger.info("采样网格：%s", setup.grid_summary(cfg))
    logger.info("随机初始化：不加载任何权重（initialization=random）")
    logger.info("消融：%s", json.dumps(plan, ensure_ascii=False))
    if sparsity_settings is not None:
        logger.info("整束稀疏：prob=%g ratio=%g ring_source=%s passthrough=%s",
                    sparsity_settings["prob"], sparsity_settings["ratio"],
                    sparsity_settings["ring_source"],
                    json.dumps(passthrough, ensure_ascii=False))
    else:
        logger.info("整束稀疏：关闭（minus_beam 的数据侧消融）")

    resume_path = output / "model/model_resume.pth"
    best_path = output / "model/model_best.pth"
    epochs_csv = output / "epochs.csv"
    stats_path = output / "full_stats.jsonl"
    trajectory_path = output / "trajectory.jsonl"
    scene_path = output / "scene_confusion.npz"
    ignore_value = setup.ignore_index(cfg)
    lab_protocol = {"config": protocol_json, "values": values, "plan_epochs": plan_epochs,
                    "ablation": ablation}

    # 数据：官方 base 配置原样 + 按 epoch 确定性 RNG 隔离
    context = mp.get_context("spawn")
    epoch_value = context.Value("q", 0)
    dataset = build_dataset(cfg.data.train)
    if not len(dataset):
        raise SystemExit("训练集为空")
    source = dataset
    owner = dataset
    if sparsity_settings is not None:
        sparse_view = full.augmentation.attach_sparsity(
            dataset, sparsity_settings, seed=values["seed"], epoch_value=epoch_value)
        source, owner = sparse_view, sparse_view.dataset
    origin_view = OriginDataset(source, owner)
    paired = pipeline.PairedDataset(origin_view, epoch_value, values["seed"])
    inner_collate = pipeline.PairedCollator(point_collate_fn, values["mix_prob"], values["seed"])
    if sparsity_settings is not None:
        inner_collate = full.augmentation.SparseCollator(inner_collate)
    loader = pipeline.build_train_loader(
        values, dataset=paired,
        sampler=pipeline.EpochSampler(paired, epoch_value, values["seed"]),
        context=context, collate_fn=FullCollator(inner_collate),
        worker_init_fn=pipeline.initialize_worker)
    if not len(loader):
        raise SystemExit("训练集小于一个 batch")
    logger.info("训练集就绪：frames=%d workers=%d batch=%d steps/epoch=%d 原点逆索引来源=%s",
                len(dataset), loader.num_workers, loader.batch_size, len(loader),
                "5 cm GridSample 之前的本帧全点（稀疏后）")

    val_dataset = build_dataset(cfg.data.val)
    if len(val_dataset) != values["validation_frames"]:
        raise SystemExit(f"验证集帧数 {len(val_dataset)} 与协议登记值 "
                         f"{values['validation_frames']} 不一致，拒绝按错误数据训练")
    val_view = OriginDataset(val_dataset, val_dataset)
    logger.info("验证集就绪：frames=%d（每轮普通验证：代表点选模 + 回填头两套原点结果）",
                len(val_dataset))

    scenes, scene_source = record.scene_ids(val_dataset.data_list, paths.get("info"),
                                            pathmod.scene_samples_path(paths))
    if scenes is None:
        logger.warning("场景标识缺失：%s；scene_confusion.npz 降级为单条全场矩阵", scene_source)
    else:
        logger.info("场景标识就绪：%d 帧 / %d 场景（%s）", len(val_dataset),
                    len(set(scenes)), scene_source)

    # 网络：按 --ablation 查表装配（E → U → 回填头）
    api, api_source = full.upstream_api()
    model = setup.build_training_model(cfg.model)
    model.custom_loss = True
    baseline_parameters = int(sum(parameter.numel() for parameter in model.parameters()))
    if plan["use_encoder"]:
        probe = full.require_spconv()
        logger.info("稀疏卷积后端：spconv %s", probe["spconv"]["detail"])
    if ablation == "minus_beam":
        logger.info("minus_beam：网络与 full 完全相同（E+U+回填头 geom），只关闭训练期整束稀疏")
    install_report = full.build_for_ablation(model, api, protocol_json, ablation)
    full.verify_installed(install_report, protocol_json)
    logger.info("整网装配：%s", full.describe(install_report))
    logger.info("上游 PTv3 API：%s", api_source)
    new_parameters = sum(int(value) for value in install_report["params"]["new"].values())
    total_parameters = install_report["params"]["total"]
    logger.info("参数量：P0 总 %d → 本组总 %d（%+d）；新增层 %d（%.4f%%）；回填头公式 %d",
                baseline_parameters, total_parameters,
                total_parameters - baseline_parameters, new_parameters,
                100.0 * new_parameters / max(total_parameters, 1),
                install_report["params"]["head_formula"])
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
    groups_report = verify_groups(optimizer, model, values, plan)
    logger.info("参数分组：%s", json.dumps(groups_report, ensure_ascii=False))

    best = {"epoch": None, "validation": None}
    peak_seen = 0
    sparsity_totals = full.augmentation.empty_epoch_stats()
    origin_totals = empty_origin_stats()

    def validate():
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        metrics = evaluation.validation_metrics(model, val_view, torch.device("cuda"),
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
                                 protocol=lab_protocol, epoch=epoch_index + 1,
                                 validation=public)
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
            if plan["use_encoder"]:
                full.encoder.reset_encoder_stats(model)
            loss_total = loss_main = 0.0
            loss_parts_sum = {"origin_ce_weighted": 0.0, "origin_ce_raw": 0.0,
                             "lovasz_raw": 0.0, "lovasz_weighted": 0.0}
            train_steps = updates_epoch = 0
            epoch_sparsity = full.augmentation.empty_epoch_stats()
            epoch_origin = empty_origin_stats()
            lr_first = [group["lr"] for group in optimizer.param_groups]
            lr_last, lr_min, lr_max = list(lr_first), list(lr_first), list(lr_first)
            model.train()
            for batch_index, packed in enumerate(iter(loader)):
                if epoch == start_epoch and batch_index < next_batch:
                    continue
                batch = packed.tensors()
                if sparsity_settings is not None:
                    full.augmentation.accumulate_epoch_stats(
                        epoch_sparsity, getattr(packed, "sparse", None))
                accumulate_origin(epoch_origin, getattr(packed, "origin", empty_origin_stats()))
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
                log_step = (attempts + 1) % 20 == 0 or batch_index + 1 == len(loader)
                grad_norm = None
                if cfg.clip_grad is not None:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
                elif log_step:
                    grad_norm = torch.stack([p.grad.detach().float().norm()
                                             for p in model.parameters() if p.grad is not None]).norm()

                watched, finite = [], True
                if not verified:
                    grads = [parameter.grad for parameter in model.parameters()
                             if parameter.requires_grad and parameter.grad is not None]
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
                for key, value in (result.get("loss_parts") or {}).items():
                    if key in loss_parts_sum:
                        loss_parts_sum[key] += float(value)
                with torch.no_grad():       # 代表点未加权 CE：只记录，便于与 P0 的 CE 对照
                    main_loss = torch.nn.functional.cross_entropy(
                        result["seg_logits"].float().reshape(-1, record.CLASSES),
                        batch["segment"].reshape(-1), ignore_index=ignore_value)
                loss_main += float(main_loss)

                if not verified and successful:
                    changed = [name for name, parameter, before in watched
                               if not torch.equal(parameter.detach(), before)]
                    if not changed:
                        raise RuntimeError("首次优化器更新没有产生任何参数变化")
                    record.write_json(output / "first_step.json", {
                        "status": "passed", "treatment": TREATMENT, "ablation": ablation,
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

                if log_step:
                    trajectory.write(json.dumps({
                        "epoch": epoch + 1, "step": batch_index + 1, "attempts": attempts,
                        "updates": updates, "lr": used_lrs,
                        "grad_norm": float(grad_norm) if torch.isfinite(grad_norm) else None,
                        "amp": scaler is not None, "step_applied": successful,
                        "scale_before": before_scale, "scale_after": after_scale,
                        "loss": float(loss.detach()), "points": int(len(batch["coord"])),
                        "loss_parts": result.get("loss_parts"),
                        "origin_points": int(len(batch["origin_segment"])),
                        "wall_seconds": time.perf_counter() - started,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                    }, ensure_ascii=False) + "\n")
                    logger.info("epoch %d/%d batch %d/%d attempts=%d updates=%d loss=%.6f "
                                "代表点=%d 原点=%d", epoch + 1, values["epochs"], batch_index + 1,
                                len(loader), attempts, updates, float(loss.detach()),
                                int(len(batch["coord"])), int(len(batch["origin_segment"])))

            train_seconds = time.perf_counter() - epoch_started
            train_peak = torch.cuda.max_memory_allocated()
            mean_total = loss_total / max(train_steps, 1)
            mean_main = loss_main / max(train_steps, 1)
            head_stats = full.head.collect_backfill_stats(model, reset=True)
            decoder_stats = full.decoder.collect_decoder_stats(model, reset=True)
            encoder_stats = full.encoder.encoder_stats(model) if plan["use_encoder"] else None
            accumulate_origin(origin_totals, epoch_origin)
            if sparsity_settings is not None:
                full.augmentation.accumulate_epoch_stats(sparsity_totals, {
                    "frames": epoch_sparsity["frames"],
                    "sparse_frames": epoch_sparsity["sparse_frames"],
                    "points": epoch_sparsity["points"], "removed": epoch_sparsity["removed"],
                    "approx_frames": epoch_sparsity["approx_frames"],
                    "synced_frames": epoch_sparsity["synced_frames"],
                    "ratios": epoch_sparsity["ratios"],
                    "beam_counts": epoch_sparsity["beam_counts"],
                    "touched_counts": epoch_sparsity["touched_counts"],
                    "ring_sources": epoch_sparsity["ring_sources"]})
                sparsity_row = full.augmentation.epoch_stats_row(epoch + 1, epoch_sparsity)
            else:
                sparsity_row = None
            validation, val_seconds, val_peak = validate()
            peak_seen = max(peak_seen, train_peak, val_peak)
            origin_metrics = validation.get("origin") or {}
            loss_parts_mean = {key: value / max(train_steps, 1)
                               for key, value in loss_parts_sum.items()}
            final_stats = {
                "epoch": epoch + 1, "ablation": ablation,
                "loss_parts_mean": loss_parts_mean,
                "train_points": origin_row(epoch + 1, epoch_origin),
                "sparsity": sparsity_row,
                "validation_origin": origin_metrics,
                "backfill": head_stats, "decoder": decoder_stats, "encoder": encoder_stats,
                "train_peak_gpu_mb": record.peak_mb(train_peak),
                "val_peak_gpu_mb": record.peak_mb(val_peak),
            }
            with stats_path.open("a", encoding="utf-8", buffering=1) as handle:
                handle.write(json.dumps(final_stats, ensure_ascii=False) + "\n")
            off = (origin_metrics.get("head_off") or {}).get("miou_pct")
            on = (origin_metrics.get("head_on") or {}).get("miou_pct")
            logger.info("epoch %d 统计：损失分量 加权CE=%.4f/原值=%.4f Lovász=%.4f/%.4f；"
                        "每帧 代表点=%.1f 原点=%.1f（比 %.3f，格对齐严格 %.4f）；"
                        "验证 代表点 mIoU=%.4f，原点 关闭=%s 启用=%s；稀疏=%s",
                        epoch + 1, loss_parts_mean["origin_ce_weighted"],
                        loss_parts_mean["origin_ce_raw"], loss_parts_mean["lovasz_raw"],
                        loss_parts_mean["lovasz_weighted"],
                        epoch_origin["rep_points"] / max(epoch_origin["frames"], 1),
                        epoch_origin["origin_points"] / max(epoch_origin["frames"], 1),
                        (epoch_origin["origin_points"] / epoch_origin["rep_points"]
                         if epoch_origin["rep_points"] else float("nan")),
                        (epoch_origin["cell_strict"] / epoch_origin["origin_points"]
                         if epoch_origin["origin_points"] else float("nan")),
                        validation["miou_pct"],
                        "n/a" if off is None else f"{off:.4f}",
                        "n/a" if on is None else f"{on:.4f}",
                        "关闭" if sparsity_row is None else
                        f"{sparsity_row['removed_fraction']:.4f}")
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

    if updates <= 0:
        raise RuntimeError("训练结束但没有任何有效参数更新（全部被 AMP 跳过），不能标记为完成")
    if best["validation"] is None:
        raise RuntimeError("训练结束但没有产生任何验证结果，不能标记为完成（也未删除恢复权重）")
    on_disk = checkpoint.load_best_metadata(best_path)
    if not on_disk or on_disk.get("epoch") != best["epoch"]:
        raise RuntimeError(f"最佳权重文件缺失或记录不一致：{best_path} -> {on_disk}；"
                           "保留恢复权重，不标记完成")
    summary = {
        "schema": "full_point_model_train_v1", "status": "completed",
        "baseline": protocol_json.get("baseline"), "protocol": protocol_json,
        "treatment": TREATMENT, "ablation": ablation, "ablation_plan": plan,
        "initialization": "random",
        "model_config": paths["ptv3_config"],
        "model_config_source": paths["ptv3_config_source"],
        "data_root": paths["data_root"], "paths_file": paths["paths_file"],
        "install_report": install_report, "model_api_source": api_source,
        "parameters": {"baseline": baseline_parameters, "total": total_parameters,
                       "delta": total_parameters - baseline_parameters,
                       "new": install_report["params"]["new"],
                       "new_total": new_parameters,
                       "new_ratio_pct": 100.0 * new_parameters / max(total_parameters, 1),
                       "head_formula": install_report["params"]["head_formula"],
                       "optimizer_groups": groups_report},
        "sparsity": {"enabled": sparsity_settings is not None,
                     "settings": sparsity_settings,
                     "proto": protocol_json.get("sparsity"),
                     "passthrough": passthrough,
                     "epoch_totals": full.augmentation.epoch_stats_row(
                         values["epochs"], sparsity_totals)
                     if sparsity_settings is not None else None},
        "origin_index": {"source": "5 cm GridSample 之前的本帧全点（稀疏后、增强后）",
                         "epoch_totals": origin_row(values["epochs"], origin_totals),
                         "two_level_mapping": "训练：本帧全点→5 cm 代表点；"
                                              "评测：片段 index + 帧 inverse 复合"},
        "loss": "格内均衡原点 CE（每 5 cm 格总权重 1，权重 1）+ 代表点 Lovász（权重 1）",
        "loss_parts_note": "loss_total 为本组目标；loss_main 为代表点未加权 CE（与 P0 对照用）；"
                           "分项原值/加权值见 full_stats.jsonl",
        "validation_point_level": "代表点（官方 data.val 采样口径，与 P0 选模口径相同）；"
                                  "同一次前向另记回填头启用/关闭两套原点结果",
        "epochs": values["epochs"], "plan_epochs": plan_epochs,
        "steps_per_epoch": len(loader), "total_steps": total_steps,
        "attempts": attempts, "updates": updates, "amp_skipped": attempts - updates,
        "train_frames": len(dataset), "validation_frames": len(val_dataset),
        "validation_grid": setup.grid_summary(cfg),
        "observation_epochs": list(pathmod.OBSERVATION_EPOCHS),
        "early_stop": "禁止（第 2/6/10/20/50 轮只是观察点；见 README）",
        "best_epoch": best["epoch"], "best_validation": best["validation"],
        "best_checkpoint": str(best_path), "resume_checkpoint": str(resume_path),
        "epochs_csv": str(epochs_csv), "full_stats": str(stats_path),
        "trajectory": str(trajectory_path), "scene_confusion": str(scene_path),
        "scene_source": scene_source, "scene_ids_resolved": scenes is not None,
        "stats_last_epoch": final_stats,
        "wall_seconds": time.perf_counter() - started,
        "peak_gpu_bytes": peak_seen, "peak_gpu_mb": record.peak_mb(peak_seen),
        "torch": torch.__version__, "gpu": args.gpu, "command": " ".join(sys.argv),
    }
    record.write_json(output / "summary.json", summary)
    if resume_path.is_file():       # 正常完成：最佳权重与记录落盘，恢复权重不再需要（AGENTS §4）
        resume_path.unlink()
        logger.info("已删除本次恢复权重：%s", resume_path)
    logger.info("训练完成：ablation=%s attempts=%d updates=%d best_epoch=%s val_mIoU=%.4f",
                ablation, attempts, updates, best["epoch"], best["validation"]["miou_pct"])


if __name__ == "__main__":
    main()
