"""逐尺度分工（scale_division）—— 训练入口（torchrun，50 轮 DITR D0 协议，四组各训一次）。

协议：照抄 ``experiments/fusion/_ditr_base``（上游 DITR ``f66d1da`` + 作者 nuScenes image
配置；默认单卡 12、可选双卡各 6；``DistributedSampler``；不开 SyncBN；AMP 与 FlashAttention 按
上游配置；seed 24549500；整网初始权重为空、DINOv2-L 从 ``hf_cache`` 离线加载后冻结；50 轮、
每轮普通验证；OneCycleLR 以 50 轮总步数构建（pct_start 0.04 / div 10 / final_div 100），
block 组 0.0002、其余 0.002；AdamW wd 0.005；Mix3D 0.8；选模=六路正常输入普通验证全场
mIoU 最高）。**本文件只替换 ``install`` 与记录字段**，协议常量一个字不改。

用法（服务器，工作目录为仓库根；四组各一个 --out）：

    torchrun --standalone --nproc_per_node=1 experiments/fusion/scale_division/train.py \\
        --paths configs/paths.local.json \\
        --config experiments/fusion/scale_division/configs/scale_division_50ep.json \\
        --treatment coarsest_only --out runs/scale_division_50ep/coarsest_only
    # 四组：four_layer / coarsest_only / coarse_semantic_fine_detail / same_capacity_point
    # 续训：同一 --out 加 --resume（每轮末覆盖 model/model_resume.pth）
    # 自检（无数据/GPU）：... train.py --self-check

产物（``--out`` 下）：``model/model_best.pth``（验证最佳，评测只读它）、
``model/model_resume.pth``（覆盖式断点，正常结束后删除）、``epochs.csv``（每轮一行，含逐类
IoU/TP/FP/FN/支持数与逐层视觉统计）、``trajectory.jsonl``（每 20 步，含当步逐层统计）、
``scene_confusion.npz``、``summary.json``、``status.json``、``config.py``、``train.log``、
``first_step.json``。
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ditr_base"
for _entry in (str(BASE), str(HERE)):
    if _entry in sys.path:
        sys.path.remove(_entry)
    sys.path.insert(0, _entry)      # 本目录必须在最前：_ditr_base 也有 evaluate.py 等同名模块
PROJECT_ROOT = HERE.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import numpy as np
import torch
import torch.distributed as dist

import model as experiment_model

DEFAULT_CONFIG = HERE / "configs/scale_division_50ep.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", help="paths.json（ditr_root/config/data_root/hf_cache/info）")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="协议 JSON")
    parser.add_argument("--treatment", choices=experiment_model.TREATMENTS,
                        help="四组之一（每组各自完整 50 轮、互不共享权重）")
    parser.add_argument("--out", help="输出目录（新运行拒绝覆盖已有目录）")
    parser.add_argument("--probe-batch", type=int, metavar="N",
                        help="单卡实测每批 N 帧，3 次更新与 2 帧验证，最多 5 批，不保存权重")
    parser.add_argument("--resume", action="store_true", help="从本 run 的 model/model_resume.pth 续训")
    parser.add_argument("--epochs", type=int,
                        help="只用于服务器链路验证：覆盖实际训练轮数；调度仍按协议总轮数构建")
    parser.add_argument("--self-check", action="store_true",
                        help="无数据/GPU：协议常量、四组装配语义、逐层统计、指标折算自检")
    return parser.parse_args()


def prepare_output(path, resume, rank):
    """新运行不得覆盖已有目录；只有 --resume 才复用原目录。"""
    path = Path(path)
    if resume:
        if not path.is_dir():
            raise SystemExit(f"--resume 但目录不存在：{path}")
        return path
    if rank == 0:
        try:
            path.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            raise SystemExit(f"输出目录已存在，拒绝覆盖：{path}（续训请加 --resume）") from None
    return path


def snapshot_parameters(model, limit=4):
    """优化器更新**之前**记录"梯度非零"的小参数快照（首步更新校验用）。"""
    watched = []
    for name, param in sorted(model.named_parameters(), key=lambda item: item[1].numel()):
        if param.requires_grad and param.grad is not None and bool(param.grad.detach().ne(0).any()):
            watched.append((name, param, param.detach().clone()))
            if len(watched) == limit:
                break
    return watched


def check_finite_loss(loss, where):
    if not bool(torch.isfinite(loss.detach())):
        raise RuntimeError(f"非有限 loss：{where}")


def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    if args.self_check:
        import smoke

        passed = smoke.run_checks(config_path)
        protocol_for_check = json.loads(config_path.read_text(encoding="utf-8"))
        if (protocol_for_check.get("v3") or {}).get("enabled"):
            from experiments.v3 import selfcheck

            passed = selfcheck.check_training_config(
                config_path, expected_family="scale_division",
                expected_group="F04b") + list(passed)
        print("自检通过：")
        for name in passed:
            print(f"  - {name}")
        return
    if not args.paths or not args.out or not args.treatment:
        raise SystemExit("训练需要 --paths、--out 与 --treatment（--self-check 除外）")
    import paths as paths_module

    protocol = json.loads(config_path.read_text(encoding="utf-8"))
    if (protocol.get("v3") or {}).get("enabled") and protocol["v3"].get("train_view") not in ("six", "only_front"):
        raise SystemExit("V3 融合训练要求 six 或 only_front 视野")
    if args.treatment not in protocol["treatments"]:
        raise SystemExit(f"协议 JSON 里没有组别 {args.treatment}（{list(protocol['treatments'])}）")
    paths = paths_module.load(args.paths)
    output = paths_module.absolute(args.out)
    total_epochs = args.epochs or protocol["protocol"]["epochs"]
    if total_epochs > protocol["protocol"]["epochs"]:
        raise SystemExit("--epochs 不能超过协议轮数（OneCycle 计划按协议总轮数构建）")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)

    dist.init_process_group(backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    status_path = None
    try:
        import setup
        setup.training_layout(protocol, world, args)
        output = prepare_output(output, args.resume, rank)
        dist.barrier()
        status_path = output / "status.json"

        def write_status(status, **extra):
            if rank == 0:
                payload = {"status": status, "rank_world": [rank, world],
                           "total_epochs": total_epochs, "treatment": args.treatment,
                           "plan_epochs": protocol["protocol"]["epochs"], **extra}
                status_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                                       encoding="utf-8")

        write_status("probing" if args.probe_batch else "running",
                     batch_size=protocol["protocol"]["batch_size"])
        provenance = paths_module.enter_upstream(paths)
        run(protocol, paths, output, args, total_epochs, rank, world, local_rank,
            provenance, write_status)
    except BaseException as error:
        try:
            if rank == 0 and status_path is not None:
                status_path.write_text(json.dumps(
                    {"status": "failed", "error": f"{type(error).__name__}: {error}"},
                    ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        finally:
            dist.destroy_process_group()
        raise
    dist.destroy_process_group()


def run(protocol, paths, output, args, total_epochs, rank, world, local_rank,
        provenance, write_status):
    import timm  # noqa: F401  上游 build_model 内部用 timm 建 DINOv2（离线缓存）
    from pointcept.datasets import build_dataset
    from pointcept.engines.defaults import default_setup
    from pointcept.utils.env import set_seed
    from pointcept.utils.logger import get_root_logger
    import pointcept.models.point_transformer_v3.point_transformer_v3m1_image as image_module

    import checkpoint
    import pipeline
    import record
    import setup

    body = protocol["protocol"]
    treatment = args.treatment
    v3_enabled = bool((protocol.get("v3") or {}).get("enabled"))
    # 旧协议四组各自是独立 run：run_id 带组别；V3 使用生成的唯一 run_id（组别单列在 v3.treatment）
    run_protocol = protocol if v3_enabled else dict(protocol, id=f"{protocol['id']}__{treatment}")
    device = torch.device(f"cuda:{local_rank}")
    # 注意：base 的 setup.build_config 读的是**协议体**的顶层键（seed/epochs/max_lr/...），
    # 它们在 config JSON 的 "protocol" 下面；这里传 body，不能传整份 JSON（也不要改底座）。
    cfg, audit = setup.build_config(paths, body, output, evaluate=False)
    cfg = default_setup(cfg)
    set_seed(body["seed"])
    log_name = "train.log" if rank == 0 else f"train.rank{rank}.log"
    logger = get_root_logger(log_file=str(output / log_name),
                             file_mode="a" if args.resume else "w")
    if rank == 0:
        cfg.dump(str(output / "config.py"))

    # ---- 模型：空整网权重 + 真实视觉初始化来源（实测可用 paths.weight 的 ViT，正式训练由上游加载）+ 冻结 + 组别装配
    stats = experiment_model.LevelStats(enabled=True)
    model, vision_init = setup.build_training_model(
        cfg.model, paths, probe=bool(args.probe_batch) and not (protocol.get("v3") or {}).get("enabled"))
    install_audit = experiment_model.install(
        model, image_module, treatment, stats,
        patch_size=protocol["image"]["patch_size"])
    install_audit["label"] = protocol["treatments"][treatment]["label"]
    frozen = pipeline.freeze_vision(model)
    from experiments.v3.host_conditions import install_host_conditions
    install_host_conditions(model, image_module, protocol)
    model = model.cuda(local_rank)
    model = setup.build_ddp(model, local_rank, body)
    pipeline.verify_vision_frozen(model)
    init_info = {"initial_weight": "empty", "dino": vision_init,
                 "dino_config_switch": audit["dinov2_frozen_config"],
                 "frozen": frozen, "hf_offline": provenance.get("hf_offline"),
                 "treatment": treatment, "install": install_audit,
                 "note": "未加载任何整网权重；DINO 来源见 dino.source（正式训练 timm_pretrained/HF_HOME 离线缓存，"
                         "实测 probe 可只用 paths.weight 中的 ViT 参数）"}
    logger.info("模型就绪：treatment=%s world=%d frozen=%s install=%s", treatment, world,
                frozen, install_audit)

    # ---- 数据：训练 + 普通验证（恒等增强、六路正常）
    from experiments.v3 import data_wiring

    dataset = data_wiring.configure_dataset(build_dataset(cfg.data.train), protocol, training=True)
    if not len(dataset):
        raise SystemExit("训练集为空")
    sampler = pipeline.build_sampler(dataset, body, rank, world)
    loader = pipeline.build_train_loader(body, dataset, sampler,
                                         pipeline.mix3d_collator(cfg), pipeline.spawn_context())
    if not len(loader):
        raise SystemExit("训练集小于一个 batch")
    val_dataset = data_wiring.configure_dataset(build_dataset(cfg.data.val), protocol, training=False)
    if len(val_dataset) != record.VALIDATION_FRAMES:
        raise SystemExit(f"普通验证帧数 {len(val_dataset)} 与协议登记值 "
                         f"{record.VALIDATION_FRAMES} 不一致（不静默评测子集）")
    scene_mapping = record.frame_scene_map(paths, [val_dataset.get_data_name(i) for i in range(len(val_dataset))])
    scene_tokens, scene_rows = record.scene_layout(
        scene_mapping, [val_dataset.get_data_name(i) for i in range(len(val_dataset))])
    logger.info("数据就绪：train=%d val=%d scenes=%d workers=%d steps/rank/epoch=%d",
                len(dataset), len(val_dataset), len(scene_tokens), loader.num_workers, len(loader))

    # ---- 优化器/调度：OneCycle 以协议总步数构建（不因 --epochs 缩短计划）
    total_steps = body["epochs"] * len(loader)
    cfg.scheduler.total_steps = total_steps
    optimizer = setup.build_training_optimizer(cfg, model)
    scheduler = setup.build_training_scheduler(cfg.scheduler, body, optimizer, total_steps)
    scaler = setup.build_scaler(cfg)
    amp = setup.amp_enabled(cfg)
    clip_grad = cfg.get("clip_grad")
    logger.info("优化器就绪：groups=%d max_lr=%s pct_start=%s total_steps=%d amp=%s",
                len(optimizer.param_groups), [group["lr"] for group in optimizer.param_groups],
                cfg.scheduler.pct_start, total_steps, amp)

    best_path = output / "model/model_best.pth"
    resume_path = output / "model/model_resume.pth"
    csv_path = output / "epochs.csv"
    scene_path = output / "scene_confusion.npz"
    columns = record.epoch_columns(groups=len(optimizer.param_groups), peak_ranks=world) \
        + experiment_model.level_stat_columns()
    lc = None
    if v3_enabled:
        from experiments.v3 import checkpoint as v3_checkpoint
        from experiments.v3 import train_state as v3_train_state

        lc = v3_train_state.CheckpointLifecycle(
            output, protocol=run_protocol, rank=rank, world=world, total_epochs=total_epochs)

        def write_v3_summary(manifest):
            if rank != 0:
                return
            summary = dict(manifest or {})
            summary.update({
                "schema": "v3_train_summary_v1", "run_id": run_protocol["id"],
                "protocol_id": protocol["id"], "treatment": treatment,
                "treatment_definition": protocol["treatments"][treatment],
                "install": install_audit, "accounting": protocol["accounting"],
                "protocol": protocol, "config_audit": audit,
                "initialization": init_info, "provenance": provenance,
                "training_status": summary.get("status"), "eval_status": "pending",
                "selection": "V3：每轮普通验证采样点全场 mIoU 严格提高更新 best（同分取早）；"
                             "last 仅真实第 50 轮；正式评测按角色/tta/条件独立进行",
                "outputs": {
                    "best_checkpoint": str(lc.best_path),
                    "last_checkpoint": str(lc.last_path) if manifest.get("last_weight") else None,
                    "resume_checkpoint": str(lc.resume_path),
                },
            })
            record.write_json(output / "summary.json", summary)
            write_status(summary["status"], best_epoch=summary.get("best_epoch"),
                         best_miou=(summary.get("best_validation") or {}).get("miou_pct"),
                         updates=summary.get("updates"), eval_status="pending")

    if not v3_enabled and rank == 0:
        record.ensure_epochs_csv(csv_path, columns)
    dist.barrier()

    best = {"epoch": None, "validation": None}
    metrics = None
    attempts = updates = 0
    start_epoch = 0
    if v3_enabled:
        outcome = lc.resume_or_finalize(model=model, optimizer=optimizer,
                                        scheduler=scheduler, scaler=scaler)
        if outcome.action == "repair_needed":
            raise SystemExit("V3 恢复/收尾受阻（保留断点，不继续训练）："
                             + "；".join(outcome.problems))
        if outcome.action == "completed":
            write_v3_summary(outcome.manifest)
            dist.barrier()
            return
        start_epoch = outcome.state.epoch
        attempts, updates = outcome.state.attempts, outcome.state.updates
        if outcome.state.best and outcome.state.best.get("validation"):
            best.update(**outcome.state.best)
        logger.info("V3 %s：epoch=%d attempts=%d updates=%d 最佳=%s(%.4f)", outcome.action,
                    start_epoch, attempts, updates, best["epoch"],
                    best["validation"]["miou_pct"] if best["validation"] else float("nan"))
    elif args.resume:
        if not resume_path.is_file():
            raise SystemExit(f"--resume 但找不到 {resume_path}")
        restored = checkpoint.restore_resume(resume_path, model, optimizer, scheduler, scaler,
                                             protocol=run_protocol)
        start_epoch, attempts, updates = (restored["epoch"], restored["attempts"],
                                          restored["updates"])
        on_disk = checkpoint.load_best_metadata(best_path)
        candidates = [item for item in (restored["best"], on_disk)
                      if item and item.get("validation") and item.get("epoch") is not None]
        if candidates:
            best.update(**max(candidates,
                              key=lambda item: (item["validation"]["miou_pct"], item["epoch"])))
        logger.info("续训：epoch=%d attempts=%d updates=%d 最佳=%s(%.4f)", start_epoch,
                    attempts, updates, best["epoch"],
                    best["validation"]["miou_pct"] if best["validation"] else float("nan"))
    if not v3_enabled and start_epoch >= total_epochs:
        raise SystemExit(f"该 run 已完成 {start_epoch} 轮（计划 {total_epochs}），没有剩余轮次")

    scene_epochs = {}
    if rank == 0 and args.resume and scene_path.is_file():
        with np.load(scene_path, allow_pickle=False) as saved:
            if saved["scenes"].tolist() != list(scene_tokens):
                raise ValueError("恢复时场景顺序与历史记录不一致")
            scene_epochs = {k: saved[k] for k in saved.files
                            if k.startswith("epoch_") and int(k.split("_")[1]) <= start_epoch}

    val_frames = 2 if args.probe_batch else len(val_dataset)

    def validate():
        """普通验证（六路正常、恒等增强）：各卡分帧 -> all_reduce 合并混淆矩阵 -> 指标。

        验证期关闭逐层统计收集（``stats.enabled=False``），避免把验证统计混进训练统计。
        """
        started = time.perf_counter()
        model.eval()
        previous = stats.enabled
        stats.enabled = False
        matrix = np.zeros((record.CLASSES, record.CLASSES), dtype=np.int64)
        scene_matrix = np.zeros((len(scene_tokens), record.CLASSES * record.CLASSES), dtype=np.int64)
        ce_sum, ce_points = 0.0, 0
        try:
            with torch.inference_mode():
                for index in range(rank, val_frames, world):
                    frame = val_dataset[index]
                    outputs, labels, frame_ce, frame_points = record.validation_predictions(model, frame, device)
                    predicted = outputs["seg_logits"].argmax(-1).cpu().numpy()
                    confusion = record.matrix_from(predicted, labels)
                    matrix += confusion
                    scene_matrix[scene_rows[index]] += confusion.reshape(-1)
                    ce_sum += frame_ce
                    ce_points += frame_points
        finally:
            stats.enabled = previous
        matrix, scene_matrix = record.reduce_int_arrays(device, matrix, scene_matrix)
        ce_sum, ce_points = record.reduce_float_scalars(device, ce_sum, ce_points)
        metrics = record.scores(matrix)
        metrics["frames"] = val_frames
        metrics["frames_this_rank"] = len(range(rank, val_frames, world))
        metrics["loss"] = record.validation_loss(ce_sum, ce_points)
        return metrics, scene_matrix, time.perf_counter() - started

    def peak_per_rank():
        peak = torch.cuda.max_memory_allocated()
        buffer = torch.tensor([float(peak)], dtype=torch.float64, device=device)
        gathered = [torch.zeros_like(buffer) for _ in range(world)]
        torch.distributed.all_gather(gathered, buffer)
        return [int(item.item()) for item in gathered]

    verified = bool(args.resume and (output / "first_step.json").is_file())
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    trajectory = (output / "trajectory.jsonl").open("a", encoding="utf-8",
                                                    buffering=1) if rank == 0 else None
    try:
        for epoch in range(start_epoch, total_epochs):
            sampler.set_epoch(epoch)
            data_wiring.set_epoch(dataset, epoch)
            model.train()
            pipeline.verify_vision_frozen(model)
            torch.cuda.reset_peak_memory_stats()   # 每卡显存峰值按轮统计
            epoch_started = time.perf_counter()
            loss_total, loss_steps = 0.0, 0
            epoch_stats = {}
            stats.clear()
            for batch_index, packed in enumerate(loader):
                batch = {key: (value.cuda(local_rank, non_blocking=True)
                               if isinstance(value, torch.Tensor) else value)
                         for key, value in packed.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=amp):
                    result = model(batch)
                    loss = result["loss"]
                check_finite_loss(loss, f"epoch={epoch} batch={batch_index}")
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                if clip_grad is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

                watched, finite = [], True
                if not verified:
                    finite = all(bool(torch.isfinite(parameter.grad).all())
                                 for parameter in model.parameters()
                                 if parameter.requires_grad and parameter.grad is not None)
                    if finite:
                        watched = snapshot_parameters(model)   # 必须在 step 之前
                    encoder = pipeline.vision_encoder(model)
                    if isinstance(encoder, torch.nn.Module) and (
                            encoder.training or any(p.grad is not None for p in encoder.parameters())):
                        raise RuntimeError("冻结的视觉编码器被训练或产生了梯度")
                if scaler is None and not finite:
                    raise RuntimeError("非有限梯度（无 AMP 时不能安全跳步）")

                learning_rates = [group["lr"] for group in optimizer.param_groups]
                successful, before_scale, after_scale = setup.apply_optimizer_step(
                    scaler, optimizer, scheduler)
                attempts += 1
                if successful:
                    updates += 1
                loss_total += float(loss.detach())
                loss_steps += 1

                # 本步逐层视觉统计（快照后并入本轮累加器；验证期不收集）
                step_stats = stats.snapshot()
                experiment_model.merge_snapshot(epoch_stats, step_stats)

                if not verified and successful:
                    changed = [name for name, parameter, before in watched
                               if not torch.equal(parameter.detach(), before)]
                    if not changed:
                        raise RuntimeError("首次优化器更新没有产生任何参数变化")
                    if rank == 0:
                        record.write_json(output / "first_step.json", {
                            "status": "passed", "epoch": epoch, "batch": batch_index,
                            "loss": float(loss.detach()), "points": int(len(batch["coord"])),
                            "attempts": attempts, "updates": updates, "amp": amp,
                            "treatment": treatment, "install": install_audit,
                            "level_stats": step_stats,
                            "updated_parameters": changed, "init": init_info,
                            "frozen": pipeline.verify_vision_frozen(model),
                            "steps_per_rank_per_epoch": len(loader), "total_steps": total_steps,
                            "world": world, "seed": body["seed"],
                            "config_audit": audit})
                    logger.info("首步验证通过：loss=%g 更新参数=%s", float(loss.detach()), changed)
                    verified = True
                elif not verified and not successful:
                    logger.info("AMP 跳步：attempt=%d loss=%g scale=%g -> %g", attempts,
                                float(loss.detach()), before_scale, after_scale)

                if rank == 0 and (args.probe_batch or attempts % 20 == 0 or batch_index + 1 == len(loader)):
                    trajectory.write(json.dumps({
                        "epoch": epoch + 1, "batch": batch_index + 1,
                        "attempts": attempts, "updates": updates,
                        "loss": float(loss.detach()), "points": int(len(batch["coord"])),
                        "learning_rates": learning_rates,
                        "level_stats": step_stats,
                        "wall_seconds": time.perf_counter() - started,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                    }, ensure_ascii=False) + "\n")
                    logger.info("epoch %d/%d batch %d/%d attempts=%d updates=%d loss=%.6f",
                                epoch + 1, total_epochs, batch_index + 1, len(loader),
                                attempts, updates, float(loss.detach()))

                if args.probe_batch and (updates >= 3 or attempts >= 5):
                    break

            if args.probe_batch:
                return record.finish_probe(output, body, attempts, updates, validate, write_status,
                                           epoch_started, vision_init)

            global_sum, global_steps = record.reduce_float_scalars(device, loss_total, loss_steps)
            mean_loss = global_sum / max(global_steps, 1)
            epoch_level_stats = experiment_model.merged_mean(epoch_stats)
            train_seconds = time.perf_counter() - epoch_started
            setup.assert_replicas_consistent(model, world)
            metrics, scene_matrix, val_seconds = validate()
            model.train()
            peaks = peak_per_rank()   # 本轮训练 + 验证的每卡显存峰值
            if v3_enabled:
                new_best = lc.preview_best(metrics, epoch=epoch + 1)
                if new_best["epoch"] == epoch + 1:
                    best.update(new_best)
                    logger.info("新最佳权重：epoch=%d val_mIoU=%.4f -> %s",
                                epoch + 1, metrics["miou_pct"], lc.best_path)
            else:
                improved = (best["validation"] is None
                            or metrics["miou_pct"] > best["validation"]["miou_pct"])
                if improved:
                    best.update(epoch=epoch + 1, validation=metrics)
                    if rank == 0:
                        checkpoint.save_best(best_path, model, protocol=run_protocol,
                                             epoch=epoch + 1, validation=metrics, init=init_info)
                    logger.info("新最佳权重：epoch=%d val_mIoU=%.4f -> %s",
                                epoch + 1, metrics["miou_pct"], best_path)
            row = {"epoch": epoch + 1, "steps_per_rank": len(loader),
                   "global_updates": updates, "amp_skipped": attempts - updates,
                   "train_total_loss": mean_loss,
                   "train_main_loss": mean_loss,   # 上游只返回一个总损失（CE+Lovász）
                   "val_loss": metrics["loss"], "val_frames": metrics["frames"],
                   "best_miou": None if best["validation"] is None else best["validation"]["miou_pct"],
                   "best_epoch": best["epoch"], "train_seconds": train_seconds,
                   "val_seconds": val_seconds, "treatment": treatment}
            for index, value in enumerate(learning_rates):
                row[f"lr_g{index}"] = value
            for index, value in enumerate(peaks):
                row[f"peak_bytes_rank{index}"] = value
            row.update(record.metrics_fields(metrics))
            row.update(epoch_level_stats)
            if v3_enabled:
                def write_scene_v3(epoch_number):
                    scene_epochs[f"epoch_{epoch_number:02d}_clean"] = scene_matrix
                    temporary = str(scene_path) + ".tmp.npz"
                    np.savez_compressed(temporary, class_names=np.array(record.CLASS_NAMES),
                                        scenes=np.array(scene_tokens), **scene_epochs)
                    os.replace(temporary, scene_path)

                rng = v3_checkpoint.capture_rng_all(rank=rank, world=world)
                lc.commit_epoch(
                    epoch=epoch + 1, model=model, optimizer=optimizer, scheduler=scheduler,
                    scaler=scaler, validation=metrics, init=init_info, attempts=attempts,
                    updates=updates, stats={"epoch": epoch + 1, "mean_train_loss": mean_loss,
                                            "attempts": attempts, "updates": updates,
                                            "treatment": treatment},
                    rng=rng, row=row, columns=columns, scene_writer=write_scene_v3)
                if rank == 0:
                    logger.info("epoch %d 完成：mean_loss=%.6f val_mIoU=%.4f lr=%s peak=%s",
                                epoch + 1, mean_loss, metrics["miou_pct"],
                                [round(value, 8) for value in learning_rates], peaks)
            elif rank == 0:
                record.append_epoch_row(csv_path, columns, row)
                scene_epochs[f"epoch_{epoch + 1:02d}_clean"] = scene_matrix
                temporary = str(scene_path) + ".tmp.npz"
                np.savez_compressed(temporary, class_names=np.array(record.CLASS_NAMES),
                                    scenes=np.array(scene_tokens), **scene_epochs)
                os.replace(temporary, scene_path)
                checkpoint.save_resume(resume_path, model, optimizer, scheduler, scaler,
                                       protocol=run_protocol, epoch=epoch + 1, attempts=attempts,
                                       updates=updates, best=best)
                logger.info("epoch %d 完成：mean_loss=%.6f val_mIoU=%.4f lr=%s peak=%s "
                            "视觉有效占比=%s dec0_proj_rows=%s dec3_proj_rows=%s "
                            "dec3_gate_ratio=%s dec3_diff_norm=%s",
                            epoch + 1, mean_loss, metrics["miou_pct"],
                            [round(value, 8) for value in learning_rates], peaks,
                            round(epoch_level_stats.get("vis_valid_ratio", float("nan")), 4),
                            round(epoch_level_stats.get("dec0_proj_rows", float("nan")), 1),
                            round(epoch_level_stats.get("dec3_proj_rows", float("nan")), 1),
                            round(epoch_level_stats.get("dec3_gate_ratio", float("nan")), 4),
                            round(epoch_level_stats.get("dec3_diff_norm", float("nan")), 4))
            dist.barrier()
    finally:
        if trajectory is not None:
            trajectory.close()

    if v3_enabled:
        if updates <= 0:
            raise RuntimeError("训练结束但没有任何有效参数更新（全部被 AMP 跳过），不能标记完成")
        final = lc.finalize() if rank == 0 else None
        if rank == 0:
            if not final.ok:
                raise RuntimeError("V3 收尾核验失败（保留恢复权重，不标记完成）："
                                   + "；".join(final.problems))
            write_v3_summary(final.manifest)
            logger.info("V3 训练收尾：status=%s best_epoch=%s last_epoch=%s updates=%d",
                        final.status, final.manifest.get("best_epoch"),
                        final.manifest.get("last_epoch"), updates)
        dist.barrier()
        return

    if updates <= 0:
        raise RuntimeError("训练结束但没有任何有效参数更新（全部被 AMP 跳过），不能标记完成")
    if best["validation"] is None:
        raise RuntimeError("训练结束但没有产生任何验证结果，不能标记完成（也未删除恢复权重）")
    on_disk = checkpoint.load_best_metadata(best_path)
    if not on_disk or on_disk.get("epoch") != best["epoch"] \
            or on_disk.get("run_id") != run_protocol["id"]:
        raise RuntimeError(f"最佳权重文件缺失或记录不一致：{best_path} -> {on_disk}；"
                           "保留恢复权重，不标记完成")
    if rank == 0:
        summary = {
            "status": "completed" if total_epochs == body["epochs"] else "completed_short_run",
            "run_id": run_protocol["id"], "protocol_id": protocol["id"],
            "treatment": treatment,
            "treatment_definition": protocol["treatments"][treatment],
            "install": install_audit,
            "accounting": protocol["accounting"],
            "plan_epochs": body["epochs"], "completed_epochs": total_epochs,
            "full_protocol": total_epochs == body["epochs"],
            "world_size": world, "batch_size_per_gpu": body["batch_size"],
            "global_batch_size": body["batch_size"] * world, "seed": body["seed"],
            "steps_per_rank_per_epoch": len(loader), "total_planned_steps": total_steps,
            "attempts": attempts, "updates": updates,
            "best_epoch": best["epoch"], "best_validation": best["validation"],
            "last_epoch_validation": metrics,
            "last_epoch_level_stats": epoch_level_stats,
            "best_checkpoint": str(best_path), "resume_checkpoint": str(resume_path),
            "scene_confusion": str(scene_path),
            "initialization": init_info, "protocol": protocol, "config_audit": audit,
            "provenance": provenance,
            "wall_seconds": time.perf_counter() - started,
            "selection": "六路正常输入的普通验证全场 mIoU 最高（同分保留较早轮）",
            "level_stats_semantics": protocol["level_stats"]["semantics"],
            "train_main_loss_note": "上游 forward 只返回一个总损失（CE+Lovász 各 1），"
                                    "因此 train_total_loss 与 train_main_loss 同值；分项未拆分",
            "val_loss_note": "验证 loss 为普通验证采样点交叉熵（求和/有效点数），不是训练目标本身",
            "level_stats_note": "逐层统计按每步快照等权平均到轮；验证期不收集；"
                                "enc 侧来自池化、dec 侧来自注入投影；dec*_proj_rows 是按层记录的投影行数",
        }
        record.write_json(output / "summary.json", summary)
        if resume_path.is_file():
            resume_path.unlink()
            logger.info("已删除本次恢复权重：%s", resume_path)
        write_status(summary["status"], best_epoch=best["epoch"],
                     best_miou=best["validation"]["miou_pct"], updates=updates)
        logger.info("训练完成：treatment=%s epochs=%d attempts=%d updates=%d best_epoch=%s "
                    "val_mIoU=%.4f", treatment, total_epochs, attempts, updates, best["epoch"],
                    best["validation"]["miou_pct"])
    dist.barrier()


if __name__ == "__main__":
    main()
