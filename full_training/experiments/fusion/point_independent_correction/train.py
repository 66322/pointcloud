"""F 组（点云始终给完整预测，图像只修正自己看得到的点）—— 单卡优先训练入口。

骨架与协议**逐项沿用** ``experiments/fusion/_ditr_base/train.py``（D0）：

- 上游 DITR ``f66d1da`` + 作者 nuScenes image 配置；单卡 ``torchrun --nproc_per_node=1``，
  默认单卡 12、可选双卡各 6；``DistributedSampler``（shuffle、drop_last、每轮 set_epoch）；
  不开 SyncBN；AMP 与 FlashAttention 按上游配置；seed 24549500；
  整网初始权重为空，DINOv2 ViT-L/14 从 ``hf_cache`` 离线加载后显式冻结；
- 50 轮、每轮普通验证；OneCycleLR 以 50 轮总步数构建（pct_start 0.04 / div 10 / final_div 100），
  ``^(?!.*img_enc).*block`` 组 0.0002、其余 0.002；AdamW wd 0.005；Mix3D 0.8；
  选模 = 六路正常输入普通验证**修正后 F** 的全场 mIoU 最高。

F 只在模型与记录上改动（``model.py``）：

- 纯点解码路径 + 四层视觉收集（掩码池化、仅有效行投影、逐行 LayerNorm）+ 修正头 + 门控；
- 损失 = 全点融合分割损失 + ``point_loss_weight`` × 全点纯点分割损失（两项均上游 CE+Lovász），
  epochs.csv 分别记录两项原值与加权值，``train_total_loss`` 是真实优化目标、
  ``train_main_loss`` 是共同主损失（融合项），两者不再同值；
- 验证同时记录修正后 F 与点头 z 的 mIoU（同一次前向，不额外前向），选模仍按协议用 F。

用法（服务器，工作目录为仓库根）：

    torchrun --standalone --nproc_per_node=1 \\
      experiments/fusion/point_independent_correction/train.py \\
      --paths configs/paths.local.json \\
      --config experiments/fusion/point_independent_correction/configs/f_group_50ep.json \\
      --out runs/ditr_f_point_independent_correction_r01
    # 续训：同一 --out 加 --resume
    # 自检（无数据/GPU）：... train.py --self-check
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "_ditr_base"
for _path in (str(BASE), str(HERE)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)
PROJECT_ROOT = HERE.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import numpy as np
import torch
import torch.distributed as dist

import record

DEFAULT_CONFIG = HERE / "configs/f_group_50ep.json"
LEVEL_NAMES = ("40cm", "20cm", "10cm", "5cm")
EXTRA_COLUMNS = (
    "train_fused_loss", "train_point_loss", "train_point_loss_weighted",
    "val_point_miou", "val_point_macc",
) + tuple(f"layer_rows_{name}" for name in LEVEL_NAMES) \
  + tuple(f"layer_valid_{name}" for name in LEVEL_NAMES) \
  + ("gate_mean", "corrected_points", "outside_changes")
LAB_SCALARS = tuple(f"lab_layer_rows_{name}" for name in LEVEL_NAMES) \
    + tuple(f"lab_layer_valid_{name}" for name in LEVEL_NAMES) \
    + ("lab_gate_mean", "lab_corrected_points", "lab_outside_changes")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", help="paths.json（ditr_root/config/data_root/hf_cache/info）")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="F 组协议 JSON")
    parser.add_argument("--out", help="输出目录（新运行拒绝覆盖已有目录）")
    parser.add_argument("--probe-batch", type=int, metavar="N",
                        help="单卡实测每批 N 帧，3 次更新与 2 帧验证，最多 5 批，不保存权重")
    parser.add_argument("--resume", action="store_true", help="从本 run 的 model/model_resume.pth 续训")
    parser.add_argument("--epochs", type=int,
                        help="只用于服务器链路验证：覆盖实际训练轮数；调度仍按协议总轮数构建")
    parser.add_argument("--self-check", action="store_true",
                        help="无数据/GPU：协议常量、import、合成层级 Point 自检（调用 smoke.py）")
    return parser.parse_args()


def prepare_output(path, resume, rank):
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


def self_check(config_path):
    """无数据/GPU：协议常量必须与 D0 一致，再加 smoke 的纯 CPU 结构检查。"""
    import smoke

    protocol = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if (protocol.get("v3") or {}).get("enabled"):
        from experiments.v3 import selfcheck

        passed = selfcheck.check_training_config(
            config_path, expected_family="point_independent_correction", expected_group="F05a")
        passed.extend(smoke.run())
        return passed
    body = protocol["protocol"]
    assert protocol["id"] == "ditr_f_point_independent_correction_50ep", protocol["id"]
    assert (body["epochs"], body["batch_size"], body["gpus"], body["global_batch_size"],
            body["seed"]) == (record.EPOCHS, record.BATCH_PER_GPU, record.GPUS,
                              record.GLOBAL_BATCH, record.SEED)
    assert protocol["validation_frames"] == record.VALIDATION_FRAMES
    assert body["optimizer"] == "AdamW" and body["weight_decay"] == 0.005
    assert body["max_lr"] == 0.002 and body["block_lr"] == 0.0002
    assert math.isclose(body["block_lr"], body["max_lr"] * 0.1)
    scheduler = body["scheduler"]
    assert (scheduler["type"], scheduler["pct_start"], scheduler["div_factor"],
            scheduler["final_div_factor"], scheduler["anneal_strategy"]) == (
                "OneCycleLR", 0.04, 10, 100, "cos")
    assert body["mix_prob"] == 0.8 and body["sync_bn"] is False
    assert body["initial_weight"] == "empty"
    assert body["dino"]["name"] == "vit_large_patch14_dinov2" and body["dino"]["frozen"] is True
    assert protocol["eval"]["tta"] == 10 and len(protocol["eval"]["tta_scales"]) == 5
    assert protocol["fusion"]["point_loss_weight"] == 0.5
    assert protocol["fusion"]["levels_cm"] == [40, 20, 10, 5]
    passed = ["protocol-constants-match-d0", "fusion-block"]
    passed.extend(smoke.run())
    return passed


def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    if args.self_check:
        passed = self_check(config_path)
        print("自检通过：")
        for name in passed:
            print(f"  - {name}")
        return
    if not args.paths or not args.out:
        raise SystemExit("训练需要 --paths 与 --out（--self-check 除外）")
    import paths as paths_module

    protocol = json.loads(config_path.read_text(encoding="utf-8"))
    if (protocol.get("v3") or {}).get("enabled") and protocol["v3"].get("train_view") not in ("six", "only_front"):
        raise SystemExit("V3 融合训练要求 six 或 only_front 视野")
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
                           "total_epochs": total_epochs,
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
    import importlib

    from pointcept.datasets import build_dataset
    from pointcept.engines.defaults import default_setup
    from pointcept.utils.env import set_seed
    from pointcept.utils.logger import get_root_logger

    import checkpoint
    import pipeline
    import setup
    from model import (freeze_vision, install, verify_vision_frozen, vision_encoder,
                       vision_parameters)

    body = protocol["protocol"]
    fusion = protocol["fusion"]
    device = torch.device(f"cuda:{local_rank}")
    cfg, audit = setup.build_config(paths, protocol, output, evaluate=False)
    cfg = default_setup(cfg)
    set_seed(body["seed"])
    log_name = "train.log" if rank == 0 else f"train.rank{rank}.log"
    logger = get_root_logger(log_file=str(output / log_name),
                             file_mode="a" if args.resume else "w")
    if rank == 0:
        cfg.dump(str(output / "config.py"))

    image_api = importlib.import_module(
        "pointcept.models.point_transformer_v3.point_transformer_v3m1_image")

    # ---- 模型：空整网权重 + DINOv2-L 离线加载+ 显式冻结 + F 组装配
    model, vision_init = setup.build_training_model(
        cfg.model, paths, probe=bool(args.probe_batch) and not (protocol.get("v3") or {}).get("enabled"))
    # 上游 dinov2_frozen=True 时 img_enc 是 FrozenDINOv2（不是 nn.Module），
    # _ditr_base/pipeline.freeze_vision 只支持 nn.Module，所以这里用 F 自带的兼容版本。
    frozen = freeze_vision(model)
    correction = install(model, image_api, loss_weight=fusion["point_loss_weight"],
                         width=fusion["projection_width"], hidden=fusion["hidden_width"],
                         conditions=tuple((protocol.get("v3") or {}).get("conditions") or ()),
                         protocol=protocol)
    point_parameters = sum(parameter.numel() for parameter in correction.parameters())
    trainable_parameters = sum(parameter.numel() for parameter in model.parameters()
                               if parameter.requires_grad)
    model = model.cuda(local_rank)
    model = setup.build_ddp(model, local_rank, protocol)
    verify_vision_frozen(model)
    init_info = {"initial_weight": "empty", "dino": vision_init,
                 "dino_config_switch": audit["dinov2_frozen_config"],
                 "frozen": frozen, "hf_offline": provenance.get("hf_offline"),
                 "correction_head_parameters": point_parameters,
                 "trainable_parameters": trainable_parameters,
                 "point_loss_weight": float(fusion["point_loss_weight"]),
                 "note": "仅冻结视觉分支使用预训练参数，点云、融合及分类头均从头初始化；"
                         "F 去掉 4 级解码的 proj_image_feat 图像加法"}
    logger.info("模型就绪：world=%d frozen=%s F修正头参数=%d 可训练参数=%d point_loss_weight=%g",
                world, frozen, point_parameters, trainable_parameters,
                fusion["point_loss_weight"])

    # ---- 数据：训练 + 普通验证（与 D0 完全相同）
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

    # ---- 优化器/调度：OneCycle 以协议总步数构建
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
    columns = record.epoch_columns(groups=len(optimizer.param_groups),
                                   peak_ranks=world) + EXTRA_COLUMNS
    v3_enabled = bool((protocol.get("v3") or {}).get("enabled"))
    lc = None
    if v3_enabled:
        from experiments.v3 import checkpoint as v3_checkpoint
        from experiments.v3 import train_state as v3_train_state

        lc = v3_train_state.CheckpointLifecycle(
            output, protocol=protocol, rank=rank, world=world, total_epochs=total_epochs)

        def write_v3_summary(manifest):
            if rank != 0:
                return
            summary = dict(manifest or {})
            summary.update({
                "schema": "v3_train_summary_v1", "run_id": protocol["id"],
                "protocol_id": protocol["id"], "protocol": protocol,
                "config_audit": audit, "initialization": init_info, "provenance": provenance,
                "training_status": summary.get("status"), "eval_status": "pending",
                "selection": "V3：每轮普通验证采样点修正后 F 全场 mIoU 严格提高更新 best（同分取早）；"
                             "last 仅真实第 50 轮；正式评测按角色/tta/条件/输出头独立进行",
                "outputs": {
                    "best_checkpoint": str(lc.best_path),
                    "last_checkpoint": str(lc.last_path) if manifest.get("last_weight") else None,
                    "resume_checkpoint": str(lc.resume_path),
                },
                "fusion": fusion,
                "parameters": {"correction_head": int(point_parameters),
                               "trainable_total": int(trainable_parameters)},
            })
            record.write_json(output / "summary.json", summary)
            write_status(summary["status"], best_epoch=summary.get("best_epoch"),
                         best_miou=(summary.get("best_validation") or {}).get("miou_pct"),
                         updates=summary.get("updates"), eval_status="pending")

    if not v3_enabled and rank == 0:
        record.ensure_epochs_csv(csv_path, columns)
    dist.barrier()

    best = {"epoch": None, "validation": None}
    metrics = metrics_point = None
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
                                             protocol=protocol)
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
        """普通验证：同一次点前向同时累计 F（修正后）与 z（点头）的混淆矩阵。"""
        started = time.perf_counter()
        model.eval()
        matrix = np.zeros((record.CLASSES, record.CLASSES), dtype=np.int64)
        point_matrix = np.zeros_like(matrix)
        scene_matrix = np.zeros((len(scene_tokens), record.CLASSES * record.CLASSES),
                                dtype=np.int64)
        ce_sum, ce_points = 0.0, 0
        with torch.inference_mode():
            for index in range(rank, val_frames, world):
                frame = val_dataset[index]
                outputs, labels, frame_ce, frame_points = record.validation_predictions(model, frame, device)
                predicted = outputs["seg_logits"].argmax(-1).cpu().numpy()
                predicted_point = outputs["point_logits"].argmax(-1).cpu().numpy()
                confusion = record.matrix_from(predicted, labels)
                matrix += confusion
                point_matrix += record.matrix_from(predicted_point, labels)
                scene_matrix[scene_rows[index]] += confusion.reshape(-1)
                ce_sum += frame_ce
                ce_points += frame_points
        matrix, point_matrix, scene_matrix = record.reduce_int_arrays(
            device, matrix, point_matrix, scene_matrix)
        ce_sum, ce_points = record.reduce_float_scalars(device, ce_sum, ce_points)
        metrics = record.scores(matrix)
        metrics["frames"] = val_frames
        metrics["frames_this_rank"] = len(range(rank, val_frames, world))
        metrics["loss"] = record.validation_loss(ce_sum, ce_points)
        point_metrics = record.scores(point_matrix)
        return metrics, point_metrics, scene_matrix, time.perf_counter() - started

    def peak_per_rank():
        peak = torch.cuda.max_memory_allocated()
        buffer = torch.tensor([float(peak)], dtype=torch.float64, device=device)
        gathered = [torch.zeros_like(buffer) for _ in range(world)]
        torch.distributed.all_gather(gathered, buffer)
        return [int(item.item()) for item in gathered]

    verified = bool(args.resume and (output / "first_step.json").is_file())
    telemetry_acc = grad_probe = diag_probe = None
    fixed_batch_cpu = None
    if v3_enabled:
        from experiments.v3 import diagnostics as v3_diagnostics
        from experiments.v3 import telemetry as v3_telemetry

        telemetry_acc = v3_telemetry.DeviceAccumulator(
            device=device, progress_every=100, initial_attempts=attempts)
        restored_telemetry = (outcome.state.stats or {}).get("telemetry_state") if v3_enabled else None
        if restored_telemetry:
            telemetry_acc.load_state_dict(restored_telemetry)
        if not verified or updates < 5:
            base_model = getattr(model, "module", model)
            named = dict(base_model.named_parameters())
            watched_names = {}
            for name, parameter in named.items():
                if not parameter.requires_grad:
                    continue
                if ("lab_correction.delta.weight" in name
                        and "new_correction_head" not in watched_names):
                    watched_names["new_correction_head"] = name
                if ("backbone.dec" in name and ".proj." in name and name.endswith(".weight")
                        and "adjacent_shared_decoder" not in watched_names):
                    watched_names["adjacent_shared_decoder"] = name
            frozen_vision = {}
            encoder = vision_encoder(model)
            frozen_vision["img_enc"] = vision_parameters(encoder)
            grad_probe = v3_telemetry.GradientProbe(
                model,
                watched=({label: named[name] for label, name in watched_names.items()}
                         or None),
                frozen_parameters=frozen_vision, initial_attempts=attempts,
                initial_updates=updates, initial_scheduler_steps=updates)
            # 续训时前 updates 条已记录在 first_updates.jsonl；只补剩余前 5 成功更新。
            grad_probe._recorded = min(int(updates), 5)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    trajectory = (output / "trajectory.jsonl").open("a", encoding="utf-8",
                                                    buffering=1) if rank == 0 else None
    try:
        for epoch in range(start_epoch, total_epochs):
            sampler.set_epoch(epoch)
            data_wiring.set_epoch(dataset, epoch)
            model.train()
            verify_vision_frozen(model)
            torch.cuda.reset_peak_memory_stats()
            epoch_started = time.perf_counter()
            loss_total, fused_total, point_total, weighted_total = 0.0, 0.0, 0.0, 0.0
            loss_steps = 0
            lab_totals = {key: 0.0 for key in LAB_SCALARS}
            for batch_index, packed in enumerate(loader):
                batch = {key: (value.cuda(local_rank, non_blocking=True)
                               if isinstance(value, torch.Tensor) else value)
                         for key, value in packed.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=amp):
                    result = model(batch)
                    loss = result["loss"]
                check_finite_loss(loss, f"epoch={epoch} batch={batch_index}")
                if v3_enabled and rank == 0 and fixed_batch_cpu is None:
                    valid_points_t = result.get("lab_valid_points")
                    if valid_points_t is not None and float(valid_points_t.detach()) > 0:
                        # 固定诊断批：第一个有图支持的训练批，只读 CPU 副本，仅 rank0 保存。
                        fixed_batch_cpu = {
                            key: (value.detach().cpu().clone() if torch.is_tensor(value) else value)
                            for key, value in batch.items()
                        }
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if grad_probe is not None and grad_probe.active:
                        grad_probe.capture_pre_unscale(scaler=scaler)
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                    if grad_probe is not None and grad_probe.active:
                        grad_probe.capture_pre_unscale(scaler=None)
                if grad_probe is not None and grad_probe.active:
                    grad_probe.capture_unscaled(scaler=scaler)
                learning_rates = [group["lr"] for group in optimizer.param_groups]
                clipped_norm = None
                if clip_grad is not None:
                    clipped_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                if grad_probe is not None and grad_probe.active:
                    grad_probe.capture_clipped(clipped_norm, lr=learning_rates)

                watched, finite = [], True
                if not verified:
                    finite = all(bool(torch.isfinite(parameter.grad).all())
                                 for parameter in model.parameters()
                                 if parameter.requires_grad and parameter.grad is not None)
                    if finite:
                        watched = snapshot_parameters(model)
                    encoder = vision_encoder(model)
                    if any(parameter.grad is not None
                           for parameter in vision_parameters(encoder)):
                        raise RuntimeError("冻结的视觉编码器被训练或产生了梯度")
                if scaler is None and not finite:
                    raise RuntimeError("非有限梯度（无 AMP 时不能安全跳步）")

                successful, before_scale, after_scale = setup.apply_optimizer_step(
                    scaler, optimizer, scheduler)
                attempts += 1
                if successful:
                    updates += 1
                loss_steps += 1
                if v3_enabled:
                    progress = telemetry_acc.add(
                        result, successful=successful, samples=int(batch["coord"].shape[0]),
                        epoch=epoch + 1)
                    if rank == 0 and progress is not None:
                        v3_telemetry.write_jsonl(
                            output / "events.jsonl",
                            [{"kind": "progress", "epoch": epoch + 1, **progress}], mode="a")
                        logger.info("V3 progress attempt=%d update=%d mean_loss=%s", attempts,
                                    updates, (progress.get("losses", {}).get("loss") or {}).get("mean"))
                    if grad_probe is not None and grad_probe.active:
                        valid_points_t = result.get("lab_valid_points")
                        valid_points = (float(valid_points_t.detach())
                                        if valid_points_t is not None else None)
                        rec = grad_probe.finish_attempt(
                            attempt=attempts, update=updates, successful=successful,
                            optimizer=optimizer, scaler=scaler, before_scale=before_scale,
                            after_scale=after_scale, lr=learning_rates,
                            valid_inputs={"image_points": valid_points,
                                          "points": int(batch["coord"].shape[0])},
                            has_image_support=(None if valid_points is None else valid_points > 0),
                            epoch=epoch + 1, batch=batch_index, loss=float(loss.detach()),
                            extra={"treatment": protocol["v3"]["treatment"]})
                        if rank == 0 and rec is not None:
                            v3_telemetry.write_jsonl(
                                output / "first_updates.jsonl", [rec], mode="a")
                else:
                    loss_total += float(loss.detach())
                    fused_total += float(result["lab_fused_loss"])
                    point_total += float(result["lab_point_loss"])
                    weighted_total += float(result["lab_point_loss_weighted"])
                    for key in LAB_SCALARS:
                        lab_totals[key] += float(result[key])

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
                            "fused_loss": float(result["lab_fused_loss"]),
                            "point_loss": float(result["lab_point_loss"]),
                            "updated_parameters": changed, "init": init_info,
                            "frozen": verify_vision_frozen(model),
                            "steps_per_rank_per_epoch": len(loader), "total_steps": total_steps,
                            "world": world, "seed": body["seed"],
                            "config_audit": audit})
                    logger.info("首步验证通过：loss=%g 更新参数=%s", float(loss.detach()), changed)
                    verified = True
                elif not verified and not successful:
                    logger.info("AMP 跳步：attempt=%d loss=%g scale=%g -> %g", attempts,
                                float(loss.detach()), before_scale, after_scale)

                if (not v3_enabled and rank == 0
                        and (args.probe_batch or attempts % 20 == 0
                             or batch_index + 1 == len(loader))):
                    trajectory.write(json.dumps({
                        "epoch": epoch + 1, "batch": batch_index + 1,
                        "attempts": attempts, "updates": updates,
                        "loss": float(loss.detach()),
                        "fused_loss": float(result["lab_fused_loss"]),
                        "point_loss": float(result["lab_point_loss"]),
                        "point_loss_weighted": float(result["lab_point_loss_weighted"]),
                        "points": int(len(batch["coord"])),
                        "learning_rates": learning_rates,
                        "wall_seconds": time.perf_counter() - started,
                        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                    }, ensure_ascii=False) + "\n")
                    logger.info("epoch %d/%d batch %d/%d attempts=%d updates=%d loss=%.6f "
                                "fused=%.6f point=%.6f",
                                epoch + 1, total_epochs, batch_index + 1, len(loader),
                                attempts, updates, float(loss.detach()),
                                float(result["lab_fused_loss"]),
                                float(result["lab_point_loss"]))

                if args.probe_batch and (updates >= 3 or attempts >= 5):
                    break

            if args.probe_batch:
                return record.finish_probe(output, body, attempts, updates, validate, write_status,
                                           epoch_started, vision_init)

            epoch_telemetry = None
            if v3_enabled:
                epoch_telemetry = telemetry_acc.epoch_merge(reset=True)
                def _loss_mean(name):
                    return (epoch_telemetry.get("losses", {}).get(name) or {}).get("mean")
                mean_loss = _loss_mean("loss")
                mean_fused = _loss_mean("fused_loss")
                mean_point = _loss_mean("point_loss")
                mean_weighted = _loss_mean("point_loss_weighted")
                mean_labs = {name: (entry or {}).get("mean")
                             for name, entry in epoch_telemetry.get("scalars", {}).items()}
                if rank == 0:
                    v3_telemetry.write_jsonl(
                        output / "telemetry_epochs.jsonl",
                        [{"kind": "epoch", "epoch": epoch + 1, **epoch_telemetry}], mode="a")
            else:
                global_sum, global_steps = record.reduce_float_scalars(device, loss_total, loss_steps)
                mean_loss = global_sum / max(global_steps, 1)
                fused_sum, point_sum = record.reduce_float_scalars(device, fused_total, point_total)
                mean_fused = fused_sum / max(global_steps, 1)
                mean_point = point_sum / max(global_steps, 1)
                mean_weighted = weighted_total / max(loss_steps, 1)
                mean_labs = {key: value / max(loss_steps, 1) for key, value in lab_totals.items()}
            train_seconds = time.perf_counter() - epoch_started
            setup.assert_replicas_consistent(model, world)
            metrics, metrics_point, scene_matrix, val_seconds = validate()
            model.train()
            peaks = peak_per_rank()
            if v3_enabled and rank == 0 and v3_diagnostics.deep_check_due(epoch + 1):
                try:
                    if fixed_batch_cpu is None:
                        v3_telemetry.write_jsonl(
                            output / "diagnostics.jsonl",
                            [{"kind": "deep_check_missing", "epoch": epoch + 1,
                              "reason": "未捕获到有图支持的固定训练批"}], mode="a")
                    else:
                        base_model = getattr(model, "module", model)
                        if diag_probe is None:
                            stages = [layer for layer in base_model.backbone.dec.modules()
                                      if isinstance(layer, image_api.SerializedUnpooling)]
                            if len(stages) != 4:
                                raise RuntimeError(f"深检需要 4 级解码，实际 {len(stages)}")
                            shared = []
                            for stage_index, layer in enumerate(stages[-2:], start=1):
                                for name, parameter in layer.named_parameters():
                                    if parameter.requires_grad:
                                        shared.append((f"shared_last2_stage{stage_index}.{name}",
                                                       parameter))
                            diag_probe = v3_diagnostics.DualHeadGradientProbe(
                                base_model, shared_params=shared, criteria=base_model.criteria,
                                loss_weight=float(base_model.lab_point_loss_weight))
                        diag_batch = {
                            key: (value.to(device) if torch.is_tensor(value) else value)
                            for key, value in fixed_batch_cpu.items()
                        }

                        def diagnostic_forward():
                            result = base_model(diag_batch)
                            if "lab_origin_ce" in result or "lab_b3_loss" in result:
                                # The probe measures the two segmentation heads. Auxiliary
                                # C0/B3 objectives are optimized in the normal training loss.
                                result = dict(result, loss=result["lab_fused_loss"] + result["lab_point_loss_weighted"])
                            return result

                        rec = diag_probe.run(
                            diagnostic_forward,
                            target=diag_batch["segment"].reshape(-1),
                            epoch=epoch + 1, update=updates, kind="deep_check",
                            extra={"fixed_batch": "first_supported_training_batch",
                                   "scope": "two_segmentation_heads_excluding_condition_auxiliary_losses",
                                   "valid_points": (None if epoch_telemetry is None else
                                                    (epoch_telemetry.get("scalars", {}).get(
                                                        "lab_valid_points") or {}).get("mean")),
                                   "gate_mean": (None if epoch_telemetry is None else
                                                 (epoch_telemetry.get("scalars", {}).get(
                                                     "lab_gate_mean") or {}).get("mean"))})
                        v3_telemetry.write_jsonl(
                            output / "diagnostics.jsonl",
                            [{"kind": "dual_head_gradient", **v3_telemetry.json_safe(rec)}],
                            mode="a")
                except Exception as error:  # 诊断不得改变正式训练；失败如实记录
                    logger.warning("V3 深检失败（不影响正式训练）：%s: %s",
                                   type(error).__name__, error)
                    v3_telemetry.write_jsonl(
                        output / "diagnostics.jsonl",
                        [{"kind": "deep_check_failed", "epoch": epoch + 1,
                          "error": f"{type(error).__name__}: {error}"}], mode="a")
            v3_metrics = None
            if v3_enabled:
                v3_metrics = dict(metrics, point_miou_pct=metrics_point["miou_pct"],
                                  point_macc_pct=metrics_point["macc_pct"])
                new_best = lc.preview_best(v3_metrics, epoch=epoch + 1)
                if new_best["epoch"] == epoch + 1:
                    best.update(new_best)
                    logger.info("新最佳权重：epoch=%d val_mIoU(F)=%.4f -> %s",
                                epoch + 1, metrics["miou_pct"], lc.best_path)
            else:
                improved = (best["validation"] is None
                            or metrics["miou_pct"] > best["validation"]["miou_pct"])
                if improved:
                    best.update(epoch=epoch + 1, validation=metrics)
                    if rank == 0:
                        checkpoint.save_best(best_path, model, protocol=protocol, epoch=epoch + 1,
                                             validation=metrics, init=init_info)
                    logger.info("新最佳权重：epoch=%d val_mIoU(F)=%.4f -> %s",
                                epoch + 1, metrics["miou_pct"], best_path)
            row = {"epoch": epoch + 1, "steps_per_rank": len(loader),
                   "global_updates": updates, "amp_skipped": attempts - updates,
                   "train_total_loss": mean_loss,
                   "train_main_loss": mean_fused,   # 共同主损失 = 融合项（不含 0.5×纯点项）
                   "train_fused_loss": mean_fused,
                   "train_point_loss": mean_point,
                   "train_point_loss_weighted": mean_weighted,
                   "val_loss": metrics["loss"], "val_frames": metrics["frames"],
                   "val_point_miou": metrics_point["miou_pct"],
                   "val_point_macc": metrics_point["macc_pct"],
                   "best_miou": (None if best["validation"] is None
                                 else best["validation"]["miou_pct"]),
                   "best_epoch": best["epoch"], "train_seconds": train_seconds,
                   "val_seconds": val_seconds}
            for index, value in enumerate(learning_rates):
                row[f"lr_g{index}"] = value
            for index, value in enumerate(peaks):
                row[f"peak_bytes_rank{index}"] = value
            for key, value in mean_labs.items():
                row[key.removeprefix("lab_")] = value
            row.update(record.metrics_fields(metrics))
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
                    scaler=scaler, validation=v3_metrics, init=init_info, attempts=attempts,
                    updates=updates, stats={"epoch": epoch + 1, "mean_train_loss": mean_loss,
                                            "mean_fused_loss": mean_fused,
                                            "mean_point_loss": mean_point,
                                            "mean_point_loss_weighted": mean_weighted,
                                            "attempts": attempts, "updates": updates,
                                            "telemetry_state": v3_telemetry.json_safe(
                                                telemetry_acc.state_dict())},
                    rng=rng, row=row, columns=columns, scene_writer=write_scene_v3)
                if rank == 0:
                    logger.info("epoch %d 完成：loss=%.6f fused=%.6f point=%.6f(加权 %.6f) "
                                "val_mIoU F=%.4f z=%.4f lr=%s peak=%s",
                                epoch + 1, mean_loss, mean_fused, mean_point, mean_weighted,
                                metrics["miou_pct"], metrics_point["miou_pct"],
                                [round(value, 8) for value in learning_rates], peaks)
            elif rank == 0:
                record.append_epoch_row(csv_path, columns, row)
                scene_epochs[f"epoch_{epoch + 1:02d}_clean"] = scene_matrix
                temporary = str(scene_path) + ".tmp.npz"
                np.savez_compressed(temporary, class_names=np.array(record.CLASS_NAMES),
                                    scenes=np.array(scene_tokens), **scene_epochs)
                os.replace(temporary, scene_path)
                checkpoint.save_resume(resume_path, model, optimizer, scheduler, scaler,
                                       protocol=protocol, epoch=epoch + 1, attempts=attempts,
                                       updates=updates, best=best)
                logger.info("epoch %d 完成：loss=%.6f fused=%.6f point=%.6f(加权 %.6f) "
                            "val_mIoU F=%.4f z=%.4f lr=%s peak=%s",
                            epoch + 1, mean_loss, mean_fused, mean_point, mean_weighted,
                            metrics["miou_pct"], metrics_point["miou_pct"],
                            [round(value, 8) for value in learning_rates], peaks)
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
    if (not on_disk or on_disk.get("epoch") != best["epoch"]
            or on_disk.get("run_id") != protocol["id"]):
        raise RuntimeError(f"最佳权重文件缺失或记录不一致：{best_path} -> {on_disk}；"
                           "保留恢复权重，不标记完成")
    if rank == 0:
        summary = {
            "status": "completed" if total_epochs == body["epochs"] else "completed_short_run",
            "run_id": protocol["id"], "protocol_id": protocol["id"],
            "plan_epochs": body["epochs"], "completed_epochs": total_epochs,
            "full_protocol": total_epochs == body["epochs"],
            "world_size": world, "batch_size_per_gpu": body["batch_size"],
            "global_batch_size": body["batch_size"] * world, "seed": body["seed"],
            "steps_per_rank_per_epoch": len(loader), "total_planned_steps": total_steps,
            "attempts": attempts, "updates": updates,
            "best_epoch": best["epoch"], "best_validation": best["validation"],
            "last_epoch_validation": metrics,
            "last_epoch_point_validation": metrics_point,
            "best_checkpoint": str(best_path), "resume_checkpoint": str(resume_path),
            "scene_confusion": str(scene_path),
            "initialization": init_info, "protocol": protocol, "config_audit": audit,
            "provenance": provenance,
            "wall_seconds": time.perf_counter() - started,
            "selection": "六路正常输入的普通验证修正后 F 全场 mIoU 最高（同分保留较早轮）",
            "loss_note": {
                "train_total_loss": "真实优化目标 = 全点融合 CE+Lovász + "
                                    "point_loss_weight × 全点纯点 CE+Lovász",
                "train_main_loss": "共同主损失 = 全点融合项（不含纯点项），与 D0 的总损失口径可比",
                "train_fused_loss": "融合项原值（全点 CE+Lovász）",
                "train_point_loss": "纯点项原值（全点 CE+Lovász）",
                "train_point_loss_weighted": "point_loss_weight × 纯点项",
                "val_loss": "验证 loss 为普通验证采样点交叉熵（F 的 logits；求和/有效点数），"
                            "不是训练目标本身",
                "point_loss_weight": float(fusion["point_loss_weight"]),
                "point_loss_weight_note": "候选权重，可配置；见 README 的未验证项",
            },
            "fusion": fusion,
            "parameters": {"correction_head": int(point_parameters),
                           "trainable_total": int(trainable_parameters)},
            "outputs": {
                "fused": "model(batch)['seg_logits']（修正后 F）",
                "point_head": "model(batch)['point_logits']（点头 z）",
                "closed_vision": "m=0 时与 point_head 逐位相同；评测由同一张量输出",
            },
        }
        record.write_json(output / "summary.json", summary)
        if resume_path.is_file():
            resume_path.unlink()
            logger.info("已删除本次恢复权重：%s", resume_path)
        write_status(summary["status"], best_epoch=best["epoch"],
                     best_miou=best["validation"]["miou_pct"], updates=updates)
        logger.info("训练完成：epochs=%d attempts=%d updates=%d best_epoch=%s val_mIoU=%s",
                    total_epochs, attempts, updates, best["epoch"],
                    best["validation"]["miou_pct"])
    dist.barrier()


if __name__ == "__main__":
    main()
