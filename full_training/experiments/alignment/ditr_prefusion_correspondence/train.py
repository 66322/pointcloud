"""ALIGN-CORR-01 & ALIGN-CORR-02: Real Full-4-Stage DITR Training Entrypoint (wired to _ditr_base).

Reuses ``full_training/experiments/fusion/_ditr_base`` (D0) 50-epoch protocol verbatim:
- Upstream DITR ``f66d1da`` + author nuScenes config (50 epochs, global batch 12, seed 24549500,
  AdamW wd 0.005, block LR 0.0002 / other LR 0.002, OneCycleLR, Mix3D 0.8, sync_bn=False);
- ``FrozenDINOv2``-compatible explicit vision freezing & per-epoch audit;
- Installs ``PreFusionRegionalMatcher`` at ``model.lab_prefusion_correspondence`` (path has no
  ``block``/``img_enc`` -> verified peak LR 0.002) with masked pooling & valid-row injection
  across all 4 intact DITR decoder stages;
- Records standard ``epochs.csv``, ``trajectory.jsonl``, ``scene_confusion.npz``, ``first_step.json``,
  ``summary.json``, ``status.json``, ``model/model_best.pth``, ``model/model_resume.pth``, plus
  ``correspondence_diagnostics.jsonl`` (center retention, mean shift px, null rejection rate,
  occluded vs clear null rate, overlap view entropy).

Usage (server, single GPU):
    torchrun --standalone --nproc_per_node=1 \\
      experiments/alignment/ditr_prefusion_correspondence/train.py \\
      --mode regional_geom_reject_multiview \\
      --paths configs/paths.local.json \\
      --config experiments/alignment/ditr_prefusion_correspondence/configs/prefusion_correspondence_50ep.json \\
      --out runs/align_corr02_multiview_r01

NOTE: Server execution requires explicit user authorization.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch import nn
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
DITR_BASE = HERE.parents[1] / "fusion" / "_ditr_base"
for _p in (str(DITR_BASE), str(HERE)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

from correspondence import (  # noqa: E402
    CORR_MODES,
    PreFusionRegionalMatcher,
    install_ditr_prefusion_correspondence,
)
import record  # noqa: E402

DEFAULT_CONFIG = HERE / "configs" / "prefusion_correspondence_50ep.json"
DIAG_KEYS = (
    "center_weight_mean", "mean_shift_px", "null_rejection_rate",
    "occluded_null_rate", "clear_null_rate", "candidate_norm_entropy",
    "overlap_point_ratio", "overlap_view_entropy",
)


def _vision_encoder(model):
    base = getattr(model, "module", model)
    enc = getattr(getattr(base, "backbone", None), "img_enc", None)
    if enc is None:
        raise RuntimeError("Upstream backbone has no img_enc")
    return enc


def _vision_parameters(encoder):
    if isinstance(encoder, nn.Module):
        return encoder.parameters()
    return encoder.vit.parameters()


def _frozen_train(self, mode=True):
    return nn.Module.train(self, False)


def freeze_vision_compat(model):
    enc = _vision_encoder(model)
    if isinstance(enc, nn.Module):
        enc.requires_grad_(False)
        enc.eval()
        enc.train = MethodType(_frozen_train, enc)
    else:
        enc.vit.requires_grad_(False)
        enc.vit.eval()
    if any(p.requires_grad for p in _vision_parameters(enc)):
        raise RuntimeError("Vision encoder still has trainable parameters after freeze")
    return {"kind": type(enc).__name__, "trainable_parameters": 0, "training": False}


def verify_vision_frozen_compat(model):
    enc = _vision_encoder(model)
    training = bool(enc.training) if isinstance(enc, nn.Module) else bool(enc.vit.training)
    if training or any(p.requires_grad for p in _vision_parameters(enc)):
        raise RuntimeError("Vision encoder freeze violated during training")
    return {"kind": type(enc).__name__, "training": False, "trainable_parameters": 0}


def corr_settings(protocol: dict, mode: str) -> dict:
    c = dict(protocol.get("correspondence") or {})
    return {
        "mode": mode,
        "query_dim": int(c.get("query_dim", 32)),
        "center_bias": float(c.get("center_bias", 3.0)),
        "null_init_bias": float(c.get("null_init_bias", -3.0)),
        "nominal_focal_px": float(c.get("nominal_focal_px", 530.0)),
        "metric_dilation_m": float(c.get("metric_dilation_m", 0.25)),
        "masked_pooling_and_valid_rows": bool(c.get("masked_pooling_and_valid_rows", True)),
    }


def protocol_for_mode(protocol: dict, mode: str) -> dict:
    out = json.loads(json.dumps(protocol))
    out["id"] = f"{protocol['id']}__{mode}"
    out["active_mode"] = mode
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=CORR_MODES)
    parser.add_argument("--paths", help="paths.local.json")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out", required=True)
    parser.add_argument("--probe-batch", type=int, metavar="N")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def prepare_output(path: Path, resume: bool, rank: int) -> Path:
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


def main(argv=None):
    args = parse_args(argv)
    raw_protocol = json.loads(Path(args.config).resolve().read_text(encoding="utf-8"))
    settings = corr_settings(raw_protocol, args.mode)
    protocol = protocol_for_mode(raw_protocol, args.mode)

    if args.dry_run:
        matcher = PreFusionRegionalMatcher(
            point_channels=32, image_channels=1024,
            query_dim=settings["query_dim"], mode=args.mode,
            center_bias=settings["center_bias"], null_init_bias=settings["null_init_bias"],
            nominal_focal_px=settings["nominal_focal_px"],
            metric_dilation_m=settings["metric_dilation_m"],
        )
        report = {
            "experiment_id": "ALIGN-CORR-01-02",
            "run_id": protocol["id"],
            "settings": settings,
            "matcher_trainable_params": int(sum(p.numel() for p in matcher.parameters())),
            "protocol": protocol["protocol"],
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    if not args.paths:
        raise SystemExit("真实训练需要 --paths（离线核对请使用 --dry-run）")

    import paths as paths_module

    paths = paths_module.load(args.paths)
    output = paths_module.absolute(args.out)
    total_epochs = args.epochs or protocol["protocol"]["epochs"]
    if total_epochs > protocol["protocol"]["epochs"]:
        raise SystemExit("--epochs 不能超过协议总轮数")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    status_path = None
    try:
        import setup

        setup.training_layout(protocol["protocol"], world, args)
        output = prepare_output(output, args.resume, rank)
        dist.barrier()
        status_path = output / "status.json"

        def write_status(status, **extra):
            if rank == 0:
                record.write_json(status_path, {
                    "status": status, "run_id": protocol["id"], "mode": args.mode,
                    "rank_world": [rank, world], "total_epochs": total_epochs, **extra,
                })

        write_status("probing" if args.probe_batch else "running",
                     batch_size=protocol["protocol"]["batch_size"])
        provenance = paths_module.enter_upstream(paths)
        run(protocol, settings, paths, output, args, total_epochs, rank, world, local_rank,
            provenance, write_status)
    except BaseException as error:
        try:
            if rank == 0 and status_path is not None:
                record.write_json(status_path, {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        finally:
            dist.destroy_process_group()
        raise
    dist.destroy_process_group()
    return 0


def run(protocol, settings, paths, output, args, total_epochs, rank, world, local_rank,
        provenance, write_status):
    from pointcept.datasets import build_dataset
    from pointcept.engines.defaults import default_setup
    from pointcept.utils.env import set_seed
    from pointcept.utils.logger import get_root_logger

    import checkpoint
    import pipeline
    import setup

    body = protocol["protocol"]
    device = torch.device(f"cuda:{local_rank}")
    cfg, audit = setup.build_config(paths, protocol, output, evaluate=False)
    cfg = default_setup(cfg)
    set_seed(body["seed"])
    log_name = "train.log" if rank == 0 else f"train.rank{rank}.log"
    logger = get_root_logger(log_file=str(output / log_name), file_mode="a" if args.resume else "w")
    if rank == 0:
        cfg.dump(str(output / "config.py"))

    image_api = importlib.import_module(
        "pointcept.models.point_transformer_v3.point_transformer_v3m1_image"
    )
    model, vision_init = setup.build_training_model(cfg.model, paths, probe=bool(args.probe_batch))
    frozen = freeze_vision_compat(model)
    matcher = install_ditr_prefusion_correspondence(model, image_api, **settings)
    matcher_params = int(sum(p.numel() for p in matcher.parameters()))
    model = model.cuda(local_rank)
    model = setup.build_ddp(model, local_rank, protocol)
    verify_vision_frozen_compat(model)

    dataset = build_dataset(cfg.data.train)
    sampler = pipeline.build_sampler(dataset, body, rank, world)
    loader = pipeline.build_train_loader(
        body, dataset, sampler, pipeline.mix3d_collator(cfg), pipeline.spawn_context()
    )
    val_dataset = build_dataset(cfg.data.val)
    if len(val_dataset) != record.VALIDATION_FRAMES:
        raise SystemExit(f"验证帧数 {len(val_dataset)} != {record.VALIDATION_FRAMES}")
    val_names = [val_dataset.get_data_name(i) for i in range(len(val_dataset))]
    scene_mapping = record.frame_scene_map(paths, val_names)
    scene_tokens, scene_rows = record.scene_layout(scene_mapping, val_names)

    total_steps = body["epochs"] * len(loader)
    cfg.scheduler.total_steps = total_steps
    optimizer = setup.build_training_optimizer(cfg, model)
    scheduler = setup.build_training_scheduler(cfg.scheduler, body, optimizer, total_steps)
    scaler = setup.build_scaler(cfg)
    amp = setup.amp_enabled(cfg)
    clip_grad = cfg.get("clip_grad")

    # Audit: lab_prefusion_correspondence MUST receive peak LR (0.002), NOT block_lr (0.0002)!
    m_ids = {id(p) for p in matcher.parameters()}
    hit_lrs = [float(g["lr"]) for g in optimizer.param_groups if any(id(p) in m_ids for p in g["params"])]
    if not hit_lrs or any(abs(lr - float(body["block_lr"])) < 1e-12 for lr in hit_lrs):
        raise SystemExit(f"lab_prefusion_correspondence 参数组 LR 异常：{hit_lrs}")

    init_info = {
        "initial_weight": "empty", "dino": vision_init, "frozen": frozen,
        "settings": settings, "matcher_params": matcher_params, "matcher_lrs": hit_lrs,
    }

    best_path = output / "model/model_best.pth"
    resume_path = output / "model/model_resume.pth"
    csv_path = output / "epochs.csv"
    diag_jsonl = output / "correspondence_diagnostics.jsonl"
    scene_path = output / "scene_confusion.npz"
    columns = record.epoch_columns(groups=len(optimizer.param_groups), peak_ranks=world) + DIAG_KEYS
    if rank == 0:
        record.ensure_epochs_csv(csv_path, columns)
    dist.barrier()

    best = {"epoch": None, "validation": None}
    attempts = updates = start_epoch = 0
    if args.resume:
        restored = checkpoint.restore_resume(resume_path, model, optimizer, scheduler, scaler, protocol=protocol)
        start_epoch, attempts, updates = restored["epoch"], restored["attempts"], restored["updates"]
        on_disk = checkpoint.load_best_metadata(best_path)
        cands = [x for x in (restored["best"], on_disk) if x and x.get("validation") and x.get("epoch") is not None]
        if cands:
            best.update(**max(cands, key=lambda x: (x["validation"]["miou_pct"], x["epoch"])))

    scene_epochs = {}
    val_frames = 2 if args.probe_batch else len(val_dataset)

    def validate():
        t_v = time.perf_counter()
        model.eval()
        matrix = np.zeros((record.CLASSES, record.CLASSES), dtype=np.int64)
        scene_mat = np.zeros((len(scene_tokens), record.CLASSES * record.CLASSES), dtype=np.int64)
        ce_sum, ce_points = 0.0, 0
        with torch.inference_mode():
            for idx in range(rank, val_frames, world):
                frame = val_dataset[idx]
                outputs, labels, frame_ce, frame_pts = record.validation_predictions(model, frame, device)
                pred = outputs["seg_logits"].argmax(-1).cpu().numpy()
                conf = record.matrix_from(pred, labels)
                matrix += conf
                scene_mat[scene_rows[idx]] += conf.reshape(-1)
                ce_sum += frame_ce
                ce_points += frame_pts
        matrix, scene_mat = record.reduce_int_arrays(device, matrix, scene_mat)
        ce_sum, ce_points = record.reduce_float_scalars(device, ce_sum, ce_points)
        m = record.scores(matrix)
        m["frames"] = val_frames
        m["loss"] = record.validation_loss(ce_sum, ce_points)
        return m, scene_mat, time.perf_counter() - t_v

    def peak_per_rank():
        buf = torch.tensor([float(torch.cuda.max_memory_allocated())], dtype=torch.float64, device=device)
        gathered = [torch.zeros_like(buf) for _ in range(world)]
        dist.all_gather(gathered, buf)
        return [int(x.item()) for x in gathered]

    verified = bool(args.resume and (output / "first_step.json").is_file())
    started = time.perf_counter()
    metrics = None
    trajectory = (output / "trajectory.jsonl").open("a", encoding="utf-8", buffering=1) if rank == 0 else None
    try:
        for epoch in range(start_epoch, total_epochs):
            sampler.set_epoch(epoch)
            model.train()
            verify_vision_frozen_compat(model)
            torch.cuda.reset_peak_memory_stats()
            ep_t0 = time.perf_counter()
            loss_sum = 0.0
            steps = 0
            diag_sum = {k: 0.0 for k in DIAG_KEYS}

            for batch_index, packed in enumerate(loader):
                batch = {k: (v.cuda(local_rank, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                         for k, v in packed.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=amp):
                    result = model(batch)
                    loss = result["loss"]
                if not bool(torch.isfinite(loss.detach())):
                    raise RuntimeError(f"非有限 loss: epoch={epoch} batch={batch_index}")
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                if clip_grad is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

                watched = snapshot_parameters(model) if not verified else []
                lrs = [g["lr"] for g in optimizer.param_groups]
                successful, _, _ = setup.apply_optimizer_step(scaler, optimizer, scheduler)
                attempts += 1
                if successful:
                    updates += 1
                loss_sum += float(loss.detach())
                steps += 1
                for k in DIAG_KEYS:
                    diag_sum[k] += float(matcher.last_diagnostics.get(k, 0.0))

                if not verified and successful:
                    changed = [n for n, p, b in watched if not torch.equal(p.detach(), b)]
                    if not changed:
                        raise RuntimeError("首次优化器更新未改变任何参数")
                    if rank == 0:
                        record.write_json(output / "first_step.json", {
                            "status": "passed", "run_id": protocol["id"], "epoch": epoch,
                            "batch": batch_index, "loss": float(loss.detach()),
                            "updated_parameters": changed, "init": init_info,
                        })
                    verified = True

                if rank == 0 and (args.probe_batch or attempts % 20 == 0 or batch_index + 1 == len(loader)):
                    trajectory.write(json.dumps({
                        "epoch": epoch + 1, "batch": batch_index + 1, "attempts": attempts,
                        "updates": updates, "loss": float(loss.detach()), "learning_rates": lrs,
                        "diagnostics": dict(matcher.last_diagnostics),
                        "wall_seconds": time.perf_counter() - started,
                    }, ensure_ascii=False) + "\n")
                if args.probe_batch and (updates >= 3 or attempts >= 5):
                    break

            if args.probe_batch:
                return record.finish_probe(output, body, attempts, updates, validate, write_status,
                                           ep_t0, vision_init)

            g_sum, g_steps = record.reduce_float_scalars(device, loss_sum, steps)
            mean_loss = g_sum / max(g_steps, 1)
            train_seconds = time.perf_counter() - ep_t0
            setup.assert_replicas_consistent(model, world)
            metrics, scene_mat, val_seconds = validate()
            model.train()
            peaks = peak_per_rank()
            if best["validation"] is None or metrics["miou_pct"] > best["validation"]["miou_pct"]:
                best.update(epoch=epoch + 1, validation=metrics)
                if rank == 0:
                    checkpoint.save_best(best_path, model, protocol=protocol, epoch=epoch + 1,
                                         validation=metrics, init=init_info)

            diag_mean = {k: diag_sum[k] / max(steps, 1) for k in DIAG_KEYS}
            row = {
                "epoch": epoch + 1, "steps_per_rank": len(loader), "global_updates": updates,
                "amp_skipped": attempts - updates, "train_total_loss": mean_loss,
                "train_main_loss": mean_loss, "val_loss": metrics["loss"], "val_frames": metrics["frames"],
                "best_miou": best["validation"]["miou_pct"] if best["validation"] else None,
                "best_epoch": best["epoch"], "train_seconds": train_seconds, "val_seconds": val_seconds,
                **diag_mean,
            }
            for i, val in enumerate(lrs):
                row[f"lr_g{i}"] = val
            for i, val in enumerate(peaks):
                row[f"peak_bytes_rank{i}"] = val
            row.update(record.metrics_fields(metrics))
            if rank == 0:
                record.append_epoch_row(csv_path, columns, row)
                with diag_jsonl.open("a", encoding="utf-8") as dfh:
                    dfh.write(json.dumps({
                        "epoch": epoch + 1, "mode": args.mode, "val_miou_pct": metrics["miou_pct"],
                        "diagnostics": diag_mean,
                    }, ensure_ascii=False) + "\n")
                scene_epochs[f"epoch_{epoch + 1:02d}_clean"] = scene_mat
                tmp = str(scene_path) + ".tmp.npz"
                np.savez_compressed(tmp, class_names=np.array(record.CLASS_NAMES),
                                    scenes=np.array(scene_tokens), **scene_epochs)
                os.replace(tmp, scene_path)
                checkpoint.save_resume(resume_path, model, optimizer, scheduler, scaler,
                                       protocol=protocol, epoch=epoch + 1, attempts=attempts,
                                       updates=updates, best=best)
            dist.barrier()
    finally:
        if trajectory is not None:
            trajectory.close()

    if rank == 0:
        summary = {
            "status": "completed" if total_epochs == body["epochs"] else "completed_short_run",
            "experiment_id": "ALIGN-CORR-01-02", "run_id": protocol["id"], "mode": args.mode,
            "best_epoch": best["epoch"], "best_validation": best["validation"],
            "last_epoch_validation": metrics, "best_checkpoint": str(best_path),
            "correspondence_diagnostics": str(diag_jsonl),
            "initialization": init_info, "protocol": protocol, "config_audit": audit,
            "provenance": provenance, "wall_seconds": time.perf_counter() - started,
        }
        record.write_json(output / "summary.json", summary)
        if resume_path.is_file():
            resume_path.unlink()
        write_status(summary["status"], best_epoch=best["epoch"],
                     best_miou=best["validation"]["miou_pct"], updates=updates)
    dist.barrier()


if __name__ == "__main__":
    raise SystemExit(main())
