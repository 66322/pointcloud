"""IMG-FREQ-02 & IMG-FREQ-03: Real Full-4-Stage DITR Training Entrypoint (wired to _ditr_base).

Reuses ``full_training/experiments/fusion/_ditr_base`` (D0) protocol verbatim:
- Upstream DITR ``f66d1da`` + author nuScenes config (50 epochs, global batch 12, seed 24549500,
  AdamW wd 0.005, block LR 0.0002 / other LR 0.002, OneCycleLR, Mix3D 0.8, sync_bn=False);
- ``FrozenDINOv2``-compatible explicit vision freezing & per-epoch audit;
- Instance-scoped ``install_ditr_frequency_guidance`` at ``model.lab_freq_fusion`` (path contains
  no ``block`` or ``img_enc`` -> receives peak LR 0.002, verified by startup LR audit);
- For ``IMG-FREQ-03`` (``--mode spatial_freq_deblur``): applies 50%-batch central Gaussian blur
  degradation exposure and computes ``frequency_band_consistency_loss`` between degraded student
  maps and detached clean teacher maps on LiDAR-supported tokens;
- Logs standard ``epochs.csv``, ``trajectory.jsonl``, ``scene_confusion.npz``, ``first_step.json``,
  ``summary.json``, ``status.json``, ``model/model_best.pth``, ``model/model_resume.pth``, plus
  ``freq_diagnostics.jsonl`` (ALPF kernel entropy, cross-depth barrier weights, offset magnitude,
  high/low band consistency losses, and delta norms).

Usage (server, single GPU):
    torchrun --standalone --nproc_per_node=1 \\
      experiments/image/frequency_guidance_positions/ditr_train.py \\
      --mode depth_barrier_alpf \\
      --paths configs/paths.local.json \\
      --config experiments/image/frequency_guidance_positions/configs/ditr_depth_barrier_freq_50ep.json \\
      --out runs/img_freq02_depth_barrier_r01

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

from ditr_hook import (  # noqa: E402
    DITR_FREQ_MODES,
    DepthBarrierFreqFusion,
    apply_ditr_image_degradation,
    install_ditr_frequency_guidance,
    project_lidar_support_mask,
)
from operators import frequency_band_consistency_loss  # noqa: E402
import record  # noqa: E402

DEFAULT_CONFIG = HERE / "configs" / "ditr_depth_barrier_freq_50ep.json"
EXTRA_COLUMNS = (
    "train_seg_loss", "train_cons_low", "train_cons_high", "train_cons_total",
    "freq_delta_abs", "freq_kernel_entropy", "freq_cross_depth_w", "freq_same_depth_w",
    "freq_offset_px",
)


def _vision_encoder(model):
    base = getattr(model, "module", model)
    enc = getattr(getattr(base, "backbone", None), "img_enc", None)
    if enc is None:
        raise RuntimeError("Upstream backbone has no img_enc (not DITR image backbone?)")
    return enc


def _vision_parameters(encoder):
    if isinstance(encoder, nn.Module):
        return encoder.parameters()
    vit = getattr(encoder, "vit", None)
    if not isinstance(vit, nn.Module):
        raise RuntimeError("img_enc is neither nn.Module nor exposes nn.Module .vit")
    return vit.parameters()


def _frozen_train(self, mode=True):
    return nn.Module.train(self, False)


def freeze_vision_compat(model):
    """Freeze vision encoder cleanly for both nn.Module and upstream non-Module FrozenDINOv2."""
    enc = _vision_encoder(model)
    if isinstance(enc, nn.Module):
        enc.requires_grad_(False)
        enc.eval()
        enc.train = MethodType(_frozen_train, enc)
    else:
        enc.vit.requires_grad_(False)
        enc.vit.eval()
    trainable = sum(p.numel() for p in _vision_parameters(enc) if p.requires_grad)
    if trainable:
        raise RuntimeError(f"Vision encoder still has {trainable} trainable parameters after freeze")
    return {"kind": type(enc).__name__, "trainable_parameters": 0,
            "parameters": int(sum(p.numel() for p in _vision_parameters(enc))), "training": False}


def verify_vision_frozen_compat(model):
    enc = _vision_encoder(model)
    training = bool(enc.training) if isinstance(enc, nn.Module) else bool(enc.vit.training)
    trainable = sum(p.numel() for p in _vision_parameters(enc) if p.requires_grad)
    if training or trainable:
        raise RuntimeError(f"Vision freeze violated: training={training}, trainable={trainable}")
    return {"kind": type(enc).__name__, "training": False, "trainable_parameters": 0}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=DITR_FREQ_MODES)
    parser.add_argument("--paths", help="paths.local.json (ditr_root/config/data_root/hf_cache/info)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Protocol JSON")
    parser.add_argument("--out", help="Output directory (new run refuses overwrite)")
    parser.add_argument("--upsample-2x", action="store_true",
                        help="Override config arm upsample_2x to True")
    parser.add_argument("--probe-batch", type=int, metavar="N",
                        help="Single-GPU probe N frames, 3 updates + 2 val frames, no ckpt")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override actual epochs (scheduler still uses full protocol epochs)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate config & build DepthBarrierFreqFusion param audit without server data")
    return parser.parse_args(argv)


def _arm_spec(protocol: dict, mode: str, force_up2x: bool) -> dict:
    fg = protocol.get("freq_guidance") or {}
    up2x = False
    for arm in protocol.get("arms", []):
        if arm.get("mode") == mode:
            up2x = bool(arm.get("upsample_2x", False))
            break
    if force_up2x:
        up2x = True
    return {
        "mode": mode,
        "bottleneck": int(fg.get("bottleneck", 64)),
        "upsample_2x": up2x,
        "deblur_exposure": dict(fg.get("deblur_exposure") or {}),
    }


def _protocol_for_mode(protocol: dict, mode: str, up2x: bool) -> dict:
    out = json.loads(json.dumps(protocol))
    out["id"] = f"{protocol['id']}__{mode}{'_2x' if up2x else ''}"
    out["active_arm"] = {"mode": mode, "upsample_2x": bool(up2x)}
    return out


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


def compute_deblur_step(
    model,
    api,
    batch: dict,
    *,
    amp: bool,
    deblur_cfg: dict,
    rng: torch.Generator,
    apply_degradation: bool,
):
    """Run IMG-FREQ-03 step: optional 50% blur exposure + frequency_band_consistency_loss."""
    base = getattr(model, "module", model)
    run_batch = batch
    cons_low = cons_high = cons_total = 0.0

    prob = float(deblur_cfg.get("probability", 0.5))
    do_degrade = bool(apply_degradation and "image" in batch and float(torch.rand((), generator=rng).item()) < prob)
    if do_degrade:
        deg_img = apply_ditr_image_degradation(
            batch["image"],
            "blur",
            blur_kernel=int(deblur_cfg.get("blur_kernel", 31)),
            blur_sigma=float(deblur_cfg.get("blur_sigma", 8.0)),
            central_half_only=bool(deblur_cfg.get("central_half_only", True)),
        )
        run_batch = dict(batch, image=deg_img)

    base._lab_freq_capture = do_degrade
    try:
        with torch.autocast("cuda" if batch["coord"].is_cuda else "cpu", enabled=amp):
            result = model(run_batch)
            seg_loss = result["loss"]
            total_loss = seg_loss
            if do_degrade and "student_maps" in base._lab_freq_cache:
                student_maps = base._lab_freq_cache["student_maps"]
                patch_size = base._lab_freq_cache["patch_size"]
                with torch.no_grad():
                    teacher_maps, _, _ = api.get_image_feat(base.backbone.img_enc, batch)
                offsets = batch.get("unmix3d_offset", batch["offset"]).long()
                support = project_lidar_support_mask(
                    batch["image_coord"], batch["image_mask"], offsets,
                    (student_maps.shape[-2], student_maps.shape[-1]), patch_size,
                )
                cons = frequency_band_consistency_loss(
                    student_maps, teacher_maps, support,
                    low_weight=float(deblur_cfg.get("low_consistency_weight", 0.15)),
                    high_weight=float(deblur_cfg.get("high_consistency_weight", 0.15)),
                )
                total_loss = seg_loss + cons["total"]
                cons_low = float(cons["low_loss"])
                cons_high = float(cons["high_loss"])
                cons_total = float(cons["total"].detach())
    finally:
        base._lab_freq_capture = False
        base._lab_freq_cache = {}

    return total_loss, float(seg_loss.detach()), cons_low, cons_high, cons_total, do_degrade


def main(argv=None):
    args = parse_args(argv)
    config_path = Path(args.config).resolve()
    raw_protocol = json.loads(config_path.read_text(encoding="utf-8"))
    arm_spec = _arm_spec(raw_protocol, args.mode, args.upsample_2x)
    protocol = _protocol_for_mode(raw_protocol, args.mode, arm_spec["upsample_2x"])

    if args.dry_run:
        mod = DepthBarrierFreqFusion(
            channels=1024, mode=args.mode,
            bottleneck=arm_spec["bottleneck"], upsample_2x=arm_spec["upsample_2x"],
        )
        report = {
            "experiment_id": "IMG-FREQ-02-03",
            "run_id": protocol["id"],
            "mode": args.mode,
            "upsample_2x": arm_spec["upsample_2x"],
            "bottleneck": arm_spec["bottleneck"],
            "module_trainable_params": int(sum(p.numel() for p in mod.parameters())),
            "deblur_exposure": arm_spec["deblur_exposure"] if args.mode == "spatial_freq_deblur" else None,
            "protocol": protocol["protocol"],
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    if not args.paths or not args.out:
        raise SystemExit("真实训练需要 --paths 与 --out（离线核对请用 --dry-run）")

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
                    "rank_world": [rank, world], "total_epochs": total_epochs,
                    "plan_epochs": protocol["protocol"]["epochs"], **extra,
                })

        write_status("probing" if args.probe_batch else "running",
                     batch_size=protocol["protocol"]["batch_size"])
        provenance = paths_module.enter_upstream(paths)
        run(protocol, arm_spec, paths, output, args, total_epochs, rank, world, local_rank,
            provenance, write_status)
    except BaseException as error:
        try:
            if rank == 0 and status_path is not None:
                record.write_json(status_path, {
                    "status": "failed", "run_id": protocol["id"],
                    "error": f"{type(error).__name__}: {error}",
                })
        finally:
            dist.destroy_process_group()
        raise
    dist.destroy_process_group()
    return 0


def run(protocol, arm_spec, paths, output, args, total_epochs, rank, world, local_rank,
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
    logger = get_root_logger(log_file=str(output / log_name),
                             file_mode="a" if args.resume else "w")
    if rank == 0:
        cfg.dump(str(output / "config.py"))

    image_api = importlib.import_module(
        "pointcept.models.point_transformer_v3.point_transformer_v3m1_image"
    )
    model, vision_init = setup.build_training_model(cfg.model, paths, probe=bool(args.probe_batch))
    frozen = freeze_vision_compat(model)
    freq_mod = install_ditr_frequency_guidance(
        model, image_api,
        mode=arm_spec["mode"],
        bottleneck=arm_spec["bottleneck"],
        upsample_2x=arm_spec["upsample_2x"],
    )
    freq_params = int(sum(p.numel() for p in freq_mod.parameters()))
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

    # Audit that lab_freq_fusion lands in peak LR group (NOT 0.1x block group!)
    freq_ids = {id(p) for p in freq_mod.parameters()}
    hit_lrs = [
        float(g["lr"]) for g in optimizer.param_groups
        if any(id(p) in freq_ids for p in g["params"])
    ]
    if not hit_lrs or any(abs(lr - float(body["block_lr"])) < 1e-12 for lr in hit_lrs):
        raise SystemExit(f"lab_freq_fusion 参数组 LR 异常：{hit_lrs}（期望峰值 {body['max_lr']}）")

    init_info = {
        "initial_weight": "empty", "dino": vision_init, "frozen": frozen,
        "mode": arm_spec["mode"], "upsample_2x": arm_spec["upsample_2x"],
        "freq_module_params": freq_params, "freq_module_lrs": hit_lrs,
    }

    best_path = output / "model/model_best.pth"
    resume_path = output / "model/model_resume.pth"
    csv_path = output / "epochs.csv"
    diag_jsonl = output / "freq_diagnostics.jsonl"
    scene_path = output / "scene_confusion.npz"
    columns = record.epoch_columns(groups=len(optimizer.param_groups), peak_ranks=world) + EXTRA_COLUMNS
    if rank == 0:
        record.ensure_epochs_csv(csv_path, columns)
    dist.barrier()

    best = {"epoch": None, "validation": None}
    attempts = updates = start_epoch = 0
    if args.resume:
        restored = checkpoint.restore_resume(resume_path, model, optimizer, scheduler, scaler,
                                             protocol=protocol)
        start_epoch, attempts, updates = restored["epoch"], restored["attempts"], restored["updates"]
        on_disk = checkpoint.load_best_metadata(best_path)
        cands = [x for x in (restored["best"], on_disk) if x and x.get("validation") and x.get("epoch") is not None]
        if cands:
            best.update(**max(cands, key=lambda x: (x["validation"]["miou_pct"], x["epoch"])))

    scene_epochs = {}
    val_frames = 2 if args.probe_batch else len(val_dataset)
    deblur_rng = torch.Generator().manual_seed(int(body["seed"]) + 1009 + rank)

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
            loss_sum = seg_sum = clow_sum = chigh_sum = ctot_sum = 0.0
            diag_accum = {"delta_abs_mean": 0.0, "kernel_norm_entropy": 0.0,
                          "cross_depth_kernel_weight_mean": 0.0, "same_depth_kernel_weight_mean": 0.0,
                          "offset_abs_px_mean": 0.0}
            diag_cnt = {k: 0 for k in diag_accum}
            steps = 0

            for batch_index, packed in enumerate(loader):
                batch = {k: (v.cuda(local_rank, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                         for k, v in packed.items()}
                optimizer.zero_grad(set_to_none=True)
                if arm_spec["mode"] == "spatial_freq_deblur":
                    loss, seg_v, c_lo, c_hi, c_tot, _ = compute_deblur_step(
                        model, image_api, batch, amp=amp,
                        deblur_cfg=arm_spec["deblur_exposure"], rng=deblur_rng, apply_degradation=True,
                    )
                else:
                    with torch.autocast("cuda", enabled=amp):
                        res = model(batch)
                        loss = res["loss"]
                    seg_v = float(loss.detach())
                    c_lo = c_hi = c_tot = 0.0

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
                lrs = [group["lr"] for group in optimizer.param_groups]
                successful, _, _ = setup.apply_optimizer_step(scaler, optimizer, scheduler)
                attempts += 1
                if successful:
                    updates += 1
                loss_sum += float(loss.detach())
                seg_sum += seg_v
                clow_sum += c_lo
                chigh_sum += c_hi
                ctot_sum += c_tot
                steps += 1
                for dk, dv in freq_mod.last_diagnostics.items():
                    if dk in diag_accum and dv is not None:
                        diag_accum[dk] += float(dv)
                        diag_cnt[dk] += 1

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
                        "updates": updates, "loss": float(loss.detach()), "seg_loss": seg_v,
                        "cons_total": c_tot, "learning_rates": lrs,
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

            diag_means = {k: (diag_accum[k] / diag_cnt[k] if diag_cnt[k] else None) for k in diag_accum}
            row = {
                "epoch": epoch + 1, "steps_per_rank": len(loader), "global_updates": updates,
                "amp_skipped": attempts - updates, "train_total_loss": mean_loss,
                "train_main_loss": seg_sum / max(steps, 1), "train_seg_loss": seg_sum / max(steps, 1),
                "train_cons_low": clow_sum / max(steps, 1), "train_cons_high": chigh_sum / max(steps, 1),
                "train_cons_total": ctot_sum / max(steps, 1),
                "freq_delta_abs": diag_means["delta_abs_mean"],
                "freq_kernel_entropy": diag_means["kernel_norm_entropy"],
                "freq_cross_depth_w": diag_means["cross_depth_kernel_weight_mean"],
                "freq_same_depth_w": diag_means["same_depth_kernel_weight_mean"],
                "freq_offset_px": diag_means["offset_abs_px_mean"],
                "val_loss": metrics["loss"], "val_frames": metrics["frames"],
                "best_miou": best["validation"]["miou_pct"] if best["validation"] else None,
                "best_epoch": best["epoch"], "train_seconds": train_seconds, "val_seconds": val_seconds,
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
                        "epoch": epoch + 1, "mode": arm_spec["mode"], "val_miou_pct": metrics["miou_pct"],
                        "diagnostics": diag_means,
                        "cons_low": row["train_cons_low"], "cons_high": row["train_cons_high"],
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
            "experiment_id": "IMG-FREQ-02-03", "run_id": protocol["id"],
            "mode": arm_spec["mode"], "upsample_2x": arm_spec["upsample_2x"],
            "best_epoch": best["epoch"], "best_validation": best["validation"],
            "last_epoch_validation": metrics, "best_checkpoint": str(best_path),
            "freq_diagnostics": str(diag_jsonl), "initialization": init_info,
            "protocol": protocol, "config_audit": audit, "provenance": provenance,
            "wall_seconds": time.perf_counter() - started,
        }
        record.write_json(output / "summary.json", summary)
        if resume_path.is_file():
            resume_path.unlink()
        write_status(summary["status"], best_epoch=best["epoch"],
                     best_miou=best["validation"]["miou_pct"], updates=updates)
    dist.barrier()


if __name__ == "__main__":
    raise SystemExit(main())
