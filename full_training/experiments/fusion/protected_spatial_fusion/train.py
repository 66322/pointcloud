"""FUSE-SPATIAL-01 & FUSE-QUAL-02: Real DITR Training Entrypoint (wired to _ditr_base).

Reuses ``full_training/experiments/fusion/_ditr_base`` (D0) 50-epoch protocol verbatim:
- Upstream DITR ``f66d1da`` + author nuScenes config (50 epochs, global batch 12, seed 24549500,
  AdamW wd 0.005, block LR 0.0002 / other LR 0.002, OneCycleLR, Mix3D 0.8, sync_bn=False);
- ``FrozenDINOv2``-compatible explicit vision freezing + optional Stage 1 frozen point backbone
  (``--freeze-point-backbone`` + ``--init-point-weight`` locking BN running stats in eval mode);
- Installs ``ProtectedSpatialFusionModule`` at ``model.lab_spatial_fusion`` (peak LR 0.002);
- Records split losses (``train_fused_loss``, ``train_point_loss``, ``train_aux_vis_loss``),
  dual validation mIoU (``val_miou`` fused + ``val_point_miou`` pure point in a single forward pass),
  AND wired ``diagnostics.py`` summaries (``net_correction_breakdown`` inside/outside visual cone
  + ``gate_calibration_summary``) into ``fusion_diagnostics.jsonl`` every epoch!

Usage (server, single GPU):
    torchrun --standalone --nproc_per_node=1 \\
      experiments/fusion/protected_spatial_fusion/train.py \\
      --arm arm_spatial_strict_cone \\
      --paths configs/paths.local.json \\
      --config experiments/fusion/protected_spatial_fusion/configs/protected_spatial_fusion_50ep.json \\
      --out runs/fuse_spatial_strict_r01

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

import numpy as np
import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
DITR_BASE = HERE.parent / "_ditr_base"
LOCAL_GLOBAL = HERE.parents[1] / "point" / "local_global_encoder"
for _p in (str(LOCAL_GLOBAL), str(DITR_BASE), str(HERE)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import diagnostics as fuse_diag  # noqa: E402
from ditr_installer import (  # noqa: E402
    freeze_vision_compat,
    install_protected_spatial_fusion,
    verify_vision_frozen_compat,
)
import importlib.util  # noqa: E402
import record  # noqa: E402
from spatial_fusion import FUSION_ARMS, ProtectedSpatialFusionModule  # noqa: E402


def _load_local_global_model():
    spec = importlib.util.spec_from_file_location("_fuse_train_lg_model", LOCAL_GLOBAL / "model.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_fuse_train_lg_model"] = mod
    spec.loader.exec_module(mod)
    return mod


e_model = _load_local_global_model()

DEFAULT_CONFIG = HERE / "configs" / "protected_spatial_fusion_50ep.json"
EXTRA_COLUMNS = (
    "train_fused_loss", "train_point_loss", "train_point_loss_weighted", "train_aux_vis_loss",
    "val_point_miou", "val_point_macc",
    "val_in_cone_w2r", "val_in_cone_r2w", "val_in_cone_net", "val_out_cone_net",
    "gate_mean_valid", "js_div_mean_valid", "outside_cone_changes",
)


def fusion_settings(protocol: dict, arm: str, *, freeze_point_backbone: bool, use_amd: bool, backend_override=None) -> dict:
    f = dict(protocol.get("fusion") or {})
    return {
        "arm": arm,
        "width": int(f.get("width", 64)),
        "backend": str(backend_override or f.get("conv_backend", "spconv")),
        "point_loss_weight": float(f.get("point_loss_weight", 0.5)),
        "aux_vis_loss_weight": float(f.get("aux_vis_loss_weight", 0.15)),
        "dark_factor": float(f.get("dark_factor", 0.25)),
        "nominal_focal_px": float(f.get("nominal_focal_px", 530.0)),
        "freeze_point_backbone": bool(freeze_point_backbone),
        "use_amd": bool(use_amd),
    }


def protocol_for_arm(protocol: dict, settings: dict) -> dict:
    out = json.loads(json.dumps(protocol))
    suffix = settings["arm"]
    if settings["freeze_point_backbone"]:
        suffix += "_frzpt"
    if settings["use_amd"]:
        suffix += "_amd"
    out["id"] = f"{protocol['id']}__{suffix}"
    out["active_settings"] = settings
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", required=True, choices=FUSION_ARMS)
    parser.add_argument("--paths", help="paths.local.json")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out", required=True)
    parser.add_argument("--freeze-point-backbone", action="store_true")
    parser.add_argument("--init-point-weight", default=None,
                        help="Optional pure-point checkpoint for Stage 1 frozen-point ablation")
    parser.add_argument("--use-amd", action="store_true")
    parser.add_argument("--backend", choices=("spconv", "torch"), default=None)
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


def _load_point_weights_into_ditr(model, weight_path: Path):
    """Load pure-point backbone + seg_head weights for Stage 1 frozen-point ablation."""
    ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    cleaned = {k.removeprefix("module."): v for k, v in state.items()}
    model_sd = model.state_dict()
    matched = {k: v for k, v in cleaned.items()
               if k in model_sd and model_sd[k].shape == v.shape
               and (k.startswith("backbone.") or k.startswith("seg_head."))
               and "img_enc" not in k and "proj_image_feat" not in k}
    if not matched:
        raise RuntimeError(f"No matching point backbone/seg_head tensors found in {weight_path}")
    model.load_state_dict(matched, strict=False)
    return len(matched)


def main(argv=None):
    args = parse_args(argv)
    raw_protocol = json.loads(Path(args.config).resolve().read_text(encoding="utf-8"))
    settings = fusion_settings(
        raw_protocol, args.arm,
        freeze_point_backbone=args.freeze_point_backbone,
        use_amd=args.use_amd,
        backend_override=args.backend,
    )
    protocol = protocol_for_arm(raw_protocol, settings)

    if args.dry_run:
        mod = ProtectedSpatialFusionModule(arm=args.arm, width=settings["width"], backend="torch")
        report = {
            "experiment_id": "FUSE-SPATIAL-01-QUAL-02",
            "run_id": protocol["id"],
            "settings": settings,
            "fusion_module_params": int(sum(p.numel() for p in mod.parameters())),
            "backends": e_model.probe_backends(),
            "protocol": protocol["protocol"],
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    if not args.paths:
        raise SystemExit("真实训练需要 --paths（离线核对请使用 --dry-run）")

    import paths as paths_module

    paths = paths_module.load(args.paths)
    output = paths_module.absolute(args.out)
    init_pt_weight = paths_module.absolute(args.init_point_weight) if args.init_point_weight else None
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
                    "status": status, "run_id": protocol["id"], "arm": args.arm,
                    "rank_world": [rank, world], "total_epochs": total_epochs, **extra,
                })

        write_status("probing" if args.probe_batch else "running",
                     batch_size=protocol["protocol"]["batch_size"])
        provenance = paths_module.enter_upstream(paths)
        run(protocol, settings, paths, output, init_pt_weight, args, total_epochs, rank, world,
            local_rank, provenance, write_status)
    except BaseException as error:
        try:
            if rank == 0 and status_path is not None:
                record.write_json(status_path, {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        finally:
            dist.destroy_process_group()
        raise
    dist.destroy_process_group()
    return 0


def run(protocol, settings, paths, output, init_pt_weight, args, total_epochs, rank, world,
        local_rank, provenance, write_status):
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

    if settings["arm"] != "arm_pointwise_mlp" and settings["backend"] == "spconv":
        probe = e_model.require_spconv()
        logger.info("稀疏卷积后端：spconv %s", probe["spconv"]["detail"])

    image_api = importlib.import_module(
        "pointcept.models.point_transformer_v3.point_transformer_v3m1_image"
    )
    model, vision_init = setup.build_training_model(cfg.model, paths, probe=bool(args.probe_batch))
    loaded_pt_tensors = 0
    if init_pt_weight is not None:
        if not init_pt_weight.is_file():
            raise SystemExit(f"找不到 --init-point-weight：{init_pt_weight}")
        loaded_pt_tensors = _load_point_weights_into_ditr(model, init_pt_weight)
        logger.info("已加载纯点初始化张量 %d 个：%s", loaded_pt_tensors, init_pt_weight)

    frozen = freeze_vision_compat(model)
    fusion_mod = install_protected_spatial_fusion(
        model, image_api,
        arm=settings["arm"],
        width=settings["width"],
        backend=settings["backend"],
        point_loss_weight=settings["point_loss_weight"],
        aux_vis_loss_weight=settings["aux_vis_loss_weight"],
        freeze_point_backbone=settings["freeze_point_backbone"],
        use_amd=settings["use_amd"],
        amd_seed=int(body["seed"]) + rank,
        dark_factor=settings["dark_factor"],
    )
    fusion_params = int(sum(p.numel() for p in fusion_mod.parameters()))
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

    f_ids = {id(p) for p in fusion_mod.parameters() if p.requires_grad}
    hit_lrs = [float(g["lr"]) for g in optimizer.param_groups if any(id(p) in f_ids for p in g["params"])]
    if not hit_lrs or any(abs(lr - float(body["block_lr"])) < 1e-12 for lr in hit_lrs):
        raise SystemExit(f"lab_spatial_fusion 参数组 LR 异常：{hit_lrs}")

    init_info = {
        "initial_weight": str(init_pt_weight) if init_pt_weight else "empty",
        "loaded_point_tensors": loaded_pt_tensors,
        "dino": vision_init, "frozen": frozen, "settings": settings,
        "fusion_params": fusion_params, "fusion_lrs": hit_lrs,
    }

    best_path = output / "model/model_best.pth"
    resume_path = output / "model/model_resume.pth"
    csv_path = output / "epochs.csv"
    diag_jsonl = output / "fusion_diagnostics.jsonl"
    scene_path = output / "scene_confusion.npz"
    columns = record.epoch_columns(groups=len(optimizer.param_groups), peak_ranks=world) + EXTRA_COLUMNS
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
        """Dual validation (fused + pure point head) + wired net_correction_breakdown & gate calibration."""
        t_v = time.perf_counter()
        model.eval()
        matrix = np.zeros((record.CLASSES, record.CLASSES), dtype=np.int64)
        point_mat = np.zeros_like(matrix)
        scene_mat = np.zeros((len(scene_tokens), record.CLASSES * record.CLASSES), dtype=np.int64)
        ce_sum, ce_points = 0.0, 0
        corr_totals = {"in_cone_w2r": 0, "in_cone_r2w": 0, "in_cone_net": 0,
                       "out_cone_w2r": 0, "out_cone_r2w": 0, "out_cone_net": 0, "total_net": 0}
        gate_samples, own_samples, pt_ok_samples, fu_ok_samples = [], [], [], []
        with torch.inference_mode():
            for idx in range(rank, val_frames, world):
                frame = val_dataset[idx]
                outputs, labels, frame_ce, frame_pts = record.validation_predictions(model, frame, device)
                f_logits = outputs["seg_logits"]
                p_logits = outputs["point_logits"]
                pred = f_logits.argmax(-1).cpu().numpy()
                pred_pt = p_logits.argmax(-1).cpu().numpy()
                conf = record.matrix_from(pred, labels)
                matrix += conf
                point_mat += record.matrix_from(pred_pt, labels)
                scene_mat[scene_rows[idx]] += conf.reshape(-1)
                ce_sum += frame_ce
                ce_points += frame_pts

                lbl_t = torch.as_tensor(labels, device=f_logits.device, dtype=torch.long)
                own_v = outputs["correction_mask"]
                nc = fuse_diag.net_correction_breakdown(p_logits, f_logits, lbl_t, own_v)
                for k in corr_totals:
                    corr_totals[k] += int(nc[k])
                if len(gate_samples) < 32 and bool(own_v.any()):
                    gate_samples.append(outputs["correction_gate"].detach().cpu())
                    own_samples.append(own_v.detach().cpu())
                    pt_ok_samples.append(p_logits.detach().cpu())
                    fu_ok_samples.append(f_logits.detach().cpu())

        nc_arr = np.array([corr_totals[k] for k in sorted(corr_totals)], dtype=np.int64)
        matrix, point_mat, scene_mat, nc_arr = record.reduce_int_arrays(
            device, matrix, point_mat, scene_mat, nc_arr
        )
        ce_sum, ce_points = record.reduce_float_scalars(device, ce_sum, ce_points)
        reduced_nc = {k: int(nc_arr[i]) for i, k in enumerate(sorted(corr_totals))}

        gate_cal = None
        if gate_samples:
            # Summarize gate calibration on local rank diagnostic sample (lightweight)
            gate_cal = {
                "sampled_frames": len(gate_samples),
                "gate_mean": float(torch.cat(gate_samples, dim=0).mean()),
                "gate_p10": float(torch.quantile(torch.cat(gate_samples, dim=0).float(), 0.10)),
                "gate_p90": float(torch.quantile(torch.cat(gate_samples, dim=0).float(), 0.90)),
            }

        m = record.scores(matrix)
        m["frames"] = val_frames
        m["loss"] = record.validation_loss(ce_sum, ce_points)
        pm = record.scores(point_mat)
        return m, pm, scene_mat, reduced_nc, gate_cal, time.perf_counter() - t_v

    def peak_per_rank():
        buf = torch.tensor([float(torch.cuda.max_memory_allocated())], dtype=torch.float64, device=device)
        gathered = [torch.zeros_like(buf) for _ in range(world)]
        dist.all_gather(gathered, buf)
        return [int(x.item()) for x in gathered]

    verified = bool(args.resume and (output / "first_step.json").is_file())
    started = time.perf_counter()
    metrics = metrics_point = None
    trajectory = (output / "trajectory.jsonl").open("a", encoding="utf-8", buffering=1) if rank == 0 else None
    try:
        for epoch in range(start_epoch, total_epochs):
            sampler.set_epoch(epoch)
            model.train()
            verify_vision_frozen_compat(model)
            torch.cuda.reset_peak_memory_stats()
            ep_t0 = time.perf_counter()
            loss_sum = fused_sum = pt_sum = ptw_sum = aux_sum = 0.0
            gate_sum = js_sum = out_chg_sum = 0.0
            steps = 0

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
                fused_sum += float(result.get("lab_fused_loss", loss.detach()))
                pt_sum += float(result.get("lab_point_loss", 0.0))
                ptw_sum += float(result.get("lab_point_loss_weighted", 0.0))
                aux_sum += float(result.get("lab_aux_vis_loss", 0.0))
                gate_sum += float(fusion_mod.last_diagnostics.get("gate_mean_valid", 0.0))
                js_sum += float(fusion_mod.last_diagnostics.get("js_div_mean_valid", 0.0))
                out_chg_sum += float(fusion_mod.last_diagnostics.get("outside_cone_changes", 0.0))
                steps += 1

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
                        "updates": updates, "loss": float(loss.detach()),
                        "fused_loss": float(result.get("lab_fused_loss", 0.0)),
                        "point_loss": float(result.get("lab_point_loss", 0.0)),
                        "learning_rates": lrs, "wall_seconds": time.perf_counter() - started,
                    }, ensure_ascii=False) + "\n")
                if args.probe_batch and (updates >= 3 or attempts >= 5):
                    break

            if args.probe_batch:
                return record.finish_probe(output, body, attempts, updates,
                                           lambda: (validate()[0],), write_status, ep_t0, vision_init)

            g_sum, g_steps = record.reduce_float_scalars(device, loss_sum, steps)
            mean_loss = g_sum / max(g_steps, 1)
            train_seconds = time.perf_counter() - ep_t0
            setup.assert_replicas_consistent(model, world)
            metrics, metrics_point, scene_mat, val_nc, val_gate_cal, val_seconds = validate()
            model.train()
            peaks = peak_per_rank()
            if best["validation"] is None or metrics["miou_pct"] > best["validation"]["miou_pct"]:
                best.update(epoch=epoch + 1, validation=metrics)
                if rank == 0:
                    checkpoint.save_best(best_path, model, protocol=protocol, epoch=epoch + 1,
                                         validation=metrics, init=init_info)

            row = {
                "epoch": epoch + 1, "steps_per_rank": len(loader), "global_updates": updates,
                "amp_skipped": attempts - updates, "train_total_loss": mean_loss,
                "train_main_loss": fused_sum / max(steps, 1),
                "train_fused_loss": fused_sum / max(steps, 1),
                "train_point_loss": pt_sum / max(steps, 1),
                "train_point_loss_weighted": ptw_sum / max(steps, 1),
                "train_aux_vis_loss": aux_sum / max(steps, 1),
                "val_loss": metrics["loss"], "val_frames": metrics["frames"],
                "val_point_miou": metrics_point["miou_pct"], "val_point_macc": metrics_point["macc_pct"],
                "val_in_cone_w2r": val_nc["in_cone_w2r"], "val_in_cone_r2w": val_nc["in_cone_r2w"],
                "val_in_cone_net": val_nc["in_cone_net"], "val_out_cone_net": val_nc["out_cone_net"],
                "gate_mean_valid": gate_sum / max(steps, 1),
                "js_div_mean_valid": js_sum / max(steps, 1),
                "outside_cone_changes": out_chg_sum / max(steps, 1),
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
                        "epoch": epoch + 1, "arm": settings["arm"],
                        "val_fused_miou_pct": metrics["miou_pct"],
                        "val_point_miou_pct": metrics_point["miou_pct"],
                        "net_correction_breakdown": val_nc,
                        "gate_calibration": val_gate_cal,
                        "train_gate_mean_valid": row["gate_mean_valid"],
                        "train_js_div_mean_valid": row["js_div_mean_valid"],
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
            "experiment_id": "FUSE-SPATIAL-01-QUAL-02", "run_id": protocol["id"],
            "settings": settings, "best_epoch": best["epoch"], "best_validation": best["validation"],
            "last_epoch_validation": metrics, "last_epoch_point_validation": metrics_point,
            "best_checkpoint": str(best_path), "fusion_diagnostics": str(diag_jsonl),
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
