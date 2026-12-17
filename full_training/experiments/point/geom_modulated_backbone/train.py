"""PT-GEOM-01 / 02 / 03: Real _ptv3_base-Wired Training Entrypoint (nuScenes-lidarseg 16-class).

Strictly reuses ``full_training/experiments/point/_ptv3_base`` real contracts without
modifying ``_ptv3_base``:
- ``--arch ptv3_geom``: Builds upstream PTv3 via ``_ptv3_base/setup.py``, installs PT-GEOM-01/02
  via ``blocks.install_ptv3_geom_backbone`` (PointModule-safe & LR-group-safe), wires optional
  ``gpu_multiscale_boundary_loss`` onto the 10->5 cm decoded features, and runs the exact
  50-epoch seed-28024989 OneCycleLR + AMP + Mix3D loop.
- ``--arch geolitept``: Instantiates standalone compact ``GeoLitePTNet`` (``lite_competitive``
  or ``symmetric``) directly on ``_ptv3_base``'s nuScenes dataset, Mix3D collator, CE+Lovasz+
  boundary objective, AdamW + OneCycleLR, AMP, checkpointing, and per-epoch validation.
- Records full ``epochs.csv``, ``trajectory.jsonl``, ``scene_confusion.npz``, ``first_step.json``,
  ``summary.json``, ``status.json``, ``model/model_best.pth``, ``model/model_resume.pth``,
  plus per-epoch ``geom_diagnostics.jsonl`` (anisotropy regime gamma/beta, PointROPE summaries &
  attention entropy, boundary-competitive saliency & residual norms, boundary loss terms).

Usage (server, single GPU):
    python experiments/point/geom_modulated_backbone/train.py \\
      --arch ptv3_geom --mode joint_all \\
      --paths configs/paths.local.json \\
      --config experiments/point/geom_modulated_backbone/configs/pt_geom_50ep.json \\
      --gpu 0 --out runs/pt_geom_joint_all_r01

NOTE: Server execution requires explicit user authorization.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PTV3_BASE = HERE.parent / "_ptv3_base"
LOCAL_GLOBAL = HERE.parent / "local_global_encoder"
for _p in (str(LOCAL_GLOBAL), str(PTV3_BASE), str(HERE)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import blocks as geom_blocks  # noqa: E402
from geometry_ops import frame_ids_from_offset, gpu_multiscale_boundary_loss  # noqa: E402
import paths as pathmod  # noqa: E402
import record  # noqa: E402
from standalone_geolitept import GeoLitePTNet  # noqa: E402


def _load_local_global_model():
    spec = importlib.util.spec_from_file_location("_pt_geom_train_lg_model", LOCAL_GLOBAL / "model.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_pt_geom_train_lg_model"] = mod
    spec.loader.exec_module(mod)
    return mod


e_model = _load_local_global_model()

DEFAULT_CONFIG = HERE / "configs" / "pt_geom_50ep.json"
PTV3_MODES = ("shallow_geomod", "deep_rope", "joint_encoder", "bc_unpool", "joint_all")
GEOLITE_MODES = ("lite_competitive", "symmetric")


def load_base_evaluate():
    spec = importlib.util.spec_from_file_location("ptv3_base_evaluate_geom", PTV3_BASE / "evaluate.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["ptv3_base_evaluate_geom"] = module
    spec.loader.exec_module(module)
    return module


def treatment_name(arch: str, mode: str) -> str:
    return f"pt_geom_{arch}_{mode}"


def resolve_arm_settings(protocol_json: dict, arch: str, mode: str, backend_override=None, boundary_override=None) -> dict:
    if arch == "ptv3_geom" and mode not in PTV3_MODES:
        raise SystemExit(f"--arch ptv3_geom requires --mode in {PTV3_MODES}, got {mode!r}")
    if arch == "geolitept" and mode not in GEOLITE_MODES:
        raise SystemExit(f"--arch geolitept requires --mode in {GEOLITE_MODES}, got {mode!r}")
    cfg = dict(protocol_json.get("pt_geom") or {})
    arm_bw = None
    for arm in protocol_json.get("arms", []):
        if arm.get("arch") == arch and arm.get("mode") == mode:
            arm_bw = arm.get("boundary_loss_weight")
            break
    bw = float(cfg.get("boundary_loss_weight", 0.1) if arm_bw is None else arm_bw)
    if boundary_override is not None:
        bw = float(boundary_override)
    backend = str(backend_override or cfg.get("conv_backend", "spconv"))
    return {
        "arch": arch,
        "mode": mode,
        "conv_backend": backend,
        "base_grid": float(cfg.get("base_grid", 0.05)),
        "bc_hidden": int(cfg.get("bc_hidden", 48)),
        "region_kv_dim": int(cfg.get("region_kv_dim", 96)),
        "region_heads": int(cfg.get("region_heads", 4)),
        "region_stride": int(cfg.get("region_stride", 4)),
        "boundary_loss_weight": bw,
        "geolitept": dict(cfg.get("geolitept") or {}),
    }


def build_geolite_model(settings: dict) -> GeoLitePTNet:
    gc = settings["geolitept"]
    return GeoLitePTNet(
        in_channels=int(gc.get("in_channels", 4)),
        num_classes=int(gc.get("num_classes", 16)),
        stage_channels=tuple(int(c) for c in gc.get("stage_channels", (36, 72, 144, 256, 384))),
        stage_depths=tuple(int(d) for d in gc.get("stage_depths", (2, 2, 2, 4, 2))),
        base_grid=float(settings["base_grid"]),
        backend=str(settings["conv_backend"]),
        decoder_mode=str(settings["mode"]),
        window_size=int(gc.get("window_size", 64)),
        use_boundary_loss=bool(settings["boundary_loss_weight"] > 0.0),
        boundary_loss_weight=float(settings["boundary_loss_weight"]),
    )


def build_geolite_optimizer_and_scheduler(model: GeoLitePTNet, values: dict, total_steps: int):
    """Parameter grouping matching PTv3 protocol: deep attention blocks @ block_lr, others @ max_lr."""
    block_params, other_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "enc_stages.3." in name or "enc_stages.4." in name:
            block_params.append(param)
        else:
            other_params.append(param)
    groups = [{"params": other_params, "lr": float(values["max_lr"])}]
    max_lrs = [float(values["max_lr"])]
    if block_params:
        groups.append({"params": block_params, "lr": float(values["block_lr"])})
        max_lrs.append(float(values["block_lr"]))
    optimizer = torch.optim.AdamW(groups, lr=float(values["max_lr"]),
                                  weight_decay=float(values["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lrs,
        total_steps=int(total_steps),
        pct_start=float(values["pct_start"]),
        anneal_strategy="cos",
        div_factor=float(values["div_factor"]),
        final_div_factor=float(values["final_div_factor"]),
    )
    return optimizer, scheduler


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", required=True, choices=("ptv3_geom", "geolitept"))
    parser.add_argument("--mode", required=True,
                        help=f"ptv3_geom: {PTV3_MODES}; geolitept: {GEOLITE_MODES}")
    parser.add_argument("--paths", help="paths.local.json (required unless --dry-run)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out", required=True)
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--backend", choices=("spconv", "torch"), default=None,
                        help="Override conv_backend (real server training requires spconv)")
    parser.add_argument("--boundary-loss-weight", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None,
                        help="Actual epochs (short run requires --plan-epochs)")
    parser.add_argument("--plan-epochs", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="Verify protocol against _ptv3_base, probe backends, audit params, and exit")
    return parser.parse_args(argv)


def snapshot_parameters(model, limit=4):
    watched = []
    for name, param in sorted(model.named_parameters(), key=lambda item: item[1].numel()):
        if param.requires_grad and param.grad is not None and bool(param.grad.detach().ne(0).any()):
            watched.append((name, param, param.detach().clone()))
            if len(watched) == limit:
                break
    return watched


def apply_optimizer_step(scaler, optimizer, scheduler):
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


def main(argv=None):
    args = parse_args(argv)
    protocol_json = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(protocol_json)
    settings = resolve_arm_settings(
        protocol_json, args.arch, args.mode,
        backend_override=args.backend, boundary_override=args.boundary_loss_weight,
    )
    treat = treatment_name(args.arch, args.mode)

    if args.dry_run:
        probe = e_model.probe_backends()
        info = {
            "experiment_id": "PT-GEOM-01-02-03",
            "treatment": treat,
            "settings": settings,
            "protocol_verified_against_ptv3_base": True,
            "values": values,
            "backends": probe,
        }
        if args.arch == "geolitept":
            dry_settings = dict(settings, conv_backend="torch")
            net = build_geolite_model(dry_settings)
            info["standalone_params"] = net.parameter_count()
            info["standalone_params_M"] = round(net.parameter_count() / 1e6, 3)
            info["ptv3_reference_params_M"] = 46.159
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    if not args.paths:
        raise SystemExit("--paths 是真实训练必填参数（离线核对请使用 --dry-run）")

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    if args.epochs and args.epochs != values["epochs"]:
        if not args.plan_epochs:
            raise SystemExit("提前结束默认禁止，须显式给 --plan-epochs（如 --epochs 10 --plan-epochs 50）")
        values = dict(values, epochs=args.epochs)
    plan_epochs = args.plan_epochs or values["epochs"]
    if plan_epochs < values["epochs"]:
        raise SystemExit(f"--plan-epochs {plan_epochs} < epochs {values['epochs']}")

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
        record.write_json(status_path, {"status": status, "treatment": treat, **extra})

    write_status("running", gpu=args.gpu, epochs=values["epochs"], plan_epochs=plan_epochs,
                 settings=settings)
    try:
        run(protocol_json, values, settings, treat, plan_epochs, paths, output, args)
    except BaseException as error:
        write_status("failed", error=f"{type(error).__name__}: {error}")
        raise
    write_status("completed")
    return 0


def run(protocol_json, values, settings, treat, plan_epochs, paths, output, args):
    from pointcept.datasets import build_dataset, point_collate_fn
    from pointcept.engines.defaults import default_setup
    from pointcept.utils.env import set_seed
    from pointcept.utils.logger import get_root_logger

    import checkpoint
    import pipeline
    import setup

    base_eval = load_base_evaluate()
    cfg = setup.build_config(paths, values, output)
    cfg = default_setup(cfg)
    set_seed(values["seed"])
    logger = get_root_logger(log_file=str(output / "train.log"),
                             file_mode="a" if args.resume else "w")
    cfg.dump(str(output / "config.py"))

    if settings["conv_backend"] == "spconv":
        probe = e_model.require_spconv()
        logger.info("稀疏卷积后端：spconv %s", probe["spconv"]["detail"])
    else:
        logger.warning("使用纯 torch 稀疏卷积后端（仅限调试/保底，不建议 50 轮正式训练）")

    resume_path = output / "model/model_resume.pth"
    best_path = output / "model/model_best.pth"
    epochs_csv = output / "epochs.csv"
    diag_jsonl = output / "geom_diagnostics.jsonl"
    trajectory_path = output / "trajectory.jsonl"
    scene_path = output / "scene_confusion.npz"
    ignore_value = setup.ignore_index(cfg)
    lab_protocol = {
        "config": protocol_json, "values": values, "plan_epochs": plan_epochs, "settings": settings,
    }

    context = mp.get_context("spawn")
    epoch_value = context.Value("q", 0)
    dataset = build_dataset(cfg.data.train)
    paired = pipeline.PairedDataset(dataset, epoch_value, values["seed"])
    loader = pipeline.build_train_loader(
        values, dataset=paired,
        sampler=pipeline.EpochSampler(paired, epoch_value, values["seed"]),
        context=context,
        collate_fn=pipeline.PairedCollator(point_collate_fn, values["mix_prob"], values["seed"]),
        worker_init_fn=pipeline.initialize_worker,
    )
    val_dataset = build_dataset(cfg.data.val)
    if len(val_dataset) != values["validation_frames"]:
        raise SystemExit(f"验证集帧数 {len(val_dataset)} != {values['validation_frames']}")
    scenes, scene_source = record.scene_ids(val_dataset.data_list, paths.get("info"),
                                            pathmod.scene_samples_path(paths))

    total_steps = plan_epochs * len(loader)
    cfg.scheduler.total_steps = total_steps

    install_report = None
    finest_bc_wrapper = None
    if settings["arch"] == "ptv3_geom":
        import pointcept.models.point_transformer_v3.point_transformer_v3m1_base as api

        model = setup.build_training_model(cfg.model)
        install_report = geom_blocks.install_ptv3_geom_backbone(
            model, api,
            mode=settings["mode"],
            backend=settings["conv_backend"],
            base_grid=settings["base_grid"],
            bc_hidden=settings["bc_hidden"],
            region_kv_dim=settings["region_kv_dim"],
            region_heads=settings["region_heads"],
            region_stride=settings["region_stride"],
        )
        finest_bc_wrapper = geom_blocks.find_finest_bc_wrapper(model)
        model.cuda()
        optimizer = setup.build_training_optimizer(cfg, model)
        scheduler = setup.build_training_scheduler(cfg.scheduler, optimizer)

        # Audit: lab_geom_region & lab_bc_unpool MUST receive peak LR (0.002), NOT block_lr (0.0002)!
        for tag in ("lab_geom_region", "lab_bc_unpool"):
            tagged_ids = {id(p) for n, p in model.named_parameters() if tag in n and p.requires_grad}
            if tagged_ids:
                lrs_hit = [
                    float(g["lr"]) for g in optimizer.param_groups
                    if any(id(p) in tagged_ids for p in g["params"])
                ]
                if any(abs(v - values["block_lr"]) < 1e-12 for v in lrs_hit):
                    raise SystemExit(f"{tag} 被误锁进 block_lr 组：{lrs_hit}（期望 {values['max_lr']}）")
    else:
        model = build_geolite_model(settings)
        model.cuda()
        optimizer, scheduler = build_geolite_optimizer_and_scheduler(model, values, total_steps)
        install_report = {"arch": "geolitept", "decoder_mode": settings["mode"],
                          "params": model.parameter_count()}

    scaler = torch.amp.GradScaler("cuda") if cfg.enable_amp else None
    columns = record.epoch_columns(len(optimizer.param_groups))
    best = {"epoch": None, "validation": None}
    peak_seen = 0

    def validate():
        t_v = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        if finest_bc_wrapper is not None:
            finest_bc_wrapper.capture_boundary_pack = False
        metrics = base_eval.validation_miou(model, val_dataset, torch.device("cuda"), scenes=scenes)
        peak = torch.cuda.max_memory_allocated()
        model.train()
        return metrics, time.perf_counter() - t_v, peak

    start_epoch, next_batch, attempts, updates = 0, 0, 0, 0
    if args.resume:
        start_epoch, next_batch, attempts, updates, restored_best = (
            checkpoint.restore_training_checkpoint(
                resume_path, model, optimizer, scheduler, scaler,
                treatment=treat, protocol=lab_protocol,
            )
        )
        on_disk = checkpoint.load_best_metadata(best_path)
        cands = [x for x in (restored_best, on_disk) if x and x.get("validation") and x.get("epoch") is not None]
        if cands:
            best.update(**max(cands, key=lambda x: (x["validation"]["miou_pct"], x["epoch"])))

    def save_ckpt(ep, batch_idx):
        checkpoint.save_training_checkpoint(
            resume_path, model, optimizer, scheduler, scaler,
            treatment=treat, protocol=lab_protocol, epoch=ep, next_batch=batch_idx,
            attempts=attempts, updates=updates, best=best,
        )

    started = time.perf_counter()
    verified = bool(args.resume and (output / "first_step.json").is_file())
    with trajectory_path.open("a", encoding="utf-8", buffering=1) as trajectory:
        for epoch in range(start_epoch, values["epochs"]):
            epoch_value.value = epoch
            ep_t0 = time.perf_counter()
            torch.cuda.reset_peak_memory_stats()
            loss_total = loss_main = boundary_loss_sum = 0.0
            train_steps = updates_epoch = 0
            lr_first = [g["lr"] for g in optimizer.param_groups]
            lr_last, lr_min, lr_max = list(lr_first), list(lr_first), list(lr_first)
            model.train()

            for batch_index, packed in enumerate(iter(loader)):
                if epoch == start_epoch and batch_index < next_batch:
                    continue
                batch = packed.tensors()
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        batch[k] = v.cuda(non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                use_ptv3_bc_loss = (
                    finest_bc_wrapper is not None and settings["boundary_loss_weight"] > 0.0
                )
                if finest_bc_wrapper is not None:
                    finest_bc_wrapper.capture_boundary_pack = use_ptv3_bc_loss

                with torch.autocast("cuda", enabled=cfg.enable_amp):
                    result = model(batch)
                    loss = result["loss"]
                    bc_val = float(result["boundary_loss"]) if "boundary_loss" in result else 0.0
                    if use_ptv3_bc_loss and finest_bc_wrapper.last_boundary_pack is not None:
                        f5, inv5, off5, fr5 = finest_bc_wrapper.last_boundary_pack
                        finest_bc_wrapper.last_boundary_pack = None
                        f_ids = fr5 if fr5 is not None else frame_ids_from_offset(off5, len(f5), f5.device)
                        bc_l, _ = gpu_multiscale_boundary_loss(
                            f5, batch["segment"].reshape(-1), inv5, f_ids, ignore_index=ignore_value
                        )
                        loss = loss + settings["boundary_loss_weight"] * bc_l
                        bc_val = float(bc_l.detach())

                if not bool(torch.isfinite(loss.detach())):
                    raise RuntimeError(f"非有限 loss: epoch={epoch} batch={batch_index}")
                if scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                if cfg.clip_grad is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)

                watched = snapshot_parameters(model) if not verified else []
                used_lrs = [g["lr"] for g in optimizer.param_groups]
                successful, _, _ = apply_optimizer_step(scaler, optimizer, scheduler)
                attempts += 1
                train_steps += 1
                if successful:
                    updates += 1
                    updates_epoch += 1
                    for i, v in enumerate(used_lrs):
                        lr_last[i] = v
                        lr_min[i] = min(lr_min[i], v)
                        lr_max[i] = max(lr_max[i], v)
                loss_total += float(loss.detach())
                boundary_loss_sum += bc_val
                with torch.no_grad():
                    ce_m = torch.nn.functional.cross_entropy(
                        result["seg_logits"].float().reshape(-1, record.CLASSES),
                        batch["segment"].reshape(-1), ignore_index=ignore_value,
                    )
                loss_main += float(ce_m)

                if not verified and successful:
                    changed = [n for n, p, b in watched if not torch.equal(p.detach(), b)]
                    if not changed:
                        raise RuntimeError("首次优化器更新未改变任何参数")
                    record.write_json(output / "first_step.json", {
                        "status": "passed", "treatment": treat, "epoch": epoch,
                        "batch": batch_index, "loss": float(loss.detach()),
                        "updated_parameters": changed, "points": int(len(batch["coord"])),
                    })
                    verified = True
                    save_ckpt(epoch, batch_index + 1)

                if attempts % 20 == 0 or batch_index + 1 == len(loader):
                    trajectory.write(json.dumps({
                        "epoch": epoch + 1, "step": batch_index + 1, "attempts": attempts,
                        "updates": updates, "lr": used_lrs, "loss": float(loss.detach()),
                        "boundary_loss": bc_val, "points": int(len(batch["coord"])),
                        "wall_seconds": time.perf_counter() - started,
                    }, ensure_ascii=False) + "\n")

            train_seconds = time.perf_counter() - ep_t0
            train_peak = torch.cuda.max_memory_allocated()
            mean_total = loss_total / max(train_steps, 1)
            mean_main = loss_main / max(train_steps, 1)
            diag_snap = (
                dict(model.last_diagnostics) if settings["arch"] == "geolitept"
                else geom_blocks.collect_geom_diagnostics(model)
            )
            validation, val_seconds, val_peak = validate()
            peak_seen = max(peak_seen, train_peak, val_peak)

            public = record.public_metrics(validation)
            prev = best["validation"]["miou_pct"] if best["validation"] else None
            if prev is None or validation["miou_pct"] > prev:
                best.update(epoch=epoch + 1, validation=public)
                checkpoint.save_best(best_path, model, treatment=treat, protocol=lab_protocol,
                                     epoch=epoch + 1, validation=public)
            if scenes is not None:
                order = sorted(validation["scenes"])
                record.write_scene_confusion(
                    scene_path, order, [validation["scenes"][s] for s in order],
                    [validation["scene_frames"][s] for s in order], epoch + 1, scene_source,
                )
            else:
                record.write_scene_confusion(
                    scene_path, ["<scene-id-missing>"], [validation["matrix"]],
                    [validation["frames"]], epoch + 1, scene_source,
                )
            row = record.epoch_row(
                epoch=epoch + 1, train_steps=train_steps, updates=updates_epoch,
                amp_skipped=train_steps - updates_epoch, loss_total=mean_total, loss_main=mean_main,
                loss_aux=mean_total - mean_main,
                lr_stats={"first": lr_first, "last": lr_last, "min": lr_min, "max": lr_max},
                validation=public, best=best, train_seconds=train_seconds, val_seconds=val_seconds,
                train_peak_bytes=train_peak, val_peak_bytes=val_peak,
                scene_confusion=str(scene_path.relative_to(output)),
                scene_frames=int(validation["frames"]), scene_source=scene_source,
            )
            record.write_epoch_row(epochs_csv, row, columns)
            with diag_jsonl.open("a", encoding="utf-8") as dfh:
                dfh.write(json.dumps({
                    "epoch": epoch + 1, "treatment": treat, "val_miou_pct": validation["miou_pct"],
                    "mean_boundary_loss": boundary_loss_sum / max(train_steps, 1),
                    "diagnostics": diag_snap,
                }, ensure_ascii=False) + "\n")
            save_ckpt(epoch + 1, 0)
            logger.info("epoch %d 完成：loss=%.6f val_mIoU=%.4f", epoch + 1, mean_total, validation["miou_pct"])

    summary = {
        "schema": "pt_geom_train_v2", "status": "completed", "treatment": treat,
        "settings": settings, "install_report": install_report,
        "protocol": protocol_json, "epochs": values["epochs"], "plan_epochs": plan_epochs,
        "attempts": attempts, "updates": updates, "best_epoch": best["epoch"],
        "best_validation": best["validation"], "best_checkpoint": str(best_path),
        "epochs_csv": str(epochs_csv), "geom_diagnostics": str(diag_jsonl),
        "wall_seconds": time.perf_counter() - started, "peak_gpu_mb": record.peak_mb(peak_seen),
        "torch": torch.__version__, "gpu": args.gpu, "command": " ".join(sys.argv),
    }
    record.write_json(output / "summary.json", summary)
    if resume_path.is_file():
        resume_path.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
