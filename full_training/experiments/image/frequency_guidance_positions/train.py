"""Training entrypoint for IMG-FREQ-01 (50-epoch controlled frequency position benchmark).

Strictly reuses ``full_training/experiments/image/_rgb_base`` real contracts without
modifying ``_rgb_base``:
- Protocol verification: ``paths.verify_protocol(config)`` & ``paths.load(args.paths)``;
- Real data pipeline: ``pipeline.FrameDataset``, ``EpochSampler``, ``collate``,
  ``pixel_ce``, ``image_mean_ce``, ``per_image_ce`` with exact batch keys ``cls`` & ``mask``;
- Checkpoints & resumption: ``checkpoint.save_training_checkpoint``,
  ``restore_training_checkpoint``, ``save_best`` (selected by ``sparse_miou_pct``);
- Standard records: ``epochs.csv``, ``trajectory.jsonl``, ``scene_confusion.npz``,
  ``first_step.json``, ``summary.json``, ``status.json``, ``config.py``, plus
  ``mechanism_diagnostics.jsonl`` (FFT spectrum, pretrained drift, intra-patch mixed-class
  divergence, edge-vs-noise selectivity, and per-group gradient/update audit).
- Supports BOTH ViT-grad variants (Positions A/B/C, keeping ViT weights frozen while
  allowing gradients to flow through ViT activations with optional gradient checkpointing)
  AND ViT-frozen variants (Positions D/E/Ctrl, zero backprop through ViT).

NOTE: Real server nuScenes training requires explicit user authorization.
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import torch

HERE = Path(__file__).resolve().parent
RGB_BASE = HERE.parent / "_rgb_base"
for _p in (str(RGB_BASE), str(HERE)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import checkpoint  # noqa: E402
import diagnostics as diagmod  # noqa: E402
import models as freq_models  # noqa: E402
import paths as pathmod  # noqa: E402
import record  # noqa: E402
import setup  # noqa: E402

DEFAULT_CONFIG = HERE / "configs" / "frequency_positions_50ep.json"
TRAJECTORY_EVERY = 20


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="IMG-FREQ-01: Multi-position frequency guidance training (wired to _rgb_base)"
    )
    parser.add_argument("--variant", required=True, choices=freq_models.VARIANTS)
    parser.add_argument("--out", required=True, help="Output directory (new run refuses overwrite)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Protocol JSON")
    parser.add_argument("--paths", default=None, help="paths.local.json (required unless --dry-run)")
    parser.add_argument("--gpu", choices=("0", "1"), default="0")
    parser.add_argument("--resume", action="store_true", help="Resume from model/model_resume.pth")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override actual epochs (requires --allow-subset for debug/short check)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Debug frame subset (requires --allow-subset; never protocol score)")
    parser.add_argument("--allow-subset", action="store_true",
                        help="Acknowledge --limit / shortened --epochs is debug-only")
    parser.add_argument("--grad-checkpointing", action="store_true",
                        help="Enable gradient checkpointing on frozen ViT for Positions A/B/C")
    parser.add_argument("--dry-run", action="store_true",
                        help="Verify protocol config and print variant/diagnostic plan without data")
    return parser.parse_args(argv)


def _variant_config(config: dict, variant: str) -> dict:
    for item in config.get("variants", {}).get("implemented", []):
        if item.get("name") == variant:
            return dict(item)
    return {"name": variant, "grad_checkpointing": variant in freq_models.GRAD_THROUGH_VIT_VARIANTS}


def make_logger(path: Path, append: bool) -> logging.Logger:
    logger = logging.getLogger("img_freq_positions")
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        try:
            h.close()
        except Exception:
            pass
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(path, mode="a" if append else "w", encoding="utf-8"),
                    logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def run_training_loop(
    *,
    model: freq_models.FrequencyPositionSegmentor,
    train_loader,
    val_loader,
    values: dict,
    config: dict,
    output: Path,
    device: torch.device,
    scene_list=None,
    scene_source: str = "unspecified",
    resume: bool = False,
    limit: Optional[int] = None,
    epoch_value=None,
    logger: Optional[logging.Logger] = None,
    use_autocast: Optional[bool] = None,
    plan_epochs: Optional[int] = None,
    run_epochs: Optional[int] = None,
) -> Dict[str, object]:
    """Reusable real-contract training & diagnostic loop (shared by server CLI & contract tests)."""
    import labels as labmod
    import pipeline

    if logger is None:
        logger = make_logger(output / "train.log", append=resume)
    amp_enabled = (device.type == "cuda") if use_autocast is None else bool(use_autocast)
    amp_dtype = str(values.get("amp", "bfloat16"))
    actual_epochs = int(run_epochs if run_epochs is not None else values["epochs"])
    sched_epochs = int(plan_epochs if plan_epochs is not None else values["epochs"])
    total_steps = sched_epochs * max(len(train_loader), 1)
    warmup_steps = max(1, int(round(total_steps * float(values["warmup_ratio"]))))

    setup.freeze_encoder(model.encoder)
    param_groups = model.parameter_groups(
        base_lr=float(values["max_lr"]),
        weight_decay=float(values["weight_decay"]),
    )
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = setup.build_scheduler(optimizer, total_steps, values)
    audit = setup.audit_frozen(model, optimizer, warmup_steps=warmup_steps)
    describe = model.describe()

    best_path = output / "model/model_best.pth"
    resume_path = output / "model/model_resume.pth"
    epochs_csv = output / "epochs.csv"
    trajectory_path = output / "trajectory.jsonl"
    scene_path = output / "scene_confusion.npz"
    diag_path = output / "mechanism_diagnostics.jsonl"
    lab_protocol = {"config": config, "values": values, "subset_limit": limit}

    diag_cfg = config.get("diagnostics") or {}
    diag_epochs = {int(e) for e in diag_cfg.get("snapshot_epochs", [1, 2, 10, 25, 50])}
    diag_max_batches = int(diag_cfg.get("max_val_batches", 8))
    enabled_metrics = set(diag_cfg.get("metrics", (
        "radial_fft_band_profile", "pretrained_feature_drift",
        "intrapatch_mixed_class_separation", "edge_vs_noise_selectivity",
        "gradient_and_update_audit",
    )))

    start_epoch, next_batch, attempts, updates = 0, 0, 0, 0
    best = {"epoch": None, "validation": None}
    if resume:
        if not resume_path.is_file():
            raise SystemExit(f"--resume 但找不到 {resume_path}")
        start_epoch, next_batch, attempts, updates, restored = (
            checkpoint.restore_training_checkpoint(
                resume_path, model, optimizer, scheduler, protocol=lab_protocol
            )
        )
        on_disk = checkpoint.load_best_metadata(best_path)
        candidates = [item for item in (restored, on_disk)
                      if item and item.get("validation") and item.get("epoch") is not None]
        if candidates:
            best.update(**max(candidates, key=lambda item: (
                item["validation"]["sparse_miou_pct"], -item["epoch"])))

    columns = record.epoch_columns()
    verified = bool(resume and (output / "first_step.json").is_file())
    peak_seen = 0

    def _peak_bytes() -> int:
        return int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0

    def _reset_peak() -> None:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def save_ckpt(ep: int, batch_idx: int) -> None:
        checkpoint.save_training_checkpoint(
            resume_path, model, optimizer, scheduler,
            protocol=lab_protocol, epoch=ep, next_batch=batch_idx,
            attempts=attempts, updates=updates, best=best,
        )

    def validate(ep_num: int):
        model.eval()
        t_val = time.perf_counter()
        _reset_peak()
        matrix = record.new_matrix()
        scenes = {}
        stats = {"frames": 0, "images": 0, "valid_pixels": 0, "empty_images": 0}
        labels_stats = pipeline.merge_stats([])
        loss_sum, loss_images = 0.0, 0

        capture_diag = ep_num in diag_epochs
        fft_list, drift_list, sep_list = [], [], []
        with torch.no_grad():
            for v_idx, packed in enumerate(val_loader):
                image = packed["image"].to(device, non_blocking=True)
                uv = packed["uv"].to(device, non_blocking=True)
                cls = packed["cls"].to(device, non_blocking=True)
                mask = packed["mask"].to(device, non_blocking=True)
                with setup.autocast(enabled=amp_enabled, dtype=amp_dtype, device=device):
                    features = model.features(image)
                logits = model.logits_from_features(features, uv)
                per_pixel = pipeline.pixel_ce(logits, cls)
                per_image, has = pipeline.per_image_ce(per_pixel, mask)
                if bool(has.any()):
                    loss_sum += float(per_image[has].sum())
                    loss_images += int(has.sum())

                predicted = logits.argmax(-1).cpu().numpy()
                target = cls.cpu().numpy()
                keep = mask.cpu().numpy()
                indices = packed["index"].numpy()
                stats["frames"] += len(indices)
                stats["images"] += len(indices)
                stats["valid_pixels"] += int(keep.sum())
                stats["empty_images"] += int((~has.cpu().numpy()).sum())
                if "stats" in packed:
                    labmod.add_stats(labels_stats, pipeline.merge_stats(packed["stats"]))
                for row_i, frame_idx in enumerate(indices):
                    rows = keep[row_i]
                    if not rows.any():
                        continue
                    record.accumulate(matrix, predicted[row_i][rows], target[row_i][rows])
                    scene = scene_list[int(frame_idx)] if scene_list else "<scene-id-missing>"
                    entry = scenes.setdefault(scene, [record.new_matrix(), 0])
                    record.accumulate(entry[0], predicted[row_i][rows], target[row_i][rows])
                    entry[1] += 1

                if capture_diag and v_idx < diag_max_batches:
                    if "radial_fft_band_profile" in enabled_metrics:
                        fft_list.append(diagmod.radial_fft_band_profile(features["last"]))
                    if "intrapatch_mixed_class_separation" in enabled_metrics:
                        sep_list.append(diagmod.intrapatch_mixed_class_separation(
                            logits, uv, cls, patch=model.patch, input_hw=model.input_hw,
                            ignore_index=pathmod.IGNORE,
                        ))
                    if "pretrained_feature_drift" in enabled_metrics and model.requires_vit_grad:
                        with setup.autocast(enabled=amp_enabled, dtype=amp_dtype, device=device):
                            raw_last = model.encoder(image)
                        drift_list.append(diagmod.pretrained_feature_drift(features["last"], raw_last))

        peak = _peak_bytes()
        metrics = record.scores(matrix)
        metrics.update(
            images=stats["images"], frames=stats["frames"],
            valid_pixels=stats["valid_pixels"], empty_images=stats["empty_images"],
            loss=(loss_sum / loss_images) if loss_images else None,
            matrix=matrix, scenes={k: v[0] for k, v in scenes.items()},
            scene_frames={k: v[1] for k, v in scenes.items()},
            coverage=record.coverage(labels_stats, stats["frames"]),
        )
        diag_summary: Dict[str, object] = {}
        if capture_diag:
            if fft_list:
                diag_summary["fft_high_to_low_mean"] = sum(x["high_to_low_ratio"] for x in fft_list) / len(fft_list)
                diag_summary["fft_low_share_mean"] = sum(x["low_band_share"] for x in fft_list) / len(fft_list)
                diag_summary["fft_high_share_mean"] = sum(x["high_band_share"] for x in fft_list) / len(fft_list)
            if sep_list:
                m_divs = [x["mixed_patch_prob_divergence"] for x in sep_list
                          if x["mixed_patch_prob_divergence"] is not None]
                p_divs = [x["pure_patch_prob_divergence"] for x in sep_list
                          if x["pure_patch_prob_divergence"] is not None]
                diag_summary["mixed_patch_prob_divergence_mean"] = (
                    sum(m_divs) / len(m_divs) if m_divs else None
                )
                diag_summary["pure_patch_prob_divergence_mean"] = (
                    sum(p_divs) / len(p_divs) if p_divs else None
                )
                diag_summary["mixed_class_patches_sampled"] = sum(x["mixed_class_patches"] for x in sep_list)
            if drift_list:
                diag_summary["pretrained_cosine_sim_mean"] = (
                    sum(x["cosine_sim_to_frozen"] for x in drift_list) / len(drift_list)
                )
                diag_summary["pretrained_rel_l2_drift_mean"] = (
                    sum(x["relative_l2_drift"] for x in drift_list) / len(drift_list)
                )
            elif "pretrained_feature_drift" in enabled_metrics:
                diag_summary["pretrained_cosine_sim_mean"] = 1.0
                diag_summary["pretrained_rel_l2_drift_mean"] = 0.0
            if "edge_vs_noise_selectivity" in enabled_metrics:
                def _probe_fn(img_t: torch.Tensor) -> torch.Tensor:
                    with setup.autocast(enabled=amp_enabled, dtype=amp_dtype, device=device):
                        f = model.features(img_t)
                    if model.parallel_wavelet is not None:
                        return model.parallel_wavelet(img_t.float())
                    return f["last"]

                diag_summary["edge_vs_noise"] = diagmod.edge_vs_noise_selectivity(
                    _probe_fn, input_hw=model.input_hw, device=device, seed=int(values["seed"])
                )
        model.train()
        setup.freeze_encoder(model.encoder)
        return metrics, time.perf_counter() - t_val, peak, diag_summary

    started = time.perf_counter()
    with trajectory_path.open("a", encoding="utf-8", buffering=1) as trajectory:
        for epoch in range(start_epoch, actual_epochs):
            if epoch_value is not None:
                epoch_value.value = epoch
            epoch_started = time.perf_counter()
            _reset_peak()
            loss_total, loss_count = 0.0, 0
            batches = updates_epoch = skipped = empty_batches = 0
            images = valid_pixels = empty_images = 0
            statistics = pipeline.merge_stats([])
            lr_values = []
            first_step_audit = None
            model.train()
            setup.freeze_encoder(model.encoder)

            for batch_index, packed in enumerate(train_loader):
                if epoch == start_epoch and batch_index < next_batch:
                    continue
                image = packed["image"].to(device, non_blocking=True)
                uv = packed["uv"].to(device, non_blocking=True)
                cls = packed["cls"].to(device, non_blocking=True)
                mask = packed["mask"].to(device, non_blocking=True)
                batches += 1
                images += len(packed["index"])
                valid_pixels += int(mask.sum())
                empty_images += int((~mask.any(1)).sum())
                if "stats" in packed:
                    labmod.add_stats(statistics, pipeline.merge_stats(packed["stats"]))

                optimizer.zero_grad(set_to_none=True)
                if model.requires_vit_grad:
                    with setup.autocast(enabled=amp_enabled, dtype=amp_dtype, device=device):
                        features = model.features(image)
                else:
                    with torch.no_grad():
                        with setup.autocast(enabled=amp_enabled, dtype=amp_dtype, device=device):
                            features = model.features(image)
                logits = model.logits_from_features(features, uv)
                per_pixel = pipeline.pixel_ce(logits, cls)
                loss, info = pipeline.image_mean_ce(per_pixel, mask)
                if loss is None:
                    empty_batches += 1
                    continue
                attempts += 1
                if not bool(torch.isfinite(loss.detach())):
                    skipped += 1
                    if skipped > 20:
                        raise RuntimeError("单轮因 loss 非有限跳过的批次超过 20 个，停止训练")
                    continue

                capture_step_audit = (not verified) or (
                    (epoch + 1) in diag_epochs and batch_index == 0
                )
                before_snap = (
                    {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
                    if capture_step_audit else None
                )
                loss.backward()
                current_lr = optimizer.param_groups[0]["lr"]
                optimizer.step()
                scheduler.step()
                updates += 1
                updates_epoch += 1
                lr_values.append(current_lr)
                loss_total += float(loss.detach())
                loss_count += 1

                if capture_step_audit and "gradient_and_update_audit" in enabled_metrics:
                    step_audit = diagmod.gradient_and_update_audit(model, optimizer, before_snap)
                    if not verified:
                        first_step_audit = step_audit
                        if step_audit["total_param_update_l2"] is None or step_audit["total_param_update_l2"] <= 0.0:
                            raise RuntimeError("首次优化器更新没有改变任何可训练参数")
                        record.write_json(output / "first_step.json", {
                            "status": "passed", "treatment": pathmod.TREATMENT,
                            "variant": model.variant, "epoch": epoch, "batch": batch_index,
                            "loss": float(loss.detach()), "lr": current_lr,
                            "images": int(len(packed["index"])),
                            "valid_pixels": int(info["valid_pixels"]),
                            "audit": step_audit,
                        })
                        verified = True
                        save_ckpt(epoch, batch_index + 1)
                    else:
                        first_step_audit = step_audit
                elif not verified:
                    record.write_json(output / "first_step.json", {
                        "status": "passed", "treatment": pathmod.TREATMENT,
                        "variant": model.variant, "epoch": epoch, "batch": batch_index,
                        "loss": float(loss.detach()), "lr": current_lr,
                        "valid_pixels": int(info["valid_pixels"]),
                    })
                    verified = True
                    save_ckpt(epoch, batch_index + 1)

                if batches % TRAJECTORY_EVERY == 0:
                    trajectory.write(json.dumps({
                        "epoch": epoch + 1, "batch": batch_index + 1, "batches": batches,
                        "updates": updates, "lr": current_lr, "loss": float(loss.detach()),
                        "images": int(len(packed["index"])),
                        "valid_pixels": int(info["valid_pixels"]),
                        "empty_images": int(info["empty_images"]),
                        "empty_batches": empty_batches,
                        "wall_seconds": time.perf_counter() - started,
                        "peak_gpu_bytes": _peak_bytes(),
                    }, ensure_ascii=False) + "\n")

            train_seconds = time.perf_counter() - epoch_started
            train_peak = _peak_bytes()
            validation, val_seconds, val_peak, diag_summary = validate(epoch + 1)
            peak_seen = max(peak_seen, train_peak, val_peak)
            if validation["sparse_miou_pct"] is None:
                raise RuntimeError("验证集没有任何可评测的标注像素，无法选模")
            previous = best["validation"]["sparse_miou_pct"] if best["validation"] else None
            if previous is None or validation["sparse_miou_pct"] > previous:
                best.update(epoch=epoch + 1, validation=record.public_metrics(validation))
                checkpoint.save_best(
                    best_path, model, protocol=lab_protocol,
                    epoch=epoch + 1, validation=record.public_metrics(validation),
                )
            order = sorted(validation["scenes"])
            record.write_scene_confusion(
                scene_path, order,
                [validation["scenes"][s] for s in order],
                [validation["scene_frames"][s] for s in order],
                epoch + 1, scene_source,
            )
            row = record.epoch_row(
                epoch=epoch + 1,
                training={"images": images, "valid_pixels": valid_pixels,
                          "empty_images": empty_images, "batches": batches,
                          "updates": updates_epoch, "amp_skipped": skipped,
                          "loss": (loss_total / max(loss_count, 1)),
                          "class_support": statistics["class_support"]},
                lr={"first": (lr_values[0] if lr_values else optimizer.param_groups[0]["lr"]),
                    "last": (lr_values[-1] if lr_values else optimizer.param_groups[0]["lr"]),
                    "min": (min(lr_values) if lr_values else None),
                    "max": (max(lr_values) if lr_values else None)},
                validation=record.public_metrics(validation),
                best=best,
                timings={"train_seconds": train_seconds, "val_seconds": val_seconds,
                         "train_peak_bytes": train_peak, "val_peak_bytes": val_peak,
                         "scene_confusion": str(scene_path.relative_to(output)),
                         "scene_frames": int(validation["frames"]),
                         "scene_source": scene_source},
            )
            record.write_epoch_row(epochs_csv, row, columns)
            diag_row = {
                "epoch": epoch + 1,
                "variant": model.variant,
                "treatment": pathmod.TREATMENT,
                "train_loss": row["train_loss_total"],
                "val_sparse_miou_pct": validation["sparse_miou_pct"],
                "val_miou_all16_pct": validation["miou_all16_pct"],
                "lr_groups": [float(g["lr"]) for g in optimizer.param_groups],
                "model_stats": dict(model.last_stats),
                "diagnostics": diag_summary,
            }
            if first_step_audit is not None:
                diag_row["grad_update_audit"] = first_step_audit
            with diag_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(diag_row, ensure_ascii=False) + "\n")
            save_ckpt(epoch + 1, 0)
            logger.info(
                "epoch %d/%d 完成：loss=%.6f lr=%g val_sparse_mIoU=%.4f mAcc=%.4f OA=%.4f",
                epoch + 1, actual_epochs, row["train_loss_total"], row["lr_last"],
                validation["sparse_miou_pct"], validation["macc_pct"], validation["oa_pct"],
            )

    if updates <= 0:
        raise RuntimeError("训练结束但没有任何有效参数更新，不能标记完成")
    if best["validation"] is None:
        raise RuntimeError("训练结束但没有产生任何验证结果，不能标记完成")
    on_disk = checkpoint.load_best_metadata(best_path)
    if not on_disk or on_disk.get("epoch") != best["epoch"]:
        raise RuntimeError(f"最佳权重文件缺失或记录不一致：{best_path} -> {on_disk}")

    summary = {
        "schema": "img_freq_positions_train_v2",
        "status": "completed",
        "experiment_id": "IMG-FREQ-01",
        "variant": model.variant,
        "treatment": pathmod.TREATMENT,
        "metric_scope": pathmod.METRIC_SCOPE,
        "reads_point_cloud_at_inference": False,
        "protocol": config,
        "values": values,
        "subset_debug": {"limit": limit, "actual_epochs": actual_epochs, "plan_epochs": sched_epochs}
        if (limit or actual_epochs != sched_epochs) else None,
        "steps_per_epoch": len(train_loader),
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "attempts": attempts,
        "updates": updates,
        "amp_skipped": attempts - updates,
        "epochs": actual_epochs,
        "model": describe,
        "freeze_audit": audit,
        "param_groups_audit": [
            {"name": g.get("name", f"g{i}"), "lr": float(g["lr"]),
             "num_params": int(sum(p.numel() for p in g["params"]))}
            for i, g in enumerate(param_groups)
        ],
        "best_epoch": best["epoch"],
        "best_validation": best["validation"],
        "best_checkpoint": str(best_path),
        "epochs_csv": str(epochs_csv),
        "trajectory": str(trajectory_path),
        "mechanism_diagnostics": str(diag_path),
        "scene_confusion": str(scene_path),
        "scene_source": scene_source,
        "wall_seconds": time.perf_counter() - started,
        "peak_gpu_mb": record.peak_mb(peak_seen),
        "peak_gpu_bytes": peak_seen,
        "torch": torch.__version__,
    }
    record.write_json(output / "summary.json", summary)
    if resume_path.is_file():
        resume_path.unlink()
    for h in list(logger.handlers):
        try:
            h.flush()
            h.close()
        except Exception:
            pass
    logger.handlers.clear()
    return summary


def main(argv=None):
    args = parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    values = pathmod.verify_protocol(config)
    vcfg = _variant_config(config, args.variant)
    use_grad_ckpt = bool(args.grad_checkpointing or vcfg.get("grad_checkpointing", False))

    if args.dry_run:
        report = {
            "experiment_id": "IMG-FREQ-01",
            "variant": args.variant,
            "treatment": freq_models.TREATMENTS[args.variant],
            "requires_vit_grad": args.variant in freq_models.GRAD_THROUGH_VIT_VARIANTS,
            "grad_checkpointing": use_grad_ckpt,
            "protocol_verified_against_rgb_base": True,
            "values": values,
            "diagnostic_hooks": config.get("diagnostics", {}),
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    if not args.paths:
        raise SystemExit("--paths 是真实训练的必填参数（离线检查请使用 --dry-run）")
    limit = pathmod.check_subset(args.limit, args.allow_subset)
    run_epochs = values["epochs"]
    if args.epochs is not None and args.epochs != values["epochs"]:
        if not args.allow_subset:
            raise SystemExit("缩短训练轮数仅允许用于调试，必须同时显式给 --allow-subset")
        run_epochs = int(args.epochs)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    paths = pathmod.load(args.paths)
    output = pathmod.prepare_output(args.out, args.resume)
    os.environ.setdefault("HF_HOME", paths["hf_cache"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

    import pipeline
    from pointcloud_lab.common import load_infos, select_infos

    original_treatment = pathmod.TREATMENT
    pathmod.TREATMENT = freq_models.TREATMENTS[args.variant]
    status_path = output / "status.json"

    def write_status(state, **extra):
        record.write_json(status_path, {
            "status": state, "treatment": pathmod.TREATMENT,
            "variant": args.variant, "subset_debug": bool(limit or run_epochs != values["epochs"]),
            **extra,
        })

    write_status("running", gpu=args.gpu, epochs=run_epochs, limit=limit,
                 command=" ".join(sys.argv), started_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    try:
        if not torch.cuda.is_available():
            raise SystemExit("需要 CUDA：真实 nuScenes 训练不提供 CPU 训练（结构检查请跑 smoke.py）")
        device = torch.device("cuda")
        logger = make_logger(output / "train.log", append=args.resume)
        record.write_config_py(output / "config.py", {
            "protocol_config": config, "values": values, "variant": args.variant,
            "grad_checkpointing": use_grad_ckpt, "subset_limit": limit,
            "paths": {k: paths.get(k) for k in ("data_root", "train_info", "val_info", "hf_cache", "paths_file")},
        })

        train_infos = select_infos(load_infos(paths["train_info"]), limit=limit) if limit else load_infos(paths["train_info"])
        val_infos = select_infos(load_infos(paths["val_info"]), limit=limit) if limit else load_infos(paths["val_info"])
        if len(val_infos) != values["validation_frames"] and not limit:
            raise SystemExit(f"验证集帧数 {len(val_infos)} 与协议 {values['validation_frames']} 不一致")
        scene_list, scene_source = record.scene_ids(val_infos, pathmod.scene_samples_path(paths))

        context = mp.get_context("spawn")
        epoch_value = context.Value("q", 0)
        train_set = pipeline.FrameDataset(train_infos, paths, values, training=True, epoch_value=epoch_value)
        train_loader = torch.utils.data.DataLoader(
            train_set, batch_size=values["batch_size"],
            sampler=pipeline.EpochSampler(train_set, epoch_value, values["seed"]),
            num_workers=values["workers"], collate_fn=pipeline.collate,
            worker_init_fn=pipeline.initialize_worker, pin_memory=True,
            prefetch_factor=values["prefetch_factor"], multiprocessing_context=context, drop_last=False,
        )
        val_set = pipeline.FrameDataset(val_infos, paths, values, training=False)
        val_loader = torch.utils.data.DataLoader(
            val_set, batch_size=values["batch_size"], shuffle=False,
            num_workers=values["workers"], collate_fn=pipeline.collate,
            worker_init_fn=pipeline.initialize_worker, pin_memory=True,
            prefetch_factor=values["prefetch_factor"], multiprocessing_context=context, drop_last=False,
        )

        with pipeline.isolated_seed(values["seed"]):
            model = freq_models.build(
                args.variant,
                hidden=values["hidden"],
                classes=values["classes"],
                head_seed=freq_models.HEAD_SEED,
                grad_checkpointing=use_grad_ckpt,
            )
        model.to(device)
        summary = run_training_loop(
            model=model, train_loader=train_loader, val_loader=val_loader,
            values=values, config=config, output=output, device=device,
            scene_list=scene_list, scene_source=scene_source,
            resume=args.resume, limit=limit, epoch_value=epoch_value,
            logger=logger, plan_epochs=values["epochs"], run_epochs=run_epochs,
        )
        summary["gpu"] = args.gpu
        summary["command"] = " ".join(sys.argv)
        record.write_json(output / "summary.json", summary)
    except BaseException as error:
        write_status("failed", error=f"{type(error).__name__}: {error}",
                     ended_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        raise
    finally:
        pathmod.TREATMENT = original_treatment

    write_status("completed", ended_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
