"""GSRC / GSRC-B0 training entry (single-card torchrun, 50 epochs, full protocol).

The loop deliberately mirrors F05a ``point_independent_correction/train.py``:
upstream DITR config/model, frozen DINOv2-L/14 Reg4 from the offline HF cache,
DistributedSampler + Mix3D collate, OneCycleLR over the 50-epoch plan, AMP scaler
with scheduler advancement only on successful updates, V3 CheckpointLifecycle
(best/last/resume, strict identities) and V3 device telemetry/gradient probes.

GSRC differences live in separate files:
* ``model.install`` builds the untouched F05a host first and adds GSRC modules with
  an isolated RNG fork (B0/B0-J use F05a unchanged);
* ``data.configure_dataset`` supplies raw-return Top2 depth maps, camera-frame
  depth/rays and, for J runs, the deterministic training-time geometry jitter;
* the optimizer builder adds a third low-LR group for the D5 offset predictor.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import inspect
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys
import time
import warnings

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "fusion" / "_ditr_base"
F05A = HERE.parents[1] / "fusion" / "point_independent_correction"
for _p in (str(BASE), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if str(F05A) not in sys.path:
    sys.path.append(str(F05A))
FT_ROOT = HERE.parents[2]
if str(FT_ROOT) not in sys.path:
    sys.path.append(str(FT_ROOT))

from experiments.alignment.gsrc import geometry as G
from experiments.alignment.gsrc import model as gsrc_model
from experiments.alignment.gsrc import protocol as GSRC

DEFAULT_CONFIG = HERE / "configs" / "gsrc_base_50ep.json"
LEVEL_NAMES = ("40cm", "20cm", "10cm", "5cm")
GSRC_SCALARS = (
    "gsrc_valid_points", "gsrc_lambda_mean", "gsrc_lambda_std",
    "gsrc_center_weight_mean", "gsrc_center_weight_std",
    "gsrc_entropy_mean", "gsrc_entropy_std", "gsrc_depth_support_rate_mean",
    "gsrc_depth_span_mean", "gsrc_feature_diff_mean", "gsrc_gap_mean",
    "gsrc_gate_increment_mean", "gsrc_valid_candidates_mean",
    "gsrc_sem_scale_mean", "gsrc_geo_scale_mean", "gsrc_pos_scale_mean",
    "gsrc_offset_abs_mean", "gsrc_offset_abs_p90", "gsrc_offset_saturation_rate",
    "gsrc_pairwise_distance_mean", "gsrc_pairwise_distance_min",
    "gsrc_overlap_rate", "gsrc_candidates_mean", "gsrc_candidate_valid_ratio",
    "gsrc_beta", "gsrc_forced_lambda_zero",
)
EXTRA_COLUMNS = (
    "train_fused_loss", "train_point_loss", "train_point_loss_weighted",
    "val_point_miou", "val_point_macc",
) + tuple(f"layer_rows_{name}" for name in LEVEL_NAMES) \
  + tuple(f"layer_valid_{name}" for name in LEVEL_NAMES) \
  + ("gate_mean", "corrected_points", "outside_changes") + GSRC_SCALARS


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paths", help="paths.json (ditr_root/config/data_root/hf_cache/info)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="GSRC effective/base config JSON")
    parser.add_argument("--out", help="output run directory (new directory refuses overwrite)")
    parser.add_argument("--resume", action="store_true", help="resume from model/model_resume.pth")
    parser.add_argument("--epochs", type=int, help="short-run override for pipeline validation; OneCycle stays on the 50-epoch plan")
    parser.add_argument("--self-check", action="store_true", help="CPU-only protocol/model self-check")
    parser.add_argument("--val-io-workers", type=int, default=GSRC.PERF_DEFAULTS["val_io_workers"],
                        help="parallel raw validation reads (0 = reference serial path)")
    parser.add_argument("--val-prefetch-depth", type=int, default=GSRC.PERF_DEFAULTS["val_prefetch_depth"],
                        help="ordered validation prefetch depth (0 = reference serial path)")
    parser.add_argument("--val-device-stats", dest="val_device_stats", action="store_true", default=True,
                        help="accumulate validation confusion/loss on device (default; exact integer matrices)")
    parser.add_argument("--no-val-device-stats", dest="val_device_stats", action="store_false",
                        help="fall back to the reference per-frame host validation accumulation")
    parser.add_argument("--dataloader-workers", type=int, default=None,
                        help="override protocol workers (debug only; formal runs keep config workers)")
    return parser.parse_args()


def prepare_output(path, resume, rank):
    path = Path(path)
    if resume:
        if not path.is_dir():
            raise SystemExit(f"--resume but output directory missing: {path}")
        return path
    if rank == 0:
        try:
            path.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            raise SystemExit(f"output directory exists, refusing overwrite: {path} (use --resume)") from None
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
    import torch

    if not bool(torch.isfinite(loss.detach())):
        raise RuntimeError(f"non-finite loss: {where}")


def self_check(config_path):
    from experiments.alignment.gsrc import smoke

    protocol = json.loads(Path(config_path).read_text(encoding="utf-8"))
    passed = ["gsrc-protocol-json-load"]
    if (protocol.get("v3") or {}).get("enabled"):
        from experiments.v3.protocol import verify_config_protocol_hash

        passed.append("protocol-hash-" + verify_config_protocol_hash(protocol)[:12])
        if protocol.get("id"):
            assert protocol["id"] == protocol["v3"].get("run_id"), "config id != v3.run_id"
        gsrc = protocol.get("gsrc") or {}
        assert gsrc.get("variant") in ("B0", "B0-J", "F9", "F5", "D5", "D5-MidKey", "D5-J")
    passed.extend(smoke.run(config_path=config_path))
    return passed


def _build_optimizer(cfg, model, body, total_steps, protocol):
    """AdamW parameter groups + OneCycleLR with audited true peak/initial LRs."""
    import torch
    from torch import nn
    from torch.optim.lr_scheduler import OneCycleLR
    import setup

    class _ParamDict(dict):
        """dict + attribute access compatible with upstream build_optimizer."""

        def __getattr__(self, key):
            try:
                return self[key]
            except KeyError as error:
                raise AttributeError(key) from error

        def __setattr__(self, key, value):
            self[key] = value

    block_keyword = str(body["param_group_keyword"])
    block_lr = float(body["block_lr"])
    max_lr = float(body["max_lr"])
    offset_lr = float(body.get("offset_lr", 0.0002))
    offset_keyword = str(body.get("offset_param_keyword", r".*lab_gsrc.*offset_predictor.*"))
    named = dict(model.named_parameters())
    trainable = {name: p for name, p in named.items() if p.requires_grad}
    frozen = {name for name, p in named.items() if not p.requires_grad}
    offset_present = any(re.search(offset_keyword, name) for name in trainable)
    param_dicts = [_ParamDict(keyword=block_keyword, lr=block_lr)]
    if offset_present:
        param_dicts.append(_ParamDict(keyword=offset_keyword, lr=offset_lr))
    cfg.param_dicts = param_dicts
    optimizer = setup.build_training_optimizer(cfg, model)
    expected_peaks = [max_lr, block_lr] + ([offset_lr] if offset_present else [])
    if len(optimizer.param_groups) != len(expected_peaks):
        raise RuntimeError(f"optimizer groups {len(optimizer.param_groups)} != expected {len(expected_peaks)}")
    member_of = {}
    groups_audit = []
    for gi, group in enumerate(optimizer.param_groups):
        names = []
        for param in group["params"]:
            matching = [name for name, candidate in trainable.items() if candidate is param]
            if len(matching) != 1:
                all_names = [name for name, candidate in named.items() if candidate is param]
                if all_names and all_names[0] in frozen:
                    raise RuntimeError(
                        f"upstream build_optimizer placed frozen registered parameter {all_names[0]!r} into "
                        f"group {gi}; GSRC requires img_enc to stay a non-nn.Module FrozenDINOv2 "
                        "(dinov2_frozen=True) and no frozen nn.Module parameters registered on the host model; "
                        "check paths['config'] and the freeze path before training")
                raise RuntimeError(
                    f"optimizer parameter in group {gi} is not a unique trainable named parameter: {all_names}")
            name = matching[0]
            if name in member_of:
                raise RuntimeError(f"parameter {name} appears in multiple optimizer groups")
            member_of[name] = gi
            names.append(name)
        groups_audit.append({"index": gi, "configured_peak_lr": float(group["lr"]),
                             "parameter_count": len(names), "numel": int(sum(p.numel() for p in group["params"])),
                             "names": names})
    if set(member_of) != set(trainable):
        missing = sorted(set(trainable) - set(member_of))
        extra = sorted(set(member_of) - set(trainable))
        raise RuntimeError(f"optimizer parameter coverage mismatch: missing={missing[:5]} extra={extra[:5]}")
    if set(member_of) & frozen:
        raise RuntimeError(f"frozen parameter entered optimizer: {sorted(set(member_of) & frozen)[:5]}")
    for name in trainable:
        if re.search(block_keyword, name):
            expected = 1
        elif offset_present and re.search(offset_keyword, name):
            expected = 2
        else:
            expected = 0
        if member_of[name] != expected:
            raise RuntimeError(f"parameter {name} assigned to group {member_of[name]}, expected {expected}")
    peaks_before = [float(group["lr"]) for group in optimizer.param_groups]
    if any(not math.isclose(a, b, rel_tol=0, abs_tol=1e-15) for a, b in zip(peaks_before, expected_peaks)):
        raise RuntimeError(f"configured group LRs {peaks_before} != expected peaks {expected_peaks}")

    runtime = deepcopy(cfg.scheduler)
    runtime.total_steps = int(total_steps)
    runtime.pop("max_lr", None)
    accepted = set(inspect.signature(OneCycleLR).parameters)
    options = {key: value for key, value in runtime.items() if key in accepted}
    scheduler = OneCycleLR(optimizer, max_lr=peaks_before, **options)
    initial_after = [float(group["lr"]) for group in optimizer.param_groups]
    expected_initial = [peak / float(body["scheduler"]["div_factor"]) for peak in peaks_before]
    if any(not math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-12) for a, b in zip(initial_after, expected_initial)):
        raise RuntimeError(f"OneCycle initial LR {initial_after} != peak/div_factor {expected_initial}")
    if any(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-12) for a, b in zip(initial_after, peaks_before)):
        raise RuntimeError("post-init OneCycle LR equals peak LR; refusing the historical mis-check")

    # Pure schedule probe on a dummy AdamW with identical group count and peaks.
    dummy_groups = [{"params": [nn.Parameter(torch.zeros(1))], "lr": peak} for peak in peaks_before]
    dummy = torch.optim.AdamW(dummy_groups, lr=peaks_before[0], weight_decay=float(body["weight_decay"]))
    dummy_scheduler = OneCycleLR(dummy, max_lr=peaks_before, **options)
    probe = {"after_init": [float(g["lr"]) for g in dummy.param_groups]}
    observed_peak = [0.0] * len(peaks_before)
    peak_step = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for step in range(int(total_steps)):
            current = [float(g["lr"]) for g in dummy.param_groups]
            if current[0] > observed_peak[0]:
                observed_peak = list(current)
                peak_step = step
            if step in (0, 1, int(total_steps) - 1):
                probe[f"step_{step}"] = current
            if step == int(total_steps) - 1:
                break
            dummy_scheduler.step()
    probe["last_step_lr"] = [float(g["lr"]) for g in dummy.param_groups]
    probe["peak_step"] = int(peak_step)
    probe["observed_peak_lr"] = observed_peak
    if any(not math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-9)
           for a, b in zip(probe["observed_peak_lr"], peaks_before)):
        raise RuntimeError(f"schedule probe peak {probe['observed_peak_lr']} != configured {peaks_before}")
    audit = {
        "optimizer": "AdamW", "weight_decay": float(body["weight_decay"]),
        "block_keyword": block_keyword, "offset_keyword": offset_keyword if offset_present else None,
        "offset_group_present": offset_present, "groups": groups_audit,
        "configured_peak_lr": peaks_before, "initial_lr_after_scheduler_init": initial_after,
        "scheduler_type": "OneCycleLR", "total_steps": int(total_steps),
        "pct_start": float(body["scheduler"]["pct_start"]),
        "div_factor": float(body["scheduler"]["div_factor"]),
        "final_div_factor": float(body["scheduler"]["final_div_factor"]),
        "anneal_strategy": body["scheduler"].get("anneal_strategy", "cos"),
        "schedule_probe": probe,
        "frozen_parameter_count": len(frozen),
        "note": "onecycle current LR after init is initial_lr (peak/div_factor), not peak; "
                "actual first/last observed LRs are recorded in epochs.csv lr_g* and summary",
    }
    return optimizer, scheduler, audit


def _validate_reference(model, val_samples, device, scene_rows, val_frames, col_rows):
    """Original host accumulation path (per-frame numpy; fallback switch)."""
    import numpy as np
    import record
    import torch

    matrix = np.zeros((record.CLASSES, record.CLASSES), dtype=np.int64)
    point_matrix = np.zeros_like(matrix)
    scene_matrix = np.zeros((len(col_rows), record.CLASSES * record.CLASSES), dtype=np.int64)
    ce_sum = 0.0
    ce_points = 0
    with torch.inference_mode():
        for index, sample in val_samples:
            outputs, labels, frame_ce, frame_points = record.validation_predictions(model, sample, device)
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
    metrics["loss"] = record.validation_loss(ce_sum, ce_points)
    point_metrics = record.scores(point_matrix)
    return metrics, point_metrics, scene_matrix


def _validate_device(model, val_samples, device, scene_rows, val_frames, col_rows, world):
    """Device-side confusion/CE accumulation; integer matrices identical to reference."""
    import torch
    import torch.distributed as dist
    from pointcept.datasets.utils import collate_fn
    import record

    classes = record.CLASSES
    matrix = torch.zeros((classes, classes), dtype=torch.int64, device=device)
    point_matrix = torch.zeros_like(matrix)
    scene_matrix = torch.zeros((len(col_rows), classes * classes), dtype=torch.int64, device=device)
    ce_sum = torch.zeros((), dtype=torch.float64, device=device)
    ce_points = torch.zeros((), dtype=torch.int64, device=device)
    with torch.inference_mode():
        for index, sample in val_samples:
            batch = {key: (value.to(device, non_blocking=True) if torch.is_tensor(value) else value)
                     for key, value in collate_fn([sample]).items()}
            target = batch.pop("segment").long().reshape(-1)
            result = model(batch)
            logits = result["seg_logits"].float()
            point_logits = result["point_logits"].float()
            valid = (target >= 0) & (target < classes)
            safe_target = torch.where(valid, target, torch.full_like(target, -1))
            ce_sum = ce_sum + torch.nn.functional.cross_entropy(
                logits, safe_target, ignore_index=-1, reduction="sum").double()
            ce_points = ce_points + valid.sum().to(torch.int64)
            sentinel = torch.where(valid, target, torch.full_like(target, classes))
            flat = sentinel * classes + logits.argmax(-1)
            fused_counts = torch.bincount(flat, minlength=(classes + 1) * classes)[:classes * classes]
            flat_p = sentinel * classes + point_logits.argmax(-1)
            point_counts = torch.bincount(flat_p, minlength=(classes + 1) * classes)[:classes * classes]
            matrix = matrix + fused_counts.reshape(classes, classes)
            point_matrix = point_matrix + point_counts.reshape(classes, classes)
            scene_matrix[scene_rows[index]] += fused_counts
    ints = torch.cat((matrix.reshape(-1), point_matrix.reshape(-1), scene_matrix.reshape(-1)))
    floats = torch.stack((ce_sum, ce_points.double()))
    if world > 1 and dist.is_available() and dist.is_initialized():
        dist.all_reduce(ints, op=dist.ReduceOp.SUM)
        dist.all_reduce(floats, op=dist.ReduceOp.SUM)
    arrays = ints.cpu().numpy()
    ce_sum_value, ce_points_value = floats.cpu().tolist()
    size = classes * classes
    matrix = arrays[:size].reshape(classes, classes)
    point_matrix = arrays[size:2 * size].reshape(classes, classes)
    scene_matrix = arrays[2 * size:].reshape(len(col_rows), classes * classes)
    metrics = record.scores(matrix)
    metrics["frames"] = val_frames
    metrics["loss"] = record.validation_loss(float(ce_sum_value), int(round(ce_points_value)))
    point_metrics = record.scores(point_matrix)
    return metrics, point_metrics, scene_matrix


def run(protocol, paths, output, args, total_epochs, rank, world, local_rank,
        provenance, write_status):
    import importlib
    import numpy as np
    import torch
    import torch.distributed as dist
    from pointcept.datasets import build_dataset
    from pointcept.engines.defaults import default_setup
    from pointcept.utils.env import set_seed
    from pointcept.utils.logger import get_root_logger

    import checkpoint
    import pipeline
    import record
    import setup
    from experiments.v3 import checkpoint as v3_checkpoint
    from experiments.v3 import diagnostics as v3_diagnostics
    from experiments.v3 import telemetry as v3_telemetry
    from experiments.v3 import train_state as v3_train_state
    from experiments.alignment.gsrc import data as gsrc_data

    body = protocol["protocol"]
    gsrc_cfg = gsrc_model.normalize_gsrc_config(protocol.get("gsrc") or {"enabled": False, "variant": "B0"})
    variant = gsrc_cfg.get("variant", "B0")
    gsrc_enabled = bool(gsrc_cfg.get("enabled", False))
    j_training = bool((protocol.get("gsrc") or {}).get("j_training", False))
    configure_train = gsrc_enabled or j_training
    configure_val = gsrc_enabled
    device = torch.device(f"cuda:{local_rank}")

    cfg, audit = setup.build_config(paths, protocol, output, evaluate=False)
    cfg = default_setup(cfg)
    set_seed(body["seed"])
    logger = get_root_logger(log_file=str(output / ("train.log" if rank == 0 else f"train.rank{rank}.log")),
                             file_mode="a" if args.resume else "w")
    if rank == 0:
        cfg.dump(str(output / "config.py"))
    image_api = importlib.import_module(
        "pointcept.models.point_transformer_v3.point_transformer_v3m1_image")

    # ---- model: upstream PTv3 + DINOv2, then F05a host / GSRC modules
    model, vision_init = setup.build_training_model(cfg.model, paths, probe=False)
    frozen = gsrc_model.f05a.freeze_vision(model)
    install_kwargs = {"loss_weight": float(protocol["fusion"]["point_loss_weight"]),
                      "width": int(protocol["fusion"].get("projection_width", 32)),
                      "hidden": int(protocol["fusion"].get("hidden_width", 64))}
    correction = gsrc_model.install(model, image_api,
                                    gsrc=protocol.get("gsrc") or {"enabled": False, "variant": "B0"},
                                    **install_kwargs)
    correction_parameters = sum(p.numel() for p in correction.parameters())
    gsrc_parameters = (int(sum(p.numel() for p in model.lab_gsrc.parameters()))
                       if getattr(model, "lab_gsrc", None) is not None else 0)
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model = model.cuda(local_rank)
    model = setup.build_ddp(model, local_rank, protocol)
    gsrc_model.f05a.verify_vision_frozen(model)
    init_info = {
        "initial_weight": "empty", "dino": vision_init, "dino_config_switch": audit["dinov2_frozen_config"],
        "frozen": frozen, "hf_offline": provenance.get("hf_offline"),
        "correction_head_parameters": int(correction_parameters),
        "gsrc_head_parameters": int(gsrc_parameters),
        "trainable_parameters": int(trainable_parameters),
        "point_loss_weight": float(protocol["fusion"]["point_loss_weight"]),
        "gsrc": (model.lab_gsrc.describe() if getattr(model, "lab_gsrc", None) is not None else None),
        "variant": variant, "j_training": j_training,
        "rng_isolation": "GSRC modules constructed inside torch.random.fork_rng(devices=[]) after F05a host install",
        "note": "only frozen vision uses pretrained parameters; PTv3/F05a/GSRC new layers start from initialization; "
                "B0/B0-J keep the exact F05a host forward",
    }
    logger.info("model ready: variant=%s world=%d frozen=%s correction_params=%d gsrc_params=%d trainable=%d",
                variant, world, frozen, correction_parameters, gsrc_parameters, trainable_parameters)

    # ---- data: train + ordinary validation
    spawn_ctx = pipeline.spawn_context()
    raw_val_get = None
    train_epoch_box = None
    if j_training:
        train_epoch_box = spawn_ctx.Value("i", 0)
        seed_value = int(body["seed"])
        jitter = gsrc_data.make_jitter(seed_value)
    else:
        jitter = None
    train_dataset = build_dataset(cfg.data.train)
    if not len(train_dataset):
        raise SystemExit("empty training set")
    if configure_train:
        train_source = gsrc_data.configure_dataset(
            train_dataset, condition="clean", jitter=jitter, epoch_box=train_epoch_box)
    else:
        train_source = train_dataset
    sampler = pipeline.build_sampler(train_source, body, rank, world)
    if args.dataloader_workers is not None:
        if args.dataloader_workers != int(body["workers"]):
            logger.warning("debug override dataloader workers %d != protocol %d (not a formal run)",
                           args.dataloader_workers, body["workers"])
        body = dict(body)
        body["workers"] = int(args.dataloader_workers)
    loader = pipeline.build_train_loader(body, train_source, sampler,
                                         pipeline.mix3d_collator(cfg), spawn_ctx)
    if not len(loader):
        raise SystemExit("training set smaller than one batch")

    val_dataset = build_dataset(cfg.data.val)
    if len(val_dataset) != record.VALIDATION_FRAMES:
        raise SystemExit(f"ordinary validation frames {len(val_dataset)} != protocol {record.VALIDATION_FRAMES}")
    raw_val_get = val_dataset.get_data
    # Configure clean validation for every variant: B0/B0-J inputs stay byte-identical
    # (clean path, no jitter), while GSRC variants receive their depth/geometry tensors.
    # One producer preserves upstream Python/NumPy draws; raw I/O prefetch sits below it.
    val_view = gsrc_data.configure_dataset(val_dataset, condition="clean")
    val_names = [val_dataset.get_data_name(i) for i in range(len(val_dataset))]
    scene_mapping = record.frame_scene_map(paths, val_names)
    scene_tokens, scene_rows = record.scene_layout(scene_mapping, val_names)
    depth_frame_bytes = gsrc_data.depth_buffer_bytes_per_frame()
    prefetch_host_estimate = gsrc_data.estimate_train_prefetch_host_bytes(
        workers=loader.num_workers, prefetch_factor=body.get("prefetch_factor", 2),
        batch_size=body["batch_size"])
    logger.info("GSRC depth buffers: %.2f MiB/frame; train prefetch host estimate %.2f GiB "
                "(depth tensors only; workers=%d prefetch_factor=%s batch=%d) - measure host RAM on the "
                "server before increasing prefetch/workers",
                depth_frame_bytes / (1024.0 ** 2), prefetch_host_estimate / (1024.0 ** 3),
                loader.num_workers, body.get("prefetch_factor", 2), body["batch_size"])
    logger.info("data ready: train=%d val=%d scenes=%d train_workers=%d steps/rank/epoch=%d "
                "configure_train=%s configure_val=%s j_training=%s",
                len(train_dataset), len(val_dataset), len(scene_tokens), loader.num_workers,
                len(loader), configure_train, configure_val, j_training)

    # ---- optimizer / scheduler / AMP
    total_steps = int(body["epochs"]) * len(loader)
    optimizer, scheduler, opt_audit = _build_optimizer(cfg, model, body, total_steps, protocol)
    scaler = setup.build_scaler(cfg)
    amp = setup.amp_enabled(cfg)
    clip_grad = cfg.get("clip_grad")
    if rank == 0:
        opt_audit["cuda_device"] = local_rank
        record.write_json(output / "optimizer_audit.json", opt_audit)
    logger.info("optimizer ready: groups=%d peaks=%s initial_after_init=%s total_steps=%d amp=%s",
                len(optimizer.param_groups), opt_audit["configured_peak_lr"],
                opt_audit["initial_lr_after_scheduler_init"], total_steps, amp)

    best_path = output / "model/model_best.pth"
    resume_path = output / "model/model_resume.pth"
    csv_path = output / "epochs.csv"
    scene_path = output / "scene_confusion.npz"
    columns = record.epoch_columns(groups=len(optimizer.param_groups), peak_ranks=world) + EXTRA_COLUMNS
    lc = v3_train_state.CheckpointLifecycle(
        output, protocol=protocol, rank=rank, world=world, total_epochs=total_epochs)

    def write_summary(manifest):
        if rank != 0:
            return
        summary = dict(manifest or {})
        summary.update({
            "schema": "gsrc_train_summary_v1", "run_id": protocol["id"],
            "protocol_id": protocol["id"], "protocol": protocol, "config_audit": audit,
            "initialization": init_info, "provenance": provenance,
            "training_status": summary.get("status"), "eval_status": "pending",
            "selection": "每轮普通验证融合头（fused）全场 mIoU 严格提高更新 best（同分取早）；"
                         "last 仅真实第 50 轮；普通验证与终评口径分开",
            "outputs": {
                "best_checkpoint": str(lc.best_path),
                "last_checkpoint": str(lc.last_path) if manifest.get("last_weight") else None,
                "resume_checkpoint": str(lc.resume_path),
                "optimizer_audit": str(output / "optimizer_audit.json"),
                "first_updates": str(output / "first_updates.jsonl"),
                "telemetry_epochs": str(output / "telemetry_epochs.jsonl"),
                "gsrc_epochs": str(output / "gsrc_epochs.jsonl"),
                "diagnostics": str(output / "diagnostics.jsonl"),
            },
            "gsrc": {"config": protocol.get("gsrc"), "description": init_info.get("gsrc")},
            "fusion": protocol.get("fusion"),
            "performance_flags": {
                "val_io_workers": int(args.val_io_workers),
                "val_prefetch_depth": int(args.val_prefetch_depth),
                "val_device_stats": bool(args.val_device_stats),
                "train_workers": int(loader.num_workers),
                "train_prefetch_factor": body.get("prefetch_factor", 2),
                "depth_buffer_bytes_per_frame": int(depth_frame_bytes),
                "train_prefetch_host_bytes_estimate": int(prefetch_host_estimate),
                "prefetch_estimate_scope": "depth tensors only in worker queues; excludes images/points/collate copies; measure on server",
            },
            "parameters": {"correction_head": int(correction_parameters),
                           "gsrc_head": int(gsrc_parameters),
                           "trainable_total": int(trainable_parameters)},
            "optimizer_initial": {key: opt_audit[key] for key in (
                "configured_peak_lr", "initial_lr_after_scheduler_init", "groups",
                "offset_group_present", "total_steps")},
        })
        record.write_json(output / "summary.json", summary)
        write_status(summary["status"], best_epoch=summary.get("best_epoch"),
                     best_miou=(summary.get("best_validation") or {}).get("miou_pct"),
                     updates=summary.get("updates"), eval_status="pending")

    dist.barrier()
    best = {"epoch": None, "validation": None}
    metrics = metrics_point = None
    attempts = updates = 0
    start_epoch = 0
    outcome = lc.resume_or_finalize(model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler)
    if outcome.action == "repair_needed":
        raise SystemExit("V3 resume/finalize blocked (resume preserved, no training): " + "; ".join(outcome.problems))
    if outcome.action == "completed":
        write_summary(outcome.manifest)
        dist.barrier()
        return
    start_epoch = outcome.state.epoch
    attempts, updates = outcome.state.attempts, outcome.state.updates
    if outcome.state.best and outcome.state.best.get("validation"):
        best.update(**outcome.state.best)
    logger.info("V3 %s: epoch=%d attempts=%d updates=%d best=%s(%.4f)", outcome.action,
                start_epoch, attempts, updates, best["epoch"],
                best["validation"]["miou_pct"] if best["validation"] else float("nan"))

    scene_epochs = {}
    if rank == 0 and args.resume and scene_path.is_file():
        with np.load(scene_path, allow_pickle=False) as saved:
            if saved["scenes"].tolist() != list(scene_tokens):
                raise ValueError("resume scene order mismatch")
            scene_epochs = {k: saved[k] for k in saved.files
                            if k.startswith("epoch_") and int(k.split("_")[1]) <= start_epoch}
    val_indices = list(range(rank, len(val_dataset), world))
    val_frames = len(val_dataset)

    def validate():
        started = time.perf_counter()
        model.eval()
        raw_prefetch = None
        try:
            if args.val_io_workers > 0:
                raw_prefetch = gsrc_data.make_raw_prefetch(raw_val_get, val_indices, args.val_io_workers)
            items = gsrc_data.iter_prepared(
                val_view, val_indices, prefetch_depth=args.val_prefetch_depth,
                raw_prefetch=raw_prefetch, token_fn=lambda i: val_view.get_data_name(i))
            samples = ((int(item["index"]), item["frame"]) for item in items)
            if args.val_device_stats:
                fused, point, scene = _validate_device(
                    model, samples, device, scene_rows, val_frames, scene_tokens, world)
            else:
                fused, point, scene = _validate_reference(
                    model, samples, device, scene_rows, val_frames, scene_tokens)
        finally:
            if raw_prefetch is not None:
                closer = getattr(raw_prefetch, "close", None)
                if callable(closer):
                    closer()
        fused["frames_this_rank"] = len(val_indices)
        return fused, point, scene, time.perf_counter() - started

    def peak_per_rank():
        peak = torch.cuda.max_memory_allocated()
        buffer = torch.tensor([float(peak)], dtype=torch.float64, device=device)
        gathered = [torch.zeros_like(buffer) for _ in range(world)]
        dist.all_gather(gathered, buffer)
        return [int(item.item()) for item in gathered]

    verified = bool(args.resume and (output / "first_step.json").is_file())
    telemetry_acc = v3_telemetry.DeviceAccumulator(
        device=device, progress_every=100, initial_attempts=attempts)
    restored_telemetry = (outcome.state.stats or {}).get("telemetry_state")
    if restored_telemetry:
        telemetry_acc.load_state_dict(restored_telemetry)
    grad_probe = None
    if not verified or updates < 5:
        base_model = getattr(model, "module", model)
        named = dict(base_model.named_parameters())
        wanted = [
            ("new_correction_head", lambda n: "lab_correction.delta.weight" in n),
            ("adjacent_shared_decoder", lambda n: "backbone.dec" in n and n.endswith(".weight")),
            ("gsrc_query", lambda n: n.endswith("lab_gsrc.query.weight")),
            ("gsrc_key", lambda n: n.endswith("lab_gsrc.key_proj.weight")
             or n.endswith("lab_gsrc.midkey_reduce12.weight") or n.endswith("lab_gsrc.midkey_sem24.weight")),
            ("gsrc_geo", lambda n: n.endswith("lab_gsrc.geo_mlp.net.0.weight")),
            ("gsrc_beta", lambda n: n.endswith("lab_gsrc.beta_raw")),
            ("gsrc_lambda", lambda n: n.endswith("lab_gsrc.reliability.lambda_head.weight")),
            ("gsrc_gate_increment", lambda n: n.endswith("lab_gsrc.reliability.gate_increment.weight")),
            ("gsrc_offset_output", lambda n: n.endswith("lab_gsrc.offset_predictor.net.2.weight")),
        ]
        watched = {}
        for label, predicate in wanted:
            for name, parameter in named.items():
                if parameter.requires_grad and predicate(name):
                    watched[label] = parameter
                    break
        frozen_vision = {"img_enc": gsrc_model.f05a.vision_parameters(gsrc_model.f05a.vision_encoder(model))}
        grad_probe = v3_telemetry.GradientProbe(
            model, watched=watched, frozen_parameters=frozen_vision,
            initial_attempts=attempts, initial_updates=updates, initial_scheduler_steps=updates)
        grad_probe._recorded = min(int(updates), 5)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    fixed_batch_cpu = None
    last_learning_rates = opt_audit["initial_lr_after_scheduler_init"]
    diag_probe = None
    for epoch in range(start_epoch, total_epochs):
        sampler.set_epoch(epoch)
        if train_epoch_box is not None:
            train_epoch_box.value = int(epoch) + 1  # J RNG keyed by 1-based epoch
        model.train()
        gsrc_model.f05a.verify_vision_frozen(model)
        torch.cuda.reset_peak_memory_stats()
        epoch_started = time.perf_counter()
        loss_steps = 0
        loader_iter = iter(loader)
        for batch_index in range(len(loader)):
            wait_started = time.perf_counter()
            packed = next(loader_iter)
            data_wait_s = time.perf_counter() - wait_started
            batch = {key: (value.cuda(local_rank, non_blocking=True) if torch.is_tensor(value) else value)
                     for key, value in packed.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                result = model(batch)
                loss = result["loss"]
            check_finite_loss(loss, f"epoch={epoch} batch={batch_index}")
            if rank == 0 and fixed_batch_cpu is None:
                valid_points_t = result.get("lab_valid_points")
                if valid_points_t is not None and float(valid_points_t.detach()) > 0:
                    fixed_batch_cpu = {
                        key: (value.detach().cpu().clone() if torch.is_tensor(value) else value)
                        for key, value in batch.items()}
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
            learning_rates = [float(group["lr"]) for group in optimizer.param_groups]
            clipped_norm = None
            if clip_grad is not None:
                clipped_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            if grad_probe is not None and grad_probe.active:
                grad_probe.capture_clipped(clipped_norm, lr=learning_rates)
            watched_params, finite = [], True
            if not verified:
                finite = all(bool(torch.isfinite(p.grad).all()) for p in model.parameters()
                             if p.requires_grad and p.grad is not None)
                if finite:
                    watched_params = snapshot_parameters(model)
                encoder = gsrc_model.f05a.vision_encoder(model)
                if any(p.grad is not None for p in gsrc_model.f05a.vision_parameters(encoder)):
                    raise RuntimeError("frozen vision encoder received gradients")
            if scaler is None and not finite:
                raise RuntimeError("non-finite gradient without AMP; refusing unsafe step")
            successful, before_scale, after_scale = setup.apply_optimizer_step(scaler, optimizer, scheduler)
            attempts += 1
            if successful:
                updates += 1
            loss_steps += 1
            # Telemetry: graph-free device accumulation; histograms stay on device.
            gd = result.get("gsrc_diagnostics") if isinstance(result.get("gsrc_diagnostics"), dict) else None
            histograms = {}
            if gd is not None and result.get("gsrc_supported_rows") is not None \
                    and int(result["gsrc_supported_rows"].numel()) > 0:
                for key in ("lambda", "center_weight", "entropy", "depth_support_rate"):
                    if key in gd and gd[key] is not None:
                        histograms[key] = gd[key]
                offsets = result.get("gsrc_offsets")
                if offsets is not None and offsets.numel():
                    moving = offsets[:, 1:, :]
                    norm = torch.linalg.vector_norm(moving.float(), dim=-1).reshape(-1) / float(gsrc_cfg["max_offset_px"])
                    histograms["offset_norm"] = norm.clamp(0.0, 1.0)
            gate_mask = result.get("correction_mask")
            gate_values = result.get("correction_gate")
            if gate_mask is not None and gate_values is not None:
                gate_values = gate_values.detach().reshape(-1)[gate_mask.detach().reshape(-1).bool()]
            progress = telemetry_acc.add(
                result, successful=successful, samples=int(batch["coord"].shape[0]), epoch=epoch + 1,
                data_wait_s=float(data_wait_s), gate_values=gate_values, histograms=histograms or None)
            if rank == 0 and progress is not None:
                v3_telemetry.write_jsonl(output / "events.jsonl",
                                         [{"kind": "progress", "epoch": epoch + 1, **progress}], mode="a")
                logger.info("progress attempt=%d update=%d mean_loss=%s", attempts, updates,
                            (progress.get("losses", {}).get("loss") or {}).get("mean"))
            if grad_probe is not None and grad_probe.active:
                valid_points_t = result.get("lab_valid_points")
                valid_points = float(valid_points_t.detach()) if valid_points_t is not None else None
                rec = grad_probe.finish_attempt(
                    attempt=attempts, update=updates, successful=successful,
                    optimizer=optimizer, scaler=scaler, before_scale=before_scale,
                    after_scale=after_scale, lr=learning_rates,
                    valid_inputs={"image_points": valid_points, "points": int(batch["coord"].shape[0])},
                    has_image_support=(None if valid_points is None else valid_points > 0),
                    epoch=epoch + 1, batch=batch_index, loss=float(loss.detach()),
                    extra={"variant": variant, "j_training": j_training})
                if rank == 0 and rec is not None:
                    v3_telemetry.write_jsonl(output / "first_updates.jsonl", [rec], mode="a")
            if not verified and successful:
                changed = [name for name, parameter, before in watched_params
                           if not torch.equal(parameter.detach(), before)]
                if not changed:
                    raise RuntimeError("first optimizer update did not change any parameter")
                if rank == 0:
                    record.write_json(output / "first_step.json", {
                        "status": "passed", "epoch": epoch, "batch": batch_index,
                        "loss": float(loss.detach()), "points": int(len(batch["coord"])),
                        "attempts": attempts, "updates": updates, "amp": amp,
                        "fused_loss": float(result["lab_fused_loss"]),
                        "point_loss": float(result["lab_point_loss"]),
                        "updated_parameters": changed, "init": init_info,
                        "frozen": gsrc_model.f05a.verify_vision_frozen(model),
                        "steps_per_rank_per_epoch": len(loader), "total_steps": total_steps,
                        "world": world, "seed": body["seed"], "config_audit": audit,
                        "optimizer_initial_lr": learning_rates,
                        "gsrc_watched": sorted(grad_probe.watched) if grad_probe is not None and hasattr(grad_probe, "watched") else None,
                    })
                logger.info("first-step verification passed: loss=%g updated=%s", float(loss.detach()), changed)
                verified = True
            elif not verified and not successful:
                logger.info("AMP skip: attempt=%d loss=%g scale=%g -> %g", attempts, float(loss.detach()),
                            before_scale, after_scale)
            last_learning_rates = learning_rates
            if args.epochs and args.epochs < int(body["epochs"]) and epoch + 1 >= args.epochs:
                pass

        epoch_telemetry = telemetry_acc.epoch_merge(reset=True)
        if rank == 0:
            epoch_record = {"kind": "epoch", "epoch": epoch + 1, **epoch_telemetry}
            v3_telemetry.write_jsonl(output / "telemetry_epochs.jsonl", [epoch_record], mode="a")
            gsrc_record = {"kind": "gsrc_epoch", "epoch": epoch + 1, "variant": variant,
                           "scalars": {k: v for k, v in epoch_telemetry.get("scalars", {}).items()
                                       if k.startswith("lab_gsrc_") or k in ("lab_gate_mean", "lab_outside_changes", "lab_corrected_points")},
                           "histograms": {k: v for k, v in epoch_telemetry.get("histograms", {}).items()
                                          if k in ("gate", "lambda", "center_weight", "entropy",
                                                   "depth_support_rate", "offset_norm")}}
            v3_telemetry.write_jsonl(output / "gsrc_epochs.jsonl", [gsrc_record], mode="a")
        def _loss_mean(name):
            return (epoch_telemetry.get("losses", {}).get(name) or {}).get("mean")
        mean_loss = _loss_mean("loss")
        mean_fused = _loss_mean("fused_loss")
        mean_point = _loss_mean("point_loss")
        mean_weighted = _loss_mean("point_loss_weighted")
        mean_labs = {name: (entry or {}).get("mean") for name, entry in epoch_telemetry.get("scalars", {}).items()}
        # scalar mean/std for gsrc histograms (lambda/center weight/entropy) are recorded as lab_* scalars
        train_seconds = time.perf_counter() - epoch_started
        setup.assert_replicas_consistent(model, world)
        metrics, metrics_point, scene_matrix, val_seconds = validate()
        model.train()
        peaks = peak_per_rank()
        v3_metrics = dict(metrics, point_miou_pct=metrics_point["miou_pct"],
                          point_macc_pct=metrics_point["macc_pct"])
        new_best = lc.preview_best(v3_metrics, epoch=epoch + 1)
        if new_best["epoch"] == epoch + 1:
            best.update(new_best)
            logger.info("new best: epoch=%d val_mIoU(fused)=%.4f -> %s", epoch + 1,
                        metrics["miou_pct"], lc.best_path)

        # Fixed-epoch deep diagnostics (isolated, read-only; failure never changes training).
        if rank == 0 and v3_diagnostics.deep_check_due(epoch + 1):
            try:
                if fixed_batch_cpu is None:
                    v3_telemetry.write_jsonl(output / "diagnostics.jsonl",
                                             [{"kind": "deep_check_missing", "epoch": epoch + 1,
                                               "reason": "no image-supported training batch captured"}], mode="a")
                else:
                    base_model = getattr(model, "module", model)
                    diag_batch = {key: (value.to(device) if torch.is_tensor(value) else value)
                                  for key, value in fixed_batch_cpu.items()}
                    if diag_probe is None:
                        stages = [layer for layer in base_model.backbone.dec.modules()
                                  if isinstance(layer, image_api.SerializedUnpooling)]
                        if len(stages) != 4:
                            raise RuntimeError(f"deep check needs 4 decoder stages, got {len(stages)}")
                        shared = []
                        for stage_index, layer in enumerate(stages[-2:], start=1):
                            for name, parameter in layer.named_parameters():
                                if parameter.requires_grad:
                                    shared.append((f"shared_last2_stage{stage_index}.{name}", parameter))
                        # Also report fused-loss gradients of GSRC branch parameters; point-head
                        # gradients are legitimately absent for these parameters.
                        for name, parameter in base_model.named_parameters():
                            if not parameter.requires_grad:
                                continue
                            if (any(tag in name for tag in (
                                    "lab_gsrc.query.", "lab_gsrc.key_proj.", "lab_gsrc.midkey_",
                                    "lab_gsrc.geo_mlp.", "lab_gsrc.beta_raw",
                                    "lab_gsrc.offset_predictor.net.2.", "lab_gsrc.reliability.",
                                    "lab_correction.delta.")) and ".weight" in name) or name.endswith("beta_raw"):
                                shared.append((f"gsrc_or_head.{name}", parameter))
                        diag_probe = v3_diagnostics.DualHeadGradientProbe(
                            base_model, shared_params=shared, criteria=base_model.criteria,
                            loss_weight=float(base_model.lab_point_loss_weight))
                    rec = diag_probe.run(
                        lambda: base_model(diag_batch), target=diag_batch["segment"].reshape(-1),
                        epoch=epoch + 1, update=updates, kind="deep_check",
                        extra={"fixed_batch": "first_supported_training_batch", "variant": variant})
                    v3_telemetry.write_jsonl(output / "diagnostics.jsonl",
                                             [{"kind": "dual_head_gradient", **v3_telemetry.json_safe(rec)}], mode="a")
                    # No-image / invalid-point identity probe on the same fixed batch.
                    no_image_batch = dict(diag_batch)
                    no_image_batch["image_mask"] = torch.zeros_like(no_image_batch["image_mask"], dtype=torch.bool)
                    with v3_diagnostics.isolated_forward(base_model):
                        out_none = base_model(no_image_batch)
                        max_diff = float((out_none["seg_logits"].float() - out_none["point_logits"].float()).abs().max())
                        any_mask = bool(out_none["correction_mask"].any())
                    v3_telemetry.write_jsonl(output / "diagnostics.jsonl", [{
                        "kind": "no_image_identity", "epoch": epoch + 1, "variant": variant,
                        "max_abs_fused_minus_point": max_diff, "any_correction_mask": any_mask,
                        "outside_changes": float(out_none.get("lab_outside_changes", torch.tensor(0.0))),
                        "passed": (max_diff == 0.0 and not any_mask),
                    }], mode="a")
            except Exception as error:  # diagnostics must never change training
                logger.warning("deep diagnostics failed (training continues): %s: %s", type(error).__name__, error)
                v3_telemetry.write_jsonl(output / "diagnostics.jsonl",
                                         [{"kind": "deep_check_failed", "epoch": epoch + 1,
                                           "error": f"{type(error).__name__}: {error}"}], mode="a")

        row = {"epoch": epoch + 1, "steps_per_rank": len(loader), "global_updates": updates,
               "amp_skipped": attempts - updates, "train_total_loss": mean_loss,
               "train_main_loss": mean_fused, "train_fused_loss": mean_fused,
               "train_point_loss": mean_point, "train_point_loss_weighted": mean_weighted,
               "val_loss": metrics["loss"], "val_frames": metrics["frames"],
               "val_point_miou": metrics_point["miou_pct"], "val_point_macc": metrics_point["macc_pct"],
               "best_miou": (None if best["validation"] is None else best["validation"]["miou_pct"]),
               "best_epoch": best["epoch"], "train_seconds": train_seconds, "val_seconds": val_seconds}
        for index, value in enumerate(learning_rates):
            row[f"lr_g{index}"] = value
        for index, value in enumerate(peaks):
            row[f"peak_bytes_rank{index}"] = value
        for key, value in mean_labs.items():
            row[key.removeprefix("lab_")] = value
        row.update(record.metrics_fields(metrics))
        if rank == 0:
            logger.info("epoch %d done: loss=%.6f fused=%.6f point=%.6f val_mIoU fused=%.4f point=%.4f "
                        "lr=%s peak=%s gsrc_lambda=%s", epoch + 1, mean_loss, mean_fused, mean_point,
                        metrics["miou_pct"], metrics_point["miou_pct"],
                        [round(v, 8) for v in learning_rates], peaks,
                        mean_labs.get("lab_gsrc_lambda_mean"))

        def write_scene(epoch_number):
            scene_epochs[f"epoch_{epoch_number:02d}_clean"] = scene_matrix
            temporary = str(scene_path) + ".tmp.npz"
            np.savez_compressed(temporary, class_names=np.array(record.CLASS_NAMES),
                                scenes=np.array(scene_tokens), **scene_epochs)
            os.replace(temporary, scene_path)

        rng = v3_checkpoint.capture_rng_all(rank=rank, world=world)
        lc.commit_epoch(
            epoch=epoch + 1, model=model, optimizer=optimizer, scheduler=scheduler,
            scaler=scaler, validation=v3_metrics, init=init_info, attempts=attempts, updates=updates,
            stats={"epoch": epoch + 1, "mean_train_loss": mean_loss, "mean_fused_loss": mean_fused,
                   "mean_point_loss": mean_point, "mean_point_loss_weighted": mean_weighted,
                   "attempts": attempts, "updates": updates,
                   "telemetry_state": v3_telemetry.json_safe(telemetry_acc.state_dict())},
            rng=rng, row=row, columns=columns, scene_writer=write_scene)
        dist.barrier()

    if updates <= 0:
        raise RuntimeError("training ended without any successful parameter update")
    final = lc.finalize() if rank == 0 else None
    if rank == 0:
        if not final.ok:
            raise RuntimeError("V3 finalize failed (resume preserved, not marked complete): "
                               + "; ".join(final.problems))
        manifest = dict(final.manifest)
        manifest["last_train_learning_rates"] = last_learning_rates
        manifest["optimizer_audit"] = opt_audit
        write_summary(manifest)
        logger.info("training complete: status=%s best_epoch=%s last_epoch=%s updates=%d",
                    final.status, manifest.get("best_epoch"), manifest.get("last_epoch"), updates)
    dist.barrier()


class _BenchmarkContext:
    """Real single-card training-step context for ``benchmark.py train``.

    ``step(logging, mode)`` executes one real forward/backward/optimizer attempt from
    the configured train loader.  ``mode`` only controls logging work:
    ``off`` (no telemetry), ``old`` (DeviceAccumulator scalar-only, F05a style) and
    ``new`` (DeviceAccumulator + gate/Gsrc histograms).  Protocol, tensors, optimizer
    and RNG are identical between modes for the same starting context.
    """

    def __init__(self, *, protocol, paths, gpu, modes, tmpdir):
        self.protocol = protocol
        self.paths = paths
        self.gpu = int(gpu)
        self.modes = tuple(modes)
        self.tmpdir = tmpdir
        self.attempts = 0
        self.updates = 0
        self.epoch = 0
        self._iterator = None
        self._telemetry = {}
        self.step_index = 0

    def describe(self):
        return {
            "schema": "gsrc_train_benchmark_context_v1", "mode": "single_gpu_real_updates",
            "variant": self.variant, "gpu": self.gpu, "physical_gpu": self.physical_gpu,
            "logical_gpu": self.logical_gpu, "device": str(self.device),
            "modes": list(self.modes), "batch_per_gpu": int(self.body["batch_size"]),
            "global_batch": int(self.body["global_batch_size"]), "workers": int(self.loader.num_workers),
            "steps_per_epoch": int(len(self.loader)), "total_plan_steps": int(self.total_steps),
            "amp": bool(self.amp), "optimizer_groups": len(self.optimizer.param_groups),
            "configured_peak_lr": self.opt_audit["configured_peak_lr"],
            "initial_lr_after_scheduler_init": self.opt_audit["initial_lr_after_scheduler_init"],
            "dino_cache": "not applicable during training (fresh augmented images each step)",
            "weight": "initialisation only; training benchmark is not an accuracy measurement",
        }

    def _next_batch(self):
        import numpy as np
        batch = next(self._iterator)
        return {key: (value.cuda(self.logical_gpu, non_blocking=True) if torch.is_tensor(value) else value)
                for key, value in batch.items()}

    def step(self, logging: bool = True, mode: str = "new"):
        """Run one real optimizer attempt; returns UpdateBenchmark outcome dict."""
        if mode not in self.modes:
            raise ValueError(f"mode {mode!r} not in supported {self.modes}")
        import numpy as np
        import torch
        wait_started = time.perf_counter()
        try:
            batch = self._next_batch()
        except StopIteration:
            self.epoch += 1
            self.sampler.set_epoch(self.epoch)
            if self.train_epoch_box is not None:
                self.train_epoch_box.value = int(self.epoch) + 1
            self._iterator = iter(self.loader)
            batch = self._next_batch()
        data_wait_s = time.perf_counter() - wait_started
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=self.amp):
            result = self.model(batch)
            loss = result["loss"]
        check_finite_loss(loss, f"benchmark epoch={self.epoch} step={self.step_index}")
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
        else:
            loss.backward()
        if self.clip_grad is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)
        successful, _, _ = setup.apply_optimizer_step(self.scaler, self.optimizer, self.scheduler)
        self.attempts += 1
        if successful:
            self.updates += 1
        self.step_index += 1
        log_bytes = 0
        if logging and mode in ("old", "new"):
            acc = self._telemetry[mode]
            histograms = None
            gate_values = None
            if mode == "new":
                gd = result.get("gsrc_diagnostics") if isinstance(result.get("gsrc_diagnostics"), dict) else None
                histograms = {}
                if gd is not None and result.get("gsrc_supported_rows") is not None \
                        and int(result["gsrc_supported_rows"].numel()) > 0:
                    for key in ("lambda", "center_weight", "entropy", "depth_support_rate"):
                        if key in gd and gd[key] is not None:
                            histograms[key] = gd[key]
                    offsets = result.get("gsrc_offsets")
                    if offsets is not None and offsets.numel():
                        moving = offsets[:, 1:, :]
                        norm = torch.linalg.vector_norm(moving.float(), dim=-1).reshape(-1) / float(self.gsrc_cfg["max_offset_px"])
                        histograms["offset_norm"] = norm.clamp(0.0, 1.0)
                gate_mask = result.get("correction_mask")
                gate_values = result.get("correction_gate")
                if gate_mask is not None and gate_values is not None:
                    gate_values = gate_values.detach().reshape(-1)[gate_mask.detach().reshape(-1).bool()]
            progress = acc.add(result, successful=successful, samples=int(batch["coord"].shape[0]),
                               epoch=self.epoch + 1, data_wait_s=float(data_wait_s),
                               gate_values=gate_values, histograms=(histograms or None))
            if progress is not None:
                log_bytes = len(json.dumps(progress, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        return {"successful": bool(successful), "samples": int(batch["coord"].shape[0]),
                "data_wait_s": float(data_wait_s), "log_bytes": int(log_bytes),
                "loss": float(loss.detach())}


def build_benchmark_context(paths, config, weight=None, gpu="0", modes=("off", "old", "new")):
    """Build a real GSRC training-step benchmark context (single GPU, rank 0)."""
    global torch, setup
    import tempfile
    import importlib
    from experiments.alignment.gsrc.benchmark import resolve_cuda_visible_gpu

    physical_gpu = str(gpu if gpu is not None else "0")
    logical_gpu = resolve_cuda_visible_gpu(physical_gpu)
    import numpy as np
    import torch
    import torch.distributed as dist
    from pointcept.datasets import build_dataset
    from pointcept.engines.defaults import default_setup
    from pointcept.utils.env import set_seed
    import pipeline
    import setup
    import paths as paths_module
    from experiments.v3 import telemetry as v3_telemetry
    from experiments.alignment.gsrc import data as gsrc_data

    if not torch.cuda.is_available():
        raise RuntimeError("train benchmark requires CUDA")
    config_path = Path(config).resolve()
    protocol = json.loads(config_path.read_text(encoding="utf-8"))
    from experiments.v3.protocol import verify_config_protocol_hash
    verify_config_protocol_hash(protocol)
    resolved = paths_module.load(paths)
    if logical_gpu >= int(torch.cuda.device_count()):
        raise RuntimeError(
            f"train benchmark requested physical gpu {physical_gpu!r} -> logical cuda:{logical_gpu}, "
            f"but only {torch.cuda.device_count()} CUDA device(s) are visible under "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    torch.cuda.set_device(logical_gpu)
    device = torch.device(f"cuda:{logical_gpu}")
    tmpdir = tempfile.TemporaryDirectory(prefix="gsrc_bench_train_")
    paths_module.enter_upstream(resolved)
    body = protocol["protocol"]
    gsrc_cfg = gsrc_model.normalize_gsrc_config(protocol.get("gsrc") or {"enabled": False, "variant": "B0"})
    set_seed(body["seed"])
    cfg, audit = setup.build_config(resolved, protocol, Path(tmpdir.name), evaluate=False)
    cfg = default_setup(cfg)
    image_api = importlib.import_module(
        "pointcept.models.point_transformer_v3.point_transformer_v3m1_image")
    model, vision_init = setup.build_training_model(cfg.model, resolved, probe=False)
    gsrc_model.f05a.freeze_vision(model)
    gsrc_model.install(model, image_api, gsrc=protocol.get("gsrc") or {"enabled": False, "variant": "B0"},
                       loss_weight=float(protocol["fusion"]["point_loss_weight"]),
                       width=int(protocol["fusion"].get("projection_width", 32)),
                       hidden=int(protocol["fusion"].get("hidden_width", 64)))
    if weight:
        payload = torch.load(weight, map_location="cpu", weights_only=False)
        state = payload.get("state_dict", payload)
        state = {key.removeprefix("module."): value for key, value in state.items()}
        model.load_state_dict(state, strict=True)
    model = model.cuda(logical_gpu)
    model.train()
    gsrc_model.f05a.verify_vision_frozen(model)
    train_dataset = build_dataset(cfg.data.train)
    j_training = bool((protocol.get("gsrc") or {}).get("j_training", False))
    if j_training or bool(gsrc_cfg.get("enabled")):
        epoch_box = mp.get_context("spawn").Value("i", 1) if j_training else None
        jitter = gsrc_data.make_jitter(int(body["seed"])) if j_training else None
        train_source = gsrc_data.configure_dataset(train_dataset, condition="clean",
                                                   jitter=jitter, epoch_box=epoch_box)
    else:
        epoch_box = None
        train_source = train_dataset
    sampler = torch.utils.data.DistributedSampler(train_source, num_replicas=1, rank=0,
                                                  shuffle=True, seed=body["seed"], drop_last=True)
    loader = pipeline.build_train_loader(body, train_source, sampler,
                                         pipeline.mix3d_collator(cfg), pipeline.spawn_context())
    total_steps = int(body["epochs"]) * len(loader)
    optimizer, scheduler, opt_audit = _build_optimizer(cfg, model, body, total_steps, protocol)
    scaler = setup.build_scaler(cfg)
    amp = setup.amp_enabled(cfg)
    ctx = _BenchmarkContext(protocol=protocol, paths=resolved, gpu=int(physical_gpu) if physical_gpu.isdigit() else physical_gpu,
                            modes=modes, tmpdir=tmpdir)
    ctx.physical_gpu = physical_gpu
    ctx.logical_gpu = int(logical_gpu)
    ctx.variant = gsrc_cfg.get("variant", "B0")
    ctx.body = body
    ctx.device = device
    ctx.loader = loader
    ctx.train_epoch_box = epoch_box
    ctx.gsrc_cfg = gsrc_cfg
    ctx.model = model
    ctx.optimizer = optimizer
    ctx.scheduler = scheduler
    ctx.scaler = scaler
    ctx.amp = amp
    ctx.clip_grad = cfg.get("clip_grad")
    ctx.opt_audit = opt_audit
    ctx.total_steps = total_steps
    ctx.sampler = sampler
    ctx.epoch = 0
    sampler.set_epoch(0)
    ctx._iterator = iter(loader)
    ctx._telemetry = {
        "old": v3_telemetry.DeviceAccumulator(device=device, progress_every=10),
        "new": v3_telemetry.DeviceAccumulator(device=device, progress_every=10),
    }
    return ctx


def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    if args.self_check:
        passed = self_check(config_path)
        print("self-check passed:")
        for name in passed:
            print(f"  - {name}")
        return
    if not args.paths or not args.out:
        raise SystemExit("training needs --paths and --out (except --self-check)")
    protocol = json.loads(config_path.read_text(encoding="utf-8"))
    if not (protocol.get("v3") or {}).get("enabled"):
        raise SystemExit("GSRC requires a GSRC effective config (v3.enabled=true); base template is not a run config")
    from experiments.v3.protocol import verify_config_protocol_hash
    verify_config_protocol_hash(protocol)
    if protocol["v3"].get("train_view") != "six":
        raise SystemExit(f"GSRC trainer only implements train_view=six, got {protocol['v3'].get('train_view')!r}")
    if protocol["v3"].get("family") != "gsrc":
        raise SystemExit(f"this trainer only runs GSRC configs; got family={protocol['v3'].get('family')!r}")
    gsrc_cfg = gsrc_model.normalize_gsrc_config(
        protocol.get("gsrc") or {"enabled": False, "variant": "B0"})
    if not gsrc_cfg.get("enabled") and gsrc_cfg.get("variant") not in ("B0", "B0-J"):
        raise SystemExit("GSRC disabled config must be the B0/B0-J baseline")
    if protocol["id"] != protocol["v3"].get("run_id"):
        raise SystemExit("config id must equal v3.run_id")
    import paths as paths_module
    import torch
    import torch.distributed as dist

    paths = paths_module.load(args.paths)
    output = paths_module.absolute(args.out)
    total_epochs = args.epochs or int(protocol["protocol"]["epochs"])
    if total_epochs > int(protocol["protocol"]["epochs"]):
        raise SystemExit("--epochs cannot exceed protocol epochs")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    # _ditr_base.setup.training_layout reads args.probe_batch (legacy probe hook); GSRC
    # uses benchmark.py instead and does not train from this flag.
    args.probe_batch = None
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
                payload = {"status": status, "rank_world": [rank, world], "total_epochs": total_epochs,
                           "plan_epochs": protocol["protocol"]["epochs"], **extra}
                status_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, allow_nan=False) + "\n",
                                       encoding="utf-8")

        write_status("running", batch_size=protocol["protocol"]["batch_size"])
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


if __name__ == "__main__":
    main()
