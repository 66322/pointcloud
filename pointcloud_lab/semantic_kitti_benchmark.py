"""Inspect native SemanticKITTI and run the pinned DITR or independent PTv3 baseline."""
import argparse
from contextlib import nullcontext
from itertools import zip_longest
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from . import semantic_kitti as sk
from .common import fresh_dir, git_state, read_json, timestamp, write_json
from .geometry import project
from .het_coverage import Coverage, SEED
from .phase4_methods import AUTONOMOUS_PROPAGATION
from .sensor_profile import SEMANTICKITTI

UPSTREAM = "f66d1dadb82e97ded7750567a043e4783305b01c"
CONFIGS = {"ditr": "semseg-pt-v3m1-0-image.py", "ptv3": "semseg-pt-v3m1-0-base.py"}


def frame_geometry(scan, xyz, color_root):
    front = SEMANTICKITTI.front
    cam = sk.calibration(scan.lidar.parents[1] / "calib.txt")
    with Image.open(scan.image(color_root)) as image:
        native_hw = image.size[::-1]
    _, visible = project(xyz, cam, native_hw)
    return {front: cam}, visible[:, None], native_hw


def timestamps(scan, color_root):
    source = scan.lidar.parents[1] / "times.txt"
    if color_root is not None and not source.is_file():
        source = scan.image(color_root).parents[1] / "times.txt"
    return sk.sequence_times(source)


def validation_frames(root, color_root, limit):
    frames = sk.scans(root, "val")
    if limit is None:
        times = timestamps(frames[0], color_root)
        if len(times) != sk.SPLIT_FRAMES["val"] or [int(scan.lidar.stem) for scan in frames] != list(range(len(times))):
            raise ValueError("Validation scans must cover every sequence-08 timestamp; use --limit for a smoke input")
    return frames[:limit]


def inspect(root, color_root, limit):
    frames = validation_frames(root, color_root, limit)
    acc, sizes, ages = Coverage(sk.CLASSES), set(), []
    times = timestamps(frames[0], color_root)
    for scan in frames:
        xyz = SEMANTICKITTI.read_points(scan.lidar)[:, :3]
        target = sk.labels(scan, len(xyz))
        cameras, mask, hw = frame_geometry(scan, xyz, color_root)
        acc.add(xyz, cameras, SEMANTICKITTI.front, mask, SEMANTICKITTI.cameras, SEMANTICKITTI.cameras, target)
        sizes.add(hw)
        index = int(scan.lidar.stem)
        if index >= len(times):
            raise ValueError(f"{scan.name}: missing scan timestamp")
        if index:
            ages.append(float(times[index] - times[index - 1]))
    return {"frames": len(frames), "native_image_hw": sorted(sizes), "groups": acc.result(),
            "actual_previous_scan_gap_seconds_range": [min(ages), max(ages)] if ages else None}


def stream(tester, frames, color_root, mode, *, visual_propagation=False):
    from .calibration import original_point_scores
    from .het_coverage import PropagationEvaluation, add_semantic_boundary_strata, fixed_strata

    report = Coverage(sk.CLASSES)
    propagation = PropagationEvaluation(sk.CLASSES) if visual_propagation else None
    retained = SEMANTICKITTI.cameras if mode == "ditr" else ()
    stream = original_point_scores(tester, pre_propagation=visual_propagation, propagation_support=visual_propagation)
    for frame, scored in zip_longest(frames, stream):
        if frame is None or scored is None or frame.name != scored[1]:
            raise ValueError("SemanticKITTI TTA frames differ from the registered split order")
        xyz = SEMANTICKITTI.read_points(frame.lidar)[:, :3]
        target = sk.labels(frame, len(xyz))
        if not np.array_equal(scored[3], target):
            raise ValueError(f"{frame.name}: SemanticKITTI original labels differ from TTA labels")
        cams, visible, _ = frame_geometry(frame, xyz, color_root)
        report.add(xyz, cams, SEMANTICKITTI.front, visible, SEMANTICKITTI.cameras, retained,
                   target, scored[2].argmax(-1).cpu().numpy())
        if propagation is not None:
            strata = fixed_strata(xyz, cams, SEMANTICKITTI.front, visible, SEMANTICKITTI.cameras)
            add_semantic_boundary_strata(strata, xyz, visible, target)
            propagation.add(scored[4].cpu().numpy(), scored[2].cpu().numpy(), target, scored[5], strata)
    groups = report.result()
    return {"frames": len(frames), "classes": list(sk.CLASSES), "groups": groups,
            **({"pre_post_propagation": propagation.result()} if propagation is not None else {}),
            **groups["all"]["segmentation"]}


def configure(cfg, root, color_root, mode, limit):
    if (cfg.data.num_classes, tuple(cfg.data.names), cfg.data.ignore_index) != (19, sk.CLASSES, -1):
        raise ValueError("SemanticKITTI needs the pinned native 19-class configuration")
    for name in ("train", "val", "test"):
        split = cfg.data[name]
        split.update(type="LabSemanticKITTIDataset", data_root=str(root), with_images=mode != "ptv3",
                     color_root=str(color_root) if color_root else None, image_off=mode == "ditr_off")
    cfg.data.test.update(split="val", limit=limit)
    cfg.hooks = [hook for hook in cfg.hooks if hook["type"] != "PreciseEvaluator"]
    for hook in cfg.hooks:
        if hook["type"] == "CheckpointLoader":
            hook["strict"] = True


def native_training_loader(trainer, cfg, torch, build_dataset, collate):
    """Keep the upstream loader for normal operation and fix its zero-worker mode."""
    if cfg.num_worker_per_gpu:
        return trainer()
    from functools import partial

    return torch.utils.data.DataLoader(
        build_dataset(cfg.data.train), batch_size=cfg.batch_size_per_gpu, shuffle=True,
        num_workers=0, collate_fn=partial(collate, mix_prob=cfg.mix_prob), pin_memory=True, drop_last=True,
    )


def native_worker_budget(requested, batch, observed):
    from .queue_resources import limit_loader, loader_budget

    budget = loader_budget(observed)
    workers, limits, _ = limit_loader(requested, 2, batch, budget)
    # Pointcept queues tensors through shared memory. Reserve half of free shm for other work.
    free_shm = budget["shm_free_bytes"]
    per_worker = 2 * (batch * 24 + 16) * 1024**2  # two prefetched batches, with per-frame and IPC headroom
    limits["upstream_tensor_shm_estimate"] = free_shm // (2 * per_worker) if free_shm is not None else 0
    workers = min(workers, limits["upstream_tensor_shm_estimate"])
    return workers, {"limits": limits, "reasons": [k for k, v in limits.items() if v == workers < requested],
                     "requested_workers": requested, "requested_prefetch_factor": 2, "per_worker_shm_estimate": per_worker}


AUTONOMOUS_TREATMENTS = ("autonomy_b_shared", "autonomy_b_bidirectional", "autonomy_c",
                         "autonomy_c_fast", "autonomy_lite_only", *AUTONOMOUS_PROPAGATION)


def native_autonomous_model(cfg, paths, method, *, training, visual_weight=None):
    import importlib

    from pointcept.models import build_model
    import timm

    from .model_init import checkpoint_only_dino_init
    from .training_models import install_treatment, load_full_state

    api = importlib.import_module("pointcept.models.point_transformer_v3.point_transformer_v3m1_image")
    with checkpoint_only_dino_init(timm):
        model = build_model(cfg.model)
    resources = dict(paths)
    if visual_weight:
        resources["weight"] = str(visual_weight)
    protocol = {"seed": SEED, "camera_dropout": .2}
    install_treatment(model, api, method, protocol, resources=resources, reloading=not training)
    if not training:
        load_full_state(model, cfg.weight)
    return model.cuda()


def run(args, root, color_root, source, output, paths):
    from pointcept.engines.defaults import default_config_parser, default_setup
    from pointcept.utils.env import set_seed

    sk.register_dataset()
    training = args.action == "train"
    workers, resource_policy = args.workers, {}
    if training:
        from .resource_monitor import inventory

        workers, resource_policy = native_worker_budget(workers, args.batch_size, inventory(include_gpu=False))
    mode = "ptv3" if args.mode == "ptv3" else "ditr"
    config = source / "configs/semantic_kitti" / CONFIGS[mode]
    cfg = default_config_parser(str(config), {
        "save_path": str(output), "weight": str(args.weight) if args.weight else None,
        "seed": SEED, "epoch": args.epochs, "eval_epoch": args.epochs,
        "batch_size": args.batch_size, "num_worker": workers, "wandb_project": None,
        "evaluate": False,
    })
    configure(cfg, root, color_root, args.mode, args.limit)
    display_mode = args.mode
    if args.treatment:
        from .phase4_data import configure_phase4_data

        cfg.model.backbone.dinov2_frozen = False
        for split in (cfg.data.train, cfg.data.val, cfg.data.test):
            configure_phase4_data(split, {args.treatment})
        if args.treatment == "autonomy_lite_only":
            display_mode = "ptv3"
    cfg = default_setup(cfg)
    if training:
        # Full training is one pass per registered epoch under the pinned scheduler.
        set_seed(SEED)
    cfg.dump(str(output / "config.py"))
    if training:
        import torch
        from pointcept.datasets import build_dataset, point_collate_fn
        from pointcept.engines.train import Trainer

        if cfg.train.type != "DefaultTrainer":
            raise ValueError("Native single-GPU adapter requires the pinned default trainer")

        class NativeTrainer(Trainer):
            def build_model(self):
                if not args.treatment:
                    return super().build_model()
                return native_autonomous_model(self.cfg, paths, args.treatment, training=True,
                                               visual_weight=args.visual_weight)

            def build_train_loader(self):
                return native_training_loader(super().build_train_loader, self.cfg, torch,
                                              build_dataset, point_collate_fn)

        trainer = NativeTrainer(cfg)
        loader = trainer.train_loader
        write_json(output / "loader.json", {
            **resource_policy, "num_workers": loader.num_workers,
            "prefetch_factor": loader.prefetch_factor, "persistent_workers": loader.persistent_workers,
            "pin_memory": loader.pin_memory, "non_blocking": True, "batch_size": loader.batch_size,
            "transport": "upstream_tensor", "source": "native_pointcept_single_gpu",
        })
        trainer.train()
        weight = output / "model/model_last.pth"
        if not weight.is_file():
            raise RuntimeError("Upstream trainer returned without a final checkpoint")
        return {"epochs": args.epochs, "training_frames": len(trainer.train_loader.dataset),
                "scheduled_batches": len(trainer.train_loader) * args.epochs, "checkpoint": "model/model_last.pth"}
    from pointcept.engines.test import SemSegTester

    frames = validation_frames(root, color_root, args.limit)
    model = native_autonomous_model(cfg, paths, args.treatment, training=False) if args.treatment else None
    return stream(SemSegTester(cfg=cfg, model=model), frames, color_root, display_mode,
                  visual_propagation=args.treatment in AUTONOMOUS_PROPAGATION)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "inspect", "train", "evaluate"))
    parser.add_argument("--paths", default="configs/paths.local.json")
    parser.add_argument("--mode", choices=("ditr", "ptv3", "ditr_off"), default="ditr")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--gpu", choices=("0", "1"))
    parser.add_argument("--after", type=Path, help="Wait for the registered active GPU campaign to finish")
    parser.add_argument("--weight", type=Path)
    parser.add_argument("--treatment", choices=AUTONOMOUS_TREATMENTS,
                        help="Use a native 19-class autonomous baseline")
    parser.add_argument("--visual-weight", type=Path,
                        help="Registered compatible DITR checkpoint supplying only its DINOv2-L subtree")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--split", choices=tuple(sk.SPLITS), action="append", help="Inventory specific official splits")
    parser.add_argument("--limit", type=int, help="Inspect/evaluate a real prefix for smoke tests")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Expected positive budget, optional positive limit and nonnegative workers")
    if args.action == "train" and (args.mode == "ditr_off" or args.limit is not None):
        parser.error("Train full native splits with DITR or independent PTv3")
    gpu = args.action in {"train", "evaluate"}
    if args.treatment and (not gpu or args.mode != "ditr"):
        parser.error("Autonomous treatments use the native DITR dataset/config container")
    if args.treatment and args.action == "train" and (args.weight or
            (not args.preview and args.treatment != "autonomy_lite_only" and not args.visual_weight)):
        parser.error("Fresh autonomous training uses --visual-weight for fused arms and no --weight")
    if args.visual_weight and (not args.treatment or args.action != "train"
                               or args.treatment == "autonomy_lite_only"):
        parser.error("--visual-weight supplies a fused native training arm")
    if args.visual_weight:
        args.visual_weight = args.visual_weight.resolve(strict=True)
    if args.split and args.action != "inventory":
        parser.error("--split applies only to inventory")
    if args.limit is not None and args.action == "inventory":
        parser.error("Inventory verifies complete official splits")
    if not args.preview and (args.out is None or (gpu and (not args.gpu or not args.after))):
        parser.error("Outputs require --out, and GPU jobs additionally require --gpu and --after")
    if not args.preview and args.action == "evaluate" and not args.weight:
        parser.error("Evaluation requires a native matching checkpoint")
    if args.weight:
        args.weight = args.weight.resolve(strict=True)
    if args.preview:
        print(json.dumps({"action": args.action, "mode": args.mode, "seed": SEED, "upstream_commit": UPSTREAM,
                          "config": CONFIGS["ptv3" if args.mode == "ptv3" else "ditr"], "treatment": args.treatment,
                          "epochs": args.epochs,
                          "batch_size": args.batch_size, "workers": args.workers,
                          "splits": sk.SPLITS, "classes": sk.CLASSES, "limit": args.limit}, indent=2))
        return
    paths = read_json(args.paths)
    root = sk.sequences(paths["semantickitti_root"])
    color = sk.sequences(paths["semantickitti_color_root"]) if paths.get("semantickitti_color_root") else None
    lab = git_state(Path(__file__).resolve().parents[1])
    if Path("/home/jovyan/zzx").is_dir():
        from .campaign import validate_server_output

        validate_server_output(args.out)
    if gpu:
        from .campaign import gpu_idle, project_gpu_lock, validate_server_output, wait_for_prior

        validate_server_output(args.out)
        source = Path(paths["ditr_root"]).resolve(strict=True)
        upstream = git_state(source)
        if upstream != {"sha": UPSTREAM, "dirty": ""}:
            raise ValueError(f"Native benchmark requires a clean, pinned DITR checkout at {UPSTREAM}")
        prior = args.after.resolve(strict=True)
        validate_server_output(prior)
        if args.out.resolve().is_relative_to(prior) or prior.is_relative_to(args.out.resolve()):
            raise ValueError("Native benchmark output must be outside the prior run")
        if args.limit is None:
            required = ("train", "val") if args.action == "train" else ("val",)
            layout = sk.layout_inventory(root, color, required,
                                         require_rgb=args.action == "evaluate" or (
                                             args.mode != "ptv3" and args.treatment != "autonomy_lite_only"))
            if not layout["ready"]:
                raise ValueError("Incomplete SemanticKITTI data; run inventory with the required splits")
    output = fresh_dir(args.out)
    started = perf_counter()
    try:
        if gpu:
            wait_for_prior(prior, output)
        with project_gpu_lock(output) if gpu else nullcontext():
            if gpu and not gpu_idle(args.gpu):
                raise RuntimeError(f"Physical GPU {args.gpu} has a running compute task")
            write_json(output / "status.json", {"status": "running", "started_at": timestamp()})
            if gpu:
                os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
                os.environ["HF_HOME"] = paths["hf_cache"]
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(output / "compile_cache")
                sys.path.insert(0, str(source))
                os.chdir(source)
                result = run(args, root, color, source, output, paths)
            elif args.action == "inspect":
                result = inspect(root, color, args.limit)
            else:
                result = sk.layout_inventory(root, color, args.split or tuple(sk.SPLITS), require_rgb=args.mode != "ptv3")
            experiment = "EXP-R02-HET-VISPROP-SK" if args.treatment in AUTONOMOUS_PROPAGATION else "EXP-HET-P2-SK"
            result.update(experiment=experiment, action=args.action, mode=args.mode, treatment=args.treatment,
                          visual_weight=args.visual_weight.name if args.visual_weight else None, seed=SEED,
                          execution=lab, upstream=upstream if gpu else None, weight=str(args.weight) if args.weight else None,
                          physical_gpu=args.gpu, wall_seconds=perf_counter() - started)
        write_json(output / "summary.json", result)
        write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
    except BaseException as error:
        write_json(output / "status.json", {"status": "failed", "ended_at": timestamp(), "error": str(error)})
        raise


if __name__ == "__main__":
    main()
