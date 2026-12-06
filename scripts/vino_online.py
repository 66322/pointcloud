"""Launch or preview a same-backbone VINO realtime-RGB comparison in the author runtime."""
import argparse
from contextlib import ExitStack, nullcontext
import json
import math
import os
import sys
from pathlib import Path

from pointcloud_lab import research_window
from pointcloud_lab.common import git_state, read_json, sha256, timestamp, write_json
from scripts.prepare_vino import (OUTDOOR_WEIGHT_SHA256, RGB_WEIGHT_SHA256, SOURCE_COMMIT)


def require_finetune_qualification(directory, inputs):
    trained = read_json(directory / "probe_inputs.json")
    summary = read_json(directory / "summary.json")
    status = read_json(directory / "status.json")
    keys = ("project_git", "author_commit", "arm", "initialization", "backbone_mode", "seed",
            "batch_size", "epochs", "input_sha256")
    views = {"clean", "only_front", "none"} if inputs["arm"] == "rgb" else {"point"}
    gradients = summary.get("updated_grad_l2", {})
    required = {"backbone.blocks.0.attn.qkv.weight", "backbone.blocks.11.attn.qkv.weight",
                "seg_heads.Default.weight"}
    if inputs["arm"] == "rgb":
        required.add("online_rgb.project.weight")
    if (status.get("status") != "completed" or summary.get("status") != "vino_first_update_ok"
            or any(trained.get(key) != inputs[key] for key in keys)
            or inputs["project_git"]["dirty"] or "H800" not in trained.get("gpu", "")
            or summary.get("frames") != 6 or summary.get("frozen_volt") is not False
            or summary.get("amp_update") is not True or summary.get("strict_reload") is not True
            or summary.get("peak_allocated_bytes", 0) <= 0 or not math.isfinite(summary.get("loss", math.inf))
            or not all(0 < gradients.get(key, 0) < math.inf for key in required)
            or set(summary.get("views", {})) != views or not all(
                row.get("finite_logits") and math.isfinite(row.get("loss", math.inf))
                for row in summary["views"].values())):
        raise ValueError("Run the matching Batch-6 H800 first update before training project Volt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "data-root", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    for key in ("point-weights", "rgb-weights", "camera-root", "train-info", "val-info", "checkpoint"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--initialization", choices=("random", "stage1", "stage2"), required=True)
    parser.add_argument("--arm", choices=("point", "rgb"), required=True)
    parser.add_argument("--backbone-mode", choices=("frozen", "finetune"), default="frozen")
    parser.add_argument("--qualification", type=Path, help="Matching completed Batch-6 H800 first-update run")
    parser.add_argument("--eval-views", choices=("clean", "only_front", "none"), default="clean")
    parser.add_argument("--gpu", choices=("0", "1"), required=True)
    parser.add_argument("--run", action="store_true", help="Execute in the independent author CUDA environment")
    parser.add_argument("--smoke-frames", type=int, choices=(1, 6), help="Check one real AMP optimizer update")
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--after", type=Path, help="Require a previous authorized batch to reach terminal state")
    research_window.add_arguments(parser)
    args = parser.parse_args()
    args.preview = not args.run
    try:
        window = research_window.request(args)
    except ValueError as error:
        parser.error(str(error))
    if args.frame_index < 0 or (args.checkpoint and args.smoke_frames):
        parser.error("Use a nonnegative frame index and select either a first update or checkpoint evaluation")
    if args.run and not (window or args.after):
        parser.error("VINO execution requires --after or an authorized maintenance receipt")
    finetune = args.backbone_mode == "finetune"
    finetune_training = finetune and not (args.smoke_frames or args.checkpoint)
    if finetune and args.initialization == "random":
        parser.error("The project fine-tuning comparison uses matched published stage1 or stage2 initialization")
    if args.qualification and not finetune_training:
        parser.error("--qualification is for project fine-tuning training")
    if args.run and finetune_training and not args.qualification:
        parser.error("Project fine-tuning training requires a matching Batch-6 first update")
    source, out = args.source.resolve(), args.out.resolve()
    config = source / "configs/nuscenes/semseg-vino-lin.py"
    if not out.is_relative_to(Path("/home/jovyan/zzx/").resolve()):
        raise ValueError("VINO run must be inside the registered server workspace")
    assess = (args.camera_root, args.train_info, args.val_info)
    if args.initialization != "random":
        expected = f"vino_outdoor_{args.initialization}.pth"
        if args.point_weights is None or args.point_weights.name != expected:
            parser.error(f"Provide the registered {expected} checkpoint")
    elif args.point_weights:
        parser.error("The random-init arm requires no point checkpoint")
    if args.arm == "rgb" and (not args.rgb_weights or any(path is None for path in assess)):
        parser.error("RGB needs DINO weights and both camera manifests")
    if args.arm == "point" and args.rgb_weights:
        parser.error("Point arm uses the native LiDAR reader")
    inputs = (args.point_weights, args.rgb_weights, args.train_info, args.val_info, args.checkpoint)
    native_indexes = [args.data_root / "info" / f"nuscenes_infos_10sweeps_{split}.pkl"
                      for split in ("train", "val")]
    files = [path for path in (config, *inputs, *native_indexes) if path is not None]
    missing = [str(path) for path in files if not path.is_file() or not path.stat().st_size]
    roots = [args.data_root / "raw"]
    if args.camera_root:
        roots.append(args.camera_root / "raw")
    missing.extend(str(directory) for directory in roots if not directory.is_dir())
    pinned = git_state(source) == {"sha": SOURCE_COMMIT, "dirty": ""} if source.is_dir() else False
    expected = {}
    if args.point_weights:
        expected[args.point_weights] = OUTDOOR_WEIGHT_SHA256[args.initialization]
    if args.rgb_weights:
        expected[args.rgb_weights] = RGB_WEIGHT_SHA256
    if not args.run:
        print(json.dumps({"arm": args.arm, "initialization": args.initialization, "config": str(config),
                          "source_matches_pin": pinned, "missing": missing, "gpu": args.gpu,
                          "backbone_mode": args.backbone_mode, "qualification_required": finetune_training,
                          "batch_size": 6, "seed": 20261101, "epochs": 2,
                          "mode": "first_update" if args.smoke_frames else "evaluate" if args.checkpoint else "train",
                          "smoke_frames": args.smoke_frames, "eval_views": args.eval_views,
                          "expected_sha256": {str(path): digest for path, digest in expected.items()}}, indent=2))
        return
    if missing or not pinned or out.exists():
        raise ValueError(f"Use a pinned clean VINO checkout, available assets and a fresh run path. Missing: {missing}")

    hashes = {path: sha256(path) for path in files}
    for path, digest in expected.items():
        if hashes[path] != digest:
            raise ValueError(f"Weight SHA-256 differs from the pinned publication: {path.name}")

    probe_inputs = {"project_git": git_state(Path(__file__).resolve().parents[1]),
                    "author_commit": SOURCE_COMMIT, "arm": args.arm, "initialization": args.initialization,
                    "backbone_mode": args.backbone_mode, "seed": 20261101, "batch_size": 6, "epochs": 2,
                    "input_sha256": {str(path.resolve()): digest for path, digest in hashes.items()}}
    if finetune_training:
        qualification = args.qualification.resolve(strict=True)
        if not qualification.is_relative_to(Path("/home/jovyan/zzx/pointcloud/runs").resolve()):
            raise ValueError("Use a first-update receipt under the project runs directory")
        require_finetune_qualification(qualification, probe_inputs)
    if args.checkpoint:
        parent_receipt = args.checkpoint.resolve().parent.parent / "probe_inputs.json"
        if finetune or parent_receipt.is_file():
            parent_inputs = read_json(parent_receipt)
            for key in ("author_commit", "arm", "initialization", "backbone_mode"):
                expected_mode = "frozen" if key == "backbone_mode" else None
                if parent_inputs.get(key, expected_mode) != probe_inputs[key]:
                    raise ValueError(f"Checkpoint provenance differs in {key}")

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    sys.path.insert(0, str(source))
    import torch

    from pointcloud_lab.campaign import (controller_lock, gpu_idle, project_gpu_lock,
                                         validate_server_output, wait_for_prior)
    from pointcloud_lab.vino_fusion import configure_project_probe, register_adapters
    from pointcept.engines.defaults import default_setup
    from pointcept.engines.test import TESTERS
    from pointcept.engines.train import TRAINERS
    from pointcept.utils.config import Config

    with ExitStack() as locks:
        if args.after:
            prior = args.after.resolve(strict=True)
            validate_server_output(prior)
            if out.is_relative_to(prior) or prior.is_relative_to(out):
                raise ValueError("VINO and its prior batch must use independent output directories")
            out.mkdir(parents=True, exist_ok=False)
            wait_for_prior(prior, out)
        if window:
            proof, _ = locks.enter_context(research_window.admit(window, out, gpu=args.gpu if args.smoke_frames else None))
        else:
            locks.enter_context(project_gpu_lock(out))
            locks.enter_context(project_gpu_lock(out, diagnostic_gpu=args.gpu))
        if not gpu_idle(args.gpu):
            raise RuntimeError("Selected GPU is already in use")
        register_adapters()
        cfg = Config.fromfile(str(config))
        absolute = lambda path: path.resolve() if path is not None else None
        configure_project_probe(cfg, data_root=args.data_root.resolve(), output=out,
                                point_weights=absolute(args.point_weights), rgb_weights=absolute(args.rgb_weights),
                                camera_root=absolute(args.camera_root), train_info=absolute(args.train_info),
                                val_info=absolute(args.val_info), eval_views=args.eval_views,
                                checkpoint=absolute(args.checkpoint), freeze_backbone=not finetune)
        (out / "model").mkdir(parents=True, exist_ok=False)
        locks.enter_context(controller_lock(out))
        execution = locks.enter_context(research_window.record_execution(out, proof) if window else nullcontext({}))
        write_json(out / "probe_inputs.json", {
            **probe_inputs,
            "eval_views": args.eval_views, "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "physical_gpu": args.gpu,
            "qualification": str(args.qualification.resolve()) if args.qualification else None,
        })
        write_json(out / "status.json", {"status": "running", "started_at": timestamp()})
        try:
            cfg = default_setup(cfg)
            if args.smoke_frames:
                from scripts.vino_first_update import check_first_update

                result = check_first_update(cfg, out, args.frame_index, args.smoke_frames, args.arm == "rgb")
                write_json(out / "summary.json", result)
                print(json.dumps(result, indent=2))
            elif args.checkpoint:
                TESTERS.build(dict(type=cfg.test.type, cfg=cfg)).test()
            else:
                TRAINERS.build(dict(type=cfg.train.type, cfg=cfg)).train()
        except BaseException as error:
            write_json(out / "status.json", {"status": "failed", "ended_at": timestamp(), "error": str(error)})
            raise
        execution["status"] = "completed"
        write_json(out / "status.json", {"status": "completed", "ended_at": timestamp()})


if __name__ == "__main__":
    main()
