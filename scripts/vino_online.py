"""Launch or preview a same-backbone VINO realtime-RGB comparison in the author runtime."""
import argparse
import json
import os
import sys
from pathlib import Path

from pointcloud_lab.common import git_state, sha256, write_json
from scripts.prepare_vino import SOURCE_COMMIT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "data-root", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    for key in ("point-weights", "rgb-weights", "camera-root", "train-info", "val-info", "checkpoint"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--initialization", choices=("random", "stage1", "stage2"), required=True)
    parser.add_argument("--arm", choices=("point", "rgb"), required=True)
    parser.add_argument("--eval-views", choices=("clean", "only_front", "none"), default="clean")
    parser.add_argument("--gpu", choices=("0", "1"), required=True)
    parser.add_argument("--run", action="store_true", help="Execute in the independent author CUDA environment")
    args = parser.parse_args()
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
    if not args.run:
        print(json.dumps({"arm": args.arm, "initialization": args.initialization, "config": str(config),
                          "source_matches_pin": pinned, "missing": missing, "gpu": args.gpu,
                          "batch_size": 6, "seed": 20261101, "epochs": 2,
                          "mode": "evaluate" if args.checkpoint else "train",
                          "eval_views": args.eval_views}, indent=2))
        return
    if missing or not pinned or out.exists():
        raise ValueError(f"Use a pinned clean VINO checkout, available assets and a fresh run path. Missing: {missing}")

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    sys.path.insert(0, str(source))
    import torch

    from pointcloud_lab.campaign import gpu_idle, project_gpu_lock
    from pointcloud_lab.vino_fusion import configure_project_probe, register_adapters
    from pointcept.engines.defaults import default_setup
    from pointcept.engines.test import TESTERS
    from pointcept.engines.train import TRAINERS
    from pointcept.utils.config import Config

    with project_gpu_lock(out):
        if not gpu_idle(args.gpu):
            raise RuntimeError("Selected GPU is already in use")
        register_adapters()
        cfg = Config.fromfile(str(config))
        absolute = lambda path: path.resolve() if path is not None else None
        configure_project_probe(cfg, data_root=args.data_root.resolve(), output=out,
                                point_weights=absolute(args.point_weights), rgb_weights=absolute(args.rgb_weights),
                                camera_root=absolute(args.camera_root), train_info=absolute(args.train_info),
                                val_info=absolute(args.val_info), eval_views=args.eval_views,
                                checkpoint=absolute(args.checkpoint))
        (out / "model").mkdir(parents=True, exist_ok=False)
        write_json(out / "probe_inputs.json", {
            "project_git": git_state(Path(__file__).resolve().parents[1]),
            "author_commit": SOURCE_COMMIT, "arm": args.arm, "initialization": args.initialization,
            "seed": cfg.seed, "batch_size": cfg.batch_size, "epochs": cfg.epoch,
            "eval_views": args.eval_views, "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "input_sha256": {str(path.resolve()): sha256(path) for path in files},
        })
        cfg = default_setup(cfg)
        (TESTERS.build(dict(type=cfg.test.type, cfg=cfg)).test() if args.checkpoint
         else TRAINERS.build(dict(type=cfg.train.type, cfg=cfg)).train())


if __name__ == "__main__":
    main()
