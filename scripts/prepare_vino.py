"""Preview a pinned VINO nuScenes downstream experiment without launching it."""
import argparse
import ast
import json
from pathlib import Path

from pointcloud_lab.common import git_state, sha256


SOURCE_COMMIT = "16c0c5cbb74bcd92ed11a07773e9b590deb2d4d2"
WEIGHT_REVISION = "cb9c7e6b88a0cd92640e05164194d589801d4db5"
OUTDOOR_WEIGHT_SHA256 = {
    "stage1": "1ae4b92954b42b8d22321032d24a1c7d90fbbe33f91d7129274ed12cfcdbbc84",
    "stage2": "5dd91840c260faa6eb52e47255229767d11fbcafc03de169742a3ae655b057a1",
}
RGB_WEIGHT_REVISION = "4610ca143709d58a633b6397a74412c2c3842454"
RGB_WEIGHT_SHA256 = "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081"
TRACKS = {"linear": ("semseg-vino-lin.py", 4, 5), "finetune": ("semseg-vino-ft.py", 16, 3)}


def preview(source, data_root, weights_dir, run_dir, python, gpu, stage, track, weight_sha256=None):
    source, data_root, weights_dir, run_dir, python = (
        Path(path).resolve() for path in (source, data_root, weights_dir, run_dir, python)
    )
    if gpu not in ("0", "1") or stage not in (1, 2):
        raise ValueError("VINO preview requires outdoor stage 1 or 2 and physical GPU 0 or 1")
    if not run_dir.is_relative_to(Path("/home/jovyan/zzx/").resolve()) or run_dir.exists():
        raise ValueError("Choose a fresh VINO output under /home/jovyan/zzx/")
    if git_state(source) != {"sha": SOURCE_COMMIT, "dirty": ""}:
        raise ValueError("VINO requires a clean checkout of the registered author commit")

    name, batch, epochs = TRACKS[track]
    config = source / "configs/nuscenes" / name
    checkpoints = weights_dir / f"vino_outdoor_stage{stage}.pth"
    indexes = [data_root / "info" / f"nuscenes_infos_10sweeps_{split}.pkl" for split in ("train", "val")]
    tree = ast.parse(config.read_text(encoding="utf-8"))
    settings = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in {"batch_size", "epoch"}}
    if settings != {"batch_size": batch, "epoch": epochs}:
        raise ValueError("VINO author's registered budget differs from the pinned config")

    missing = [str(path) for path in (python, checkpoints, *indexes) if not path.is_file() or not path.stat().st_size]
    for directory in ("samples/LIDAR_TOP", "lidarseg/v1.0-trainval", "panoptic/v1.0-trainval"):
        if not (data_root / "raw" / directory).is_dir():
            missing.append(str(data_root / "raw" / directory))
    expected_digest = OUTDOOR_WEIGHT_SHA256[f"stage{stage}"]
    if weight_sha256 is not None and weight_sha256.lower() != expected_digest:
        raise ValueError("Requested digest differs from the pinned VINO publication")
    digest = None
    if checkpoints.is_file() and checkpoints.stat().st_size:
        digest = sha256(checkpoints)
        if digest != expected_digest:
            raise ValueError("VINO outdoor checkpoint SHA-256 mismatch")
    overrides = [f"data.{split}.data_root={data_root}" for split in ("train", "val", "test")]
    args = [str(python), "-m", "tools.train", "--config-file", str(config),
            "--num-gpus", "1", "--num-machines", "1", "--dist-url", "auto", "--options",
            f"save_path={run_dir}", f"weight={checkpoints}", *overrides]
    return {
        "plan": "VINO outdoor nuScenes author config on one H800",
        "source_commit": SOURCE_COMMIT, "cwd": str(source), "argv": args if not missing else None,
        "environment": {"CUDA_VISIBLE_DEVICES": gpu}, "track": track,
        "batch_size": batch, "epochs": epochs, "weights_stage": stage, "weights": str(checkpoints),
        "weights_sha256": digest, "expected_weights_sha256": expected_digest,
        "weight_revision": WEIGHT_REVISION, "missing_assets": missing, "preflight": "filesystem_only",
        "required_runtime": {"python": "3.12", "torch": "2.8.0", "cuda": "12.6",
                             "operators": ["spconv", "flash-attn", "torch-scatter", "pointops"]},
        "pending": ["CUDA ABI and first frame", "strict pretrained restore", "original-point label and order check"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "data-root", "weights-dir", "run-dir", "python"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--gpu", choices=("0", "1"), required=True)
    parser.add_argument("--stage", choices=(1, 2), type=int, required=True)
    parser.add_argument("--track", choices=TRACKS, default="linear")
    parser.add_argument("--weight-sha256")
    args = parser.parse_args()
    print(json.dumps(preview(**vars(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
