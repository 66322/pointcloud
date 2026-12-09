"""Read-only inventory of frozen dependencies and configured dataset entry points."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from .common import read_json


PINS = {
    "anchorup_repo": "8e899109dab1d6f09577b9c81923a34eac4633f2",
    "litept_repo": "436d04801c8151faebe66a1b2d368a9711e7e6aa",
    "dinov2_repo": "7764ea0f912e53c92e82eb78a2a1631e92725fc8",
    "dinov3_repo": "6876159a11b4df116f30f667f8c9888617df0751",
    "pointcept_ptv3_repo": "4e277e6802eb3a6299fd71f707394d918b96f5fc",
    "anyup_repo": "351807a9c4287368732cc247f26c7c81c9139af4",
    "freqfusion_repo": "3fb0c70637a3c194fb74294d3ce4681958b26241",
    "rein_repo": "38b688ea7236b0aa58d1186dcaf37a240816bd81",
    "uplift_repo": "e58d213d79c125d5cceaa7af0fefb6a94677bf55",
    "jafar_repo": "25321a2def9b00d06a8a8794ca0a799dcfd18d86",
    "loftup_repo": "0751a9b3cf7d5d4d1be181abc6f44fe3f43c77d8",
}
FIELD = re.compile(r"\b[a-z][a-z0-9_]*_(?:repo|commit|weight|predictions|root)\b")
CORE = ("ditr_root", "expected_upstream_commit", "config", "weight", "hf_cache", "data_root", "info",
        "semantickitti_root", "semantickitti_color_root", "semanticstf_root",
        "anchorup_repo", "anchorup_commit", "anchorup_weight")
DITR_PIN = "f66d1dadb82e97ded7750567a043e4783305b01c"


def frozen_gaps(progress):
    groups = progress["frozen_selection"]["pending"]
    rows = {}
    for group, value in groups.items():
        methods = value if isinstance(value, dict) else {None: value}
        for method, reason in methods.items():
            keys = sorted(set(FIELD.findall(reason)))
            if keys:
                for key in keys:
                    rows.setdefault(key, []).append({"group": group, "method": method})
    return rows


def git(root, *args):
    return subprocess.run(["git", "--no-optional-locks", "-C", str(root), *args],
                          text=True, capture_output=True, timeout=10, check=True).stdout.strip()


def check(key, paths):
    value = paths.get(key)
    if not value:
        return {"status": "unset"}
    if key.endswith("_commit"):
        expected = DITR_PIN if key == "expected_upstream_commit" else PINS.get(key.removesuffix("_commit") + "_repo")
        valid = isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{40}", value))
        return {"status": "configured" if valid and (expected is None or value == expected) else "pin_mismatch",
                "configured_commit": value, "reviewed_commit": expected}
    if not isinstance(value, str):
        return {"status": "invalid_path_value"}
    path = Path(value)
    if not path.is_absolute():
        return {"status": "requires_absolute_path"}
    if key.endswith("_weight") or key in {"config", "weight", "info"}:
        return {"status": "file_present", "name": path.name, "bytes": path.stat().st_size} if (
            path.is_file() and path.stat().st_size > 0) else {"status": "missing_or_empty_file"}
    if not path.is_dir():
        return {"status": "missing_directory"}
    if key.endswith("_repo") or key == "ditr_root":
        pin = paths.get("expected_upstream_commit" if key == "ditr_root" else key.removesuffix("_repo") + "_commit")
        expected = DITR_PIN if key == "ditr_root" else PINS.get(key)
        try:
            if Path(git(path, "rev-parse", "--show-toplevel")).resolve() != path.resolve():
                return {"status": "not_git_worktree_root"}
            head = git(path, "rev-parse", "--verify", "HEAD")
            clean = not git(path, "status", "--porcelain")
        except (OSError, subprocess.SubprocessError):
            return {"status": "git_unavailable_or_invalid"}
        return {"status": "repo_checked" if clean and head == pin and (expected is None or pin == expected)
                else "repo_dirty_or_pin_mismatch", "head": head, "clean": clean, "reviewed_commit": expected}
    if key == "semanticstf_root":
        try:
            from pointcloud_lab.semanticstf import calibration, validation_tokens

            tokens = validation_tokens(path)
            calibration(path)
            first = tokens[0]
            required = (path / "val/velodyne" / f"{first}.bin", path / "val/labels" / f"{first}.label",
                        path / "val/images" / f"{first}.png")
            if not all(file.is_file() for file in required):
                return {"status": "val_layout_incomplete"}
        except ImportError:
            return {"status": "validation_dependencies_unavailable"}
        except (OSError, ValueError, KeyError, TypeError):
            return {"status": "val_manifest_or_calibration_invalid"}
        return {"status": "val_manifest_and_first_point_paths_checked", "validation_frames": len(tokens),
                "rgb_contents": "not decoded"}
    if key == "data_root":
        cameras = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK",
                   "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
        checked = {name: (path / name).is_dir() for name in
                   ("info", "raw/samples/LIDAR_TOP", "raw/lidarseg/v1.0-trainval",
                    *(f"raw/samples/{camera}" for camera in cameras))}
        for split in ("train", "val"):
            checked[f"{split}_info"] = (path / f"info/nuscenes_infos_10sweeps_{split}.pkl").is_file()
        return {"status": "layout_checked" if all(checked.values()) else "standard_paths_missing",
                "standard_paths": checked, "panoptic_trainval": (path / "raw/panoptic/v1.0-trainval").is_dir()}
    if key in {"semantickitti_root", "semantickitti_color_root"}:
        from pointcloud_lab.semantic_kitti import sequences

        try:
            sequence = sequences(path) / "08"
            expected = ("velodyne", "labels", "calib.txt") if key == "semantickitti_root" else ("image_2",)
            checked = {item: (sequence / item).exists() for item in expected}
        except (OSError, ValueError):
            return {"status": "sequences_directory_missing"}
        return {"status": "validation_layout_checked" if all(checked.values()) else "validation_layout_incomplete",
                "sequence_08": checked}
    if key.endswith("_predictions"):
        return {"status": "directory_present",
                "contains_prediction_files": next(path.glob("*_pred.npy"), None) is not None}
    return {"status": "directory_present"}


def dataset_samples(paths):
    from . import semantic_kitti as sk
    from . import semanticstf as stf

    report = {}
    for key, reader in (("semantickitti_root", sk), ("semanticstf_root", stf)):
        root = paths.get(key)
        if not root or not Path(root).is_absolute():
            report[key] = {"status": "requires_configured_absolute_root"}
            continue
        try:
            if reader is sk:
                scans = sk.sequences(root)
                scan = sk.Scan(scans / "08/velodyne/000000.bin")
                color = paths.get("semantickitti_color_root")
                if color and not Path(color).is_absolute():
                    raise ValueError("color root must be absolute")
                frame = sk.read_frame(scan, color_root=sk.sequences(color) if color else None)
            else:
                cameras, hw = stf.calibration(root)
                token = next(iter(stf.validation_tokens(root)))
                frame = stf.read_frame(root, token, cameras, hw)
            valid = frame["segment"] >= 0
            visible = frame["image_mask"].any(axis=1)
            report[key] = {"status": "one_validation_frame_decoded", "frame": frame["name"],
                           "points": len(valid), "valid_labels": int(valid.sum()),
                           "camera_count": int(frame["image"].shape[0]), "visible_points": int(visible.sum()),
                           "image_coverage": float(visible.mean())}
        except (OSError, KeyError, TypeError, ValueError) as error:
            report[key] = {"status": "sample_failed", "reason": str(error)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progress", type=Path, required=True, help="Existing GitHub server receipt JSON")
    parser.add_argument("--paths", type=Path, help="Optional local resource paths to check without writes")
    parser.add_argument("--candidate", action="append", default=[], metavar="KEY=VALUE",
                        help="Check a proposed path or commit without changing the registry")
    parser.add_argument("--sample-datasets", action="store_true",
                        help="Decode one labelled validation frame each for configured SK and STF")
    args = parser.parse_args()
    progress = read_json(args.progress)
    paths = read_json(args.paths) if args.paths else {}
    gaps = frozen_gaps(progress)
    for candidate in args.candidate:
        key, separator, value = candidate.partition("=")
        if not separator or not value or key not in {*CORE, *gaps, *PINS}:
            parser.error(f"invalid resource candidate: {candidate}")
        paths[key] = value
    result = {key: {"frozen_users": uses, "local": check(key, paths)} for key, uses in sorted(gaps.items())}
    unresolved = sorted(group for group in progress["frozen_selection"]["pending"]
                        if not any(use["group"] == group for rows in gaps.values() for use in rows))
    print(json.dumps({"decoded_dataset_samples": dataset_samples(paths) if args.sample_datasets else None,
                      "run_id": progress["run_id"], "observed_at": progress["observed_at"],
                      "scope": "receipt and local filesystem only; no CUDA, imports of external models or downloads",
                      "resources": result, "dataset_and_runtime": {key: check(key, paths) for key in CORE},
                      "pending_without_explicit_resource_fields": unresolved},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
