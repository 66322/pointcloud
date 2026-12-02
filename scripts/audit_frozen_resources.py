"""Read-only inventory of missing resources named in one Phase 4 receipt."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from pointcloud_lab.common import read_json


PINS = {
    "litept_repo": "436d04801c8151faebe66a1b2d368a9711e7e6aa",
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
        expected = PINS.get(key.removesuffix("_commit") + "_repo")
        valid = isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{40}", value))
        return {"status": "configured" if valid and (expected is None or value == expected) else "pin_mismatch",
                "configured_commit": value, "reviewed_commit": expected}
    if not isinstance(value, str):
        return {"status": "invalid_path_value"}
    path = Path(value)
    if not path.is_absolute():
        return {"status": "requires_absolute_path"}
    if key.endswith("_weight"):
        return {"status": "file_present", "name": path.name, "bytes": path.stat().st_size} if (
            path.is_file() and path.stat().st_size > 0) else {"status": "missing_or_empty_file"}
    if not path.is_dir():
        return {"status": "missing_directory"}
    if key.endswith("_repo"):
        pin = paths.get(key.removesuffix("_repo") + "_commit")
        expected = PINS.get(key)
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
    return {"status": "directory_present", "contains_prediction_files": next(path.glob("*_pred.npy"), None) is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progress", type=Path, required=True, help="Existing GitHub server receipt JSON")
    parser.add_argument("--paths", type=Path, help="Optional local resource paths to check without writes")
    args = parser.parse_args()
    progress = read_json(args.progress)
    paths = read_json(args.paths) if args.paths else {}
    gaps = frozen_gaps(progress)
    result = {key: {"frozen_users": uses, "local": check(key, paths)} for key, uses in sorted(gaps.items())}
    unresolved = sorted(group for group in progress["frozen_selection"]["pending"]
                        if not any(use["group"] == group for rows in gaps.values() for use in rows))
    print(json.dumps({"run_id": progress["run_id"], "observed_at": progress["observed_at"],
                      "scope": "receipt and local filesystem only; no CUDA, imports of external models or downloads",
                      "resources": result, "pending_without_explicit_resource_fields": unresolved},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
