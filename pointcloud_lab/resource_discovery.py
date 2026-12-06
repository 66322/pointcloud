"""Find registered or likely project resources by metadata, without downloads or hashing."""
import argparse
from collections import defaultdict, deque
from itertools import islice
import json
import os
from pathlib import Path
import re

from .common import read_json
from .resource_audit import CORE, PINS, check
from .workspace_audit import contained, git, symlink

FAMILIES = {
    "LitePT": r"litept", "Volt": r"\bvolt\b|kadiryilmaz", "VINO": r"vino|adrkruse",
    "DINOv2": r"dinov2|dino[-_][a-z]14", "DINOv3": r"dinov3",
    "AnchorUp": r"anchorup", "FreqFusion": r"freqfusion", "AnyUp": r"anyup",
    "Rein": r"\brein\b|simple_reins", "JAFAR": r"jafar", "LoftUp": r"loftup",
    "UPLiFT": r"uplift", "Pointcept": r"pointtransformerv3|official_ptv3|pointcept_ptv3",
    "Sonata": r"sonata", "Concerto": r"concerto", "Utonia": r"utonia",
    "MixPT": r"mixpt", "PhasorPT": r"phasorpt", "DOS": r"observable.softmaps|\bdos\b",
    "nuScenes": r"nuscenes|lidarseg", "SemanticKITTI": r"semantic.?kitti|data_odometry",
    "SemanticSTF": r"semantic.?stf",
}
FAMILIES = {k: re.compile(v, flags=re.I) for k, v in FAMILIES.items()}
ROOTS = ("pointcloud/workspace/resources", "pointcloud/workspace/third_party",
         "pointcloud_data", "pointcloud_repro", "litept_repro", "pointcloud_ptv3_official",
         "pointcloud/external", "pointcloud/_weights", "pointcloud/data", "pointcloud")
CACHE_ENV = ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TORCH_HOME", "XDG_CACHE_HOME")
SKIP = {".git", "runs", "site-packages", "samples", "sweeps", "image_2", "velodyne",
        "blobs", "__pycache__", "workspace", "records"}
ARCHIVES = (".zip", ".tar", ".tar.gz", ".tgz", ".7z")
WEIGHTS = (".pt", ".pth", ".safetensors", ".ckpt", ".bin")


def found(path, relative):
    name = path.name.lower()
    named = symlink(path) or path.is_dir() or name.endswith((*ARCHIVES, *WEIGHTS))
    names = [key for key, pattern in FAMILIES.items() if named and pattern.search(relative)]
    if not symlink(path) and path.is_dir():
        if any((path / f).is_dir() for f in ("sequences", "dataset/sequences")):
            names.append("SemanticKITTI")
        if (path / "val/val.txt").is_file() and (path / "calib").is_dir():
            names.append("SemanticSTF")
        if (path / "raw/samples/LIDAR_TOP").is_dir() and (path / "info").is_dir():
            names.append("nuScenes")
    return set(names)


def scan(root, starts, max_entries, depth):
    hits = defaultdict(dict)
    coverage = []
    for base in starts:
        if not contained(base, root) or not base.is_dir():
            continue
        pending = deque([(base, 0)])
        visited = 0
        while pending and visited < max_entries:
            path, level = pending.popleft()
            visited += 1
            try:
                relative = path.relative_to(root).as_posix().lower()
                for family in found(path, relative):
                    if len(hits[family]) < 20 and str(path) not in hits[family]:
                        row = {"path": str(path), "symlink": symlink(path)}
                        if not symlink(path) and path.is_dir() and (path / ".git").exists():
                            row["head"] = git(path, "rev-parse", "--verify", "HEAD")
                        elif (not symlink(path) or contained(path, root)) and path.is_file():
                            row["bytes"] = path.stat().st_size
                        hits[family][str(path)] = row
                if not symlink(path) and path.is_dir() and level < depth:
                    with os.scandir(path) as entries:
                        pending.extend((Path(e.path), level + 1) for e in islice(entries, max_entries)
                                       if e.name not in SKIP)
            except OSError:
                continue
        coverage.append({"root": str(base), "entries_examined": visited, "budget_exhausted": bool(pending)})
    return hits, coverage


def report(root, registries, depth, max_entries):
    starts = [root / name for name in ROOTS]
    starts.extend(Path(value) for key in CACHE_ENV if (value := os.environ.get(key)) and Path(value).is_absolute())
    registered = {}
    for file in registries:
        if not contained(file, root) or not file.is_file():
            continue
        paths = read_json(file)
        for key, value in paths.items():
            if (key not in {*CORE, *PINS} and not key.endswith(("_root", "_repo", "_weight"))) or not value:
                continue
            if isinstance(value, str) and Path(value).is_absolute() and contained(Path(value), root):
                candidate = Path(value)
                registered.setdefault(key, {})[value] = {
                    "registry": str(file), "present": candidate.exists(),
                    "checked": check(key, paths) if key in {*CORE, *PINS} else None,
                }
                if candidate.is_dir():
                    starts.append(candidate)
    hits, coverage = scan(root, list(dict.fromkeys(starts)), max_entries, depth)
    return {"roots": coverage, "registered": registered,
            "models_and_datasets": {family: {"discovery": "candidate" if hits[family] else "not_seen_in_sample",
                                             "candidates": list(hits[family].values()),
                                             "sha256": "not_checked", "gpu_qualification": "not_checked"}
                                    for family in FAMILIES}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/jovyan/zzx"))
    parser.add_argument("--registry", type=Path, action="append", default=[])
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--entries", type=int, default=160)
    parser.add_argument("--json", action="store_true", help="Print detailed JSON; optionally redirect to workspace")
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir() or not 1 <= args.entries <= 1000 or not 0 <= args.depth <= 8:
        parser.error("Expected an existing root, 1–1000 entries per root and depth 0–8")
    project = root / "pointcloud"
    defaults = [project / suffix for suffix in ("runs/phase4_full_20261130_r01/paths.json",
                "workspace/recovery/20261206/configs/paths.local.json", "configs/paths.local.json")]
    result = report(root, [*defaults, *args.registry], args.depth, args.entries)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for family, row in result["models_and_datasets"].items():
            best = row["candidates"][:3]
            print(f"{family:<15} {row['discovery']:<20} " + " | ".join(item["path"] for item in best))
        print(f"{len(result['registered'])} registered fields; no asset hashes or GPU checks performed")


if __name__ == "__main__":
    main()
