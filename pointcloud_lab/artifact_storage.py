"""Read-only storage observations for a registered experiment tree."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import shutil
import stat


GIB = 1024**3
COST_GIB = {"train_weights": 1.31, "train_resume": 1.66, "dense_evaluation": 1.8}
NUSCENES_VAL_POINTS = 208_978_400
WEIGHTS = {".pt", ".pth", ".ckpt", ".safetensors"}
PREDICTIONS = {".npy", ".npz", ".bin", ".label"}


def category(relative):
    parts = tuple(part.lower() for part in relative.parts)
    name, suffix = parts[-1], relative.suffix.lower()
    if name == "temporal_state.npz" or (suffix in WEIGHTS and (
            "resume" in name or ("pauses" in parts and "model" in parts))):
        return "resume_checkpoints"
    if "cache" in parts or "features" in parts or any(p.endswith(("_cache", "-cache")) for p in parts[:-1]):
        return "cache"
    if "submit" in parts and suffix in PREDICTIONS | {".txt"}:
        return "benchmark_submission"
    if suffix in PREDICTIONS and ("result" in parts or "predictions" in parts or name.endswith("_pred.npy")):
        return "point_predictions"
    if suffix in PREDICTIONS and "calibration" in parts:
        return "evaluation_arrays"
    if suffix in WEIGHTS:
        return "model_weights"
    if suffix in {".log", ".jsonl"} or name.startswith("events.out.tfevents."):
        return "logs"
    if suffix in {".json", ".csv", ".yaml", ".yml", ".md", ".txt"}:
        return "metrics_and_metadata"
    return "other"


def count_size(bucket, info):
    bucket["files"] += 1
    bucket["logical_bytes"] += info.st_size
    blocks = getattr(info, "st_blocks", None)
    if blocks is None:
        bucket["missing_allocations"] += 1
    else:
        bucket["allocated_bytes"] += blocks * 512


def display(bucket):
    return {"files": bucket["files"], "logical_bytes": bucket["logical_bytes"],
            "allocated_bytes": None if bucket["missing_allocations"] else bucket["allocated_bytes"]}


def disk_snapshot(root, jobs=(), *, warning_gib=20, details=None):
    """Count every regular file inode once and never descend into links or other filesystems."""
    root = Path(root).resolve(strict=True)
    top = root.stat()
    began = datetime.now(timezone.utc)
    totals, counts, errors = Counter(), defaultdict(Counter), Counter()
    evals, linked = defaultdict(lambda: defaultdict(Counter)), {}
    evaluation_ids = {job["id"] for job in jobs if job["kind"] in {"eval", "diag_eval", "gpu_diag"}}
    # fwalk uses open/fstat to prevent concurrent directory-to-symlink swaps on POSIX.
    fd_walk = getattr(os, "fwalk", None)
    onerror = lambda _error: errors.update(("walk_error",))
    if fd_walk:
        walk = fd_walk(root, topdown=True, onerror=onerror, follow_symlinks=False)
    else:
        walk = ((*entry, None) for entry in os.walk(root, onerror=onerror, followlinks=False))
    aliases, entries, directory_blocks = 0, 0, 0 if hasattr(top, "st_blocks") else None
    for directory, folders, names, fd in walk:
        here = Path(directory)
        if fd is None and here.resolve() != here:
            folders[:] = []
            errors["unsafe_directory"] += 1
            continue
        try:
            current = os.fstat(fd) if fd is not None else here.lstat()
        except OSError:
            folders[:] = []
            errors["stat_error"] += 1
            continue
        if not stat.S_ISDIR(current.st_mode):
            folders[:] = []
            errors["unsafe_directory"] += 1
            continue
        if current.st_dev != top.st_dev:
            folders[:] = []
            errors["other_filesystem"] += 1
            continue
        if directory_blocks is not None:
            directory_blocks += current.st_blocks * 512
        folders.sort()
        names.sort()
        for name in [*folders, *names]:
            path = here / name
            try:
                info = os.stat(name, dir_fd=fd, follow_symlinks=False) if fd is not None else path.lstat()
            except OSError:
                errors["stat_error"] += 1
                if name in folders:
                    folders.remove(name)
                continue
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                errors["links_skipped"] += 1
                if name in folders:
                    folders.remove(name)
                continue
            if stat.S_ISDIR(info.st_mode):
                if info.st_dev != top.st_dev:
                    if name in folders:
                        folders.remove(name)
                    errors["other_filesystem"] += 1
                continue
            if info.st_dev != top.st_dev:
                errors["other_filesystem"] += 1
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            entries += 1
            relative = path.relative_to(root)
            inode = (info.st_dev, info.st_ino)
            if info.st_nlink > 1:
                if inode in linked:
                    aliases += 1
                    if details is not None:
                        details["same_inode_aliases"].append([linked[inode], relative.as_posix()])
                    continue
                linked[inode] = relative.as_posix() if details is not None else True
            if details is not None:
                if info.st_size >= 64 * 1024**2:
                    details["large"].append({"file": relative.as_posix(), "bytes": info.st_size})
                if relative.suffix in {".tmp", ".partial"}:
                    details["temporary"].append(relative.as_posix())
            kind = category(relative)
            count_size(totals, info)
            count_size(counts[kind], info)
            if len(relative.parts) > 2 and relative.parts[0] == "jobs" and relative.parts[1] in evaluation_ids:
                count_size(evals[relative.parts[1]][kind], info)
    after = root.stat()
    disk = shutil.disk_usage(root)
    total = display(totals)
    allocated = total["allocated_bytes"]
    estimate = forecast(jobs)
    minimum = warning_gib * GIB
    return {
        "schema": 1, "started_at": began.isoformat(), "ended_at": datetime.now(timezone.utc).isoformat(),
        "scope": hashlib.sha256(f"{root}:{top.st_dev}:{top.st_ino}".encode()).hexdigest(),
        "eligible_for_delta": bool(allocated is not None and directory_blocks is not None
                                   and (top.st_dev, top.st_ino) == (after.st_dev, after.st_ino)
                                   and not (errors["walk_error"] or errors["stat_error"] or errors["unsafe_directory"])),
        "unique_regular_files": total, "regular_file_entries": entries, "hardlink_aliases_excluded": aliases,
        "directory_allocated_bytes": directory_blocks,
        "tree_allocated_bytes": allocated + directory_blocks if allocated is not None and directory_blocks is not None else None,
        "categories": {name: display(value) for name, value in sorted(counts.items())},
        "evaluation_outputs": {key: {name: display(value) for name, value in value.items()}
                               for key, value in sorted(evals.items())},
        "skips": dict(errors), "filesystem": {"total_bytes": disk.total, "free_bytes": disk.free,
            "warning_below_bytes": int(minimum),
            "warning": disk.free < minimum or disk.free - estimate["known_estimated_bytes"] < minimum},
        "forecast": estimate,
    }


def forecast(jobs):
    pending, uncertain = Counter(), Counter()
    for job in jobs:
        if job["status"] not in {"pending", "running", "paused"}:
            continue
        kind = job["kind"]
        if kind == "train":
            pending["train_weights"] += 1
            if job.get("checkpoint_layout") == "split":
                pending["train_resume"] += 1
            else:
                uncertain["combined_training_checkpoint"] += 1
        elif job.get("archive_paired_predictions"):
            pending["paired_uint8_cache"] += 1
        elif (kind == "eval" and not job.get("metrics_only")) or job.get("diagnostic") == "pretrained_eval":
            pending["dense_evaluation"] += 1
        else:
            uncertain[kind] += 1
    estimate = sum(cost * pending[key] for key, cost in COST_GIB.items())
    return {"model": "user-observed rounded GiB and a paired prediction payload estimate", "unit_gib": COST_GIB,
            "paired_payload_bytes_per_full_nuscenes_validation": NUSCENES_VAL_POINTS,
            "modelled_artifacts": dict(pending), "unpriced_jobs": dict(uncertain),
            "known_estimated_bytes": int(estimate * GIB) + pending["paired_uint8_cache"] * NUSCENES_VAL_POINTS,
            "scope_note": "Gross per unfinished job, assuming full nuScenes val for paired caches. Excludes unpriced jobs, temp peaks, headers and retention."}


def disk_delta(previous, current):
    if (not all(row.get("schema") == 1 and row.get("eligible_for_delta") for row in (previous, current))
            or previous.get("scope") != current.get("scope")
            or previous["ended_at"] > current["started_at"]):
        return None
    return {"previous_ended_at": previous["ended_at"], "current_ended_at": current["ended_at"],
            "allocated_bytes": current["tree_allocated_bytes"] - previous["tree_allocated_bytes"],
            "logical_bytes": current["unique_regular_files"]["logical_bytes"] - previous["unique_regular_files"]["logical_bytes"]}
