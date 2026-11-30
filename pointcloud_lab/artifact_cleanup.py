"""Inventory and remove explicitly disposable experiment files after evidence export."""
import argparse
import json
from pathlib import Path

from .campaign import DONE, TERMINAL, atomic_json, controller_lock, optional_json, process_alive, project_gpu_lock
from .common import read_json, timestamp

DISPOSABLE = {
    "checkpoint": {".pth", ".pt", ".ckpt"},
    "predictions": {".npy", ".npz", ".bin"},
    "temporary": {".tmp", ".partial"},
    "features": {".npy", ".npz", ".pth", ".pt"},
    "cache": {".npy", ".npz"},
}


def child(root, relative):
    name = Path(relative)
    if name.is_absolute() or not name.parts or ".." in name.parts:
        raise ValueError(f"Expected a path relative to the registered run: {relative}")
    full = root / name
    if full.resolve() != full or full.is_symlink():
        raise ValueError(f"Artifact path traverses a link: {relative}")
    return full


def inventory(root):
    root = Path(root).resolve()
    files, bytes_used, big, temporary, seen, aliases = 0, 0, [], [], {}, []
    for file in root.rglob("*"):
        if file.is_symlink() or not file.is_file() or file.resolve() != file:
            continue
        info = file.stat()
        relative = file.relative_to(root).as_posix()
        files += 1
        bytes_used += info.st_size
        if info.st_size >= 64 * 1024**2:
            big.append({"file": relative, "bytes": info.st_size})
        if file.suffix in DISPOSABLE["temporary"]:
            temporary.append(relative)
        inode = (info.st_dev, info.st_ino)
        if info.st_nlink > 1:
            if inode in seen:
                aliases.append([seen[inode], relative])
            seen[inode] = relative
    return {"files": files, "logical_bytes": bytes_used, "large": big, "temporary": temporary,
            "same_inode_aliases": aliases}


def plan_cleanup(root, record, policy):
    root, record = Path(root).resolve(), Path(record).resolve()
    if not root.is_dir() or not record.is_dir():
        raise ValueError("Run and archived evidence directories must exist")
    state = read_json(root / "status.json")
    if state["status"] not in TERMINAL | {"completed_with_failures"}:
        raise ValueError("Only terminal runs are eligible for cleanup")
    controller = optional_json(root / "controller.json")
    if controller and process_alive(controller["pid"], root):
        raise ValueError("An active run controller still owns the output")
    queue = optional_json(root / "queue.json") or {"jobs": []}
    if any(job["status"] not in TERMINAL for job in queue["jobs"]):
        raise ValueError("Run queue has unfinished jobs")
    if policy.get("schema") != 1 or policy.get("dependency_review") != "complete":
        raise ValueError("Cleanup requires a registered dependency review")
    keep = {child(root, name) for name in policy.get("keep", ())}
    cited = {child(root, name) for name in policy.get("dependencies", ())}
    evidence = read_json(record / "artifact_manifest.json")
    if not {"summary.json", "status.json"}.issubset(evidence):
        raise ValueError("Complete lightweight evidence must be exported before cleanup")
    if read_json(record / "status.json")["status"] != state["status"]:
        raise ValueError("Evidence status differs from the run")
    if read_json(record / "summary.json") != read_json(root / "summary.json"):
        raise ValueError("Evidence summary differs from the run")
    seen, result = set(), []
    for artifact in policy["artifacts"]:
        file = child(root, artifact["file"])
        if file in seen:
            raise ValueError(f"Duplicate cleanup declaration: {artifact['file']}")
        seen.add(file)
        if artifact["class"] != "D" or file in keep | cited:
            continue
        if artifact["type"] not in DISPOSABLE or file.suffix not in DISPOSABLE[artifact["type"]]:
            raise ValueError(f"Unapproved artifact type: {artifact['file']}")
        if not artifact.get("reason") or not artifact.get("experiment"):
            raise ValueError("Disposable artifacts need an experiment ID and a reason")
        if not file.exists():
            continue
        if not file.is_file():
            raise ValueError(f"Cleanup works on individual registered files: {artifact['file']}")
        if any(parent in file.parents for parent in keep | cited):
            continue
        info = file.stat()
        result.append({**artifact, "bytes": info.st_size, "mtime_ns": info.st_mtime_ns,
                       "inode": info.st_ino})
    return result


def apply_cleanup(root, record, policy):
    root = Path(root).resolve()
    selected = plan_cleanup(root, record, policy)
    log = child(root, "artifact_cleanup.jsonl")
    for item in selected:
        file = child(root, item["file"])
        current = file.stat()
        if (current.st_size, current.st_mtime_ns, current.st_ino) != (
                item["bytes"], item["mtime_ns"], item["inode"]):
            raise ValueError(f"Artifact changed since review: {item['file']}")
        event = {**item, "timestamp": timestamp(), "record": str(Path(record).resolve()),
                 "reclaimed_bytes": current.st_size if current.st_nlink == 1 else 0,
                 "dependency_review": "complete"}
        # Persist the intent before removing any individual file.
        with log.open("a", encoding="utf-8", buffering=1) as stream:
            stream.write(json.dumps(dict(event, action="planned"), ensure_ascii=False) + "\n")
            file.unlink()
            stream.write(json.dumps(dict(event, action="removed"), ensure_ascii=False) + "\n")
    if selected:
        state = child(root, "artifact_state.json")
        child(root, "artifact_state.json.tmp")
        previous = optional_json(state) or {"removed": []}
        removed = sorted(set(previous["removed"]) | {item["file"] for item in selected})
        weights = any(Path(name).suffix in DISPOSABLE["checkpoint"] for name in removed)
        atomic_json(state, {
            "experiment_status": read_json(root / "status.json")["status"],
            "retention": "weights_partly_or_fully_cleaned" if weights else "temporary_artifacts_cleaned",
            "removed": removed, "updated_at": timestamp()})
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--apply", action="store_true", help="Default is inventory and dry-run")
    args = parser.parse_args()
    root = args.run.resolve()
    runs = Path("/home/jovyan/zzx/pointcloud/runs").resolve()
    if root == runs or not root.is_relative_to(runs):
        parser.error("Only registered output runs under /home/jovyan/zzx/pointcloud/runs are eligible")
    if bool(args.record) != bool(args.policy) or (args.apply and not args.policy):
        parser.error("A cleanup plan needs both --record and --policy")
    stats = inventory(root)
    if args.policy:
        policy = read_json(args.policy)
        if args.apply:
            with controller_lock(root), project_gpu_lock(root):
                candidates = apply_cleanup(root, args.record, policy)
        else:
            candidates = plan_cleanup(root, args.record, policy)
        stats["cleanup"] = candidates
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
