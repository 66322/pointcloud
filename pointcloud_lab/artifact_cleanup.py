"""Inventory and remove explicitly disposable experiment files after evidence export."""
import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .campaign import DONE, TERMINAL, atomic_json, controller_lock, optional_json, process_alive, project_gpu_lock
from .common import read_json, timestamp

DISPOSABLE = {
    "checkpoint": {".pth", ".pt", ".ckpt"},
    "predictions": {".npy", ".npz", ".bin"},
    "temporary": {".tmp", ".partial"},
    "features": {".npy", ".npz", ".pth", ".pt"},
    "cache": {".npy", ".npz"},
}
SERVER_RUNS = Path("/home/jovyan/zzx/pointcloud/runs")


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


def plan_cleanup(root, record, policy, *, controller_pid=None):
    root, record = Path(root).resolve(), Path(record).resolve()
    if not root.is_dir() or not record.is_dir():
        raise ValueError("Run and archived evidence directories must exist")
    state = read_json(root / "status.json")
    if state["status"] not in TERMINAL | {"completed_with_failures"}:
        raise ValueError("Only terminal runs are eligible for cleanup")
    controller = optional_json(root / "controller.json")
    if controller and controller["pid"] != controller_pid and process_alive(controller["pid"], root):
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
    registered_root = SERVER_RUNS.resolve()
    shared, unreadable = (registered_references(registered_root, root)
                          if root.is_relative_to(registered_root) else (set(), []))
    if unreadable:
        return []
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
        if info.st_nlink > 1 or any(file == ref or ref in file.parents for ref in shared):
            continue
        result.append({**artifact, "bytes": info.st_size, "mtime_ns": info.st_mtime_ns,
                       "inode": info.st_ino})
    return result


def apply_cleanup(root, record, policy, *, controller_pid=None):
    root = Path(root).resolve()
    selected = plan_cleanup(root, record, policy, controller_pid=controller_pid)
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


def registered_references(runs, root):
    """Read reference paths from sibling runs without entering their artifact trees."""
    path_refs, unreadable = set(), []

    def visit(value, parent):
        if isinstance(value, str) and Path(value).is_absolute():
            try:
                path = Path(value).resolve()
                if path.is_relative_to(root):
                    path_refs.add(path)
            except OSError:
                unreadable.append(str(parent))
        elif isinstance(value, dict):
            for entry in value.values():
                visit(entry, parent)
        elif isinstance(value, list):
            for entry in value:
                visit(entry, parent)

    parents = [runs]
    while parents:
        parent = parents.pop()
        for sibling in sorted(parent.iterdir()):
            if sibling.is_symlink() or not sibling.is_dir() or sibling == root:
                continue
            if sibling in root.parents:
                parents.append(sibling)
                continue
            files = [sibling / name for name in ("queue.json", "paths.json", "provenance.json", "retention_plan.json")]
            if not any(path.exists() for path in files):
                # A nested campaign group can contain other registered runs.
                if not (sibling / "status.json").exists():
                    parents.append(sibling)
                continue
            for path in files:
                if path.is_file():
                    try:
                        visit(read_json(path), path)
                    except (ValueError, OSError):
                        unreadable.append(str(path))
    return path_refs, sorted(set(unreadable))


def automatic_policy(root, jobs, record, runs):
    """Promote only consumed, documented diagnostic intermediates to class D."""
    root, record, runs = Path(root).resolve(), Path(record), Path(runs).resolve()
    if root == runs or not root.is_relative_to(runs):
        raise ValueError("Automatic retention is limited to registered project outputs")
    paths, unreadable = registered_references(runs, root)
    keep, artifacts = [], []
    for job in jobs:
        here = Path(job["output"])
        if here.parent != root / "jobs" or here.name != job["id"] or here.resolve() != here:
            continue
        if (here / "model").is_dir():
            keep.append((here / "model").relative_to(root).as_posix())
        if job.get("diagnostic") == "ordered_memory":
            checkpoint = here / "temporal_state.npz"
            if job["status"] != "completed" or not (record / "jobs" / job["id"] / "summary.json").is_file():
                if checkpoint.is_file():
                    keep.append(checkpoint.relative_to(root).as_posix())
                continue
        elif job.get("diagnostic") != "pretrained_eval" or job.get("disposable") is not True:
            continue
        consumers = [item for item in jobs if job["id"] in item["dependencies"]]
        temporal = job.get("diagnostic") == "ordered_memory"
        ready = (job["status"] == "completed" and (temporal or bool(consumers))
                 and all(item["status"] == "completed"
                         and (record / "jobs" / item["id"] / "summary.json").is_file() for item in consumers))
        patterns = ("temporal_state.npz",) if temporal else ("result/*_pred.npy", "calibration/*.npz")
        for pattern in patterns:
            for file in sorted(here.glob(pattern)):
                if file.is_symlink() or file.resolve() != file or not file.is_file():
                    continue
                linked = file.stat().st_nlink > 1 or any(file == p or p in file.parents for p in paths)
                disposable = ready and not unreadable and not linked
                reason = ("ordered run and state recovery complete" if disposable and temporal
                          else "registered diagnostic consumer evidence exported" if disposable
                          else "producer or consumer evidence missing" if not ready
                          else "registered references could not all be read" if unreadable
                          else "shared inode or registered external reference")
                artifacts.append({"file": file.relative_to(root).as_posix(), "class": "D" if disposable else "C",
                                  "type": "predictions", "experiment": job["id"], "reason": reason,
                                  "consumers": [item["id"] for item in consumers]})
    return {"schema": 1, "dependency_review": "complete", "artifacts": artifacts, "keep": sorted(keep),
            "shared_references": sorted(str(p) for p in paths), "unreadable_registries": unreadable,
            "default_class": "C", "note": "Unclassified files are retained, including weights and caches."}


def finalize_queue(root, jobs, runs):
    from .export_record import export

    root = Path(root).resolve()
    evidence = child(root, "evidence")
    if not evidence.exists():
        with TemporaryDirectory(prefix=".evidence-", dir=root) as temp:
            snapshot = Path(temp) / "snapshot"
            export(root, snapshot)
            os.replace(snapshot, evidence)
    policy_path = child(root, "retention_plan.json")
    policy = automatic_policy(root, jobs, evidence, runs)
    previous = optional_json(policy_path) or {"artifacts": []}
    current = {item["file"]: item for item in policy["artifacts"]}
    for item in previous["artifacts"]:
        if not child(root, item["file"]).exists():
            current.setdefault(item["file"], item)
    policy["artifacts"] = list(current.values())
    atomic_json(policy_path, policy)
    removed = apply_cleanup(root, evidence, policy, controller_pid=os.getpid())
    manifest = read_json(evidence / "artifact_manifest.json")
    for name in ("retention_plan.json", "artifact_cleanup.jsonl", "artifact_state.json"):
        source = child(root, name)
        if source.is_file():
            target = child(evidence, name)
            shutil.copy2(source, target)
            manifest[name] = {"bytes": target.stat().st_size}
    atomic_json(evidence / "artifact_manifest.json", manifest)
    return {"record": str(evidence), "removed": len(removed),
            "retained_registered": len([item for item in policy["artifacts"] if item["class"] != "D"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--apply", action="store_true", help="Default is inventory and dry-run")
    args = parser.parse_args()
    root = args.run.resolve()
    runs = SERVER_RUNS.resolve()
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
