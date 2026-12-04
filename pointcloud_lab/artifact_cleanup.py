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
TRAIN_FILES = {"weights": "model_last.pth", "resume": "model_resume.pth"}


def protected_weights(job):
    from .phase4_methods import DIRECT_CONTROLS

    return (job.get("protected_weight") or job.get("method") in
            {"control", "b8_cross_ptv3_dinov2", *DIRECT_CONTROLS.values()})


def validate_training_review(review, jobs):
    if not isinstance(review, dict) or set(review) != {"schema", "training"} or review["schema"] != 1:
        raise ValueError("A training artifact review requires schema=1 and a training map")
    train = {job["id"]: job for job in jobs if job.get("kind") == "train"}
    if not isinstance(review["training"], dict):
        raise ValueError("Review training must be a map keyed by the registered training job ID")
    for identifier, decision in review["training"].items():
        if identifier not in train:
            raise ValueError(f"Unknown training job in artifact review: {identifier}")
        if not isinstance(decision, dict) or set(decision) - {"weights", "resume", "reason", "future_dependencies"}:
            raise ValueError(f"Invalid artifact disposition fields for {identifier}")
        refs = decision.get("future_dependencies", [])
        if (not isinstance(refs, list) or any(not isinstance(ref, str) or not ref.strip() for ref in refs)
                or not isinstance(decision.get("reason"), str) or not decision["reason"].strip()
                or not any(kind in decision for kind in TRAIN_FILES)
                or any(decision[k] not in {"A", "B", "C", "D"} for k in TRAIN_FILES if k in decision)):
            raise ValueError(f"Review needs an evidence-based reason and class for {identifier}")
        if decision.get("weights") == "D" and protected_weights(train[identifier]):
            raise ValueError(f"Protected baseline or direct control: {identifier}")
    return review


def child(root, relative):
    name = Path(relative)
    if name.is_absolute() or not name.parts or ".." in name.parts:
        raise ValueError(f"Expected a path relative to the registered run: {relative}")
    full = root / name
    if full.resolve() != full or full.is_symlink():
        raise ValueError(f"Artifact path traverses a link: {relative}")
    return full


def inventory(root):
    from .artifact_storage import disk_snapshot

    details = {"large": [], "temporary": [], "same_inode_aliases": []}
    snapshot = disk_snapshot(root, details=details)
    return {**snapshot["unique_regular_files"], **details, "disk_snapshot": snapshot}


def preview_resume_retention(root, runs):
    """Preview current and paused checkpoints without writing a policy or acquiring a lock."""
    root, runs = Path(root).resolve(), Path(runs).resolve()
    queue_path = child(root, "queue.json")
    before = queue_path.read_bytes()
    jobs = json.loads(before)["jobs"]
    evidence = child(root, "evidence")
    status = read_json(child(root, "status.json"))
    terminal = (status["status"] in TERMINAL | {"completed_with_failures"}
                and all(job["status"] in TERMINAL for job in jobs))
    controller = optional_json(child(root, "controller.json"))
    if terminal and controller and process_alive(controller["pid"], root):
        terminal = False
    references, unreadable = registered_references(runs, root)
    policy_path = child(root, "retention_review.json")
    decisions = validate_training_review(optional_json(policy_path) or {"schema": 1, "training": {}}, jobs)
    _, training = training_dispositions(root, jobs, evidence, decisions["training"], references, unreadable)
    reviews = []
    for job in jobs:
        if job.get("kind") != "train":
            continue
        state = training[job["id"]]
        resume = state.get("artifacts", {}).get("resume")
        paths = [(resume["file"], resume["state"] == "candidate", resume["reason"])] if resume else []
        for pause in job.get("performance_pauses", ()):
            paused = pause.get("archived_output")
            if not paused or not Path(paused).is_relative_to(root):
                continue
            archive = Path(paused).relative_to(root)
            if archive.parts != ("resources", "pauses", pause.get("pause_id"), "outputs", job["id"]):
                continue
            # Historical optimizer state requires its own documented disposition. Final
            # weights in an unsplit archive can also contain the only loadable model.
            paths.append(((archive / "model" / TRAIN_FILES["resume"]).as_posix(), False,
                          "historical pause: review recovery and archive dependencies explicitly"))
            paths.append(((archive / "model" / TRAIN_FILES["weights"]).as_posix(), False,
                          "historical pause: may hold recovery state or its only loadable weights"))
        for relative, eligible, reason in paths:
            try:
                file = child(root, relative)
            except ValueError:
                reviews.append({"job": job["id"], "file": relative, "candidate": False, "reason": "linked path"})
                continue
            if not file.is_file():
                continue
            info = file.stat()
            if info.st_nlink > 1 or unreadable or any(
                    file == ref or ref in file.parents for ref in references):
                eligible, reason = False, "shared inode, registered consumer or unreadable registry"
            reviews.append({"job": job["id"], "file": relative, "logical_bytes": info.st_size,
                            "allocated_bytes": info.st_blocks * 512 if hasattr(info, "st_blocks") else None,
                            "candidate": terminal and eligible, "reason": reason})
    stable = queue_path.read_bytes() == before and read_json(child(root, "status.json")) == status
    if not stable:
        for review in reviews:
            review["candidate"] = False
    return {"preview_only": True, "terminal_run": terminal, "queue_unchanged": stable,
            "run_protection": "active or unfinished run" if not terminal else None, "checkpoints": reviews,
            "unreadable_registry_count": len(unreadable)}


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
    training = {job["id"]: job for job in queue["jobs"] if job.get("kind") == "train"}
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
        parts = file.relative_to(root).parts
        training_path = (len(parts) == 4 and parts[0] == "jobs" and parts[2] == "model"
                         and parts[3] in TRAIN_FILES.values())
        if training_path:
            job = training.get(parts[1])
            if not job or not archived_training(root, record, job, queue["jobs"]):
                continue
            if protected_weights(job) and file.name == TRAIN_FILES["weights"]:
                continue
        elif artifact.get("training"):
            continue
        info = file.stat()
        if info.st_nlink > 1 or any(file == ref or ref in file.parents for ref in shared):
            continue
        result.append({**artifact, "bytes": info.st_size, "mtime_ns": info.st_mtime_ns,
                       "inode": info.st_ino})
    return result


def cleanup_receipts(root):
    """Read the committed state and per-file intent left by an interrupted cleanup."""
    root = Path(root)
    removed = set((optional_json(root / "artifact_state.json") or {}).get("removed", ()))
    journal = root / "artifact_cleanup.jsonl"
    if journal.is_file() and not journal.is_symlink():
        with journal.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                    if item["action"] in {"planned", "removed"} and not child(root, item["file"]).exists():
                        removed.add(item["file"])
                except (ValueError, KeyError, TypeError):
                    continue
    return removed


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
                 "reclaimed_bytes": getattr(current, "st_blocks", 0) * 512 if current.st_nlink == 1 and hasattr(current, "st_blocks")
                 else current.st_size if current.st_nlink == 1 else 0,
                 "dependency_review": "complete"}
        # Persist the intent before removing any individual file.
        with log.open("a", encoding="utf-8", buffering=1) as stream:
            stream.write(json.dumps(dict(event, action="planned", reclaimed_bytes=0), ensure_ascii=False) + "\n")
            file.unlink()
            stream.write(json.dumps(dict(event, action="removed"), ensure_ascii=False) + "\n")
        item["reclaimed_bytes"] = event["reclaimed_bytes"]
    if selected:
        state = child(root, "artifact_state.json")
        child(root, "artifact_state.json.tmp")
        previous = optional_json(state) or {"removed": []}
        removed = sorted(set(previous["removed"]) | {item["file"] for item in selected})
        weights = any(Path(name).suffix in DISPOSABLE["checkpoint"] for name in removed)
        atomic_json(state, {
            "experiment_status": read_json(root / "status.json")["status"],
            "retention": "weights_partly_or_fully_cleaned" if weights else "temporary_artifacts_cleaned",
            "removed": removed, "updated_at": timestamp(),
            "reclaimed_bytes": previous.get("reclaimed_bytes", 0) + sum(x["reclaimed_bytes"] for x in selected)})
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
            files = [sibling / name for name in ("queue.json", "paths.json", "provenance.json", "retention_review.json")]
            if not any(path.exists() for path in files):
                # A nested campaign group can contain other registered runs.
                if not (sibling / "status.json").exists():
                    parents.append(sibling)
                continue
            for path in files:
                if path.is_file():
                    try:
                        payload = read_json(path)
                        visit(payload, path)
                        if path.name == "queue.json" and isinstance(payload, dict):
                            for job in payload.get("jobs", ()):
                                job_path = Path(job["output"])
                                if job_path.parent == sibling / "jobs" and job_path.resolve() == job_path:
                                    provenance = job_path / "provenance.json"
                                    if provenance.is_file():
                                        visit(read_json(provenance), provenance)
                    except (ValueError, OSError, KeyError, TypeError):
                        unreadable.append(str(path))
    return path_refs, sorted(set(unreadable))


def archived_training(root, record, train, jobs):
    if train["kind"] != "train" or train["status"] != "completed":
        return False
    evaluations = [job for job in jobs if job.get("train_job") == train["id"]]
    if not evaluations or any(job["status"] != "completed" for job in evaluations):
        return False
    consumers = [job for job in jobs if train["id"] in job["dependencies"]]
    if any(job["status"] != "completed" for job in consumers):
        return False
    for job in [train, *evaluations, *[j for j in consumers if j not in evaluations]]:
        here = Path(job["output"])
        receipt = record / "jobs" / job["id"]
        if here != root / "jobs" / job["id"] or here.resolve() != here:
            return False
        live = optional_json(here / "summary.json")
        status = optional_json(receipt / "status.json")
        if (not status or status.get("status") != "completed" or not live
                or live != optional_json(receipt / "summary.json")):
            return False
        if job["kind"] == "eval" and not {"miou_pct", "macc_pct", "oa_pct"} <= live.keys():
            return False
    return True


def training_dispositions(root, jobs, record, review, refs, unreadable):
    """Classify only registered training paths with evidenced finished consumers."""
    artifacts, states = [], {}
    for job in jobs:
        if job.get("kind") != "train":
            continue
        identifier = job["id"]
        here = Path(job["output"])
        if here != root / "jobs" / identifier or here.resolve() != here:
            states[identifier] = {"state": "reused", "source": str(here)}
            continue
        decision = review.get(identifier, {})
        completed = archived_training(root, record, job, jobs)
        dependencies = decision.get("future_dependencies", [])
        parts = {}
        for kind, filename in TRAIN_FILES.items():
            file = here / "model" / filename
            rel = file.relative_to(root).as_posix()
            resume_only = kind == "resume" and job.get("checkpoint_layout") == "split"
            if kind == "resume" and not resume_only:
                continue
            predeclared = job.get("discard_weight_reason") if kind == "weights" else None
            is_protected = kind == "weights" and protected_weights(job)
            default_class = ("B" if job.get("retain_optimizer") else "D") if resume_only else (
                "A" if is_protected else "D" if predeclared else "C")
            level = decision.get(kind, default_class)
            reason = decision.get("reason", predeclared or "evaluation weights retained for review")
            if resume_only and kind not in decision:
                reason = ("preserve restart state for a full backbone retraining" if level == "B" else
                          "completed evaluation has separate loadable weights; optimizer state has no registered future use")
            if level == "D":
                if not completed:
                    level, reason = "C", "training, required evaluation or archived evidence is incomplete"
                elif not (here / "model" / TRAIN_FILES["weights"]).is_file() and file.exists():
                    level, reason = "B", "loadable terminal model weights are missing"
                elif dependencies or unreadable or any(file == ref or ref in file.parents for ref in refs):
                    level, reason = "B", "future, shared or unreadable references"
                elif file.exists() and (file.resolve() != file or file.is_symlink() or file.stat().st_nlink > 1):
                    level, reason = "B", "checkpoint path is shared or linked"
            parts[kind] = {"class": level, "file": rel, "reason": reason,
                           "state": "candidate" if level == "D" and file.is_file() else
                           "retained" if file.is_file() else "absent"}
            if file.is_file() and file.resolve() == file:
                artifacts.append({"file": rel, "class": level, "reason": reason,
                                  "experiment": identifier, "type": "checkpoint", "training": True})
        states[identifier] = {"artifacts": parts, "future_dependencies": dependencies}
    return artifacts, states


def automatic_policy(root, jobs, record, runs, review=None):
    """Promote completed and dependency-reviewed project artifacts to class D."""
    root, record, runs = Path(root).resolve(), Path(record), Path(runs).resolve()
    if root == runs or not root.is_relative_to(runs):
        raise ValueError("Automatic retention is limited to registered project outputs")
    paths, unreadable = registered_references(runs, root)
    if review is None:
        review_path = root / "retention_review.json"
        review = read_json(review_path) if review_path.exists() else {"schema": 1, "training": {}}
    review = validate_training_review(review, jobs)
    artifacts, training = training_dispositions(root, jobs, record, review["training"], paths, unreadable)
    keep = []
    for job in jobs:
        here = Path(job["output"])
        if here.parent != root / "jobs" or here.name != job["id"] or here.resolve() != here:
            continue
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
            "training": training, "default_class": "C"}


def finalize_queue(root, jobs, runs, *, evidence_only=False):
    from .export_record import export

    root = Path(root).resolve()
    evidence = child(root, "evidence")
    if not evidence.exists():
        with TemporaryDirectory(prefix=".evidence-", dir=root) as temp:
            snapshot = Path(temp) / "snapshot"
            export(root, snapshot)
            os.replace(snapshot, evidence)
    if evidence_only:
        return {"evidence": str(evidence), "removed": 0}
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
    removed_state = cleanup_receipts(root)
    for entry in policy["training"].values():
        for part in entry.get("artifacts", {}).values():
            if part["file"] in removed_state:
                part["state"] = "cleaned"
    atomic_json(child(root, "weight_retention.json"), policy["training"])
    manifest = read_json(evidence / "artifact_manifest.json")
    for name in ("retention_plan.json", "retention_review.json", "weight_retention.json",
                 "artifact_cleanup.jsonl", "artifact_state.json"):
        source = child(root, name)
        if source.is_file():
            target = child(evidence, name)
            shutil.copy2(source, target)
            manifest[name] = {"bytes": target.stat().st_size}
    atomic_json(evidence / "artifact_manifest.json", manifest)
    return {"record": str(evidence), "removed": len(removed),
            "removed_checkpoint_files": sum(item.get("training", False) for item in removed),
            "reclaimed_bytes": sum(item["reclaimed_bytes"] for item in removed),
            "retained_registered": len([item for item in policy["artifacts"] if item["class"] != "D"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--record", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--review", type=Path, help="Review specific training jobs in a terminal Phase 4 run")
    parser.add_argument("--disk-snapshot", action="store_true", help="Count actual allocation by artifact and evaluation")
    parser.add_argument("--resume-preview", action="store_true", help="Inspect current and historical resume files read-only")
    parser.add_argument("--apply", action="store_true", help="Default is inventory and dry-run")
    args = parser.parse_args()
    root = args.run.resolve()
    runs = SERVER_RUNS.resolve()
    if root == runs or not root.is_relative_to(runs):
        parser.error("Only registered output runs under /home/jovyan/zzx/pointcloud/runs are eligible")
    if args.disk_snapshot or args.resume_preview:
        if args.apply or args.review or args.policy or args.record:
            parser.error("Observation options cannot be combined with a cleanup policy")
        result = {}
        if args.disk_snapshot:
            from .artifact_storage import disk_snapshot

            jobs = read_json(child(root, "queue.json"))["jobs"]
            result["disk_snapshot"] = disk_snapshot(root, jobs)
        if args.resume_preview:
            result["resume_preview"] = preview_resume_retention(root, runs)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if args.review and args.policy:
        parser.error("Specify a training review or an individual-file policy")
    if (bool(args.record) != bool(args.policy) and not args.review) or (args.apply and not (args.policy or args.review)):
        parser.error("A cleanup plan needs both --record and --policy")
    if args.review:
        if not (root / "plan.json").is_file() or read_json(root / "plan.json").get("schema") != "phase4_suite_v1":
            parser.error("Training review applies only to a registered Phase 4 queue")
        queue = read_json(root / "queue.json")["jobs"]
        raw = validate_training_review(read_json(args.review), queue)
        record = child(root, "evidence")
        if args.apply:
            with controller_lock(root), project_gpu_lock(root):
                policy = automatic_policy(root, queue, record, runs, review=raw)
                plan_cleanup(root, record, policy)
                atomic_json(child(root, "retention_review.json"), raw)
                stats = finalize_queue(root, queue, runs)
        else:
            policy = automatic_policy(root, queue, record, runs, review=raw)
            candidates = plan_cleanup(root, record, policy)
            stats = {"training": policy["training"], "candidates": candidates,
                     "candidate_bytes": sum(item["bytes"] for item in candidates)}
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return
    stats = inventory(root)
    if args.policy:
        policy = read_json(args.policy)
        if args.apply:
            with controller_lock(root), project_gpu_lock(root):
                candidates = apply_cleanup(root, args.record, policy)
        else:
            candidates = plan_cleanup(root, args.record, policy)
        stats["cleanup"] = candidates
        stats["candidate_bytes"] = sum(item["bytes"] for item in candidates)
        if args.apply:
            stats["reclaimed_bytes"] = sum(item["reclaimed_bytes"] for item in candidates)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
