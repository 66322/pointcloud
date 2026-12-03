"""Read a Phase 4 queue or progress receipt without interacting with its controller."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from pointcloud_lab.campaign import DONE, TERMINAL, dependency_state
from pointcloud_lab.common import read_json


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "records/analyses/phase4_invalid_visual_risk_20261203.md"
ENTRY = re.compile(r"^\| `([A-Za-z0-9_-]+)` \| (train|eval) \|", re.MULTILINE)


def risk_ids():
    rows = ENTRY.findall(REGISTRY.read_text(encoding="utf-8"))
    result = dict(rows)
    if len(result) != len(rows) or Counter(result.values()) != {"train": 28, "eval": 46}:
        raise ValueError("The registered 74-task risk table has changed")
    return result


def receipt_path(terminal, evidence, run_id, job_id):
    reference = evidence.get(job_id)
    if not reference:
        return None
    parts = Path(reference).parts
    if (len(parts) != 4 or parts[0] != run_id or parts[1] == ".."
            or parts[2:] != ("jobs", f"{job_id}.json")):
        raise ValueError(f"Invalid terminal receipt path for {job_id}")
    return terminal.parents[2].joinpath(*parts)


def availability(queue, job, receipt, *, progress):
    key = job["id"]
    output = Path(job.get("output") or queue.parent / "jobs" / key)
    paths = {}
    if not progress:
        paths.update(dispatch_log=Path(job.get("log") or queue.parent / "logs" / f"{key}.log"),
                     job_log=output / ("train.log" if job["kind"] == "train" else "test.log"),
                     status=output / "status.json", summary=output / "summary.json")
        if job["kind"] == "train":
            paths.update(evaluation_weights=output / "model/model_last.pth",
                         resume_weights=output / "model/model_resume.pth")
    if receipt is not None:
        paths["terminal_receipt"] = receipt
    return {label: {"path": str(path), "present": path.is_file()} for label, path in paths.items()}


def inspect(queue, *, receipt=None):
    queue = Path(queue).resolve(strict=True)
    before = queue.read_bytes()
    snapshot = json.loads(before)
    progress = snapshot.get("schema") in {"server_receipt_v1", "server_receipt_v2"}
    run_id = snapshot["run_id"] if progress else queue.parent.name
    jobs = snapshot["jobs"]
    by_id = {job["id"]: job for job in jobs}
    registry = risk_ids()
    if len(by_id) != len(jobs):
        raise ValueError("Duplicate queue job IDs")
    missing = registry.keys() - by_id.keys()
    if missing:
        raise ValueError(f"Queue is missing {len(missing)} registered risk tasks")
    selected = [job for job in jobs if job["id"] in registry]
    if any(job["kind"] != registry[job["id"]] for job in selected):
        raise ValueError("Queue task kind disagrees with the risk registry")
    if any((missing_deps := set(job["dependencies"]) - by_id.keys()) for job in selected):
        raise ValueError(f"Missing risk task dependencies: {sorted(missing_deps)}")
    statuses = TERMINAL | {"pending", "running", "paused"}
    unknown = {job["status"] for job in selected} - statuses
    if unknown:
        raise ValueError(f"Unrecognized queue statuses: {sorted(unknown)}")
    terminal = Path(receipt).resolve(strict=True) if receipt else queue if progress else None
    terminal_snapshot = read_json(terminal) if receipt else snapshot if progress else None
    if terminal_snapshot is not None and terminal_snapshot["run_id"] != run_id:
        raise ValueError("Queue and terminal receipts belong to different runs")
    evidence = terminal_snapshot.get("terminal_evidence", {}) if terminal_snapshot else {}
    completed = {}
    for job in selected:
        if job["status"] in DONE:
            path = receipt_path(terminal, evidence, run_id, job["id"])
            completed[job["id"]] = availability(queue, job, path, progress=progress)
            completed[job["id"]].setdefault(
                "terminal_receipt", {"path": None, "present": False if terminal else None})
    counts = Counter(job["status"] for job in selected)
    pending = [job for job in selected if job["status"] == "pending"]
    return {
        "run_id": run_id, "source": str(queue), "source_kind": "progress_receipt" if progress else "queue",
        "queue_updated_at": snapshot.get("queue_updated_at" if progress else "updated_at"),
        "queue_unchanged_during_inspection": before == queue.read_bytes(),
        "status_counts": {status: counts[status] for status in sorted(statuses)},
        "completed_or_reused": sum(counts[status] for status in DONE),
        "failed_or_blocked": counts["failed"] + counts["blocked"],
        "running_jobs": [{"id": job["id"], "gpu": job.get("gpu"), "visual_risk": job["id"] in registry}
                         for job in jobs if job["status"] == "running"],
        "pending_risk_tasks": [{"id": job["id"], "dependency_state": dependency_state(job, by_id),
                                "dependencies": job["dependencies"]} for job in pending],
        "completed_artifacts": completed,
        "terminal_receipt_source": str(terminal) if terminal else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True, help="Explicit queue.json or archived progress.json")
    parser.add_argument("--receipt", type=Path, help="Optional matching archived progress.json for terminal receipts")
    args = parser.parse_args()
    print(json.dumps(inspect(args.queue, receipt=args.receipt), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
