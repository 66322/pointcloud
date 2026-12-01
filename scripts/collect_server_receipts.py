#!/usr/bin/env python3
"""Collect small, read-only server receipts. Never runs Git or GPU work."""
import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
TERMINAL = {"completed", "reused", "failed", "blocked"}
ALLOWED = {
    "summary.json", "status.json", "runtime.json", "loader.json",
    "loader_resume.json", "first_step.json", "coverage.json",
    "confusions.json", "per_class.csv", "coverage_curve.csv",
    "fit.json", "evaluation.json", "memory_protocol.json", "model_audit.json",
    "experiment.json", "protocol.json", "provenance.json",
}
SUBDIRS = ("result", "calibration")
MAX_BYTES = 2_000_000
FIELDS = ("id", "kind", "phase", "method", "het_model", "condition",
          "camera_count", "status", "groups", "dependencies", "started_at",
          "ended_at", "exit_code", "error", "resources")
SECRET = re.compile(r"password|passwd|secret|credential|api[_-]?key|access[_-]?token|auth[_-]?token|private[_-]?key|authorization", re.I)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scrub(value):
    # Best-effort redaction is not a substitute for review before public upload.
    if isinstance(value, dict):
        return {str(scrub(k)): "[REDACTED]" if SECRET.search(str(k)) else scrub(v)
                for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    if isinstance(value, str):
        value = value.replace("/home/jovyan/zzx/", "<project_root>/")
        value = re.sub(r"(?:gh[pousr]_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+)",
                       "[REDACTED]", value)
        value = re.sub(r"(https?://)[^/\s@]+:[^/\s@]+@", r"\1[REDACTED]@", value)
        return value
    return value


def encode(value):
    return json.dumps(scrub(value), ensure_ascii=False, indent=2, sort_keys=True,
                      allow_nan=False) + "\n"


def safe_name(name):
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", name):
        raise ValueError(f"Unsafe identifier: {name!r}")
    return name


def inside_regular(path, base):
    return path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(base)


def read_artifact(path, base):
    if not inside_regular(path, base):
        return None, "missing or unsafe path"
    if path.stat().st_size > MAX_BYTES:
        return None, f"over {MAX_BYTES} bytes; review separately"
    try:
        if path.suffix == ".json":
            value = read_json(path)
        else:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                value = list(csv.DictReader(stream))
        encode(value)
        return value, None
    except (OSError, ValueError) as exc:
        return None, str(exc)


def collect(run, inbox, now=None):
    run = Path(run).resolve(strict=True)
    inbox = Path(inbox).resolve(strict=True)
    if inbox.is_relative_to(run) or run.is_relative_to(inbox):
        raise ValueError("Use a separate synchronization checkout")
    run_id = safe_name(run.name)
    qpath = run / "queue.json"
    if not inside_regular(qpath, run):
        raise ValueError("Missing or unsafe queue.json")
    initial = qpath.read_bytes()
    queue = json.loads(initial)
    jobs = queue["jobs"]
    keys = [safe_name(j["id"]) for j in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate job IDs")

    now = now or datetime.now(timezone.utc)
    stamp = now.astimezone(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
    parent = inbox / run_id
    if parent.resolve() != parent or parent.is_symlink():
        raise ValueError("Unsafe run receipt directory")
    previous = {}
    if parent.is_dir():
        for folder in sorted(parent.iterdir(), reverse=True):
            if folder.is_symlink() or not folder.is_dir():
                continue
            old = folder / "jobs"
            if old.is_dir() and not old.is_symlink():
                for path in old.glob("*.json"):
                    if inside_regular(path, parent):
                        previous.setdefault(path.name, path)
    dest = parent / stamp
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "jobs").mkdir()
    evidence = {}
    new = 0
    for job in jobs:
        if job["status"] not in TERMINAL:
            continue
        key = job["id"]
        item = {k: job.get(k) for k in FIELDS}
        item.update({"run_id": run_id, "artifacts": {}, "omitted": {}})
        output = Path(job.get("output") or run / "jobs" / key)
        if not output.is_absolute():
            # Legacy relative output paths are not guessed.
            item["omitted"]["output"] = "relative path; review frozen queue"
        else:
            directory = output.resolve()
            local = directory == run / "jobs" / key and not output.is_symlink()
            if not local:
                item["omitted"]["output"] = "nonlocal or reused output; review via formal export"
            else:
                for base in (directory, *(directory / name for name in SUBDIRS)):
                    if not base.is_dir() or base.is_symlink():
                        continue
                    for name in sorted(ALLOWED):
                        path = base / name
                        if not path.exists():
                            continue
                        rel = path.relative_to(directory).as_posix()
                        value, error = read_artifact(path, directory)
                        if error:
                            item["omitted"][rel] = error
                        else:
                            item["artifacts"][rel] = value
        filename = key + ".json"
        content = encode(item)
        prior = previous.get(filename)
        if prior is not None and prior.read_text(encoding="utf-8") == content:
            evidence[key] = prior.relative_to(inbox).as_posix()
        else:
            out = dest / "jobs" / filename
            out.write_text(content, encoding="utf-8")
            evidence[key] = out.relative_to(inbox).as_posix()
            new += 1

    for name in ("comparison.csv",):
        path = run / name
        if inside_regular(path, run) and path.stat().st_size <= MAX_BYTES:
            (dest / name).write_text(scrub(path.read_text(encoding="utf-8")), encoding="utf-8")
    snapshot, snapshot_error = read_artifact(run / "code/snapshot.json", run)
    counts = dict(Counter(j["status"] for j in jobs))
    progress = {
        "schema": "server_receipt_v1", "run_id": run_id,
        "observed_at": now.isoformat(), "queue_updated_at": queue.get("updated_at"),
        "total_jobs": len(jobs), "status_counts": counts,
        "by_kind": {k: dict(Counter(j["status"] for j in jobs if j["kind"] == k))
                    for k in sorted({j["kind"] for j in jobs})},
        "jobs": [{k: j.get(k) for k in ("id", "kind", "phase", "method", "condition",
                                       "status", "dependencies")} for j in jobs],
        "terminal_evidence": evidence, "new_or_changed_terminal_receipts": new,
        "source_snapshot": snapshot, "source_snapshot_missing_reason": snapshot_error,
        "queue_unchanged_during_read": qpath.read_bytes() == initial,
        "note": "Lightweight server observation, not a formal full-run export. Review before publishing.",
    }
    (dest / "progress.json").write_text(encode(progress), encoding="utf-8")
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    dest = collect(args.run, ROOT / "records/server_uploads")
    # stdout is exactly one repo-relative path, for shell command substitution.
    print(dest.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
