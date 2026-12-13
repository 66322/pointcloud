#!/usr/bin/env python3
"""Collect bounded, read-only server receipts without running Git or training."""
import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TERMINAL = {"completed", "reused", "failed", "blocked"}
ALLOWED = {
    "summary.json", "status.json", "runtime.json", "loader.json",
    "loader_resume.json", "point_source.json", "first_step.json", "first_step_trace.json", "first_update_audit.json", "coverage.json",
    "confusions.json", "per_class.csv", "coverage_curve.csv",
    "fit.json", "evaluation.json", "memory_protocol.json", "model_audit.json",
    "experiment.json", "protocol.json", "provenance.json",
}
SUBDIRS = ("result", "calibration")
MAX_BYTES = 2_000_000
FIELDS = ("id", "kind", "phase", "method", "het_model", "condition",
          "camera_count", "status", "groups", "dependencies", "started_at",
          "ended_at", "exit_code", "resources")
SECRET = re.compile(r"password|passwd|secret|credential|api[_-]?key|access[_-]?token|auth[_-]?token|private[_-]?key|authorization", re.I)
SNAPSHOT_NAME = re.compile(r"\d{8}_\d{6}_\d{6}_UTC")
WINDOW_FIELDS = ("step", "epoch", "updates", "amp_skipped_steps", "wall_seconds", "data_wait_seconds",
                 "window_seconds_per_step", "window_data_wait_seconds_per_step",
                 "samples_per_second", "sampled_points_per_second", "profiled_steps",
                 "peak_allocated_bytes", "profile_h2d_ms_per_step", "profile_model_stream_ms_per_step")


def failure_reason(error):
    normalized = str(error or "").lower()
    for category, patterns in {
        "gpu_out_of_memory": ("cuda out of memory", "outofmemoryerror"),
        "host_memory_or_shm": ("bus error", "shared memory", "oom-kill", "memoryerror"),
        "checkpoint_mismatch": ("size mismatch", "missing key(s)", "unexpected key(s)"),
        "upstream_dependency": ("modulenotfounderror", "importerror", "undefined symbol"),
        "first_update_nonfinite": ("non-finite first training loss", "non-finite first training gradients",
                                   "first successful step has non-finite gradients"),
        "missing_input": ("filenotfounderror", "no such file", "missing input"),
        "dependency_failed": ("dependency", "prerequisite"),
        "interrupted": ("interrupt", "terminated", "sigterm"),
    }.items():
        if any(pattern in normalized for pattern in patterns):
            return category
    return "unclassified" if normalized else None


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scrub(value):
    # Best-effort redaction is not a substitute for review before public upload.
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            key = str(key)
            if key in {"error", "traceback", "stderr", "stdout", "command", "argv"}:
                continue
            if key == "dirty" and isinstance(child, str):
                result[key] = bool(child)
                continue
            if key == "tokens" and isinstance(child, list) and all(isinstance(t, str) for t in child):
                encoded = json.dumps(child, separators=(",", ":"), ensure_ascii=False).encode()
                result["ordered_frame_count"] = len(child)
                result["ordered_frame_sha256"] = hashlib.sha256(encoded).hexdigest()
            else:
                result[str(scrub(key))] = "[REDACTED]" if SECRET.search(key) else scrub(child)
        return result
    if isinstance(value, list):
        return [scrub(v) for v in value]
    if isinstance(value, str):
        if value.startswith("/home/jovyan/zzx/"):
            value = "<project_root>/" + value.removeprefix("/home/jovyan/zzx/")
        elif (value.startswith(("/", "~/")) or re.match(r"^[a-zA-Z]:[\\/]", value)
              or "\nTraceback " in value):
            return "[REDACTED]"
        value = re.sub(r"(?:gh[pousr]_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+)",
                       "[REDACTED]", value)
        value = re.sub(r"(https?://)[^/\s@]+@", r"\1[REDACTED]@", value)
        value = re.sub(r"(?i)\b(?:bearer\s+|hf_|sk-(?:proj-)?)[A-Za-z0-9_.-]{12,}", "[REDACTED]", value)
        value = re.sub(r"(?i)([?&](?:token|key|signature|x-amz-signature)=)[^&\s]+", r"\1[REDACTED]", value)
        return value
    return value


def encode(value, *, compact=False):
    return json.dumps(scrub(value), ensure_ascii=False, indent=None if compact else 2, sort_keys=True,
                      allow_nan=False) + "\n"


def safe_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,179}", name):
        raise ValueError(f"Unsafe identifier: {name!r}")
    return name


def inside_regular(path, base):
    return (path.is_relative_to(base) and path.is_file() and path.resolve() == path
            and not path.is_symlink())


def read_artifact(path, base, *, research=False):
    if not inside_regular(path, base):
        return None, "missing or unsafe path"
    large = path.stat().st_size > MAX_BYTES
    if large and not (research and path.name in {"summary.json", "scene_confusions.json"}):
        return None, f"over {MAX_BYTES} bytes; review separately"
    try:
        if path.suffix == ".json":
            value = read_json(path)
            if large and path.name == "summary.json":
                # P1 repeats the same point predictions for many hypothetical camera layouts.
                value = {k: v for k, v in value.items() if k in {
                    "frames", "condition", "miou_pct", "miou_present_pct", "macc_pct", "oa_pct",
                    "class_iou_pct", "class_precision_pct", "per_class", "confusion", "labelled_points",
                    "groups", "coverage_definition", "reference_conditions", "actual_image_coverage_pct",
                    "selected_camera_frames", "point_head_comparison", "pre_post_propagation",
                    "fusion_diagnostics", "projection_displacement", "visual_route_coarse_to_fine",
                    "visual_queries", "dino_encoder_calls", "scene_evidence", "scene_evidence_scope",
                    "instance_strata_unavailable"}}
                refs = value.get("reference_conditions", {})
                if refs:
                    value["reference_conditions"] = {k: refs[k] for k in ("clean", "only_front") if k in refs}
                value["receipt_subset"] = "aggregates only; point reference views limited to clean and only_front"
        else:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                value = list(csv.DictReader(stream))
        encode(value, compact=research)
        return value, None
    except (OSError, ValueError, csv.Error):
        return None, "invalid or unreadable structured artifact"


def training_samples(path):
    """Keep actual logged samples, not interpolated learning rates or epoch means."""
    fields = ("epoch", "step", "updates", "loss", "lr", "learning_rate", "lrs",
              "val_miou", "val_miou_pct", "amp_skipped_steps", "wall_seconds",
              "data_wait_seconds", "samples_per_second", "peak_allocated_bytes",
              "distillation_loss", "shared_head_gradient_cosine", "mechanism")
    rows, skipped = [], 0
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                row = json.loads(line, parse_constant=lambda _: None)
            except ValueError:
                skipped += 1
                continue
            if not isinstance(row, dict) or "step" not in row:
                skipped += 1
                continue
            rows.append({k: row[k] for k in fields if k in row})
    columns = [k for k in fields if any(k in r for r in rows)]
    return {"columns": columns, "rows": [[r.get(k) for k in columns] for r in rows],
            "skipped_lines": skipped}


def block_record(job, status, states):
    """Keep the scheduler explanation, including a conditional skip and its actual threshold."""
    reason = next((d[k] for d in (job, status) for k in
                   ("error", "blocked_reason", "reason", "message") if d.get(k)), None)
    if reason:
        # Never publish a command line, traceback, account, credential or a host path.
        reason = scrub((str(reason).strip().splitlines() or [""])[-1])
        if SECRET.search(reason) or re.search(r"(?i)\b(token|key|bearer|ssh|curl|env)\b|@|://", reason):
            reason = "[redacted]"
        reason = re.sub(r"(?<!\w)(?:[A-Za-z]:)?[/\\]\S+", "<path>", reason)[:500]
    return {"id": job["id"], "kind": job["kind"], "status": job["status"],
            "reason": reason, "category": failure_reason(reason),
            "dependencies": {k: states.get(k) for k in job.get("dependencies", [])},
            "scene_gate": job.get("scene_gate"), "scene_gate_evidence": job.get("scene_gate_evidence")}


def add_research_details(run, job, output, item, counts):
    artifacts = item["artifacts"]
    summary = artifacts.get("summary.json") or {}
    if job["kind"] == "train":
        # Run-level plans and actual training metadata are deliberately separate.
        phase = job.get("phase")
        if phase and re.fullmatch(r"[\w.-]+", phase):
            plan, error = read_artifact(run / (phase + "_protocol.json"), run)
            if not error:
                item["planned_protocol"] = plan
        if job["status"] == "completed":
            actual = any((artifacts.get(name) or {}).get("protocol")
                         for name in ("experiment.json", "provenance.json"))
            counts["train_with_protocol"] += int(actual)
            path = output / "trajectory.jsonl"
            if not inside_regular(path, run):
                item["omitted"]["trajectory.jsonl"] = "not available"
                return
            try:
                curve = training_samples(path)
            except OSError:
                item["omitted"]["trajectory.jsonl"] = "unreadable"
                return
            item["training_samples"] = curve
            counts["train_with_samples"] += int(bool(curve["rows"]))
            counts["logged_steps"] += len(curve["rows"])
            counts["skipped_lines"] += curve["skipped_lines"]
    elif job["kind"] == "eval" and job["status"] == "completed":
        classes = summary.get("class_iou_pct") or summary.get("per_class") or {}
        counts["eval_with_miou"] += int(summary.get("miou_pct") is not None)
        counts["eval_with_16_classes"] += int(len(classes) == 16)
        counts["eval_with_scene_confusions"] += int("scene_confusions.json" in artifacts)


def training_windows(path, base):
    if not inside_regular(path, base):
        return []
    try:
        with path.open("rb") as stream:
            length = path.stat().st_size
            stream.seek(max(0, length - 65536))
            data = stream.read(65536)
    except OSError:
        return []
    lines = data.split(b"\n")
    rows = []
    # The first line can have been cut by seek and the last by a concurrent write.
    for line in lines[int(length > 65536):-1][-12:]:
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if isinstance(row, dict) and type(row.get("step")) is int:
            row = {k: row[k] for k in WINDOW_FIELDS if type(row.get(k)) in (int, float)
                   and math.isfinite(row[k])}
            rows.append(row)
    return rows


def device_observation():
    """Query physical devices only. No process inventory is collected."""
    try:
        query = subprocess.run(
            ["nvidia-smi", "--id=0,1", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=4, check=True,
        )
        devices = {}
        for row in csv.reader(query.stdout.splitlines()):
            index, utilization, used, total = map(int, row)
            if index not in (0, 1) or index in devices or not 0 <= utilization <= 100 or not 0 <= used <= total:
                raise ValueError("Invalid device sample")
            devices[index] = {"utilization_pct": utilization, "memory_used_mib": used, "memory_total_mib": total}
        if set(devices) != {0, 1}:
            raise ValueError("Missing GPU 0 or 1")
        return {"at": datetime.now(timezone.utc).isoformat(), "devices": devices}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"unavailable": "GPU 0/1 query failed"}


def collect(run, inbox, now=None, *, gpu=False, disk=False, disk_warning_gib=20, research=False):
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
            if (not SNAPSHOT_NAME.fullmatch(folder.name) or folder.name >= stamp
                    or not inside_regular(folder / "progress.json", parent)):
                continue
            old = folder / "jobs"
            if old.is_dir() and not old.is_symlink():
                for path in old.glob("*.json"):
                    if inside_regular(path, parent):
                        previous.setdefault(path.name, path)
    final = parent / stamp
    dest = parent / ("." + stamp + ".partial")
    if final.exists():
        raise FileExistsError(final)
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "jobs").mkdir()
    evidence = {}
    research_counts = Counter()
    states = {j["id"]: j["status"] for j in jobs}
    blocked = []
    allowed = ALLOWED | {"scene_confusions.json"} if research else ALLOWED
    live_windows = {}
    live_batch_sizes = {}
    devices = device_observation() if gpu else None
    new = 0
    for job in jobs:
        if job["status"] not in TERMINAL and not (job["kind"] == "train" and job["status"] == "running"):
            continue
        key = job["id"]
        output = Path(job.get("output") or run / "jobs" / key)
        if research and job["status"] != "reused" and (run / "jobs" / key).is_dir():
            output = run / "jobs" / key
        local = output.is_absolute() and output == run / "jobs" / key and output.resolve() == output
        windows = training_windows(output / "trajectory.jsonl", run) if local and job["kind"] == "train" else []
        if job["status"] == "running":
            if windows:
                live_windows[key] = windows
                effective = (job.get("resources") or {}).get("settings", {}).get("batch_size")
                if type(effective) is int and effective > 0:
                    live_batch_sizes[key] = effective
            continue
        item = {k: job.get(k) for k in FIELDS}
        item.update({"run_id": run_id, "artifacts": {}, "omitted": {}})
        if job["status"] in {"failed", "blocked"}:
            item["failure_category"] = failure_reason(job.get("error"))
        if windows:
            item["training_tail_windows"] = windows
        if not local:
            item["omitted"]["output"] = "nonlocal or reused output; review via formal export"
        else:
            for base in (output, *(output / name for name in SUBDIRS)):
                if not base.is_dir() or base.resolve() != base:
                    continue
                for name in sorted(allowed):
                    path = base / name
                    if not path.exists():
                        continue
                    rel = path.relative_to(output).as_posix()
                    value, error = read_artifact(path, output, research=research)
                    if error:
                        item["omitted"][rel] = error
                    else:
                        item["artifacts"][rel] = value
            if research:
                add_research_details(run, job, output, item, research_counts)
        if research and job["status"] == "blocked":
            blocked.append(block_record(job, item["artifacts"].get("status.json") or {}, states))
        filename = key + ".json"
        content = encode(item, compact=research)
        prior = previous.get(filename)
        if prior is not None and encode(read_json(prior), compact=research) == content:
            evidence[key] = prior.relative_to(inbox).as_posix()
        else:
            out = dest / "jobs" / filename
            out.write_text(content, encoding="utf-8")
            evidence[key] = (final / "jobs" / filename).relative_to(inbox).as_posix()
            new += 1

    snapshot, snapshot_error = read_artifact(run / "code/snapshot.json", run)
    selection, _ = read_artifact(run / "selection.json", run)
    reuse, _ = read_artifact(run / "reuse.json", run)
    counts = dict(Counter(j["status"] for j in jobs))
    storage = None
    if disk:
        from pointcloud_lab.artifact_storage import disk_delta, disk_snapshot

        storage = disk_snapshot(run, jobs, warning_gib=disk_warning_gib)
        for old in sorted(parent.glob("*/progress.json"), reverse=True):
            if old.parent.name >= stamp or not inside_regular(old, parent):
                continue
            prior = read_json(old).get("disk_snapshot")
            if isinstance(prior, dict) and prior.get("scope") == storage["scope"] and prior.get("eligible_for_delta"):
                storage["net_since_previous_valid"] = disk_delta(prior, storage)
                break
    unchanged = qpath.read_bytes() == initial
    if storage is not None and not unchanged:
        storage.update(eligible_for_delta=False, net_since_previous_valid=None)
    progress = {
        "schema": "server_receipt_v2", "run_id": run_id,
        "observed_at": now.isoformat(), "queue_updated_at": queue.get("updated_at"),
        "total_jobs": len(jobs), "status_counts": counts,
        "by_kind": {k: dict(Counter(j["status"] for j in jobs if j["kind"] == k))
                    for k in sorted({j["kind"] for j in jobs})},
        "jobs": [{k: j.get(k) for k in ("id", "kind", "phase", "method", "condition",
                                       "status", "dependencies", "groups", "camera_count", "shift_x", "het_model",
                                       "started_at", "ended_at", "gpu")} for j in jobs],
        "terminal_evidence": evidence, "new_or_changed_terminal_receipts": new,
        "source_snapshot": snapshot, "source_snapshot_missing_reason": snapshot_error,
        "queue_unchanged_during_read": unchanged,
        "frozen_selection": {k: selection.get(k) for k in ("groups", "method", "pending")}
        if isinstance(selection, dict) else None,
        "recorded_reuse": reuse.get("jobs") if isinstance(reuse, dict) else None,
        "running_training_windows": live_windows if unchanged else {},
        "running_training_batch_sizes": live_batch_sizes if unchanged else {},
        "device_observation": devices if unchanged else None,
        **({"disk_snapshot": storage} if storage is not None else {}),
        "note": "Lightweight server observation, not a formal full-run export. Review before publishing.",
    }
    if research:
        (dest / "blocked.json").write_text(encode(blocked), encoding="utf-8")
        research_counts.update(blocked=len(blocked),
                               blocked_with_reason=sum(bool(b["reason"]) and b["reason"] != "[redacted]" for b in blocked))
        progress["research_counts"] = dict(research_counts)
        print("Queue:", counts, "Research evidence:", dict(research_counts), file=sys.stderr)
        print("Blocked:", dict(Counter(b["reason"] for b in blocked)), file=sys.stderr)
    (dest / "progress.json").write_text(encode(progress), encoding="utf-8")
    dest.rename(final)
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--research", action="store_true",
                        help="Collect sampled training curves, evaluation breakdowns and blocked reasons")
    parser.add_argument("--gpu-observation", action="store_true", help="One device-only sample for physical GPUs 0 and 1")
    parser.add_argument("--disk-snapshot", action="store_true", help="Opt in to a read-only artifact tree walk")
    parser.add_argument("--disk-warning-gib", type=float, default=20)
    args = parser.parse_args()
    if not math.isfinite(args.disk_warning_gib) or args.disk_warning_gib < 0:
        parser.error("Disk warning threshold must be finite and nonnegative")
    if args.disk_snapshot:
        sys.path.insert(0, str(ROOT))
    dest = collect(args.run, ROOT / "records/server_uploads", research=args.research, gpu=args.gpu_observation,
                   disk=args.disk_snapshot, disk_warning_gib=args.disk_warning_gib)
    # stdout is exactly one repo-relative path, for shell command substitution.
    print(dest.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
