"""Publish a small reviewed evidence bundle; no git command is executed."""
import argparse
from collections import deque
from itertools import islice
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import read_json, write_json
from .training_protocol import METHODS
from .scene_metrics import SCENE_CONFUSIONS

ALLOWED = (
    "status.json", "preflight.json", "summary.json", "confusions.json", SCENE_CONFUSIONS, "per_class.csv", "stf_tokens.json",
    "report.md", "provenance.json", "model_audit.json", "runtime.json", "tokens.json",
    "comparison.csv", "coverage_curve.csv",
    "smoke_equivalence.json",
    "protocol.json", "experiment.json", "point_source.json", "first_step.json", "first_step_trace.json", "first_update_audit.json",
    "config.py", "trajectory.jsonl",
    "loader.json", "loader_resume.json",
    "plan.json", "screen_protocol.json", "medium_protocol.json", "queue.json", "reuse.json",
    "selection.json", "maintenance_execution.json", "artifact_state.json", "retention_plan.json", "artifact_cleanup.jsonl",
    "retention_review.json", "weight_retention.json", "artifact_finalize.json",
    "fit.json", "evaluation.json", "frame_scenes.json", "coverage.json", "ordered_tokens.json", "memory_protocol.json",
    "trial.json", "comparison_inputs.json",
)


def export(source, target, *, recursive=True):
    source, target = Path(source).resolve(), Path(target).resolve()
    if not source.is_dir():
        raise ValueError("Missing run directory")
    status = read_json(source / "status.json")
    if status["status"] in {"running", "waiting_for_prior", "paused_for_performance"}:
        raise ValueError("Cannot freeze evidence while a run is active")
    queue = source / "queue.json"
    if recursive and queue.is_file() and any(job["status"] in {"pending", "running", "paused"}
                               for job in read_json(queue)["jobs"]):
        raise ValueError("Cannot freeze a queue with unfinished jobs")
    if recursive and queue.is_file() and (source / "plan.json").exists() and read_json(
            source / "plan.json").get("schema") == "proposal_v1":
        from .proposal_record import export_proposal
        return export_proposal(source, target)
    files = {source / name for name in ALLOWED if (source / name).is_file()}
    files.update(source.glob("*_protocol.json"))
    if not recursive:
        files = {path for path in files if not path.is_symlink() and path.is_file()}
    trajectory = source / "trajectory.jsonl"
    sampled = trajectory in files and trajectory.stat().st_size > 2_000_000
    if sampled:
        files.remove(trajectory)
    files = sorted(files)
    if any(x.stat().st_size > 5_000_000 for x in files) or sum(x.stat().st_size for x in files) > 10_000_000:
        raise ValueError("Evidence bundle too large; review before publication")
    target.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for path in files:
        shutil.copy2(path, target / path.name)
        manifest[path.name] = {"bytes": path.stat().st_size}
    if sampled:
        sample = target / "trajectory_sample.jsonl"
        with trajectory.open(encoding="utf-8") as stream:
            first = list(islice(stream, 24))
            last = deque(stream, maxlen=120)
        sample.write_text("".join((*first, *last)), encoding="utf-8")
        manifest[sample.name] = {"bytes": sample.stat().st_size,
                                 "source_bytes": trajectory.stat().st_size,
                                 "selection": "first 24 and final 120 original records"}
    if recursive and queue.is_file():
        runtime = source / "resources"
        revisions = sorted((runtime / "revisions").glob("*.json"))
        pauses = sorted((runtime / "pauses").glob("*/receipt.json"))
        if revisions or pauses:
            history = target / "resource_history.json"
            write_json(history, {"revisions": [read_json(path) for path in revisions],
                                 "pauses": [read_json(path) for path in pauses]})
            manifest[history.name] = {"bytes": history.stat().st_size}
    # Keep small exact final metric lines, not the full runtime log.
    log = source / "test.log"
    if log.is_file() and (recursive or not log.is_symlink()):
        with log.open(encoding="utf-8", errors="replace") as stream:
            metrics = deque((line.rstrip("\n") for line in stream if "Val result:" in line or
                             ("Class_" in line and "Result:" in line)), maxlen=256)
        (target / "metric_lines.txt").write_text("\n".join(metrics) + "\n", encoding="utf-8")
        manifest["metric_lines.txt"] = {"bytes": (target / "metric_lines.txt").stat().st_size}
    write_json(target / "artifact_manifest.json", manifest)
    (target / "README.md").write_text(
        "# Experiment evidence\n\n"
        f"Run status: {status['status']}.\n\n"
        "Source outputs remain on the server. This folder contains lightweight evidence only.\n"
        "Before committing: add purpose, comparison, observed result, limitation and next decision here.\n"
        "A completed diagnostic/intervention is not automatically a trained-method improvement.\n",
        encoding="utf-8",
    )
    if not recursive:
        return
    # A batch bundles the two actual experiment results with one export command.
    for name in ("mean_visible_cameras", "first_visible_camera", *METHODS, "train", "val"):
        child = source / name
        if (child / "status.json").is_file():
            export(child, target / name)
    jobs = source / "jobs"
    if jobs.is_dir():
        if queue.is_file():
            # Export only directories currently referenced by this queue.
            # Interrupted archives remain untouched beside the live outputs.
            children = {Path(job.get("output", jobs / job["id"])).resolve()
                        for job in read_json(queue)["jobs"] if job["status"] != "reused"}
            children = sorted(child for child in children if child.parent == jobs.resolve())
        else:
            children = sorted(jobs.iterdir())
        for child in children:
            if child.is_dir() and not child.is_symlink() and (child / "status.json").is_file():
                export(child, target / "jobs" / child.name)


def export_job(source, key, target):
    """Freeze one terminal node without writing to its queue or weight directory."""
    source = Path(source).resolve(strict=True)
    destination = Path(target).absolute()
    target = destination.resolve()
    if (not re.fullmatch(r"[\w-]+", key) or target.is_relative_to(source)
            or destination != target or target.exists()):
        raise ValueError("Expected a registered job ID and a fresh, non-linked record outside the run")
    queued = read_json(source / "queue.json")
    jobs = {row["id"]: row for row in queued["jobs"]}
    job = jobs.get(key)
    if job is None or job["status"] not in {"completed", "reused", "failed", "blocked"}:
        raise ValueError("Select a terminal job from this queue")
    inputs = source / "jobs"
    directory = Path(job.get("output") or inputs / key).resolve()
    local = directory == inputs / key and inputs.resolve() == inputs
    state_path = directory / "status.json"
    if job["status"] != "reused" and not local:
        raise ValueError("Job output leaves the registered run")
    if job["status"] == "completed" and (state_path.is_symlink() or not state_path.is_file() or
                                        read_json(state_path).get("status") != "completed"):
        raise ValueError("Completed queue entry has no corresponding completed status")
    receipt = {k: job.get(k) for k in ("id", "kind", "phase", "method", "het_model", "condition", "status",
                                       "started_at", "ended_at", "exit_code", "error", "groups")}
    receipt["run_id"] = source.name
    receipt["queue_updated_at"] = queued.get("updated_at")
    receipt["resources"] = job.get("resources")
    receipt["dependencies"] = {parent: jobs.get(parent, {}).get("status") for parent in job["dependencies"]}
    receipt["consumers"] = {row["id"]: row["status"] for row in jobs.values() if key in row["dependencies"]}
    receipt["reused_output"] = (directory.relative_to(source.parent).as_posix()
                                if job["status"] == "reused" and directory.is_relative_to(source.parent) else None)
    snapshot = source / "code/snapshot.json"
    if snapshot.is_file() and snapshot.resolve().is_relative_to(source):
        receipt["source_snapshot"] = read_json(snapshot)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".record-", dir=target.parent) as temporary:
        staged = Path(temporary) / "job"
        if local and state_path.is_file() and not state_path.is_symlink() and job["status"] != "reused":
            state = read_json(state_path).get("status")
            if state not in {"running", "waiting_for_prior", "paused_for_performance"}:
                export(directory, staged, recursive=False)
        if not staged.exists():
            staged.mkdir()
            (staged / "README.md").write_text(
                "# Experiment evidence\n\nSee job_receipt.json for the terminal status and evidence link.\n",
                encoding="utf-8")
        write_json(staged / "job_receipt.json", receipt)
        # mkdir is exclusive even on systems where rename could replace an empty directory.
        if target.parent.resolve() != target.parent:
            raise ValueError("Record parent changed during export")
        target.mkdir(exist_ok=False)
        for item in staged.iterdir():
            if item.name != "job_receipt.json":
                item.rename(target / item.name)
        (staged / "job_receipt.json").rename(target / "job_receipt.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--record", required=True)
    parser.add_argument("--job", help="Export a single terminal job while its campaign continues")
    args = parser.parse_args()
    if args.job:
        from .campaign import validate_server_output

        if Path(args.run).resolve().is_relative_to(Path("/home/jovyan/zzx").resolve()):
            validate_server_output(args.record)
        export_job(args.run, args.job, args.record)
    else:
        export(args.run, args.record)
    print(f"Review {args.record}, then git add that exact directory")


if __name__ == "__main__":
    main()
