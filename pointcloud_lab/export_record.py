"""Publish a small reviewed evidence bundle; no git command is executed."""
import argparse
import shutil
from pathlib import Path

from .common import read_json, write_json
from .training_protocol import METHODS

ALLOWED = (
    "status.json", "preflight.json", "summary.json", "confusions.json", "per_class.csv", "stf_tokens.json",
    "report.md", "provenance.json", "model_audit.json", "runtime.json", "tokens.json",
    "comparison.csv",
    "smoke_equivalence.json",
    "protocol.json", "experiment.json", "first_step.json", "config.py", "trajectory.jsonl",
    "plan.json", "screen_protocol.json", "medium_protocol.json", "queue.json", "reuse.json",
    "selection.json", "artifact_state.json", "retention_plan.json", "artifact_cleanup.jsonl",
    "retention_review.json", "weight_retention.json", "artifact_finalize.json",
    "fit.json", "evaluation.json", "frame_scenes.json", "coverage.json", "ordered_tokens.json", "memory_protocol.json",
    "trial.json", "comparison_inputs.json",
)


def export(source, target):
    source, target = Path(source).resolve(), Path(target).resolve()
    if not source.is_dir():
        raise ValueError("Missing run directory")
    status = read_json(source / "status.json")
    if status["status"] in {"running", "waiting_for_prior", "paused_for_performance"}:
        raise ValueError("Cannot freeze evidence while a run is active")
    queue = source / "queue.json"
    if queue.is_file() and any(job["status"] in {"pending", "running", "paused"}
                               for job in read_json(queue)["jobs"]):
        raise ValueError("Cannot freeze a queue with unfinished jobs")
    if queue.is_file() and (source / "plan.json").exists() and read_json(
            source / "plan.json").get("schema") == "proposal_v1":
        from .proposal_record import export_proposal
        return export_proposal(source, target)
    files = {source / name for name in ALLOWED if (source / name).is_file()}
    files.update(source.glob("*_protocol.json"))
    files = sorted(files)
    if any(x.stat().st_size > 5_000_000 for x in files) or sum(x.stat().st_size for x in files) > 10_000_000:
        raise ValueError("Evidence bundle too large; review before publication")
    target.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for path in files:
        shutil.copy2(path, target / path.name)
        manifest[path.name] = {"bytes": path.stat().st_size}
    if queue.is_file():
        runtime = source / "resources"
        revisions = sorted((runtime / "revisions").glob("*.json"))
        pauses = sorted((runtime / "pauses").glob("*/receipt.json"))
        if revisions or pauses:
            history = target / "resource_history.json"
            write_json(history, {"revisions": [read_json(path) for path in revisions],
                                 "pauses": [read_json(path) for path in pauses]})
            manifest[history.name] = {"bytes": history.stat().st_size}
    # Keep small exact final metric lines, not the full runtime log.
    if (source / "test.log").is_file():
        lines = (source / "test.log").read_text(encoding="utf-8", errors="replace").splitlines()
        metrics = [x for x in lines if "Val result:" in x or
                   ("Class_" in x and "Result:" in x)]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--record", required=True)
    args = parser.parse_args()
    export(args.run, args.record)
    print(f"Review {args.record}, then git add that exact directory")


if __name__ == "__main__":
    main()
