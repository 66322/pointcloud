"""Compare the current Phase 4 plan to a read-only frozen run receipt."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .common import git_state, read_json, timestamp
from .phase4_campaign import expand


def audit(run, root, spec):
    run, root = Path(run).resolve(strict=True), Path(root).resolve(strict=True)

    def optional(path):
        return read_json(path) if path.is_file() else None

    observed = read_json(run / "queue.json")
    jobs = observed["jobs"]
    frozen = {j["id"]: j for j in jobs}
    if len(frozen) != len(jobs):
        raise ValueError("Duplicate frozen job IDs")
    unresolved_edges = {j["id"]: sorted(set(j.get("dependencies", ())) - frozen.keys()) for j in jobs}
    early_terminal = {j["id"]: [parent for parent in j.get("dependencies", ()) if parent in frozen and
                                frozen[parent]["status"] not in {"completed", "reused"}]
                      for j in jobs if j["status"] in {"completed", "reused"}}
    _, static, static_pending = expand(spec, root, run)
    current = {j["id"]: j for j in static}
    selection = optional(run / "selection.json")
    reuse = optional(run / "reuse.json")
    source = optional(run / "code/snapshot.json")
    frozen_plan = optional(run / "plan.json")
    protocols = {phase: optional(run / f"{phase}_protocol.json")
                 for phase in sorted({j["phase"] for j in jobs if j["kind"] == "train"})}

    def count(items):
        return dict(Counter(j["kind"] for j in items))

    diagnostics = []
    for job in jobs:
        if job["kind"] not in {"cpu_diag", "diag_eval", "gpu_diag"}:
            continue
        directory = Path(job["output"]).resolve()
        state, summary, evidence = None, None, []
        if directory.is_relative_to(run) or (job["status"] == "reused" and directory.is_relative_to(run.parent)):
            state = optional(directory / "status.json")
            summary = optional(directory / "summary.json")
            evidence = [name for name in ("summary.json", "status.json", "provenance.json", "coverage.json",
                                         "manifest.json", "runtime.json", "result", "calibration", "confusions.json",
                                         "coverage_curve.csv", "fit.json", "evaluation.json", "per_class.csv")
                        if (directory / name).exists()]
        diagnostics.append({"id": job["id"], "kind": job["kind"], "phase": job["phase"],
                            "task": job.get("diagnostic"), "condition": job.get("condition"),
                            "queue_status": job["status"], "artifact_status": (state or {}).get("status"),
                            "summary_fields": sorted(summary) if isinstance(summary, dict) else None,
                            "embedded_summary": bool(job.get("summary")), "artifacts": evidence,
                            "output_inside_frozen_run": directory.is_relative_to(run),
                            "recorded_output": (directory.relative_to(run.parent).as_posix()
                                                if directory.is_relative_to(run.parent) else None)})
    common_fields = ("kind", "method", "condition", "camera_count", "shift_x", "groups", "dependencies")
    result = {
        "observed_at": timestamp(), "run_id": run.name, "audit_code": git_state(root),
        "frozen_source": source, "frozen_plan_matches_current": frozen_plan == spec if frozen_plan is not None else None,
        "queue_updated_at": observed.get("updated_at"), "run_status": optional(run / "status.json"),
        "static_counts": count(static), "frozen_counts": count(jobs),
        "frozen_status_counts": dict(Counter(j["status"] for j in jobs)),
        "missing_dependency_ids": {k: v for k, v in unresolved_edges.items() if v},
        "completed_with_unfinished_dependencies": {k: v for k, v in early_terminal.items() if v},
        "current_only": {key: {field: current[key].get(field) for field in common_fields}
                         for key in sorted(current.keys() - frozen.keys())},
        "frozen_only": {key: {field: frozen[key].get(field) for field in common_fields}
                        for key in sorted(frozen.keys() - current.keys())},
        "shared_id_differences": {key: {field: [current[key].get(field), frozen[key].get(field)]
                                        for field in common_fields if current[key].get(field) != frozen[key].get(field)}
                                  for key in sorted(current.keys() & frozen.keys())},
        "static_pending": static_pending,
        "frozen_selection": ({key: selection.get(key) for key in ("groups", "method", "pending")}
                             if selection is not None else None),
        "recorded_reused_ids": reuse.get("jobs") if reuse is not None else None,
        "queue_reused_ids": [j["id"] for j in jobs if j["status"] == "reused"],
        "frozen_training_protocols": protocols,
        "tokens_count": len(tokens) if (tokens := optional(run / "tokens.json")) is not None else None,
        "diagnostics": diagnostics,
        "diagnostic_queue_status_counts": dict(Counter(d["queue_status"] for d in diagnostics)),
        "diagnostics_with_completed_artifacts": sum(d["artifact_status"] == "completed" and
                                                    d["summary_fields"] is not None for d in diagnostics),
    }
    result["shared_id_differences"] = {k: v for k, v in result["shared_id_differences"].items() if v}
    result["queue_unchanged_during_read"] = read_json(run / "queue.json") == observed
    result["diagnostic_terminal_without_completed_artifacts"] = [
        d["id"] for d in diagnostics if d["queue_status"] in {"completed", "reused"} and
        (d["artifact_status"] != "completed" or d["summary_fields"] is None)
    ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=Path("configs/training/phase4_b1_b25_suite.json"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(audit(args.run, root, read_json(args.plan)), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
