"""Validate a research review order against immutable frozen Phase 4 job definitions."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .campaign import TERMINAL, dependency_state
from .common import read_json
from .visual_risk_registry import RISK_TASKS, verify_risk_jobs


RUN_ID = "phase4_full_20261130_r01"


def catalog_digest(jobs):
    rows = sorted((j["id"], j["kind"], j["method"], sorted(j["dependencies"])) for j in jobs)
    return sha256(json.dumps(rows, separators=(",", ":")).encode("ascii")).hexdigest()


def build_scope(plan, jobs, through):
    by_id = verify_risk_jobs(jobs)
    if (plan["schema"] != "phase4_dispatch_priority_v1" or plan["run_id"] != RUN_ID
            or plan["catalog_sha256"] != catalog_digest(jobs)):
        raise ValueError("Priority catalog does not match the frozen Phase 4 definitions")
    stages = plan["stages"]
    if (not stages or len({stage["id"] for stage in stages}) != len(stages)
            or "all" in {stage["id"] for stage in stages}
            or through not in {"all", *(stage["id"] for stage in stages)}):
        raise ValueError("Unknown or duplicate research review stage")

    ranks = {}
    selected = set()
    group_ids = set()
    for stage in stages:
        if not stage["groups"]:
            raise ValueError("Research review stages must contain registered task groups")
        for group in stage["groups"]:
            if not group["jobs"] or group["id"] in group_ids:
                raise ValueError("Priority plan contains an empty or duplicate group")
            group_ids.add(group["id"])
            for job_id in group["jobs"]:
                if job_id in ranks or job_id not in by_id:
                    raise ValueError(f"Unknown or duplicate queued priority task: {job_id}")
                ranks[job_id] = len(ranks)
        if through == stage["id"]:
            selected = set(ranks)

    if through == "all":
        selected = set(ranks)
    if not selected:
        raise ValueError("The chosen review has no registered jobs")

    visiting = set()

    def include(job_id, rank):
        if job_id in visiting:
            raise ValueError(f"Frozen priorities contain a dependency cycle at {job_id}")
        if job_id in RISK_TASKS:
            raise ValueError(f"Priority group depends on a held visual risk task: {job_id}")
        selected.add(job_id)
        ranks[job_id] = min(ranks.get(job_id, rank), rank)
        visiting.add(job_id)
        for parent in by_id[job_id]["dependencies"]:
            include(parent, rank)
        visiting.remove(job_id)

    added_by_dependencies = set(selected)
    for job_id in sorted(selected, key=ranks.__getitem__):
        include(job_id, ranks[job_id])
    added_by_dependencies = selected - added_by_dependencies
    return ranks, None if through == "all" else selected, added_by_dependencies


def inspect(plan, jobs, through):
    ranks, selected, closure = build_scope(plan, jobs, through)
    by_id = {job["id"]: job for job in jobs}
    eligible = [job for job in jobs if (selected is None or job["id"] in selected)
                and job["id"] not in RISK_TASKS and job["status"] not in TERMINAL]
    return {"run_id": RUN_ID, "through": through, "job_catalog_sha256": catalog_digest(jobs),
            "counts": dict(Counter(job["kind"] for job in eligible)), "additional_dependencies": sorted(closure),
            "ready_in_order": [job["id"] for job in sorted(eligible, key=lambda job: ranks.get(job["id"], len(ranks)))
                               if job["status"] == "pending" and dependency_state(job, by_id) == "ready"],
            "held_risk_pending": sum(j["id"] in RISK_TASKS and j["status"] == "pending" for j in jobs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True, help="Queue or archived progress receipt")
    parser.add_argument("--priority-file", type=Path, required=True)
    parser.add_argument("--review-stage", required=True)
    args = parser.parse_args()
    print(json.dumps(inspect(read_json(args.priority_file), read_json(args.queue)["jobs"], args.review_stage),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
