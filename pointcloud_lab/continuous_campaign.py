"""Run the approved maintenance queue, frozen Phase 4, then ready Phase 5 work."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

from . import campaign, maintenance, research_window
from .common import read_json, timestamp, write_json
from .phase4_campaign import continuous_diagnostics, expand
from .point_lineage import PARENT, validate_c0


FROZEN_RUN = "phase4_full_20261130_r01"
PHASE5 = "configs/training/phase5_heterogeneous_suite.json"
R02 = "configs/training/research_model_r02.json"
EXTRA_PHASE5 = frozenset({
    "EXP-HET-D1", "EXP-HET-P1-A", "EXP-HET-P1-B", "EXP-HET-P1-C", "EXP-UNI-4",
    "STAGE2-PT-01", "STAGE2-PT-02", "STAGE2-IMG-03", "STAGE2-QUAL-01",
    "STAGE2-C-TRANSFER", "STAGE2-DIST-01", "STAGE2-MISS-01", "STAGE2-PROP-01",
    "STAGE4-ARCH-MVP", "STAGE4-ARCH-CORE", "STAGE4-ARCH-TTA", "STAGE5-ARCH-STF",
})


def plans():
    phase5 = read_json(campaign.ROOT / PHASE5)
    r02 = read_json(campaign.ROOT / R02)["stages"]
    stages = phase5["stages"]
    window_order = ("STAGE1-DIAG-05", "STAGE1-DIAG-05-VISUAL", "EXP-R02-B33-PTV3",
                    "EXP-R02-B34-PTV3", "STAGE2-PT-01", "EXP-R02-C33-ANCHORUP",
                    "EXP-R02-B3-PROJECTION", "EXP-R02-C36-PMM", "EXP-R02-HET-VISPROP")
    by_id = {stage["id"]: stage for stage in (*stages, *r02)}
    if EXTRA_PHASE5 - by_id.keys():
        raise ValueError("Continuous Phase 5 selection references a stage missing from the registered plans")
    window = [by_id[key] for key in window_order]
    later = [stage for stage in stages if stage["id"] not in research_window.NUMERIC_DIAGNOSTIC_GROUPS
             and (stage.get("default", True) or stage["id"] in EXTRA_PHASE5)] + r02
    # Keep the other stage definitions available for prerequisite expansion.
    later_ids = {stage["id"] for stage in later}
    later_stages = [*later, *(stage for stage in stages if stage["id"] not in later_ids)]
    return (dict(phase5, stages=window, continuous_diagnostics=True), [s["id"] for s in window],
            dict(phase5, stages=later_stages), [s["id"] for s in later])


def counts(jobs):
    by_id = {job["id"]: job for job in jobs}
    return {"total": len(jobs), **Counter(job["status"] for job in jobs),
            "dependency_ready": sum(job["status"] == "pending" and
                                    campaign.dependency_state(job, by_id) == "ready" for job in jobs)}


def queue_status(run):
    snapshot = campaign.optional_json(run / "queue.json")
    if not snapshot:
        return {"state": "not_started"}
    selection = campaign.optional_json(run / "selection.json") or {}
    state = (campaign.optional_json(run / "status.json") or {}).get("status")
    return {"state": state, **counts(snapshot["jobs"]), "unexpanded": selection.get("pending", {}),
            "running_jobs": [{key: job.get(key) for key in ("id", "gpu", "started_at", "log")}
                             for job in snapshot["jobs"] if job["status"] == "running"]}


def terminal(run):
    info = queue_status(run)
    return (info["state"] in {"completed", "completed_with_failures"}
            and not any(info.get(state) for state in ("pending", "running", "paused")))


def frozen_paths(window_run, paths):
    result = dict(paths)
    if result.get("autonomy_c0_pt_run"):
        return result
    protocol = read_json(campaign.ROOT / "configs/training/phase5_autonomous_training.json")
    for job in read_json(window_run / "queue.json")["jobs"]:
        if job["method"] == PARENT and job["kind"] == "train" and job["status"] == "completed":
            candidate = dict(paths, autonomy_c0_pt_run=job["output"])
            try:
                validate_c0(candidate, protocol)
            except (KeyError, OSError, ValueError) as error:
                print(f"C0 candidate not yet qualified: {error}", flush=True)
            else:
                return candidate
    return result


def stage_runs(out):
    return out / f"{out.name}_window", out / f"{out.name}_phase5"


def verify_released_increment(frozen, out, original_id, increment_id, marker):
    """Resume the archived sequence after a separately released Phase 4 handoff."""
    current = campaign.optional_json(out / "sequence.json") or {}
    original = campaign.optional_json(frozen / "resources" / "maintenance" / f"{original_id}.json") or {}
    released = campaign.optional_json(frozen / "resources" / "maintenance" / f"{increment_id}.json") or {}
    if (current.get("stage") != "frozen_phase4" or current.get("run") != str(frozen)
            or original.get("id") != original_id or original.get("status") != "released"
            or marker.get("id") != increment_id or marker.get("status") != "released"
            or marker.get("abandoned") or released != marker):
        raise RuntimeError("The incremental maintenance ID lacks an archived release for this Phase 4 stage")


def drive(args, frozen, out):
    window_run, phase5_run = stage_runs(out)
    priority_file = getattr(args, "priority_file", None)
    review_stage = getattr(args, "review_stage", None)
    gpus = getattr(args, "gpus", "0,1")
    auth = ["--maintenance-run", str(frozen), "--maintenance-id", args.maintenance_id,
            "--authorize-maintenance"]
    identity = {"frozen": str(frozen), "maintenance_id": args.maintenance_id,
                "paths": str(args.paths.resolve()), "official_ptv3": str(args.official_ptv3.resolve())}
    with campaign.controller_lock(out) as lock:
        identity_file = out / "experiment.json"
        if identity_file.exists():
            if read_json(identity_file) != identity:
                raise ValueError("Restart the sequence with the original frozen run, inputs and authorization")
        else:
            if priority_file:
                raise RuntimeError("Priority-based recovery only resumes an already recorded continuous sequence")
            window, window_groups, phase5, phase5_groups = plans()
            write_json(out / "window_plan.json", window)
            write_json(out / "phase5_plan.json", phase5)
            write_json(out / "stage_groups.json", {"window": window_groups, "phase5": phase5_groups})
            campaign.atomic_json(identity_file, identity)
        plans_snapshot = read_json(out / "stage_groups.json")

        def launch(run, stage, extras):
            print(f"START {stage}: {run}", flush=True)
            campaign.atomic_json(out / "sequence.json", {"stage": stage, "run": str(run), "at": timestamp()})
            command = [sys.executable, "-u", "-m", "pointcloud_lab.campaign", "--continuous", "--out", str(run)]
            env = dict(os.environ)
            env.pop("PYTHONPATH", None)
            subprocess.run([*command, *extras, "--gpus", gpus], cwd=campaign.ROOT, env=env,
                           pass_fds=(lock.fileno(),), check=True)
            state = queue_status(run)["state"]
            if stage == "frozen_phase4" and review_stage and state == "paused_for_review":
                campaign.atomic_json(out / "sequence.json", {"stage": stage, "run": str(run),
                                                            "review_stage": review_stage,
                                                            "status": state, "at": timestamp()})
                return False
            if not terminal(run):
                raise RuntimeError(f"{stage} stopped before terminal status: {state}")
            return True

        increment_id = getattr(args, "resume_after_maintenance_id", None)
        if increment_id and not terminal(frozen):
            if not terminal(window_run):
                raise RuntimeError("An incremental Phase 4 resume requires the original window to be terminal")
            verify_released_increment(frozen, out, args.maintenance_id, increment_id, maintenance.read_marker(frozen))

        if priority_file:
            if not terminal(window_run):
                raise RuntimeError("Priority-based recovery requires the original window to be terminal")
            from .dispatch_priority import build_scope

            build_scope(read_json(priority_file), read_json(frozen / "queue.json")["jobs"], review_stage)
        if not terminal(window_run):
            if (window_run / "queue.json").is_file():
                extras = ["--resume", *auth]
            else:
                with research_window.admit({"run": str(frozen), "id": args.maintenance_id}, window_run):
                    pass
                extras = ["--plan", str(out / "window_plan.json"), "--paths", str(args.paths.resolve()),
                          "--official-ptv3", str(args.official_ptv3.resolve()), *auth]
                for group in plans_snapshot["window"]:
                    extras.extend(("--group", group))
            launch(window_run, "maintenance_window", extras)

        if not terminal(frozen):
            record = maintenance.read_marker(frozen)
            if record.get("id") != args.maintenance_id:
                if not increment_id:
                    raise RuntimeError("Refusing to release or resume a different Phase 4 maintenance record")
                verify_released_increment(frozen, out, args.maintenance_id, increment_id, record)
            elif record.get("status") != "released":
                maintenance.release_dispatch(frozen, args.maintenance_id)
            extras = ["--resume", "--hold-unqualified-visual"]
            if priority_file:
                extras += ["--priority-file", str(priority_file.resolve()), "--review-stage", review_stage]
            if not launch(frozen, "frozen_phase4", extras):
                return

        if not terminal(phase5_run):
            if (phase5_run / "queue.json").is_file():
                extras = ["--resume"]
            else:
                paths = frozen_paths(window_run, read_json(args.paths))
                write_json(out / "phase5_paths.json", paths)
                extras = ["--plan", str(out / "phase5_plan.json"), "--paths", str(out / "phase5_paths.json"),
                          "--after", str(frozen)]
                for group in plans_snapshot["phase5"]:
                    extras.extend(("--group", group))
            launch(phase5_run, "phase5", extras)
        campaign.atomic_json(out / "sequence.json", {"stage": "complete", "at": timestamp()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--paths", type=Path)
    parser.add_argument("--official-ptv3", type=Path)
    parser.add_argument("--maintenance-id")
    parser.add_argument("--authorize-window-and-release", action="store_true")
    parser.add_argument("--priority-file", type=Path)
    parser.add_argument("--review-stage")
    parser.add_argument("--gpus", choices=("0", "1", "0,1"), default="0,1")
    parser.add_argument("--resume-after-maintenance-id",
                        help="Resume a recorded Phase 4 stage after the operator releases a separate maintenance ID")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if bool(args.priority_file) != bool(args.review_stage) or (args.priority_file and (args.status or args.preview)):
        parser.error("Priority-based recovery requires both a priority file and an explicit review stage")
    frozen, out = args.frozen.resolve(), args.out.resolve()
    if args.status:
        window_run, phase5_run = stage_runs(out)
        marker = maintenance.read_marker(frozen)
        payload = {"sequence": campaign.optional_json(out / "sequence.json"),
                   "maintenance": {key: marker.get(key) for key in ("id", "status", "queue_sha256")},
                   "phase4": queue_status(frozen), "window": queue_status(window_run),
                   "phase5": queue_status(phase5_run),
                   "phase4_priority": campaign.optional_json(frozen / "resources/dispatch_priority.json")}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif args.preview:
        window, window_groups, phase5, phase5_groups = plans()
        resources = read_json(args.paths) if args.paths else None
        for name, plan, groups in (("window", window, window_groups), ("phase5", phase5, phase5_groups)):
            _, jobs, pending = expand(plan, campaign.ROOT, out / name, groups, resources, allow_blocked=True)
            if name == "window":
                from .official_ptv3 import jobs as native_jobs

                jobs, excluded = continuous_diagnostics(jobs)
                print("Operator-verified CUDA skips:", excluded)
                jobs = native_jobs(out / name) + jobs
            print(json.dumps({"stage": name, **counts(jobs), "kinds": dict(Counter(j["kind"] for j in jobs)),
                              "unexpanded": pending}, ensure_ascii=False, indent=2))
    else:
        if (not args.authorize_window_and_release or not args.paths or not args.official_ptv3
                or not args.maintenance_id or not maintenance.SAFE_ID.fullmatch(args.maintenance_id)):
            parser.error("Provide inputs and explicitly authorize continuous maintenance and automatic Phase 4 release")
        if args.resume_after_maintenance_id and (
                not maintenance.SAFE_ID.fullmatch(args.resume_after_maintenance_id)
                or args.resume_after_maintenance_id == args.maintenance_id
                or not (out / "experiment.json").is_file()):
            parser.error("An incremental resume requires a distinct released maintenance ID and the original sequence")
        if sys.platform != "linux" or frozen.name != FROZEN_RUN:
            parser.error("Automatic transition targets the registered Linux Phase 4 run")
        research_window.verify_location({"run": str(frozen)}, out)
        out.mkdir(parents=True, exist_ok=True)
        drive(args, frozen, out)


if __name__ == "__main__":
    main()
