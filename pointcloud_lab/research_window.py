"""Admit registered research jobs during an explicitly authorized Phase 4 pause."""
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import sys

from . import campaign, maintenance
from .common import read_json, sha256, timestamp
from .visual_numeric import STAGE as VISUAL_NUMERIC_STAGE


NUMERIC_DIAGNOSTIC_GROUPS = frozenset({"STAGE1-DIAG-05", VISUAL_NUMERIC_STAGE})
CONTINUATION_GROUPS = frozenset({
    "EXP-R03-INDEPENDENT-GATE", "EXP-R03-METRIC-OFFSET", "EXP-R03-METRIC-LOCAL",
    "EXP-R04-TOKEN-TEMPLATE", "EXP-R04-CALIBRATION-COVARIANCE", "EXP-R04-PIXEL-DETAIL",
    "EXP-R04-FACTORED-GATE", "EXP-R04-RANGE-CONTEXT", "EXP-R04-OBSERVATION-STATE",
    "EXP-R04-DECODER-ROUTE",
})
WINDOW_GROUPS = NUMERIC_DIAGNOSTIC_GROUPS | CONTINUATION_GROUPS | frozenset({
    "STAGE2-PT-01",
    "EXP-R02-B34-PTV3", "EXP-R02-B33-PTV3", "EXP-R02-C33-ANCHORUP",
    "EXP-R02-B3-PROJECTION", "EXP-R02-C36-PMM", "EXP-R02-HET-VISPROP",
})


def add_arguments(parser):
    parser.add_argument("--maintenance-run", type=Path, help="Frozen Phase 4 run with a paused maintenance receipt")
    parser.add_argument("--maintenance-id", help="ID of the archived maintenance receipt")
    parser.add_argument("--authorize-maintenance", action="store_true", help="Confirm this independent job is approved")


def request(args):
    run = getattr(args, "maintenance_run", None)
    maintenance_id = getattr(args, "maintenance_id", None)
    authorized = getattr(args, "authorize_maintenance", False)
    if not (run or maintenance_id or authorized):
        return None
    if (not run or not maintenance_id or not authorized or not maintenance.SAFE_ID.fullmatch(maintenance_id)
            or args.after or args.preview):
        raise ValueError("Specify all maintenance authorization arguments without --after or --preview")
    return {"run": str(run.resolve(strict=True)), "id": maintenance_id}


def validate_selection(suite, groups, jobs, protocols):
    selected = set(groups)
    if not suite.get("shared_cpu_budget") or not selected or selected - WINDOW_GROUPS:
        raise ValueError("Select explicitly approved research or numerical diagnostic groups")
    stages = {stage["id"]: stage for stage in suite["stages"]}
    if any(stages[group]["deps"] for group in selected):
        raise ValueError("Maintenance groups must have no external stage dependencies")
    diagnostics = selected & NUMERIC_DIAGNOSTIC_GROUPS
    job_ids = {job["id"] for job in jobs}
    for job in jobs:
        allowed_groups = selected
        if job.get("proposal"):
            allowed_groups = selected | {f"{group}/seed_20261101" for group in selected & CONTINUATION_GROUPS}
        phase = job["phase"]
        if (phase in diagnostics and stages[phase].get("task") == "diagnostics"
                and job["kind"] == "gpu_diag" and job.get("diagnostic") == "first_update"):
            allowed_groups = selected | {f"{phase}/gpu_diag"}
        if set(job["groups"]) - allowed_groups:
            raise ValueError("Maintenance jobs must belong to the explicitly selected groups")
        if set(job["dependencies"]) - job_ids:
            raise ValueError("Maintenance jobs must have no external job dependencies")
    if any(job["kind"] == "train" and tuple(protocols[job["phase"]][key]
            for key in ("epochs", "batch_size", "seed")) != (2, 6, 20261101) for job in jobs):
        raise ValueError("Maintenance training is limited to the registered Batch 6 two-epoch screen")


def verify_location(window, output):
    run = Path(window["run"])
    maintenance.check_phase4(run)
    campaign.validate_server_output(output)
    if output.is_relative_to(run) or run.is_relative_to(output):
        raise ValueError("The independent output and frozen Phase 4 run must not overlap")
    if campaign.ROOT.resolve().is_relative_to(run):
        raise ValueError("Use an independent checkout outside the frozen Phase 4 run")
    return run


@contextmanager
def admit(window, output, *, gpu=None):
    if sys.platform != "linux" or gpu not in {None, "0", "1"}:
        raise ValueError("Independent maintenance execution requires Linux flock and GPU 0/1")
    run = verify_location(window, output)
    gpus = ("0", "1") if gpu is None else (gpu,)
    with ExitStack() as locks:
        shared = gpu is not None
        streams = [locks.enter_context(campaign.controller_lock(run, shared=shared)),
                   locks.enter_context(campaign.project_gpu_lock(output, shared=shared))]
        streams.extend(locks.enter_context(campaign.project_gpu_lock(output, diagnostic_gpu=device))
                       for device in gpus)
        record = maintenance.read_marker(run)
        maintenance.check_pause_receipt(run, window["id"], record, gpus=gpus)
        archive = run / "resources" / "maintenance" / (window["id"] + ".json")
        if not archive.resolve(strict=True).is_relative_to(run) or read_json(archive) != record:
            raise RuntimeError("Maintenance marker differs from the archived authorization receipt")
        proof = dict(window, archived_receipt_sha256=sha256(archive), queue_sha256=record["queue_sha256"],
                     original_controller=record["original_controller"], gpus=list(gpus))
        yield proof, tuple(stream.fileno() for stream in streams)


def supervised_command(command, fds, env):
    from .throughput import LOCKED_TRIAL

    return [sys.executable, "-c", LOCKED_TRIAL, *command], {
        **env, "POINTCLOUD_EVAL_LOCK_FDS": ",".join(map(str, fds))
    }


@contextmanager
def record_execution(output, proof):
    receipt = output / "maintenance_execution.json"
    previous = campaign.optional_json(receipt)
    if previous and (previous["admission"] != proof or previous["status"] in {"completed", "completed_with_failures"}):
        raise RuntimeError("Independent run is terminal or its original authorization has changed")
    state = {"admission": proof, "status": "running", "pid": os.getpid(), "started_at": timestamp(),
             "attempt": previous["attempt"] + 1 if previous else 1}
    campaign.atomic_json(receipt, state)
    try:
        yield state
    except BaseException as error:
        state.update(status="failed", error=str(error))
        raise
    finally:
        campaign.atomic_json(receipt, dict(state, ended_at=timestamp(), phase4_release="requires_explicit_authorization"))
