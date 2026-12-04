"""An explicitly authorized dispatch handoff for a frozen Phase 4 queue."""
import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

from . import campaign, pidfd_compat, queue_resources as resources
from .common import read_json, sha256, timestamp


PAUSED = "maintenance_paused"
OPEN = {"requested", "draining", "paused"}
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def marker_path(run):
    return run / "resources" / "maintenance.json"


def read_marker(run):
    path = marker_path(run)
    try:
        return read_json(path)
    except FileNotFoundError:
        return {}


def publish(run, record):
    history = marker_path(run).parent / "maintenance"
    if not SAFE_ID.fullmatch(record["id"]) or not history.resolve().is_relative_to(run):
        raise ValueError("Maintenance receipts must use a safe ID and stay inside the registered run")
    history.mkdir(parents=True, exist_ok=True)
    campaign.atomic_json(history / (record["id"] + ".json"), record)
    campaign.atomic_json(marker_path(run), record)


def selected_evals(jobs, requested):
    """Only pending evaluation prerequisites may be recruited into the drain."""
    by_id = {job["id"]: job for job in jobs}
    allowed, visiting = set(), set()

    def visit(key):
        job = by_id[key]
        if job["kind"] not in {"eval", "diag_eval"}:
            raise ValueError(f"Maintenance cannot dispatch prerequisite {key} ({job['kind']})")
        if key in visiting:
            raise ValueError(f"Cycle in selected evaluation dependencies at {key}")
        if key in allowed:
            return
        if job["status"] not in campaign.TERMINAL | {"pending", "running"}:
            raise ValueError(f"Selected evaluation {key} cannot drain from {job['status']}")
        visiting.add(key)
        if job["status"] == "pending" and campaign.dependency_state(job, by_id) != "blocked":
            for dependency in job["dependencies"]:
                if by_id[dependency]["status"] not in campaign.TERMINAL | {"running"}:
                    visit(dependency)
        visiting.remove(key)
        allowed.add(key)

    for key in requested:
        if key not in by_id:
            raise ValueError(f"Unknown evaluation job {key}")
        visit(key)
    return sorted(allowed)


def same_process(process):
    return resources.proc_identity(process["pid"]) == process["identity"]


def track_jobs(run, jobs, tracked):
    def visit(pid, expected):
        if resources.proc_identity(pid) != expected or not expected:
            return
        tracked[str(pid)] = expected
        for child in resources.child_pids(pid):
            visit(child, resources.proc_identity(child))

    for job in jobs:
        if job["status"] != "running" or not resources.job_process_matches(job["pid"], job, run):
            continue
        argv = resources.proc_args(job["pid"])
        if argv[1:2] == ["-c"]:
            raise RuntimeError("A registered launch is still at its pipe gate. Retry after dispatch finishes.")
        visit(job["pid"], resources.proc_identity(job["pid"]))


def live_tasks(record):
    return [int(pid) for pid, identity in record["tracked_processes"].items()
            if resources.proc_identity(int(pid)) == identity]


def original_controller(run):
    registered = read_json(run / "controller.json")
    pid = registered["pid"]
    argv = resources.proc_args(pid)
    identity = resources.proc_identity(pid)
    output = resources.option(argv, "--out")
    if (not identity or argv[1:3] not in [["-m", "pointcloud_lab.campaign"],
                                          ["-u", "-m"]] or
            resources.option(argv, "-m") != "pointcloud_lab.campaign" or not output):
        raise RuntimeError("Could not identify the live registered Phase 4 controller")
    cwd = Path(f"/proc/{pid}/cwd").resolve(strict=True)
    if (cwd / output).resolve() != run:
        raise RuntimeError("Registered controller command points to a different run")
    if not os.path.samefile(f"/proc/{pid}/exe", sys.executable):
        raise RuntimeError("Activate the original Phase 4 controller Python environment before handoff")
    return {"pid": pid, "identity": identity, "registration": registered, "argv": argv, "cwd": str(cwd)}


def handoff(run, record):
    """Stop only the verified scheduler. Registered jobs keep their own PIDs."""
    original = record["original_controller"]
    if read_json(run / "controller.json") != original["registration"]:
        raise RuntimeError("A different controller registered. Resolve the maintenance request before retrying.")
    if not same_process(original):
        if record["status"] != "draining":
            raise RuntimeError("Original controller exited before the handoff was recorded")
        return
    with ExitStack() as stack:
        pid = original["pid"]
        fd = resources.open_pid(stack, pid, original["identity"])
        stack.callback(resources.send, fd, signal.SIGCONT)
        resources.stopped(pid, fd)
        if resources.proc_args(pid) != original["argv"] or not resources.alive_fd(fd):
            raise RuntimeError("Frozen controller changed during handoff")
        jobs = read_json(run / "queue.json")["jobs"]
        if record["status"] == "requested" and all(job["status"] in campaign.TERMINAL for job in jobs):
            raise RuntimeError("The original queue is already terminal. Let its controller exit normally.")
        # Reject an unregistered launch or unrelated in-flight controller helper.
        registered = {job["pid"] for job in jobs if job["status"] == "running"
                      and resources.job_process_matches(job["pid"], job, run)}
        unknown = {child for child in resources.child_pids(pid) if resources.proc_identity(child)} - registered
        if unknown:
            raise RuntimeError(f"Controller is between dispatch and registration or running a helper: {sorted(unknown)}")
        allowed = selected_evals(jobs, record["requested_evals"]) if record["status"] == "requested" else record["allowed_evals"]
        track_jobs(run, jobs, record["tracked_processes"])
        record.update(status="draining", allowed_evals=allowed, handoff_prepared_at=timestamp())
        publish(run, record)
        resources.send(fd, signal.SIGKILL)
        resources.wait_exit([fd])


def frozen_controller_call(run, operation, payload=None):
    """Run only the frozen command builder/reporter, without creating a GPU job."""
    script = """import json, sys
from pathlib import Path
from pointcloud_lab.common import read_json
from pointcloud_lab.phase4_campaign import command, report
operation, run = sys.argv[1], Path(sys.argv[2])
jobs = read_json(run / 'queue.json')['jobs']
if operation == 'report':
    report(run, jobs)
else:
    job, frames = json.load(sys.stdin)
    print(json.dumps(command(job, run, {row['id']: row for row in jobs}, frames)))
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    child = subprocess.run([sys.executable, "-c", script, operation, str(run)], cwd=run / "code",
                           input=json.dumps(payload), text=True, capture_output=True, env=env,
                           check=False, timeout=60)
    if child.returncode:
        raise RuntimeError(f"Frozen controller {operation} failed: {child.stderr.strip()[-1500:]}")
    return json.loads(child.stdout) if operation == "command" else None


@contextmanager
def run_locks(run, output):
    with campaign.controller_lock(run) as dispatch, campaign.project_gpu_lock(output) as gpu:
        yield dispatch, gpu


def check_phase4(run):
    campaign.validate_server_output(run)
    if not marker_path(run).resolve().is_relative_to(run):
        raise ValueError("Maintenance status must stay inside the registered run")
    plan = read_json(run / "plan.json")
    if plan.get("schema") != "phase4_suite_v1" or plan.get("shared_cpu_budget"):
        raise ValueError("Maintenance handoff supports frozen Phase 4 queues")


def check_quiescent(run, record, *, gpus=("0", "1")):
    if (read_json(run / "controller.json") != record["original_controller"]["registration"]
            or same_process(record["original_controller"])):
        raise RuntimeError("Original dispatch controller has not exited at this maintenance boundary")
    if live_tasks(record):
        raise RuntimeError("Tracked project tasks are still alive")
    if not all(campaign.gpu_idle(gpu) for gpu in gpus):
        if gpus == ("0", "1"):
            raise RuntimeError("GPU 0 and GPU 1 must both be idle")
        raise RuntimeError(f"Required maintenance GPUs must be idle: {', '.join(gpus)}")


def pause_dispatch(run, maintenance_id, requested):
    check_phase4(run)
    pidfd_preflight = pidfd_compat.require_pidfd()
    home = marker_path(run).parent
    home.mkdir(exist_ok=True)
    with campaign.controller_lock(home, "operations.lock"):
        record = read_marker(run)
        if record.get("status") not in OPEN:
            if (home / "maintenance" / (maintenance_id + ".json")).exists():
                raise ValueError("Choose a unique maintenance ID")
            before_status = read_json(run / "status.json")
            if before_status["status"] != "running":
                raise RuntimeError("A new maintenance handoff requires the running Phase 4 controller")
            earlier_pause = campaign.optional_json(home / "pause.json") or {}
            if earlier_pause.get("status") in {"stopping", "paused"}:
                raise RuntimeError("Resolve the existing targeted pause before requesting a handoff")
            selected_evals(read_json(run / "queue.json")["jobs"], requested)
            record = {"id": maintenance_id, "status": "requested", "requested_at": timestamp(),
                      "requested_evals": sorted(set(requested)), "original_controller": original_controller(run),
                      "before_status": before_status,
                      "pidfd_preflight": pidfd_preflight,
                      "tracked_processes": {}}
            publish(run, record)
        elif record["id"] != maintenance_id or record["requested_evals"] != sorted(set(requested)):
            raise ValueError("Retry the same maintenance ID and evaluation list")
        if record["status"] == "paused":
            with run_locks(run, run):
                check_pause_receipt(run, maintenance_id, record)
            return record
        handoff(run, record)
        with run_locks(run, run):
            if (read_json(run / "controller.json") != record["original_controller"]["registration"]
                    or same_process(record["original_controller"])):
                raise RuntimeError("A dispatcher still owns this queue")
            jobs = read_json(run / "queue.json")["jobs"]

            def observe(active):
                before = dict(record["tracked_processes"])
                track_jobs(run, active, record["tracked_processes"])
                if before != record["tracked_processes"]:
                    publish(run, record)

            if not record.get("drain_started_at"):
                record["drain_started_at"] = timestamp()
                publish(run, record)
            try:
                result = campaign.execute_queue(
                    run, jobs, len(read_json(run / "tokens.json")),
                    poll_seconds=2,
                    command_builder=lambda job, _run, _by_id, frames: frozen_controller_call(run, "command", [job, frames]),
                    reporter=lambda _run, _jobs: frozen_controller_call(run, "report"),
                    managed_resources=(home / "current.json").is_file(),
                    drain_evals=set(record["allowed_evals"]), observe_jobs=observe)
                if result != PAUSED or any(job["status"] == "running" for job in jobs):
                    raise RuntimeError("Drain did not confirm that new dispatch has stopped")
                check_quiescent(run, record)
                record.pop("last_error", None)
                record.update(status="paused", paused_at=timestamp(), queue_sha256=sha256(run / "queue.json"),
                              evaluations={job["id"]: job["status"] for job in jobs
                                           if job["id"] in record["allowed_evals"]})
                campaign.atomic_json(run / "status.json", {**record.get("before_status", {}),
                                                          "status": PAUSED, "maintenance_id": maintenance_id,
                                                          "paused_at": record["paused_at"]})
                publish(run, record)
            except BaseException as error:
                record.update(status="draining", last_error=str(error), last_error_at=timestamp())
                publish(run, record)
                raise
        return record


def check_pause_receipt(run, maintenance_id, record, *, gpus=("0", "1")):
    status = read_json(run / "status.json")
    if (record.get("id") != maintenance_id or record.get("status") != "paused"
            or status.get("status") != PAUSED or status.get("maintenance_id") != maintenance_id
            or record.get("queue_sha256") != sha256(run / "queue.json")):
        raise RuntimeError("Maintenance acknowledgement is missing, stale or belongs to a different ID")
    if any(job["status"] == "running" for job in read_json(run / "queue.json")["jobs"]):
        raise RuntimeError("Queue still records running tasks")
    if gpus == ("0", "1"):
        check_quiescent(run, record)
    else:
        check_quiescent(run, record, gpus=gpus)


def release_dispatch(run, maintenance_id, *, abandon=False):
    check_phase4(run)
    with campaign.controller_lock(marker_path(run).parent, "operations.lock"):
        record = read_marker(run)
        if record.get("id") != maintenance_id or record.get("status") not in OPEN:
            raise RuntimeError("No matching open maintenance window")
        if same_process(record["original_controller"]):
            if not abandon or record["status"] == "paused":
                raise RuntimeError("The original dispatcher is still alive")
            original = record["original_controller"]
            if read_json(run / "controller.json") != original["registration"]:
                raise RuntimeError("A different controller registered during maintenance")
            pidfd_compat.require_pidfd()
            with ExitStack() as stack:
                fd = resources.open_pid(stack, original["pid"], original["identity"])
                resources.send(fd, signal.SIGCONT)
            record.update(status="cancelled", released_at=timestamp())
            publish(run, record)
            return record
        with run_locks(run, run):
            if abandon:
                track_jobs(run, read_json(run / "queue.json")["jobs"], record["tracked_processes"])
                check_quiescent(run, record)
            else:
                check_pause_receipt(run, maintenance_id, record)
            # Publish a closed lease before updating the top-level queue status.
            record.update(status="released", released_at=timestamp(), abandoned=abandon)
            publish(run, record)
            current = read_json(run / "status.json")
            if current.get("status") not in {"completed", "completed_with_failures", "failed"} or any(
                    job["status"] not in campaign.TERMINAL for job in read_json(run / "queue.json")["jobs"]):
                campaign.atomic_json(run / "status.json", {**record.get("before_status", {}),
                                                          "status": "maintenance_released",
                                                          "maintenance_id": maintenance_id,
                                                          "released_at": record["released_at"]})
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    cmd = parser.add_subparsers(dest="action", required=True)
    cmd.add_parser("status")
    request = cmd.add_parser("drain")
    request.add_argument("--id", required=True)
    request.add_argument("--authorize", required=True, action="store_true")
    request.add_argument("--eval", action="append", default=[])
    release = cmd.add_parser("release")
    release.add_argument("--id", required=True)
    release.add_argument("--authorize", required=True, action="store_true")
    release.add_argument("--abandon-drain", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    if args.action == "status":
        record = read_marker(run)
    elif not SAFE_ID.fullmatch(args.id):
        parser.error("Provide a safe maintenance ID")
    elif args.action == "drain":
        record = pause_dispatch(run, args.id, args.eval)
    else:
        record = release_dispatch(run, args.id, abandon=args.abandon_drain)
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
