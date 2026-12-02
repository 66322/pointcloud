"""Authorized replacement of an existing drain: defer not-yet-started evaluations."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import sys

from . import campaign, maintenance, pidfd_compat, queue_resources as resources
from .common import read_json, timestamp


def verify_target(run, record, pid, identity, checkout):
    """Only the exact previous maintenance CLI, never a job or original controller."""
    if resources.proc_identity(pid) != identity or not identity:
        raise RuntimeError("Previous maintenance process identity does not match")
    argv = resources.proc_args(pid)
    prefix = ["-u", "-m", "pointcloud_lab.maintenance", "--run", str(run),
              "drain", "--id", record["id"], "--authorize"]
    tail = argv[1 + len(prefix):]
    if (argv[1:1 + len(prefix)] != prefix or len(tail) % 2
            or any(flag != "--eval" for flag in tail[::2])
            or sorted(set(tail[1::2])) != record["requested_evals"]):
        raise RuntimeError("Previous maintenance command does not match the registered drain")
    if (Path(f"/proc/{pid}/cwd").resolve(strict=True) != checkout
            or not os.path.samefile(f"/proc/{pid}/exe", sys.executable)):
        raise RuntimeError("Previous maintenance checkout or Python differs")
    if pid == record["original_controller"]["pid"]:
        raise RuntimeError("Refusing to target the original campaign controller")


def verify_boundary(run, record, pid=None):
    if record.get("status") != "draining" or not record.get("drain_started_at"):
        raise RuntimeError("Only a registered active drain can defer evaluations")
    if (read_json(run / "controller.json") != record["original_controller"]["registration"]
            or maintenance.same_process(record["original_controller"])):
        raise RuntimeError("Original controller has not completed handoff")
    jobs = read_json(run / "queue.json")["jobs"]
    by_id = {j["id"]: j for j in jobs}
    for key in record["allowed_evals"]:
        job = by_id[key]
        if (job["status"] != "pending" or not resources.never_started(job)
                or Path(job["output"]).exists()):
            raise RuntimeError(f"Evaluation is no longer untouched: {key}; leave the existing drain in place")
    if any(j["status"] == "running" and j["kind"] != "train" for j in jobs):
        raise RuntimeError("A non-training job is already running; leave the existing drain in place")
    if pid is not None and any(resources.proc_identity(child) for child in resources.child_pids(pid)):
        raise RuntimeError("Previous drain has a live helper or child; retry at a quiet dispatch boundary")
    maintenance.track_jobs(run, jobs, record["tracked_processes"])
    return jobs


def defer(run, maintenance_id, old_pid, checkout):
    """Replace only a verified drain process, preserving all registered training jobs."""
    maintenance.check_phase4(run)
    campaign.validate_server_output(checkout)
    if checkout == campaign.ROOT:
        raise ValueError("Use a new independent checkout, not the previous live maintenance checkout")
    pidfd_compat.require_pidfd()
    home = maintenance.marker_path(run).parent
    intent_path = home / "maintenance" / (maintenance_id + ".defer-evals.json")
    with campaign.controller_lock(home, "defer-evals.lock"):
        record = maintenance.read_marker(run)
        if record.get("id") != maintenance_id:
            raise RuntimeError("Maintenance ID does not match")
        if record.get("status") == "paused":
            return record
        prior = campaign.optional_json(intent_path)
        if prior and (prior["pid"] != old_pid or prior["checkout"] != str(checkout)):
            raise RuntimeError("Retry with the same previous drain PID and checkout")
        if not record.get("requested_evals"):
            if not prior or not record.get("eval_deferral"):
                raise RuntimeError("No matching recorded evaluation deferral")
        else:
            identity = prior["identity"] if prior else resources.proc_identity(old_pid)
            if identity and resources.proc_identity(old_pid) == identity:
                verify_target(run, record, old_pid, identity, checkout)
                with ExitStack() as stack:
                    fd = resources.open_pid(stack, old_pid, identity)
                    stack.callback(resources.send, fd, signal.SIGCONT)
                    resources.stopped(old_pid, fd)
                    verify_target(run, record, old_pid, identity, checkout)
                    # Re-read after stopping: the previous CLI may have saved a new queue state.
                    record = maintenance.read_marker(run)
                    if record.get("id") != maintenance_id:
                        raise RuntimeError("Maintenance ID changed during handoff")
                    verify_boundary(run, record, old_pid)
                    if prior and (prior["requested_evals"] != record["requested_evals"]
                                  or prior["allowed_evals"] != record["allowed_evals"]):
                        raise RuntimeError("Evaluation selection changed since the deferral request")
                    intent = prior or {"id": maintenance_id, "pid": old_pid, "identity": identity,
                                       "checkout": str(checkout), "requested_evals": record["requested_evals"],
                                       "allowed_evals": record["allowed_evals"], "requested_at": timestamp()}
                    campaign.atomic_json(intent_path, intent)
                    resources.send(fd, signal.SIGKILL)
                    resources.wait_exit([fd])
            elif not prior:
                raise RuntimeError("Previous drain is no longer live and no deferral intent exists")
            else:
                intent = prior
            # The old process cannot publish after this point. Both old locks
            # must be released before changing the maintenance selection.
            with campaign.controller_lock(home, "operations.lock"), maintenance.run_locks(run, run):
                record = maintenance.read_marker(run)
                if record.get("id") != maintenance_id or record.get("requested_evals") != intent["requested_evals"] or record.get("allowed_evals") != intent["allowed_evals"]:
                    raise RuntimeError("Maintenance selection changed; do not overwrite it")
                verify_boundary(run, record)
                record.update(requested_evals=[], allowed_evals=[],
                              deferred_evals=intent["allowed_evals"],
                              eval_deferral={**intent, "applied_at": timestamp()})
                maintenance.publish(run, record)
        # Re-adopt the same recorded tasks using the existing no-evaluation
        # drain path; normal receipt and two-GPU safety checks still apply.
        return maintenance.pause_dispatch(run, maintenance_id, [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--old-pid", type=int, required=True)
    parser.add_argument("--old-checkout", type=Path, required=True)
    parser.add_argument("--authorize", required=True, action="store_true")
    args = parser.parse_args()
    if not maintenance.SAFE_ID.fullmatch(args.id) or args.old_pid <= 1:
        parser.error("Provide a safe maintenance ID and previous maintenance PID")
    print(json.dumps(defer(args.run.resolve(strict=True), args.id, args.old_pid,
                           args.old_checkout.resolve(strict=True)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
