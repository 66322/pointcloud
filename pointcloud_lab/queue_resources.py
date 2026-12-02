"""Versioned execution settings and a targeted performance pause for Phase 4."""
import argparse
from collections import Counter
from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
import re
import select
import signal
import time
from uuid import uuid4

from . import campaign
from .common import fresh_dir, git_state, read_json, timestamp, write_json
from .phase4_methods import POINT_ONLY_METHODS
from .training_protocol import validate_protocol


def option(command, key):
    return command[command.index(key) + 1] if key in command else None


def proc_args(pid):
    try:
        return [os.fsdecode(part) for part in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if part]
    except FileNotFoundError:
        return []


def proc_identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else [
            Path("/proc/sys/kernel/random/boot_id").read_text().strip(), fields[19]]
    except FileNotFoundError:
        return None


def job_process_matches(pid, job, run):
    args = proc_args(pid)
    expected = job.get("process_identity")
    if not args or (expected and proc_identity(pid) != expected):
        return False
    if option(args, "--job") == job["id"] and option(args, "--queue") == str(run / "queue.json"):
        return True
    return option(args, "--out") == job["output"]


def never_started(job):
    return not (job.get("started_at") or job.get("pid") or job.get("command")
                or job.get("resume_checkpoint") or job.get("resume_temporal"))


def validate_cache(value, key, paths):
    root = Path(value).resolve(strict=True)
    campaign.validate_server_output(root)
    manifest = read_json(root / "manifest.json")
    expected = {"train"} if key == "decoded_train_cache" else {"val", "test"}
    if (manifest.get("schema") != 1 or manifest.get("status") != "ready"
            or manifest.get("split") not in expected
            or manifest.get("dataset", {}).get("data_root") != str(Path(paths["data_root"]).resolve())
            or not manifest["dataset"].get("with_images")
            or manifest.get("upstream_git") != git_state(paths["ditr_root"])):
        raise ValueError(f"Cache is incompatible with the frozen dataset or upstream checkout: {root}")
    return str(root)


def stage(run, changes):
    from .maintenance import OPEN, read_marker

    home = run / "resources"
    home.mkdir(exist_ok=True)
    with campaign.controller_lock(home, "operations.lock"), campaign.controller_lock(home, "policy.lock"):
        if read_marker(run).get("status") in OPEN:
            raise RuntimeError("Release maintenance before staging a resource revision")
        current = campaign.optional_json(home / "current.json") or {}
        settings = {**current.get("settings", {}), **changes}
        for key, value in settings.items():
            if key in {"workers", "prefetch_factor"}:
                if type(value) is not int or value < (0 if key == "workers" else 1):
                    raise ValueError(f"Invalid {key}: {value}")
                continue
            if key not in {"decoded_train_cache", "decoded_val_cache"}:
                raise ValueError(f"Unsupported resource setting {key}")
            if value is not None:
                settings[key] = validate_cache(value, key, read_json(run / "paths.json"))
        jobs = read_json(run / "queue.json")["jobs"]
        pause = campaign.optional_json(home / "pause.json") or {}
        eligible = [job["id"] for job in jobs if
                    (job["status"] == "pending" and never_started(job))
                    or (pause.get("status") == "paused" and job["status"] == "paused")]
        revision = {"id": uuid4().hex, "requested_at": timestamp(), "settings": settings,
                    "eligible_job_ids": eligible}
        revisions = home / "revisions"
        revisions.mkdir(exist_ok=True)
        campaign.atomic_json(revisions / (revision["id"] + ".json"), revision)
        campaign.atomic_json(home / "current.json", revision)
        return {"revision": revision["id"], "settings": settings, "eligible_jobs": len(eligible)}


def loader_budget(observed):
    """Divide a host snapshot between two jobs and reserve a controller and CPU diagnostic."""
    io = next((line for line in (observed.get("io_pressure") or "").splitlines()
               if line.startswith("some ")), "")
    pressure = re.search(r"avg10=([0-9.]+)", io)
    return {
        "cores": observed["cpu_budget"], "controller_threads": 1, "cpu_diagnostic_slots": 1,
        "gpu_main_threads": 2, "worker_threads": 1,
        "memory_available_bytes": observed.get("memory", {}).get("conservative_available_bytes"),
        "shm_free_bytes": (observed.get("shm") or {}).get("free"),
        "io_pressure_avg10_pct": float(pressure[1]) if pressure else None,
        "data_storage": observed.get("storage", {}),
    }


def limit_loader(workers, prefetch, batch, budget):
    """Reserve bounded in-flight NumPy batches, leaving half of available RAM to other work."""
    mib = 1024**2
    core_limit = max(0, (int(budget["cores"]) - budget["controller_threads"]
                         - budget["cpu_diagnostic_slots"] - budget["gpu_main_threads"]) // 2)
    limits = {"shared_cpu": core_limit}
    memory = budget["memory_available_bytes"]
    if memory is not None:
        # Planning estimate, recorded alongside worker allocations. Actual peaks require profiling.
        limits["host_memory"] = memory // (4 * mib * (192 + prefetch * batch * 24))
    shm = budget["shm_free_bytes"]
    if shm is not None:
        # NumPy pipe transport does not use tensor shared storage. Allow room for process IPC.
        limits["shared_memory_ipc"] = shm // (2 * mib)
    if (budget["io_pressure_avg10_pct"] or 0) >= 10:
        limits["io_pressure"] = 4
    applied = min(workers, *limits.values())
    return applied, limits, [key for key, limit in limits.items() if limit == applied < workers]


def cpu_slots(job):
    settings = job.get("resources", {}).get("settings", {})
    return 1 + settings.get("workers", 0) + settings.get("io_workers", 0) + bool(settings.get("prefetch_frames"))


def effective_command(job, run, command, profile=None, *, shared_cpu=None):
    """Freeze exact input files before dispatching. A resumed job keeps those paths."""
    saved = job.get("resources")
    if saved:
        for key, flag in (("protocol_file", "--protocol"), ("paths_file", "--paths")):
            if saved.get(key):
                command[command.index(flag) + 1] = saved[key]
        for key in ("io_workers", "prefetch_frames"):
            value = saved.get("settings", {}).get(key)
            flag = "--" + key.replace("_", "-")
            if value is not None:
                if flag in command:
                    command[command.index(flag) + 1] = str(value)
                else:
                    command.extend((flag, str(value)))
        return command
    train = "pointcloud_lab.train" in command
    evaluate = "pointcloud_lab.evaluate" in command and job.get("condition") != "stf_val"
    protocol_file, paths_file = option(command, "--protocol"), option(command, "--paths")
    protocol = read_json(protocol_file) if train else {}
    paths = read_json(paths_file) if train or evaluate else {}
    cache_key = "decoded_train_cache" if train else "decoded_val_cache"
    model = job.get("het_model", job.get("method"))
    cache_allowed = (train or evaluate) and (model not in POINT_ONLY_METHODS or
                                            (train and model == "het_lidar_distill"))
    effective = {}
    if train:
        effective.update(workers=protocol["workers"], prefetch_factor=protocol["prefetch_factor"])
    launch_request = profile.get("settings", {}) if profile and job["id"] in profile["eligible_job_ids"] else {}
    requested, limits, reductions = {}, {}, []
    if cache_allowed:
        effective[cache_key] = paths.get(cache_key)
    baseline = dict(effective)
    if profile and job["id"] in profile["eligible_job_ids"] and never_started(job):
        effective.update({k: v for k, v in profile["settings"].items() if k in effective})
    revision = profile["id"] if effective != baseline else None
    if train:
        requested = {key: {"value": effective[key],
                           "source": ("launch_override" if profile and profile.get("id") == "launch"
                                      else "resource_revision") if key in launch_request and never_started(job)
                           else "protocol_default"} for key in ("workers", "prefetch_factor")}
    phase5 = isinstance(shared_cpu, dict)
    if phase5 and train:
        workers, limits, reductions = limit_loader(effective["workers"], effective["prefetch_factor"],
                                                  protocol["batch_size"], shared_cpu)
        if reductions:
            effective["workers"] = workers
            revision = (revision + "-" if revision else "") + "shared-budget"
    if phase5 and evaluate:
        # The eval input pipeline uses a separate prefetch thread in addition to raw I/O threads.
        capacity = max(0, (int(shared_cpu["cores"]) - 4) // 2)
        prefetch_frames = int(option(command, "--prefetch-frames") or 1)
        effective["prefetch_frames"] = int(capacity > 0) * prefetch_frames
        effective["io_workers"] = min(2, max(0, capacity - int(effective["prefetch_frames"] > 0)))
        if (shared_cpu["io_pressure_avg10_pct"] or 0) >= 10 and effective["io_workers"]:
            effective["io_workers"] = 0
            reductions.append("io_pressure")
        if capacity < 3:
            reductions.append("shared_cpu")
        memory = shared_cpu["memory_available_bytes"]
        if memory is not None and memory < 2 * 1024**3 and (effective["io_workers"] or effective["prefetch_frames"]):
            effective.update(io_workers=0, prefetch_frames=0)
            reductions.append("host_memory")
        for key in ("io_workers", "prefetch_frames"):
            flag = "--" + key.replace("_", "-")
            if flag in command:
                command[command.index(flag) + 1] = str(effective[key])
            else:
                command.extend((flag, str(effective[key])))
    if shared_cpu is not None and not phase5 and (train or evaluate):
        # Reserve one controller/CPU slot plus the two main GPU processes.
        # Worker count can be zero on a tightly constrained host.
        per_gpu = max(0, (int(shared_cpu) - 3) // 2)
        if train and effective["workers"] > per_gpu:
            effective["workers"] = per_gpu
            revision = (revision + "-shared-cpu") if revision else "shared-cpu"
        if evaluate:
            effective["io_workers"] = min(2, max(0, per_gpu - 1))
            command.extend(("--io-workers", str(effective["io_workers"])))
    if revision:
        if not re.fullmatch(r"[\w-]+", job["id"]):
            raise ValueError("Unsafe job identifier")
        directory = run / "resources" / "effective" / job["id"] / revision
        directory.mkdir(parents=True, exist_ok=True)
        if train and any(effective[key] != baseline[key] for key in ("workers", "prefetch_factor")):
            protocol_file = str(directory / "protocol.json")
            protocol.update(workers=effective["workers"], prefetch_factor=effective["prefetch_factor"])
            campaign.atomic_json(protocol_file, validate_protocol(protocol))
            command[command.index("--protocol") + 1] = protocol_file
        if cache_allowed and effective[cache_key] != baseline[cache_key]:
            paths_file = str(directory / "paths.json")
            paths[cache_key] = effective[cache_key]
            campaign.atomic_json(paths_file, paths)
            command[command.index("--paths") + 1] = paths_file
    job["resources"] = {"revision": revision, "recorded_at": timestamp(), "settings": effective,
                        "protocol_file": protocol_file, "paths_file": paths_file}
    if shared_cpu is not None:
        job["resources"]["observed_shared_cpu_budget"] = shared_cpu["cores"] if phase5 else shared_cpu
    if phase5:
        job["resources"].update(shared_budget=shared_cpu, requested=requested, worker_limits=limits,
                                reduction_reasons=reductions, main_processes=1)
        if train and not effective["workers"]:
            job["resources"]["reduction_reasons"].append("prefetch_inapplicable_without_workers")
    if train:
        job["resources"]["settings"].update(
            batch_size=protocol["batch_size"], seed=protocol["seed"], pin_memory=True,
            persistent_workers=bool(effective["workers"]), transport="numpy",
            prefetch_factor_effective=effective["prefetch_factor"] if effective["workers"] else None,
            worker_threads=1 if effective["workers"] else 0, non_blocking=True,
        )
    return command


def open_pid(stack, pid, identity):
    if not identity or proc_identity(pid) != identity:
        raise RuntimeError(f"Process identity no longer matches PID {pid}")
    fd = os.pidfd_open(pid)
    stack.callback(os.close, fd)
    if proc_identity(pid) != identity:
        raise RuntimeError(f"Process changed while opening PID {pid}")
    return fd


def alive_fd(fd):
    poll = select.poll()
    poll.register(fd, select.POLLIN)
    return not poll.poll(0)


def send(fd, sig):
    if alive_fd(fd):
        try:
            signal.pidfd_send_signal(fd, sig)
        except ProcessLookupError:
            pass


def stopped(pid, fd):
    send(fd, signal.SIGSTOP)
    deadline = time.monotonic() + 10
    while alive_fd(fd) and time.monotonic() < deadline:
        stat = Path(f"/proc/{pid}/stat")
        try:
            if stat.read_text().rsplit(")", 1)[1].split()[0] == "T":
                return
        except FileNotFoundError:
            break
        time.sleep(.05)
    if alive_fd(fd):
        raise RuntimeError(f"PID {pid} did not reach a stopped state")


def child_pids(pid):
    children = set()
    for path in Path(f"/proc/{pid}/task").glob("*/children"):
        try:
            children.update(int(child) for child in path.read_text().split())
        except FileNotFoundError:
            continue
    return children


def wait_exit(fds, seconds=20):
    deadline = time.monotonic() + seconds
    while any(alive_fd(fd) for fd in fds) and time.monotonic() < deadline:
        time.sleep(.1)
    if any(alive_fd(fd) for fd in fds):
        raise RuntimeError("Targeted processes are still exiting. Inspect the pause receipt and rerun pause.")


def stop_jobs(run, jobs, record, receipt):
    with ExitStack() as stack:
        targets = {}
        def freeze_tree(pid, identity, job_id):
            if pid in targets or not identity:
                return
            fd = open_pid(stack, pid, identity)
            stack.callback(send, fd, signal.SIGCONT)
            stopped(pid, fd)
            targets[pid] = (fd, identity, job_id)
            if alive_fd(fd):
                for child in child_pids(pid):
                    freeze_tree(child, proc_identity(child), job_id)
        for prior in record.get("processes", []):
            if proc_identity(prior["pid"]) == prior["identity"]:
                freeze_tree(prior["pid"], prior["identity"], prior["job"])
        for job in jobs:
            if job["status"] == "running" and job_process_matches(job["pid"], job, run):
                freeze_tree(job["pid"], proc_identity(job["pid"]), job["id"])
        record["processes"] = [{"pid": pid, "identity": identity, "job": job_id}
                               for pid, (_, identity, job_id) in targets.items()]
        campaign.atomic_json(receipt, record)
        for fd, _, _ in targets.values():
            send(fd, signal.SIGTERM)
        for fd, _, _ in targets.values():
            send(fd, signal.SIGCONT)
        wait_exit([fd for fd, _, _ in targets.values()])


def pause(run, *, already_stopped=False, job_ids=()):
    from .maintenance import OPEN, read_marker

    if not already_stopped and (not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal")):
        raise RuntimeError("Safe pause requires Linux pidfd support and Python 3.9+")
    home = run / "resources"
    home.mkdir(exist_ok=True)
    with campaign.controller_lock(home, "operations.lock"), ExitStack() as stack:
        if read_marker(run).get("status") in OPEN:
            raise RuntimeError("A maintenance handoff already controls dispatch")
        marker = home / "pause.json"
        previous = campaign.optional_json(marker) or {}
        if previous.get("status") == "paused":
            return previous
        if already_stopped:
            stack.enter_context(campaign.controller_lock(run))
            stack.enter_context(campaign.project_gpu_lock(run))
        continuing = previous.get("status") == "stopping"
        controller = read_json(run / "controller.json")
        pid = controller["pid"]
        args = proc_args(pid)
        fd = None
        if option(args, "-m") == "pointcloud_lab.campaign" and option(args, "--out") == str(run):
            if already_stopped:
                raise RuntimeError("Controller is still live. No stop signal was sent.")
            fd = open_pid(stack, pid, proc_identity(pid))
            stack.callback(send, fd, signal.SIGCONT)
            stopped(pid, fd)
            if proc_args(pid) != args:
                raise RuntimeError("Controller command changed while pausing")
        queue = read_json(run / "queue.json")
        jobs = queue["jobs"]
        if already_stopped and (any(job["status"] == "running" and job_process_matches(job["pid"], job, run)
                                    for job in jobs)
                                or not all(campaign.gpu_idle(gpu) for gpu in ("0", "1"))):
            raise RuntimeError("A child or GPU task is still live. No stop signal was sent.")
        recoverable = {job["id"] for job in jobs if job["status"] in {"running", "failed"}}
        if set(job_ids) - recoverable:
            raise ValueError("Explicit pause IDs must refer to running or failed queue jobs")
        if fd is not None and alive_fd(fd):
            registered = {job["pid"] for job in jobs if job["status"] == "running"
                          and job_process_matches(job["pid"], job, run)}
            unknown = {child for child in child_pids(pid) if proc_identity(child)} - registered
            if unknown:
                raise RuntimeError(f"Controller is between dispatch and registration or running a helper: {sorted(unknown)}. Retry pause.")
        if continuing:
            directory = Path(previous["receipt"]).parent
            record = read_json(previous["receipt"])
        else:
            directory = fresh_dir(home / "pauses" / uuid4().hex)
            record = {"id": directory.name, "reason": "performance_optimization", "requested_at": timestamp(),
                      "controller": controller, "status": "stopping"}
            for name, data in (("queue", queue), ("status", read_json(run / "status.json")),
                               ("controller", controller)):
                write_json(directory / f"{name}.before.json", data)
        receipt = directory / "receipt.json"
        campaign.atomic_json(receipt, record)
        campaign.atomic_json(marker, {"id": record["id"], "status": "stopping", "receipt": str(receipt)})
        if fd is not None:
            # The stopped scheduler cannot dispatch. This signal is exclusively
            # for its verified PID. The workers are dealt with under both locks.
            send(fd, signal.SIGKILL)
            wait_exit([fd])
        with (nullcontext() if already_stopped else ExitStack()) as locks:
            if not already_stopped:
                locks.enter_context(campaign.controller_lock(run))
                locks.enter_context(campaign.project_gpu_lock(run))
            if read_json(run / "controller.json") != controller:
                raise RuntimeError("Another controller registered during the pause")
            queue = read_json(run / "queue.json")
            jobs = queue["jobs"]
            if not already_stopped:
                stop_jobs(run, jobs, record, receipt)
            changed = []
            for job in jobs:
                if (job["status"] != "running" and job["id"] not in job_ids
                        and not (job["status"] == "paused" and job.get("pause_id") == record["id"])):
                    continue
                output = Path(job["output"])
                state = campaign.optional_json(output / "status.json")
                if state and (state.get("status") == "completed"
                              or state.get("status") == "failed" and job["id"] not in job_ids):
                    # Let the scheduler reconcile a terminal receipt as usual.
                    continue
                if job.get("command"):
                    effective_command(job, run, list(job["command"]))
                job.update(status="paused", pause_id=record["id"])
                changed.append({"id": job["id"], "pid": job.get("pid"), "output": job["output"],
                                "log": job.get("log"), "job_status_before_pause": state})
            record.update(status="paused", paused_at=timestamp(), jobs=changed)
            campaign.atomic_json(receipt, record)
            campaign.atomic_json(run / "queue.json", {**queue, "jobs": jobs, "updated_at": timestamp()})
            campaign.atomic_json(run / "status.json", {"status": "paused_for_performance",
                                 "paused_at": record["paused_at"], "pause_id": record["id"]})
            previous = {"id": record["id"], "status": "paused", "receipt": str(receipt),
                        "jobs_paused": len(changed)}
            campaign.atomic_json(marker, previous)
            return previous


def prepare_resume(run, jobs, restart_paused):
    marker = run / "resources" / "pause.json"
    pause_state = campaign.optional_json(marker) or {}
    if pause_state.get("status") == "stopping":
        raise RuntimeError("Pause has not finished. Complete the targeted pause before resuming.")
    for job in jobs:
        if job["status"] != "paused":
            continue
        output = Path(job["output"])
        checkpoint = ("model_resume.pth" if job.get("checkpoint_layout") == "split" else "model_last.pth")
        resume_train = not restart_paused and job["kind"] == "train" and (output / "model" / checkpoint).is_file()
        status = campaign.optional_json(output / "status.json") or {}
        resume_eval = (not restart_paused and job.get("diagnostic") == "ordered_memory"
                       and status.get("status") == "running"
                       and (output / "temporal_state.npz").is_file())
        history = {"pause_id": job["pause_id"], "previous_resources": job.get("resources"),
                   "previous_pid": job.get("pid"), "resumed_at": timestamp()}
        if resume_train or resume_eval:
            job["resume_checkpoint" if resume_train else "resume_temporal"] = True
        else:
            pause_dir = run / "resources" / "pauses" / job["pause_id"]
            archive = pause_dir / "outputs" / job["id"]
            archive.parent.mkdir(exist_ok=True)
            if output.exists():
                if archive.exists() or output.is_symlink() or output.parent != run / "jobs":
                    raise ValueError(f"Cannot move paused output into a unique audit directory: {output}")
                output.rename(archive)
            history["archived_output"] = str(archive) if archive.exists() else None
            # Explicit restart opts into a newly selected profile. A restart
            # because no checkpoint exists keeps the old execution settings.
            if restart_paused:
                job.pop("resources", None)
            for key in ("started_at", "pid", "command", "process_identity", "resume_checkpoint", "resume_temporal"):
                job.pop(key, None)
        job.setdefault("performance_pauses", []).append(history)
        job.update(status="pending")
    if pause_state.get("status") == "paused":
        return {**pause_state, "status": "resumed", "resumed_at": timestamp(), "restart_paused": restart_paused}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    action = parser.add_subparsers(dest="action", required=True)
    action.add_parser("pause")
    stopped_action = action.add_parser("record-pause", help="Register an already stopped queue without sending signals")
    stopped_action.add_argument("--job", action="append", default=[],
                                help="Explicitly include a manually interrupted task marked failed")
    action.add_parser("inspect")
    settings = action.add_parser("stage")
    settings.add_argument("--workers", type=int)
    settings.add_argument("--prefetch-factor", type=int)
    for key in ("train", "val"):
        settings.add_argument(f"--decoded-{key}-cache", help="Ready cache directory, or 'off'")
    args = parser.parse_args()
    run = Path(args.run).resolve()
    campaign.validate_server_output(run)
    if read_json(run / "plan.json").get("schema") != "phase4_suite_v1":
        raise ValueError("Resource updates require a Phase 4 unified queue")
    if args.action in {"pause", "record-pause"}:
        print(json.dumps(pause(run, already_stopped=args.action == "record-pause",
                               job_ids=getattr(args, "job", ()))))
    elif args.action == "stage":
        changes = {key: (None if value == "off" else value) for key, value in vars(args).items()
                   if key not in {"run", "action"} and value is not None}
        if not changes:
            parser.error("Provide at least one resource setting")
        print(json.dumps(stage(run, changes)))
    else:
        jobs = read_json(run / "queue.json")["jobs"]
        print("Queue", dict(Counter(job["status"] for job in jobs)))
        print("Controller", read_json(run / "controller.json"))
        print("Pause", campaign.optional_json(run / "resources" / "pause.json"))
        for job in jobs:
            if job["status"] in {"running", "paused", "failed"}:
                print(job["id"], job["status"], job.get("pid"), job.get("resources"))


if __name__ == "__main__":
    main()
