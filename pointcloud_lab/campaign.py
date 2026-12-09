"""Persistent two-GPU continuation queue, with independent failure isolation.

No Torch import in the controller. The older frozen queue finishes normally;
completed same-budget work is reused. Every new GPU job runs from this queue's
own code/config snapshot and has an independent output directory.
"""
import argparse
from collections import deque
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from .common import fresh_dir, git_state, load_infos, read_json, replace_record, timestamp, write_json
from .eval_conditions import condition_description
from .run_training import training_command, validation_command
from .training_protocol import validate_protocol

ROOT = Path(__file__).resolve().parents[1]
DONE = {"completed", "reused"}
TERMINAL = DONE | {"failed", "blocked"}


def atomic_json(path, payload):
    path = Path(path)
    write_json(str(path) + ".tmp", payload)
    replace_record(str(path) + ".tmp", path)


def optional_json(path):
    try:
        return read_json(path)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def validate_plan(plan):
    required = {"id", "screen_protocol", "medium_epochs", "medium_methods", "robust_methods",
                "robust_camera_counts", "projection_methods", "projection_shift_x"}
    if not required <= set(plan) or set(plan) - required - {"local_occlusion"}:
        raise ValueError(f"Queue plan keys must be {sorted(required)}")
    protocol = validate_protocol(plan["screen_protocol"])
    for key in ("medium_methods", "robust_methods", "projection_methods"):
        methods = plan[key]
        if len(methods) != len(set(methods)) or set(methods) - set(protocol["methods"]):
            raise ValueError(f"{key} requires unique screened methods")
        if methods and "control" not in methods:
            raise ValueError(f"{key} must include its matched control")
    if (not isinstance(plan["medium_epochs"], int)
            or plan["medium_epochs"] <= protocol["epochs"]):
        raise ValueError("Medium budget must exceed screen epochs")
    counts = plan["robust_camera_counts"]
    if len(counts) != len(set(counts)) or set(counts) - {0, 1, 3}:
        raise ValueError("Unique missing-camera counts from 0,1,3 required")
    local = plan.get("local_occlusion")
    if local and (not {"methods", "patterns", "fractions"} == set(local)
                  or not set(local["methods"]) <= set(protocol["methods"])
                  or "control" not in local["methods"] or len(set(local["methods"])) != len(local["methods"])
                  or not set(local["patterns"]) <= {"box", "stripe"}
                  or len(set(local["patterns"])) != len(local["patterns"])
                  or len(set(local["fractions"])) != len(local["fractions"])
                  or any(f not in {.25, .5} for f in local["fractions"])):
        raise ValueError("Local occlusion requires supported conditions and a matched control")
    return plan


def make_jobs(plan, output):
    jobs = []
    def add(name, kind, phase, method, dependencies=(), **condition):
        jobs.append(dict(id=name, kind=kind, phase=phase, method=method,
                         dependencies=list(dependencies), status="pending",
                         output=str(output / "jobs" / name), **condition))
    for method in plan["screen_protocol"]["methods"]:
        train = f"screen_{method}_train"
        add(train, "train", "screen", method)
        add(f"screen_{method}_clean", "eval", "screen", method, [train],
            train_job=train, condition="clean", camera_count=6, shift_x=0.0)
    for method in plan["robust_methods"]:
        train = f"screen_{method}_train"
        for count in plan["robust_camera_counts"]:
            add(f"robust_{method}_cam{count}", "eval", "robust", method, [train],
                train_job=train, condition=f"camera_{count}", camera_count=count, shift_x=0.0)
    for method in plan["projection_methods"]:
        train = f"screen_{method}_train"
        add(f"projection_{method}_shift", "eval", "projection", method, [train],
            train_job=train, condition="pixel_shift_x", camera_count=6,
            shift_x=plan["projection_shift_x"])
    local = plan.get("local_occlusion")
    if local:
        for method in local["methods"]:
            train = f"screen_{method}_train"
            for pattern in local["patterns"]:
                for fraction in local["fractions"]:
                    name = f"{pattern}_{int(fraction * 100)}pct"
                    add(f"robust_{method}_{name}", "eval", "robust", method, [train], train_job=train,
                        condition=name, camera_count=6, shift_x=0., local_pattern=pattern, local_fraction=fraction)
    for method in plan["medium_methods"]:
        train = f"medium_{method}_train"
        add(train, "train", "medium", method, [f"screen_{method}_clean"])
        add(f"medium_{method}_clean", "eval", "medium", method, [train],
            train_job=train, condition="clean", camera_count=6, shift_x=0.0)
    return jobs


def dependency_state(job, by_id):
    states = [by_id[key]["status"] for key in (*job["dependencies"], *job.get("review_controls", ()))]
    if any(state in {"failed", "blocked"} for state in states):
        return "blocked"
    return "ready" if all(state in DONE for state in states) else "waiting"


def same_budget(left, right):
    execution = {"id", "methods", "workers", "prefetch_factor", "profile_steps"}
    return ({k: v for k, v in left.items() if k not in execution}
            == {k: v for k, v in right.items() if k not in execution})


def reuse_campaign_results(jobs, prior, protocol, paths, tokens):
    """Reuse matching completed nodes from a prior campaign, including its 10ep nodes.

    Only treatments with unchanged implementations are eligible. Evaluation reuse also
    requires the very same training artifact, validation frames and input condition.
    """
    previous = optional_json(prior / "queue.json")
    old_paths = optional_json(prior / "paths.json")
    cache_keys = {"decoded_train_cache", "decoded_val_cache"}
    current_paths = {k: v for k, v in paths.items() if k not in cache_keys}
    original_paths = {k: v for k, v in (old_paths or {}).items() if k not in cache_keys}
    if not previous or not old_paths or original_paths != current_paths:
        return []
    if optional_json(prior / "tokens.json") != tokens:
        return []
    allowed = {"control", "mean", "bilinear", "camera_dropout", "whole_camera_dropout",
               "camera_dropout_half", "uniform_camera_dropout"}
    by_id = {job["id"]: job for job in jobs}
    old_by_id = {job["id"]: job for job in previous["jobs"]}
    reused = []
    for job in jobs:
        if job["status"] != "pending" or job["phase"] not in {"screen", "robust"} or job["method"] not in allowed:
            continue
        for old in previous["jobs"]:
            if old["status"] not in DONE or (old["kind"], old["method"]) != (job["kind"], job["method"]):
                continue
            source = Path(old.get("source", old["output"]))
            training = source if job["kind"] == "train" else Path(
                old_by_id[old["train_job"]].get("source", old_by_id[old["train_job"]]["output"]))
            saved = optional_json(training / "experiment.json")
            if not saved or saved["method"] != job["method"] or not same_budget(saved["protocol"], protocol):
                continue
            state, summary = optional_json(source / "status.json"), optional_json(source / "summary.json")
            if not state or state["status"] != "completed" or summary is None:
                continue
            if not (training / "model/model_last.pth").is_file():
                continue
            if job["kind"] == "eval":
                if not {"miou_pct", "macc_pct", "oa_pct"}.issubset(summary):
                    continue
                selected = by_id[job["train_job"]]
                if selected["status"] != "reused" or Path(selected["output"]).resolve() != training.resolve():
                    continue
                provenance = optional_json(source / "provenance.json")
                expected = condition_description(job["camera_count"], job["shift_x"])
                if (not provenance or provenance.get("tokens") != tokens
                        or provenance.get("experiment", {}).get("assignment", "official") != "official"
                        or provenance.get("evaluation_condition") != expected
                        or old.get("camera_count") != job["camera_count"]
                        or old.get("shift_x") != job["shift_x"]):
                    continue
            job.update(status="reused", reused_from=str(source), output=str(source), summary=summary,
                       reuse_reason="completed prior campaign; matched method, budget, dataset and evaluation")
            reused.append(job["id"])
            break
    return reused


def reuse_prior(jobs, prior, protocol, paths, tokens):
    """Only reuse completed artifacts with matching budget, machine paths/tokens."""
    reused = [job["id"] for job in jobs if job["status"] == "reused"]
    prior_protocol = optional_json(prior / "protocol.json")
    prior_paths = optional_json(prior / "paths.json")
    prior_tokens = optional_json(prior / "tokens.json")
    if (prior_protocol is None or not same_budget(protocol, prior_protocol)
            or prior_paths != paths or prior_tokens != tokens):
        return {"reused": reused, "reason": "prior common budget/paths/tokens do not match; retained saved reuse"}
    for job in jobs:
        if job["phase"] != "screen" or job["status"] != "pending":
            continue
        candidate = prior / job["method"] / ("train" if job["kind"] == "train" else "val")
        status = optional_json(candidate / "status.json")
        summary = optional_json(candidate / "summary.json")
        if not status or status.get("status") != "completed" or summary is None:
            continue
        training = prior / job["method"] / "train"
        saved = optional_json(training / "experiment.json")
        if (not saved or saved.get("method") != job["method"]
                or not same_budget(saved["protocol"], protocol)):
            continue
        if not (training / "model/model_last.pth").is_file():
            continue
        if job["kind"] == "eval":
            provenance = optional_json(candidate / "provenance.json")
            if (not provenance or provenance.get("tokens") != tokens
                    or provenance.get("experiment", {}).get("assignment", "official") != "official"):
                continue
            condition = provenance.get("evaluation_condition")
            if condition and (condition["camera_count"] != 6 or condition["pixel_shift_x"] != 0):
                continue
            if not {"miou_pct", "macc_pct", "oa_pct"}.issubset(summary):
                continue
        job.update(status="reused", output=str(candidate), summary=summary,
                   reused_from=str(candidate), ended_at=timestamp())
        reused.append(job["id"])
    return {"reused": reused, "reason": "completed same-budget prior artifacts"}


def gpu_idle(gpu):
    result = subprocess.run(
        ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10, check=True)
    return not result.stdout.strip()


def process_alive(pid, output=None):
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        return windows_process_alive(pid)
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError):
        return False
    except PermissionError:
        return True

    process = Path(f"/proc/{pid}")
    if not Path("/proc/self/stat").exists():
        return True
    try:
        fields = (process / "stat").read_bytes().rsplit(b") ", 1)[-1].split()
        if not fields or fields[0] in {b"Z", b"X"}:
            return False
        if output is None:
            return True
        args = [os.fsdecode(arg) for arg in (process / "cmdline").read_bytes().split(b"\0") if arg]
        if "--out" not in args or args.index("--out") + 1 == len(args):
            return False
        declared = Path(args[args.index("--out") + 1])
        cwd = (process / "cwd").resolve(strict=True)
        return (cwd / declared).resolve() == Path(output).resolve()
    except (FileNotFoundError, ProcessLookupError):
        return False
    except PermissionError:
        return True


def windows_process_alive(pid):
    # os.kill(pid, 0) sends a console event on Windows. Wait on a read-only
    # process handle instead, requiring only the SYNCHRONIZE access right.
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if not handle:
        return ctypes.get_last_error() == 5  # Access denied is inconclusive.
    try:
        return kernel.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT
    finally:
        kernel.CloseHandle(handle)


def controller_lock(output, filename="controller.lock", *, shared=False):
    """An OS-held lock prevents two resumed controllers from sharing a queue."""
    lockfile = output / filename
    if lockfile.is_symlink():
        raise ValueError(f"Controller locks cannot be symlinks: {lockfile}")
    stream = lockfile.open("a+b")
    if stream.tell() == 0:
        stream.write(b"0")
        stream.flush()
    stream.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            if shared:
                raise ValueError("Shared GPU diagnostic locks require Linux flock")
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
            fcntl.flock(stream, mode | fcntl.LOCK_NB)
    except (OSError, ValueError) as error:
        stream.close()
        if isinstance(error, ValueError):
            raise
        raise RuntimeError(f"A controller already owns {output / filename}")
    return stream


def validate_server_output(output):
    if not Path(output).resolve().is_relative_to(Path("/home/jovyan/zzx").resolve()):
        raise ValueError("GPU outputs must stay under /home/jovyan/zzx/")


def project_gpu_lock(output, *, shared=False, diagnostic_gpu=None):
    """Formal/legacy owners take the original gate; diagnostics also lock a device."""
    if sys.platform != "linux":
        raise ValueError("GPU controllers run on the authorized Linux server")
    project = Path("/home/jovyan/zzx/pointcloud").resolve()
    if not project.is_relative_to(Path("/home/jovyan/zzx").resolve()):
        raise ValueError("Project root must remain inside the authorized server tree")
    validate_server_output(output)
    if diagnostic_gpu is not None:
        if shared or diagnostic_gpu not in {"0", "1"}:
            raise ValueError("Device locks are exclusive and limited to GPU 0/1")
        return controller_lock(project, f".gpu{diagnostic_gpu}.diagnostic.lock")
    return controller_lock(project, ".gpu01.controller.lock", shared=shared)


class AdoptedProcess:
    """Observe, without killing, a job from an interrupted controller."""
    def __init__(self, job, run=None):
        self.pid, self.output = job["pid"], Path(job["output"])
        self.returncode = None
        self.job, self.run = job, run

    def poll(self):
        if self.run is not None:
            from .queue_resources import job_process_matches
            alive = job_process_matches(self.pid, self.job, self.run)
        else:
            alive = process_alive(self.pid, self.output)
        if alive:
            return None
        status = optional_json(self.output / "status.json")
        self.returncode = 0 if status and status.get("status") == "completed" else 1
        return self.returncode


def job_command(job, output, by_id, frame_count):
    if job["kind"] == "train":
        command = training_command(
            output / "paths.json", output / f"{job['phase']}_protocol.json",
            job["method"], job["gpu"], job["output"])
        return command + (["--resume"] if job.get("resume_checkpoint") else [])
    command = validation_command(
        output / "paths.json", by_id[job["train_job"]]["output"], output / "tokens.json",
        job["gpu"], job["output"], frame_count,
        output / "code/configs/experiments/default_assignment.json")
    command += ["--camera-count", str(job["camera_count"]), "--pixel-shift-x", str(job["shift_x"])]
    if "local_pattern" in job:
        command += ["--local-occlusion", job["local_pattern"], "--local-occlusion-fraction", str(job["local_fraction"])]
    if job.get("metrics_only"):
        command.append("--metrics-only")
    return command


def write_reports(output, jobs):
    rows = []
    controls = {(job["phase"], job.get("condition")): job["summary"]["miou_pct"]
                for job in jobs if job["kind"] == "eval" and job["method"] == "control"
                and job["status"] in DONE}
    for job in jobs:
        if job["kind"] != "eval":
            continue
        metrics = job.get("summary", {})
        miou = metrics.get("miou_pct")
        control = controls.get((job["phase"], job["condition"]))
        rows.append(dict(
            id=job["id"], phase=job["phase"], method=job["method"],
            condition=job["condition"], status=job["status"], miou_pct=miou,
            delta_vs_matched_control_pp=(
                round(miou - control, 4) if miou is not None and control is not None else None),
            macc_pct=metrics.get("macc_pct"), oa_pct=metrics.get("oa_pct"),
            source=job["output"]))
    atomic_json(output / "summary.json", {"kind": "multi_route_queue", "results": rows,
                "note": "Screen and medium budgets use separate controls; see protocol snapshots"})
    if rows:
        with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# Multi-route queue", "",
             "| Phase | Method | Condition | Status | mIoU % | Delta vs matched control pp |",
             "|---|---|---|---|---:|---:|"]
    for row in rows:
        miou, delta = row["miou_pct"], row["delta_vs_matched_control_pp"]
        lines.append(f"| {row['phase']} | {row['method']} | {row['condition']} | {row['status']} | "
                     f"{miou if miou is not None else ''} | {delta if delta is not None else ''} |")
    failed = [job for job in jobs if job["status"] in {"failed", "blocked"}]
    if failed:
        lines += ["", "## Failed or dependent tasks", ""]
        lines += [f"- {job['id']}: {job['status']}; {job.get('error', '')}" for job in failed]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def queue_summary(job, result):
    """Keep complete Phase 5 per-point strata in each job's own receipt."""
    def coverage(entry):
        group = entry.get("groups", {}).get("all", {})
        return {"groups": {"all": {key: group[key] for key in ("all_points", "valid_points") if key in group}}}

    if job.get("diagnostic") == "het_coverage":
        return {key: result[key] for key in ("dataset", "frames", "counts") if key in result}
    if job.get("het_condition"):
        summary = {key: result[key] for key in ("miou_pct", "macc_pct", "oa_pct", "frames") if key in result}
        summary.update(coverage(result))
        if "reference_conditions" in result:
            summary["reference_conditions"] = {key: coverage(entry)
                                                for key, entry in result["reference_conditions"].items()}
        return summary
    return result


def shared_runtime_failure(message):
    message = message.lower()
    return any(detail in message for detail in (
        "no space left on device", "found no nvidia driver", "cuda driver version is insufficient",
        "cuda driver initialization failed", "uncorrectable ecc error", "gpu has fallen off the bus",
        "no module named 'torch'", "no module named 'pointcept'", "no module named 'spconv'",
        "ditr upstream head does not match", "ditr has tracked changes against its registered checkout",
        "ditr has unreviewed untracked or ignored paths", "ditr index hides tracked paths",
        "frozen config, checkpoint or cache path changed since launch",
    ))


def sparse_tuner_failure(message):
    return "all_profile_res.empty()" in message and "can't find suitable algorithm" in message


def execute_queue(output, jobs, frame_count, *, poll_seconds=15, command_builder=None, reporter=None,
                  managed_resources=False, shared_cpu=None, drain_evals=None, observe_jobs=None, lock_fds=(),
                  pause_shared_errors=False, priority=None, selected_ids=None, gpus=("0", "1"), scene_gate=None):
    command_builder = command_builder or job_command
    reporter = reporter or write_reports
    draining = drain_evals is not None
    if not gpus or len(set(gpus)) != len(gpus) or set(gpus) - {"0", "1"}:
        raise ValueError("Dispatch must select physical GPU 0 and/or 1")
    if draining and selected_ids is not None:
        raise ValueError("Review scope and maintenance draining are separate operations")
    if scene_gate is None and any(job.get("scene_gate") for job in jobs):
        raise ValueError("Conditional nodes require the admitted scene-evidence evaluator")
    paused = False
    by_id, active = {job["id"]: job for job in jobs}, {}
    reviewed_scene = set()
    if any(job["status"] == "pending" and job.get("gpu_affinity") not in {*gpus, None}
           and (selected_ids is None or job["id"] in selected_ids) for job in jobs):
        raise ValueError("A selected pending task requires another physical GPU")
    for job in jobs:
        if job["status"] == "running":
            gpu = "cpu" if job["kind"] == "cpu_diag" else job["gpu"]
            if gpu not in {"0", "1", "cpu"} or (gpu == "cpu" and job["kind"] != "cpu_diag"):
                raise ValueError("Saved queue may only own GPU 0 or 1")
            if gpu in active:
                raise ValueError("Saved queue has multiple active jobs on one GPU")
            if managed_resources and not draining and job.get("command"):
                from .queue_resources import effective_command
                effective_command(job, output, list(job["command"]))
            active[gpu] = (job, AdoptedProcess(job, output if managed_resources or draining else None), None)
    def save():
        atomic_json(output / "queue.json", {"jobs": jobs, "updated_at": timestamp()})
        reporter(output, jobs)
    try:
        save()
        while any(job["status"] not in TERMINAL for job in jobs):
            if observe_jobs is not None:
                observe_jobs([job for job, _, _ in active.values()])
            for gpu, (job, process, stream) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                if stream is not None:
                    stream.close()
                result = optional_json(Path(job["output"]) / "summary.json")
                status = optional_json(Path(job["output"]) / "status.json")
                if (draining and isinstance(process, AdoptedProcess)
                        and (not status or status.get("status") not in {"completed", "failed"}
                             or status.get("status") == "completed" and not result)):
                    raise RuntimeError(f"No terminal task receipt for {job['id']}; maintenance cannot certify the drain")
                if (managed_resources and not draining and isinstance(process, AdoptedProcess) and not status
                        and not Path(job["output"]).exists() and not job.get("recovered_unreleased_launch")):
                    job.update(status="pending", recovered_unreleased_launch=True)
                    del active[gpu]
                    save()
                    continue
                if (not draining and isinstance(process, AdoptedProcess) and code != 0 and job["kind"] == "train"
                        and status and status["status"] == "running"
                        and (lock_fds or not job.get("resume_checkpoint"))
                        and (Path(job["output"]) / "model" /
                             ("model_resume.pth" if job.get("checkpoint_layout") == "split" else "model_last.pth")).is_file()):
                    job.update(status="pending", resume_checkpoint=True)
                    del active[gpu]
                    save()
                    continue
                if (not draining and isinstance(process, AdoptedProcess) and code != 0 and job.get("diagnostic") == "ordered_memory"
                        and status and status["status"] == "running" and not job.get("resume_temporal")
                        and (Path(job["output"]) / "temporal_state.npz").is_file()):
                    job.update(status="pending", resume_temporal=True)
                    del active[gpu]
                    save()
                    continue
                if (not draining and isinstance(process, AdoptedProcess) and code != 0
                        and job.get("official_ptv3") in {"author", "scratch"}
                        and status and status["status"] == "running"):
                    job.update(status="pending", resume_native_eval=True)
                    del active[gpu]
                    save()
                    continue
                valid_result = (isinstance(result, dict) and (
                    {"miou_pct", "macc_pct", "oa_pct"}.issubset(result)
                    if job["kind"] in {"eval", "diag_eval"} else "counts" in result
                    if job["kind"] in {"cpu_diag", "gpu_diag"}
                    else "optimizer_updates" in result))
                if (code == 0 and valid_result and status
                        and (not job.get("require_coverage_pass") or result.get("verdict") == "passed")
                        and status.get("status") == "completed"):
                    if "seed" in job and job["kind"] == "eval":
                        # Per-class, weather and route evidence stays in each job's summary.
                        sparse = result.get("groups", {}).get("sparse_support", {})
                        result = {**{k: result[k] for k in ("miou_pct", "macc_pct", "oa_pct")},
                                  "sparse_support_miou_pct": sparse.get("miou_pct")}
                    job.update(status="completed", summary=queue_summary(job, result))
                    print(f"DONE {job['id']}: {job['output']}", flush=True)
                else:
                    log = Path(job.get("log", ""))
                    tail = "No final completed status/summary"
                    if log.is_file():
                        with log.open(encoding="utf-8", errors="replace") as stream:
                            tail = "".join(deque(stream, maxlen=25)).rstrip()
                    job.update(status="failed", error=f"exit={code}; {tail}")
                    repeated_sparse_error = False
                    if pause_shared_errors and job["kind"] == "train" and sparse_tuner_failure(tail):
                        job["startup_failure"] = "spconv_algorithm_selection"
                        repeated_sparse_error = any(
                            previous.get("startup_failure") == job["startup_failure"]
                            and previous["method"] != job["method"] for previous in jobs)
                    if pause_shared_errors and ((status or {}).get("shared_error") or shared_runtime_failure(tail)
                                                or repeated_sparse_error):
                        paused = True
                        job["shared_error"] = True
                    action = ("shared runtime failure, draining active tasks" if job.get("shared_error")
                              else "independent tasks will continue")
                    print(f"FAILED {job['id']}: {action}; {log}", flush=True)
                if draining and isinstance(process, AdoptedProcess):
                    job.update(ended_at=status.get("ended_at") or timestamp(), exit_code=None,
                               exit_code_source="terminal_task_receipt")
                else:
                    job["ended_at"], job["exit_code"] = timestamp(), code
                del active[gpu]
                save()
            for job in jobs:
                if (job["status"] != "pending" or draining and job["id"] not in drain_evals
                        or selected_ids is not None and job["id"] not in selected_ids):
                    continue
                depend = dependency_state(job, by_id)
                if depend == "blocked":
                    job.update(status="blocked", error="A required training/validation job failed")
                    save()
                elif (depend == "ready" and not paused and job.get("scene_gate")
                      and job["id"] not in reviewed_scene):
                    evidence, error = scene_gate(job, by_id)
                    reviewed_scene.add(job["id"])
                    job["scene_gate_evidence"] = evidence
                    if error:
                        job.update(status="blocked", error=error)
                    save()
            if draining and not active and all(by_id[key]["status"] in TERMINAL for key in drain_evals):
                return "maintenance_paused"
            if paused:
                if not active:
                    return "paused_shared_error"
                time.sleep(poll_seconds)
                continue
            if selected_ids is not None and not active and all(
                    by_id[job_id]["status"] in TERMINAL for job_id in selected_ids):
                if any(job["status"] not in TERMINAL for job in jobs):
                    return "paused_for_review"
                break
            for gpu in ("cpu", *gpus):
                if gpu in active:
                    continue
                if shared_cpu is not None:
                    cores = shared_cpu["cores"] if isinstance(shared_cpu, dict) else shared_cpu
                    slots = max(1, int(cores) - int(isinstance(shared_cpu, dict)))
                    if len(active) >= slots:
                        continue
                eligible = (job for job in jobs if job["status"] == "pending"
                            and (not draining or job["id"] in drain_evals)
                            and (selected_ids is None or job["id"] in selected_ids)
                            and (job["kind"] == "cpu_diag") == (gpu == "cpu")
                            and job.get("gpu_affinity", gpu) == gpu
                            and dependency_state(job, by_id) == "ready")
                ready = min(eligible, key=priority, default=None) if priority else next(eligible, None)
                if ready is None:
                    continue
                if draining and Path(ready["output"]).exists():
                    raise RuntimeError(f"Maintenance will not dispatch an evaluation with existing output: {ready['id']}")
                try:
                    if gpu != "cpu" and not gpu_idle(gpu):
                        continue
                except (OSError, subprocess.SubprocessError) as error:
                    message = f"Cannot inspect GPU {gpu}: {error}"
                    if ready.get("gpu_probe_error") != message:
                        ready["gpu_probe_error"] = message
                        print(f"WAIT {message}; retrying without starting a GPU job", flush=True)
                        save()
                    continue
                ready.pop("gpu_probe_error", None)
                ready["gpu"] = None if gpu == "cpu" else gpu
                command = command_builder(ready, output, by_id, frame_count)
                if managed_resources:
                    from .queue_resources import effective_command

                    command = effective_command(ready, output, command,
                                                optional_json(output / "resources/current.json"),
                                                shared_cpu=shared_cpu)
                    resources = ready["resources"]
                    if isinstance(shared_cpu, dict) and active:
                        from .queue_resources import cpu_slots

                        occupied = sum(cpu_slots(job) for job, _, _ in active.values())
                        if occupied + cpu_slots(ready) + shared_cpu["controller_threads"] > int(shared_cpu["cores"]):
                            continue
                    resources.setdefault("dispatches", []).append({
                        "at": timestamp(), "gpu": ready["gpu"],
                        "source": ("frozen_effective_settings" if resources.get("dispatches")
                                   or ready.get("resume_checkpoint") or ready.get("resume_temporal")
                                   else "first_dispatch"),
                        "resume_checkpoint": bool(ready.get("resume_checkpoint")),
                    })
                ready["log"] = str(output / "logs" / f"{ready['id']}.log")
                append = managed_resources or ready.get("resume_checkpoint") or ready.get("resume_temporal")
                stream = Path(ready["log"]).open("a" if append else "w", encoding="utf-8")
                try:
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES="") if gpu == "cpu" else dict(os.environ)
                    if lock_fds:
                        from .research_window import supervised_command

                        launch_command, env = supervised_command(command, lock_fds, env)
                    else:
                        launch_command = command
                    launch_options = dict(cwd=output / "code", stdout=stream, stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL, env=env)
                    gate_options = {"lock_fds": lock_fds} if lock_fds else {}
                    with launch_gate(launch_command, managed_resources or draining or bool(lock_fds), launch_options,
                                     **gate_options) as (process, release):
                        ready.update(status="running", pid=process.pid, started_at=timestamp(), command=command)
                        if managed_resources or draining:
                            from .queue_resources import proc_identity

                            ready["process_identity"] = proc_identity(process.pid)
                        active[gpu] = (ready, process, stream)
                        save()
                        release()
                except OSError as error:
                    if gpu in active or draining:
                        raise
                    stream.close()
                    ready.update(status="failed", error=str(error), ended_at=timestamp())
                    save()
                    continue
                except BaseException:
                    stream.close()
                    raise
                slot = "CPU" if gpu == "cpu" else f"GPU {gpu}"
                print(f"START {ready['id']}: {slot}, PID {process.pid}, log={ready['log']}", flush=True)
            if any(job["status"] not in TERMINAL for job in jobs):
                time.sleep(poll_seconds)
        save()
    except BaseException:
        save()  # Leave running PIDs available for --resume adoption.
        raise
    finally:
        for _, _, stream in active.values():
            if stream is not None:
                stream.close()
    if draining:
        return "maintenance_paused"
    return "completed_with_failures" if any(job["status"] in {"failed", "blocked"} for job in jobs) else "completed"


@contextmanager
def launch_gate(command, enabled, options, *, lock_fds=()):
    if not enabled or sys.platform != "linux":
        yield subprocess.Popen(command, **options), lambda: None
        return
    # A controller lost between Popen and queue publication closes the pipe
    # without starting work. POSIX exec preserves the registered child PID.
    gate = ("import os,sys\n"
            "fd=int(sys.argv[1])\n"
            "go=os.read(fd,1)\n"
            "os.close(fd)\n"
            "if go==b'1': os.execv(sys.argv[2],sys.argv[2:])\n")
    read_fd, write_fd = os.pipe()
    try:
        env = dict(options.get("env", os.environ))
        env.update({key: "1" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                         "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")})
        options.update(env=env)
        child = subprocess.Popen([sys.executable, "-c", gate, str(read_fd), *command],
                                 pass_fds=(read_fd, *lock_fds), **options)
        yield child, lambda: os.write(write_fd, b"1")
    finally:
        os.close(read_fd)
        os.close(write_fd)


def wait_for_prior(prior, output, poll_seconds=15):
    if not prior.is_dir():
        raise ValueError(f"Prior batch directory missing: {prior}")
    last = None
    while True:
        state = optional_json(prior / "status.json")
        status = state.get("status") if state else "status_not_ready"
        if status in {"completed", "failed", "completed_with_failures"}:
            controller = optional_json(prior / "controller.json")
            queue = optional_json(prior / "queue.json") or {}
            prior_jobs = queue.get("jobs", ())
            if ((not controller or not process_alive(controller["pid"], prior.resolve()))
                    and all(job["status"] in TERMINAL for job in prior_jobs)):
                return
        atomic_json(output / "status.json", {
            "status": "waiting_for_prior", "prior_batch": str(prior),
            "prior_status": status, "updated_at": timestamp()})
        if status != last:
            print(f"WAIT {prior}: status={status}; no GPU jobs launched", flush=True)
            last = status
        time.sleep(poll_seconds)


def main():
    from .research_window import add_arguments, request

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", default="configs/paths.local.json")
    parser.add_argument("--plan", default="configs/training/multi_route_queue.json")
    parser.add_argument("--after", help="Wait for this existing batch; reuse completed same-budget work")
    add_arguments(parser)
    parser.add_argument("--review-grant", type=Path, help="Approved independent Phase 4 review handoff")
    parser.add_argument("--authorize-review", help="Exact SHA-256 of the reviewed handoff grant")
    parser.add_argument("--out")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--restart-paused", action="store_true",
                        help="Start intentionally paused jobs from scratch, retaining their previous artifacts")
    parser.add_argument("--preview", action="store_true", help="Expand a plan without data or a GPU")
    parser.add_argument("--preview-details", action="store_true", help="Include selected nodes and dependencies")
    parser.add_argument("--archive-paired-predictions", action="store_true",
                        help="Opt into original-point uint8 predictions for selected Phase 5 propagation nodes")
    parser.add_argument("--seed", type=int, action="append", help="Select registered training seeds explicitly; a native plan has one fixed seed")
    parser.add_argument("--with-stf", action="store_true", help="Include external single-camera weather validation")
    parser.add_argument("--group", action="append", default=[], help="Select a registered Phase 4 suite stage")
    parser.add_argument("--method", help="Run one Phase 4 candidate and its registered controls")
    parser.add_argument("--diagnostic-job", action="append", default=[],
                        help="Select an exact first-update job ID from an explicit numeric diagnostic group")
    parser.add_argument("--official-ptv3", type=Path, help="Pinned native Pointcept inputs for an authorized window")
    parser.add_argument("--continuous", action="store_true", help="Pause new dispatch on a shared execution failure")
    parser.add_argument("--hold-unqualified-visual", action="store_true",
                        help="Hold registered visual-risk IDs when resuming the frozen Phase 4")
    parser.add_argument("--priority-file", type=Path, help="Reviewed frozen Phase 4 dispatch order")
    parser.add_argument("--review-stage", help="Stop naturally after this cumulative priority stage, or all")
    parser.add_argument("--gpus", choices=("0", "1", "0,1"), default="0,1",
                        help="Physical GPUs available for new suite tasks")
    parser.add_argument("--retention-review", help="Reviewed Phase 4 training artifact decisions")
    parser.add_argument("--workers", type=int, help="Requested DataLoader workers for a new Phase 5 suite")
    parser.add_argument("--prefetch-factor", type=int, help="Requested prefetch per worker for a new Phase 5 suite")
    args = parser.parse_args()
    if args.preview_details and not args.preview:
        parser.error("--preview-details requires --preview")
    if not args.out and not args.preview:
        parser.error("--out is required for an actual run")
    source_plan = Path(args.out) / "plan.json" if args.resume else args.plan
    plan = read_json(source_plan)
    if plan.get("schema") == "phase4_suite_v1":
        from .phase4_campaign import run

        if args.restart_paused and not args.resume:
            parser.error("--restart-paused requires --resume")
        return run(args, plan)
    if request(args) or args.review_grant or args.authorize_review:
        parser.error("Independent execution requires an approved research suite")
    if (args.group or args.method or args.diagnostic_job or args.official_ptv3 or args.continuous
            or args.hold_unqualified_visual or args.priority_file or args.review_stage
            or args.gpus != "0,1" or args.retention_review or args.restart_paused
            or args.workers is not None or args.prefetch_factor is not None or args.archive_paired_predictions):
        parser.error("Stage and diagnostic job selection require a phase4_suite_v1 plan")
    if plan.get("schema") == "proposal_v1":
        from .proposal_queue import run
        return run(args)
    plan = validate_plan(plan)
    seed = plan["screen_protocol"]["seed"]
    if args.with_stf:
        parser.error("This plan evaluates nuScenes. External evaluation needs its own comparison plan.")
    if args.seed is not None and (args.resume or args.seed != [seed]):
        parser.error(f"This plan has one fixed seed ({seed}); resume uses its saved protocol.")
    if args.preview:
        if args.resume:
            parser.error("--preview takes a plan, not a running queue")
        jobs = make_jobs(plan, Path("."))
        training = sum(job["kind"] == "train" for job in jobs)
        print(f"Seed {seed}; GPU 0/1; {training} train, {len(jobs) - training} eval")
        print("Methods: " + ", ".join(plan["screen_protocol"]["methods"]))
        return
    output = Path(args.out).resolve()
    validate_server_output(output)
    if args.resume:
        paths = read_json(output / "paths.json")
        prior_value = read_json(output / "provenance.json")["prior_batch"]
        prior = Path(prior_value) if prior_value else None
        jobs = read_json(output / "queue.json")["jobs"]
    else:
        paths = read_json(args.paths)
        prior = Path(args.after).resolve() if args.after else None
        output = fresh_dir(output)
        (output / "jobs").mkdir()
        (output / "logs").mkdir()
        shutil.copytree(ROOT / "pointcloud_lab", output / "code/pointcloud_lab",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (output / "code/configs/experiments").mkdir(parents=True)
        shutil.copy2(ROOT / "configs/experiments/default_assignment.json",
                     output / "code/configs/experiments/default_assignment.json")
        write_json(output / "code/snapshot.json", {
            "source_git": git_state(ROOT), "created_at": timestamp()})
        write_json(output / "plan.json", plan)
        write_json(output / "paths.json", paths)
        write_json(output / "screen_protocol.json", plan["screen_protocol"])
        write_json(output / "medium_protocol.json", dict(
            plan["screen_protocol"], id=plan["id"] + "_medium", epochs=plan["medium_epochs"]))
        write_json(output / "provenance.json", {
            "lab_git": git_state(ROOT), "created_at": timestamp(),
            "prior_batch": str(prior) if prior else None,
            "medium_initialization": "fresh original pretrained checkpoint; not resume of 2 epochs",
            "promotion_policy": "predeclared medium methods, not filtered by screen score",
            "robust_conditions": [condition_description(n) for n in plan["robust_camera_counts"]],
            "projection_condition": condition_description(6, plan["projection_shift_x"])})
        jobs = make_jobs(plan, output)
        atomic_json(output / "queue.json", {"jobs": jobs, "updated_at": timestamp()})
    lock = controller_lock(output)
    atomic_json(output / "controller.json", {"pid": os.getpid(), "started_at": timestamp()})
    try:
        if prior:
            wait_for_prior(prior, output)
        tokens_file = output / "tokens.json"
        if tokens_file.is_file():
            tokens = read_json(tokens_file)
        else:
            tokens = [str(item["lidar_token"]) for item in load_infos(paths["info"])]
            write_json(tokens_file, tokens)
        if prior:
            reuse = reuse_prior(jobs, prior, plan["screen_protocol"], paths, tokens)
            inherited = reuse_campaign_results(jobs, prior, plan["screen_protocol"], paths, tokens)
            reuse["reused"] = sorted(set(reuse["reused"] + inherited))
            reuse["campaign_reused"] = inherited
            atomic_json(output / "queue.json", {"jobs": jobs, "updated_at": timestamp()})
            atomic_json(output / "reuse.json", reuse)
            print(f"REUSE {len(reuse['reused'])} completed jobs; {reuse['reason']}", flush=True)
        atomic_json(output / "status.json", {"status": "running", "started_at": timestamp()})
        with project_gpu_lock(output):
            final = execute_queue(output, jobs, len(tokens))
        atomic_json(output / "status.json", {"status": final, "ended_at": timestamp()})
    except BaseException as error:
        atomic_json(output / "status.json", {
            "status": "failed", "ended_at": timestamp(), "error": str(error),
            "recovery": "resume this campaign; recorded running children are observed, not relaunched"})
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
