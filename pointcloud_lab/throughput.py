"""Short DITR training trial using an existing queue's actual protocol and paths."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time

from . import campaign, maintenance
from .common import fresh_dir, git_state, read_json, timestamp, write_json
from .diagnostic_upstream import audit_upstream
from .queue_resources import option, validate_cache
from .performance import MODES, TRACE_BYTES, distribution, validate_window
from .queue_resources import limit_loader, loader_budget
from .resource_monitor import inventory
from .run_training import training_command

FROZEN_TRAIN = "03a6865434a4515aa45101594aa982c033ad7e1f4f7dc0345ffc9f17b6cfa589"
HISTORICAL = {"source": "finetune_stage1_r02_first_updates_20261101",
              "control_seconds_per_step": .45845, "gate_seconds_per_step": .46266,
              "control_cumulative_wait_per_step_at_140": .013, "gate_cumulative_wait_per_step_at_140": .017}

# Keep the inherited locks while the diagnostic and any orphaned descendants exit,
# including when the outer CLI is killed or the profiler itself crashes.
LOCKED_TRIAL = """import ctypes, os, signal, subprocess, sys
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
    raise OSError(ctypes.get_errno(), "Cannot supervise orphaned diagnostic descendants")
for signum in (signal.SIGTERM, signal.SIGINT):
    signal.signal(signum, lambda *_args: None)
try:
    inherited = tuple(map(int, filter(None, os.environ.get("POINTCLOUD_EVAL_LOCK_FDS", "").split(","))))
    exit_code = subprocess.call(sys.argv[1:], pass_fds=inherited)
finally:
    while True:
        try:
            os.waitpid(-1, 0)
        except ChildProcessError:
            break
raise SystemExit(exit_code if exit_code >= 0 else 128 - exit_code)
"""


def source_hash(path):
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def measured_window(rows, start, end, batch):
    """Use differences of cumulative counters within one invocation."""
    segment = []
    for row in rows:
        if segment and (row["step"] <= segment[-1]["step"] or row["wall_seconds"] < segment[-1]["wall_seconds"]
                        or row["data_wait_seconds"] < segment[-1]["data_wait_seconds"]):
            segment = []
        segment.append(row)
    by_step = {row["step"]: row for row in segment}
    if start not in by_step or end not in by_step or end <= start:
        return None
    first, last = by_step[start], by_step[end]
    count = end - start
    seconds = last["wall_seconds"] - first["wall_seconds"]
    if seconds <= 0:
        return None
    stable = [row for row in segment if start < row["step"] <= end]
    wait = (last["data_wait_seconds"] - first["data_wait_seconds"]) / count
    return {"start_step": start, "end_step": end, "steps": count, "wall_seconds": seconds,
            "seconds_per_step": seconds / count, "frames_per_second": count * batch / seconds,
            "data_wait_seconds_per_step": wait,
            "wall_minus_data_wait_seconds_per_step": seconds / count - wait,
            "optimizer_updates": (last["updates"] - first["updates"]
                                  if "updates" in first and "updates" in last else None),
            "window_started_at": first.get("at"), "window_ended_at": last.get("at"),
            "sampled_cuda_sync_seconds_per_step": (
                sum(row["sampled_cuda_sync_seconds"] for row in stable) / count
                if all("sampled_cuda_sync_seconds" in row for row in stable) else None),
            "profiled_steps_this_invocation": last.get("profiled_steps"),
            "profile_h2d_ms_per_step": last.get("profile_h2d_ms_per_step"),
            "profile_model_stream_ms_per_step": last.get("profile_model_stream_ms_per_step")}


def read_trajectory(output):
    path = output / "trajectory.jsonl"
    if path.is_file():
        lines = path.read_text(encoding="utf-8").splitlines()
        rows = []
        for offset, line in enumerate(lines):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if offset != len(lines) - 1:
                    raise
        return rows
    log = output / "train.log"
    if not log.is_file():
        return []
    pattern = re.compile(r"Train \S+: \[(\d+)/\d+\].*?wall/step=([\d.]+)s wait/step=([\d.]+)s")
    with log.open(encoding="utf-8", errors="replace") as stream:
        return [{"step": int(step), "wall_seconds": float(wall) * int(step),
                 "data_wait_seconds": float(wait) * int(step)}
                for line in stream if (match := pattern.search(line))
                for step, wall, wait in [match.groups()]]


def recorded_training(output, start, end):
    saved = campaign.optional_json(output / "experiment.json") or {}
    protocol = saved.get("protocol", {})
    provenance = campaign.optional_json(output / "provenance.json") or {}
    batch = protocol.get("batch_size", 6)
    return {
        "window_source": "trajectory.jsonl" if (output / "trajectory.jsonl").is_file() else "train.log",
        "window": measured_window(read_trajectory(output), start, end, batch),
        "protocol": {k: protocol.get(k) for k in
                     ("seed", "batch_size", "workers", "prefetch_factor", "epochs", "proposal_inputs", "profile_steps")},
        "execution": {k: provenance.get(k) for k in
                      ("torch", "gpu_model", "amp", "empty_cache_per_step", "upstream_git", "loader_transport",
                       "train_frames_per_epoch", "steps_per_epoch", "dino_trainable_elements")},
        "decoded_train_cache_configured": bool(provenance.get("decoded_raw_cache")),
    }


def training_job(jobs, requested):
    choices = [job for job in jobs if job["kind"] == "train" and
               (job["id"] == requested if requested else job["method"] == "control" and job["status"] != "reused")]
    if not choices:
        raise ValueError("No matching queue training job. Supply its ID with --job.")
    return max(choices, key=lambda job: (
        (Path(job["output"]) / "experiment.json").is_file(),
        job["status"] in {"running", "paused"}, bool(job.get("started_at"))))


def evidence(run, jobs, selected, reference_end):
    history = {}
    for name in ("finetune_stage1_20261101_r02", "multi_route_20261101_r01"):
        root = run.parent / name
        prior = campaign.optional_json(root / "queue.json") or {}
        locations = {method: root / method / "train" for method in ("control", "gate")}
        locations.update({job["id"]: Path(job["output"]) for job in prior.get("jobs", [])
                          if job["kind"] == "train" and job["method"] in {"control", "mean"}})
        history[name] = {label: recorded_training(path, 20, 140) for label, path in locations.items() if path.is_dir()}
    current = {job["id"]: recorded_training(Path(job["output"]), reference_end - 120, reference_end)
               for job in jobs if job["kind"] == "train" and job["method"] in {selected["method"], "mean"}
               and job["status"] != "reused" and (Path(job["output"]) / "experiment.json").is_file()}
    return {"archived_reference": HISTORICAL, "historical_server_records": history,
            "current_reference_end_step": reference_end, "current_server_records": current}


def summarize_resources(samples, gpu, result):
    stable = [sample for sample in samples
              if result["window_started_at"] <= sample["at"] <= result["window_ended_at"]]
    values, vram, cpu_pressure, available = [], [], [], []
    for sample in stable:
        for row in csv.reader(sample["gpus"].get("rows", []), skipinitialspace=True):
            if len(row) > 5 and row[0] == gpu:
                if row[3].strip().isdigit():
                    values.append(int(row[3]))
                if row[5].strip().isdigit():
                    vram.append(int(row[5]))
        value = sample["memory"]["conservative_available_bytes"]
        if value is not None:
            available.append(value)
        pressure = re.search(r"^some avg10=([\d.]+)", sample["cpu_pressure"] or "")
        if pressure:
            cpu_pressure.append(float(pressure[1]))
    return {"resource_samples_in_window": len(stable), "gpu_samples_in_window": len(values),
            "mean_gpu_utilization_pct": statistics.mean(values) if values else None,
            "median_gpu_utilization_pct": statistics.median(values) if values else None,
            "peak_gpu_used_mib": max(vram, default=None),
            "cpu_budget": stable[-1]["cpu_budget"] if stable else None,
            "max_cpu_pressure_some_avg10": max(cpu_pressure, default=None),
            "min_available_memory_bytes": min(available, default=None)}


def source_audit(run, checkout):
    def manifest(src):
        return {path.relative_to(src).as_posix(): source_hash(path)
                for path in sorted((src / "pointcloud_lab").rglob("*.py"))}

    frozen = run / "code"
    if not (frozen / "pointcloud_lab/train.py").is_file():
        raise ValueError("Frozen adapter snapshot is unavailable")
    left, right = manifest(frozen), manifest(checkout)
    return {"frozen_snapshot": campaign.optional_json(frozen / "snapshot.json"),
            "checkout_git": git_state(checkout), "frozen_trainer_sha256": left["pointcloud_lab/train.py"],
            "frozen_only": sorted(left.keys() - right.keys()), "checkout_only": sorted(right.keys() - left.keys()),
            "changed": {key: [left[key], right[key]] for key in sorted(left.keys() & right.keys())
                        if left[key] != right[key]}}


def diagnostic_inputs(run, job):
    job_out = Path(job["output"])
    saved = campaign.optional_json(job_out / "experiment.json")
    command = job.get("command", [])
    dispatch = job.get("resources") or {}
    protocol_path = Path(dispatch.get("protocol_file") or option(command, "--protocol")
                         or run / f"{job['phase']}_protocol.json")
    paths_file = Path(dispatch.get("paths_file") or option(command, "--paths") or run / "paths.json")
    protocol = saved["protocol"] if saved else read_json(protocol_path)
    loader = (campaign.optional_json(job_out / "loader_resume.json")
              or campaign.optional_json(job_out / "loader.json"))
    provenance = campaign.optional_json(job_out / "provenance.json") or {}
    evidence = {"job": job["id"], "method": job["method"],
                "protocol_source": "job experiment.json" if saved else "dispatched protocol file",
                "protocol": protocol, "observed_loader": loader,
                "dispatch_settings": dispatch.get("settings"),
                "frozen_runtime": {key: provenance.get(key) for key in (
                    "lab_git", "source_snapshot", "upstream_git", "gpu_model", "torch", "amp",
                    "empty_cache_per_step", "loader_transport", "steps_per_epoch", "train_frames_per_epoch")}}
    return protocol, paths_file, evidence


def diagnostic_protocol(protocol, evidence, args):
    loader = evidence["observed_loader"] or {}
    dispatch = evidence["dispatch_settings"] or {}
    workers = (loader.get("num_workers", dispatch.get("workers", protocol["workers"]))
               if args.workers is None else args.workers)
    prefetch = ((loader.get("prefetch_factor") or dispatch.get("prefetch_factor") or protocol["prefetch_factor"])
                if args.prefetch_factor is None else args.prefetch_factor)
    return {**protocol, "workers": workers, "prefetch_factor": prefetch, "profile_steps": 0}


def collect_trial(cmd, output, cwd, env, *, file_limit=False, lock_fds=()):
    def limit_files():
        import resource

        _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        cap = TRACE_BYTES if hard == resource.RLIM_INFINITY else min(hard, TRACE_BYTES)
        resource.setrlimit(resource.RLIMIT_FSIZE, (cap, hard))

    if lock_fds:
        cmd = [sys.executable, "-c", LOCKED_TRIAL, *cmd]
    samples = []
    with (output / "console.log").open("x", encoding="utf-8") as log, (
            output / "resources.jsonl").open("x", encoding="utf-8", buffering=1) as telemetry:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True,
                                preexec_fn=limit_files if file_limit else None, pass_fds=lock_fds)
        try:
            while proc.poll() is None:
                sample = inventory()
                samples.append(sample)
                telemetry.write(json.dumps(sample) + "\n")
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
    return proc.returncode, samples


def trial_environment(output, gpu):
    tmp = output / "tmp"
    tmp.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, TMPDIR=str(tmp), PYTHONDONTWRITEBYTECODE="1")
    env.pop("POINTCLOUD_EVAL_LOCK_FDS", None)
    env.update({key: "1" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                     "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")})
    return env


def profiler_command(executable, command, report):
    return [executable, "profile", "--trace=cuda,nvtx,osrt", "--sample=none", "--cpuctxsw=none",
            "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "--wait=all",
            "--output", str(report), *command]


@contextmanager
def diagnostic_locks(run, output, gpu, paired):
    if not paired:
        with maintenance.run_locks(run, output) as locks:
            yield locks
        return
    # Acquire in the same order as the legacy controller. Inheritance retains
    # all three locks until the supervised child and its descendants exit.
    with (campaign.controller_lock(run, shared=True) as dispatch,
          campaign.project_gpu_lock(output, shared=True) as project,
          campaign.project_gpu_lock(output, diagnostic_gpu=gpu) as device):
        yield dispatch, project, device


def batch_window(receipt, provenance, batch, workers, prefetch):
    loader = receipt["loader"]
    effective = (loader["batch_size"], loader["num_workers"], loader["prefetch_factor"])
    if effective != (batch, workers, prefetch if workers else None):
        raise RuntimeError("Effective DataLoader settings differ from the requested protocol")
    if receipt["counts"]["frames"] != batch * receipt["units"]:
        raise RuntimeError("Measured frame count disagrees with effective Batch Size")
    return {"requested_batch_size": batch, "effective_batch_size": loader["batch_size"],
            "steps_per_epoch": provenance["steps_per_epoch"],
            "estimated_epoch_seconds": receipt["seconds_per_unit"] * provenance["steps_per_epoch"],
            "amp_enabled": provenance["amp"], "train_frames_per_epoch": provenance["train_frames_per_epoch"],
            "samples_used_per_epoch": provenance["samples_used_per_epoch"],
            "model_points_per_batch": distribution(row["model_points"] for row in receipt["rows"])}


def run_diagnostic(args, run, output):
    checkout = campaign.ROOT
    campaign.validate_server_output(checkout)
    if checkout.is_relative_to(run) or output.is_relative_to(run):
        raise ValueError("Use an independent code checkout and output outside the frozen run")
    audit = source_audit(run, checkout)
    if not audit["checkout_git"]["sha"] or audit["checkout_git"]["dirty"] != "":
        raise ValueError("Use a clean diagnostic checkout to record an exact commit")
    finish = args.warmup_steps + args.steps
    task = "evaluation" if args.eval_tokens else "training"
    maintenance_id = getattr(args, "maintenance_id", None)
    batch_study = getattr(args, "batch_size", None)
    paired = getattr(args, "paired_batch_trial", False)
    with diagnostic_locks(run, output, args.gpu if paired else None, paired) as locks:
        queue = read_json(run / "queue.json")
        receipt = maintenance.read_marker(run)
        if maintenance_id:
            maintenance.check_phase4(run)
            maintenance.check_pause_receipt(run, maintenance_id, receipt)
        else:
            state = read_json(run / "status.json")["status"]
            if receipt.get("status") in maintenance.OPEN or state not in {
                    "completed", "failed", "completed_with_failures"} or any(
                    job["status"] not in campaign.TERMINAL for job in queue["jobs"]):
                raise RuntimeError("Phase 4 must be terminal or have an explicitly selected maintenance acknowledgement")
            required_idle = (args.gpu,) if paired else ("0", "1")
            if not all(campaign.gpu_idle(gpu) for gpu in required_idle):
                raise RuntimeError(f"Project GPU(s) {', '.join(required_idle)} must be idle before the trial")
        executable = shutil.which("nsys") if args.mode == "nsys" else None
        version = (subprocess.run([executable, "--version"], text=True, capture_output=True, check=True).stdout.strip()
                   if executable else None)
        if args.mode == "nsys" and not executable:
            raise RuntimeError("nsys executable is unavailable in this environment")
        uuid = subprocess.run(["nvidia-smi", "-i", args.gpu, "--query-gpu=uuid",
                               "--format=csv,noheader,nounits"], capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()
        if not re.fullmatch(r"GPU-[\da-fA-F-]+", uuid):
            raise RuntimeError("Selected physical GPU did not return exactly one UUID")
        if task == "training":
            job = training_job(queue["jobs"], args.job)
            protocol, paths_file, frozen_inputs = diagnostic_inputs(run, job)
            if (protocol["batch_size"], protocol["seed"]) != (6, 20261101):
                raise ValueError("Select a frozen job with batch 6 and seed 20261101")
            applied_protocol = diagnostic_protocol(protocol, frozen_inputs, args)
            if batch_study is not None:
                if job["method"] != "control" or any(key in protocol for key in (
                        "proposal_inputs", "proposal_training", "het_training")):
                    raise ValueError("Select the registered clean native DITR Control training job")
                observed = inventory(include_gpu=False)
                budget = loader_budget(observed)
                workers, limits, reasons = limit_loader(args.workers, args.prefetch_factor,
                                                         args.batch_capacity, budget)
                if reasons:
                    raise RuntimeError(f"Use one safe loader setting across the study; "
                                       f"this host currently allows {workers} workers: {limits}")
                applied_protocol["batch_size"] = batch_study
        else:
            paths_file = run / "paths.json"
            tokens = read_json(args.eval_tokens)
            if (not isinstance(tokens, list) or len(tokens) < finish
                    or any(not isinstance(token, str) for token in tokens)
                    or len(set(tokens)) != len(tokens)):
                raise ValueError("Use a registered ordered list of at least warmup plus measured unique tokens")
        paths = read_json(paths_file)
        campaign.validate_server_output(paths["hf_cache"])
        override = getattr(args, "upstream_root", None)
        if override:
            campaign.validate_server_output(override)
        upstream, _ = audit_upstream(paths, root_override=override)
        original_root = str(Path(paths["ditr_root"]).resolve())
        inputs = upstream["inputs"]
        effective_paths = {**paths, "ditr_root": upstream["root"], "config": inputs["config"]["path"],
                           "weight": inputs["weight"]["path"], "hf_cache": inputs["hf_cache"],
                           "diagnostic_frozen_upstream_root": original_root,
                           "diagnostic_input_identity": inputs}
        fresh_dir(output)
        write_json(output / "status.json", {"status": "running", "started_at": timestamp()})
        status = {}
        try:
            child_paths = output / "paths.json"
            write_json(child_paths, effective_paths)
            if task == "training":
                write_json(output / "protocol.json", applied_protocol)
                child = training_command(child_paths, output / "protocol.json", job["method"], args.gpu, output / task)
                child.extend(("--benchmark-stop-step", str(finish)))
                if args.checkpoint_probe:
                    child.append("--checkpoint-probe")
            else:
                write_json(output / "tokens.json", tokens[:finish])
                child = [sys.executable, "-u", "-m", "pointcloud_lab.evaluate", "--paths", str(child_paths),
                         "--experiment", str(checkout / "configs/experiments/default_assignment.json"),
                         "--tokens", str(output / "tokens.json"), "--gpu", args.gpu, "--out", str(output / task)]
                if args.no_image_cache:
                    child.append("--no-image-cache")
            child.extend(("--performance-mode", args.mode, "--performance-warmup", str(args.warmup_steps),
                          "--performance-steps", str(args.steps)))
            if args.record_shapes:
                child.append("--performance-record-shapes")
            report = output / "timeline"
            env = trial_environment(output, uuid)
            env.pop("PYTHONPATH", None)
            env.update(DITR_DIAGNOSTIC_GPU_UUID=uuid, HF_HOME=inputs["hf_cache"],
                       PYTHONPYCACHEPREFIX=str(output / "tmp" / "isolated-pycache"))
            for option_name in ("XDG_CACHE_HOME", "XDG_CONFIG_HOME", "TORCH_HOME", "TORCH_EXTENSIONS_DIR",
                                "CUDA_CACHE_PATH", "TRITON_CACHE_DIR", "PYTORCH_KERNEL_CACHE_PATH"):
                cache = output / "tmp" / option_name.lower()
                cache.mkdir()
                env[option_name] = str(cache)
            write_json(output / "trial.json", {"mode": args.mode, "task": task,
                       "started_at": timestamp(), "queue": run.name,
                       "maintenance_id": maintenance_id,
                       "job": job["id"] if task == "training" else None,
                       "physical_gpu": args.gpu, "initial_weight": Path(inputs["weight"]["path"]).name,
                       "initial_weight_bytes": inputs["weight"]["bytes"],
                       "upstream_git": {"sha": upstream["sha"], "tracked_clean": upstream["tracked_clean"]},
                       "upstream_audit": upstream, "original_upstream_root": original_root,
                       "paths_sha256": source_hash(paths_file),
                       "effective_paths_sha256": source_hash(child_paths), "nsys_version": version,
                       "frozen_comparison": audit})
            cmd = profiler_command(executable, child, report) if executable else child
            if task == "training":
                reference = diagnostic_protocol(protocol, frozen_inputs,
                                                argparse.Namespace(workers=None, prefetch_factor=None))
                reference_loader = {"workers": reference["workers"], "prefetch_factor":
                                    reference["prefetch_factor"] if reference["workers"] else None}
                checkout_loader = {"workers": applied_protocol["workers"], "prefetch_factor":
                                   applied_protocol["prefetch_factor"] if applied_protocol["workers"] else None}
                write_json(output / "protocol_comparison.json", {
                    "frozen": frozen_inputs, "checkout_protocol": applied_protocol,
                    "protocol_changes": {key: [protocol.get(key, 0), applied_protocol[key]]
                                         for key in ("workers", "prefetch_factor", "profile_steps")
                                         if protocol.get(key, 0) != applied_protocol[key]},
                    "frozen_loader_reference": reference_loader,
                    "loader_overrides": {key: [value, checkout_loader[key]]
                                         for key, value in reference_loader.items() if value != checkout_loader[key]},
                    "scope": "independent checkout baseline; different source and measurement window",
                    "maintenance_id": maintenance_id})
            exit_code, samples = collect_trial(cmd, output, checkout, env,
                                               file_limit=args.mode in {"torch", "nsys"},
                                               lock_fds=tuple(lock.fileno() for lock in locks))
            status = campaign.optional_json(output / task / "status.json") or {}
            expected = "benchmark_completed" if task == "training" else "completed"
            if exit_code or status.get("status") != expected:
                raise RuntimeError(f"Diagnostic child failed (exit={exit_code}, status={status.get('status')})")
            receipt = read_json(output / task / "performance.json")
            if task == "training":
                loader = receipt["loader"]
                workers = applied_protocol["workers"]
                prefetch = applied_protocol["prefetch_factor"] if workers else None
                if (loader["batch_size"], loader["num_workers"], loader["prefetch_factor"]) != (
                        applied_protocol["batch_size"], workers, prefetch):
                    raise RuntimeError("Effective DataLoader settings differ from the requested protocol")
            window = {key: value for key, value in receipt.items() if key != "rows"}
            artifacts = {}
            if executable:
                for path in (*output.glob("timeline*.nsys-rep"), *output.glob("timeline*.qdrep")):
                    artifacts[path.name] = path.stat().st_size
                if not artifacts or any(size <= 0 or size >= TRACE_BYTES for size in artifacts.values()):
                    raise RuntimeError("Expected a nonempty Nsight Systems report below the artifact limit")
            extra = {}
            if batch_study is not None:
                provenance = read_json(output / task / "provenance.json")
                extra = {"batch_study": {**batch_window(receipt, provenance, batch_study, workers, prefetch),
                                         "load_block": "paired" if paired else "standalone",
                                         "loader_budget": budget, "loader_capacity_limits": limits,
                                         "budgeted_max_batch": args.batch_capacity,
                                         "peer_gpu": summarize_resources(samples, str(1 - int(args.gpu)), receipt)}}
            write_json(output / "summary.json", {"status": "completed", "task": task, "physical_gpu": args.gpu,
                       "maintenance_id": maintenance_id,
                       "window": window, "resources": summarize_resources(samples, args.gpu, receipt),
                       "nsys_artifacts_bytes": artifacts, **extra})
            write_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
        except BaseException as error:
            failure = {"status": "failed", "ended_at": timestamp(), "error": str(error)}
            if batch_study is not None:
                failure.update(requested_batch_size=batch_study, physical_gpu=args.gpu,
                               load_block="paired" if paired else "standalone",
                               cuda_oom=status.get("cuda_oom"), last_loaded_batch=status.get("last_loaded_batch"))
            write_json(output / "status.json", failure)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out")
    parser.add_argument("--job", help="Exact training job ID; default is the started Control")
    parser.add_argument("--gpu", default="0", choices=("0", "1"))
    parser.add_argument("--workers", type=int, help="Override workers for an explicitly registered comparison")
    parser.add_argument("--prefetch-factor", type=int, help="Override the selected job's prefetch for a diagnostic")
    parser.add_argument("--maintenance-id", help="Use this exact, acknowledged maintenance window")
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--reference-end-step", type=int, default=1560)
    parser.add_argument("--decoded-train-cache", help="Optional, already built compatible decoded cache")
    parser.add_argument("--checkout-code", action="store_true",
                        help="Explicitly benchmark the checkout if the frozen trainer differs")
    parser.add_argument("--audit-frozen", action="store_true", help="Read-only frozen/checkout package comparison")
    parser.add_argument("--audit-upstream", action="store_true", help="Read-only source and frozen input preflight")
    parser.add_argument("--upstream-root", type=Path, help="Use a separate DITR worktree at the registered commit")
    parser.add_argument("--hash-weight", action="store_true", help="Record the checkpoint SHA-256 during preflight")
    parser.add_argument("--mode", choices=MODES, help="Run one independent, complete-checkout diagnostic")
    parser.add_argument("--eval-tokens", type=Path, help="Ordered nuScenes validation tokens for full TTA")
    parser.add_argument("--no-image-cache", action="store_true", help="Disable the existing evaluation frame cache")
    parser.add_argument("--record-shapes", action="store_true", help="Include shapes in PyTorch Profiler only")
    parser.add_argument("--checkpoint-probe", action="store_true", help="Time a temporary training checkpoint")
    parser.add_argument("--batch-size", type=int, help="Post-Phase-4 Batch Size study, including the new batch-6 control")
    parser.add_argument("--batch-capacity", type=int, help="Largest registered batch for common loader budgeting")
    parser.add_argument("--paired-batch-trial", action="store_true", help="Allow one study trial on the peer GPU")
    args = parser.parse_args()
    if args.batch_size is not None:
        if (args.mode != "throughput" or args.maintenance_id or not args.job or args.eval_tokens
                or args.workers is None or args.prefetch_factor is None
                or args.batch_capacity is None or not 1 <= args.batch_size <= args.batch_capacity):
            parser.error("Batch studies require terminal Phase 4, an explicit Control job, throughput mode, "
                         "--workers, --prefetch-factor and --batch-capacity >= --batch-size")
    elif args.paired_batch_trial or args.batch_capacity is not None:
        parser.error("Batch study lock and capacity options require --batch-size")
    run = Path(args.run).resolve()
    if args.audit_upstream:
        if args.audit_frozen or args.mode or args.out or args.maintenance_id:
            parser.error("Upstream preflight reads frozen inputs without starting a trial")
        paths_file = run / "paths.json"
        if args.job:
            job = training_job(read_json(run / "queue.json")["jobs"], args.job)
            _, paths_file, _ = diagnostic_inputs(run, job)
        receipt, _ = audit_upstream(read_json(paths_file), root_override=args.upstream_root,
                                    hash_weight=args.hash_weight)
        print(json.dumps({"frozen_paths_file": str(paths_file), **receipt}, indent=2))
        return
    if args.hash_weight or (args.upstream_root and not args.mode):
        parser.error("Require --audit-upstream for --hash-weight, or an audit/diagnostic for --upstream-root")
    if args.audit_frozen:
        if args.mode or args.out or args.maintenance_id:
            parser.error("A frozen source audit reads the run and prints JSON without a trial output")
        audit = source_audit(run, campaign.ROOT)
        if args.job:
            selected = training_job(read_json(run / "queue.json")["jobs"], args.job)
            _, _, audit["training_inputs"] = diagnostic_inputs(run, selected)
        print(json.dumps(audit, indent=2))
        return
    if not args.out:
        parser.error("A trial requires a fresh output path")
    output = Path(args.out).resolve()
    for path in (run, output):
        campaign.validate_server_output(path)
    if output.is_relative_to(run):
        parser.error("Trial output must be outside the existing run")
    if args.mode:
        if (args.workers is not None and args.workers < 0
                or args.prefetch_factor is not None and args.prefetch_factor < 1
                or args.eval_tokens and (args.workers is not None or args.prefetch_factor is not None)):
            parser.error("Training overrides require nonnegative workers and positive prefetch")
        if args.checkout_code or args.decoded_train_cache or (args.eval_tokens and args.job):
            parser.error("Diagnostics use the full checkout, frozen paths and one task")
        if (args.no_image_cache and not args.eval_tokens) or (
                args.checkpoint_probe and (args.eval_tokens or args.mode != "modules")):
            parser.error("Image cache applies to evaluation and checkpoint probe to training modules")
        try:
            args.steps = validate_window(args.mode, args.warmup_steps, args.steps, args.record_shapes)
        except ValueError as error:
            parser.error(str(error))
        def interruption(_signum, _frame):
            raise SystemExit("Diagnostic supervisor received SIGTERM")

        original_handler = signal.signal(signal.SIGTERM, interruption)
        try:
            run_diagnostic(args, run, output)
        finally:
            signal.signal(signal.SIGTERM, original_handler)
        return
    if args.eval_tokens or args.no_image_cache or args.record_shapes or args.checkpoint_probe or (
            args.maintenance_id is not None or args.prefetch_factor is not None):
        parser.error("These options require a diagnostic mode")
    args.workers = 16 if args.workers is None else args.workers
    if args.workers not in (8, 16, 24, 32):
        parser.error("Legacy short trials use 8, 16, 24 or 32 workers")
    args.steps = 120 if args.steps is None else args.steps
    if (args.warmup_steps < 20 or args.warmup_steps % 20 or not 100 <= args.steps <= 200
            or args.reference_end_step < 121):
        parser.error("Use warm-up in multiples of 20 and 100–200 measured steps")
    with campaign.controller_lock(run), campaign.project_gpu_lock(run):
        if maintenance.read_marker(run).get("status") in maintenance.OPEN:
            raise RuntimeError("Use the independent mode with an explicit maintenance ID")
        if not all(campaign.gpu_idle(gpu) for gpu in ("0", "1")):
            raise RuntimeError("Both GPUs must be idle before the short trial")
        jobs = read_json(run / "queue.json")["jobs"]
        job = training_job(jobs, args.job)
        saved = campaign.optional_json(Path(job["output"]) / "experiment.json")
        command = job.get("command", [])
        protocol_path = option(command, "--protocol") or run / f"{job['phase']}_protocol.json"
        protocol = saved["protocol"] if saved else read_json(protocol_path)
        if (protocol["batch_size"], protocol["seed"]) != (6, 20261101):
            raise ValueError("The selected training needs the registered batch 6 and seed 20261101")
        paths_file = option(command, "--paths") or str(run / "paths.json")
        paths = read_json(paths_file)
        if args.decoded_train_cache:
            paths["decoded_train_cache"] = validate_cache(args.decoded_train_cache, "decoded_train_cache", paths)
        frozen = run / "code"
        checkout = campaign.ROOT
        trainer = Path("pointcloud_lab/train.py")
        train_sha = source_hash(frozen / trainer)
        if not args.checkout_code and train_sha not in {FROZEN_TRAIN, source_hash(checkout / trainer)}:
            raise ValueError("Frozen trainer differs from the reviewed version. See the runbook before using --checkout-code.")
        fresh_dir(output)
        snapshot = output / "code"
        source = checkout if args.checkout_code else frozen
        shutil.copytree(source / "pointcloud_lab", snapshot / "pointcloud_lab",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        shutil.copy2(checkout / trainer, snapshot / trainer)
        if (frozen / "snapshot.json").is_file() and not args.checkout_code:
            shutil.copy2(frozen / "snapshot.json", snapshot / "snapshot.json")
        write_json(output / "comparison_inputs.json", evidence(run, jobs, job, args.reference_end_step))
        protocol = {**protocol, "workers": args.workers, "prefetch_factor": 2}
        write_json(output / "protocol.json", protocol)
        if args.decoded_train_cache:
            paths_file = str(output / "paths.json")
            write_json(paths_file, paths)
        write_json(output / "trial.json", {"started_at": timestamp(), "queue": run.name, "job": job["id"],
                   "physical_gpu": args.gpu, "warmup_steps": args.warmup_steps, "steps": args.steps,
                   "runtime_source": "checkout" if args.checkout_code else "frozen queue with benchmark stop handler",
                   "decoded_train_cache": bool(paths.get("decoded_train_cache")),
                   "frozen_trainer_sha256": train_sha, "benchmark_git": git_state(checkout)})
        finish = args.warmup_steps + args.steps
        cmd = training_command(paths_file, output / "protocol.json", job["method"], args.gpu, output / "training")
        cmd.extend(("--benchmark-stop-step", str(finish)))
        exit_code, samples = collect_trial(cmd, output, snapshot, trial_environment(output, args.gpu))
        status = campaign.optional_json(output / "training/status.json") or {}
        result = measured_window(read_trajectory(output / "training"), args.warmup_steps, finish, 6)
        complete = exit_code == 0 and status.get("status") == "benchmark_completed" and result is not None
        if complete:
            result.update(summarize_resources(samples, args.gpu, result))
        summary = {"status": "completed" if complete else "failed", "exit_code": exit_code,
                   "workers": args.workers, "prefetch_factor": 2, "batch_size": 6, "seed": protocol["seed"],
                   "physical_gpu": args.gpu, "window": result,
                   "target_met": bool(complete and result["seconds_per_step"] <= .465
                                      and result["data_wait_seconds_per_step"] <= .030)}
        write_json(output / "summary.json", summary)
        write_json(output / "status.json", {"status": summary["status"], "ended_at": timestamp()})
        print(json.dumps(summary, indent=2), flush=True)
        if not complete:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
