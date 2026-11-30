"""Short DITR training trial using an existing queue's actual protocol and paths."""
import argparse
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
import time

from . import campaign
from .common import fresh_dir, git_state, read_json, timestamp, write_json
from .queue_resources import option, validate_cache
from .resource_monitor import inventory
from .run_training import training_command

FROZEN_TRAIN = "03a6865434a4515aa45101594aa982c033ad7e1f4f7dc0345ffc9f17b6cfa589"
HISTORICAL = {"source": "finetune_stage1_r02_first_updates_20261101",
              "control_seconds_per_step": .45845, "gate_seconds_per_step": .46266,
              "control_cumulative_wait_per_step_at_140": .013, "gate_cumulative_wait_per_step_at_140": .017}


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
            "median_gpu_utilization_pct": statistics.median(values) if values else None,
            "peak_gpu_used_mib": max(vram, default=None),
            "cpu_budget": stable[-1]["cpu_budget"] if stable else None,
            "max_cpu_pressure_some_avg10": max(cpu_pressure, default=None),
            "min_available_memory_bytes": min(available, default=None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--job", help="Exact training job ID; default is the started Control")
    parser.add_argument("--gpu", default="0", choices=("0", "1"))
    parser.add_argument("--workers", type=int, default=16, choices=(8, 16, 24, 32))
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--reference-end-step", type=int, default=1560)
    parser.add_argument("--decoded-train-cache", help="Optional, already built compatible decoded cache")
    parser.add_argument("--checkout-code", action="store_true",
                        help="Explicitly benchmark the checkout if the frozen trainer differs")
    args = parser.parse_args()
    if (args.warmup_steps < 20 or args.warmup_steps % 20 or not 100 <= args.steps <= 200
            or args.reference_end_step < 121):
        parser.error("Use warm-up in multiples of 20 and 100–200 measured steps")
    run, output = Path(args.run).resolve(), Path(args.out).resolve()
    for path in (run, output):
        campaign.validate_server_output(path)
    with campaign.controller_lock(run), campaign.project_gpu_lock(run):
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
        tmp = output / "tmp"
        tmp.mkdir()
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
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, TMPDIR=str(tmp), PYTHONDONTWRITEBYTECODE="1")
        env.update({key: "1" for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                         "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")})
        samples = []
        with (output / "console.log").open("x", encoding="utf-8") as log, (
                output / "resources.jsonl").open("x", encoding="utf-8", buffering=1) as telemetry:
            proc = subprocess.Popen(cmd, cwd=snapshot, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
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
        status = campaign.optional_json(output / "training/status.json") or {}
        result = measured_window(read_trajectory(output / "training"), args.warmup_steps, finish, 6)
        complete = proc.returncode == 0 and status.get("status") == "benchmark_completed" and result is not None
        if complete:
            result.update(summarize_resources(samples, args.gpu, result))
        summary = {"status": "completed" if complete else "failed", "exit_code": proc.returncode,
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
