"""Run an independent, resumable two-GPU DITR evaluation study under maintenance."""
import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from . import campaign, maintenance
from .common import fresh_dir, git_state, read_json, sha256, timestamp, write_json
from .diagnostic_upstream import audit_upstream
from .resource_monitor import gpu_info, inventory
from .run_training import validation_command
from .throughput import LOCKED_TRIAL, trial_environment

DEFAULT = campaign.ROOT / "configs/experiments/ditr_eval_study.json"
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")
SHA = re.compile(r"[a-f0-9]{40}\Z")
GPUS = ("0", "1")
TERMINAL = {"completed", "failed", "blocked", "incompatible"}
BASE_OPTIONS = dict(native=False, fragment_batch=1, frame_batch=1,
                    host_cache=False, reuse_image_transfer=False, skip_views=False)


def validate_plan(plan):
    if (plan["schema"] != "ditr_eval_study_v1" or plan["seed"] != 20261101 or plan["gpus"] != [0, 1]
            or not SHA.fullmatch(plan["frozen_sha"]) or plan["validation_frames"] != 6019
            or not 1 <= plan["screen_frames"] < 6019 or not 0 < plan["minimum_gain"] < 1):
        raise ValueError("Invalid DITR evaluation study protocol")
    sizes = plan["fragment_batches"]
    if sizes[:4] != [2, 4, 8, 16] or any(type(size) is not int for size in sizes) or sizes != sorted(set(sizes)):
        raise ValueError("Register increasing fragment capacity starting at 2/4/8/16")
    if (not plan["cases"] or plan["io_workers"] < 0 or plan["prefetch_frames"] < 0
            or any(not ID.fullmatch(k) or not ID.fullmatch(row["eval"]) or not ID.fullmatch(row["train"])
                   for k, row in plan["cases"].items())):
        raise ValueError("Invalid input cases or loader configuration")
    return plan


def safe_path(path, root):
    path = Path(path)
    if not path.is_absolute() or not path.resolve().is_relative_to(root):
        raise ValueError(f"Path must stay within {root}: {path}")
    return path.resolve()


def frozen_source(run, checkout, expected):
    code = run / "code"
    recorded = read_json(code / "snapshot.json")["source_git"]
    if recorded != {"sha": expected, "dirty": ""} or code.is_symlink():
        raise ValueError("Frozen source snapshot does not identify the registered clean commit")
    tree = subprocess.check_output(["git", "-C", str(checkout), "ls-tree", "-rz", expected, "--",
                                    "pointcloud_lab", "configs/experiments/default_assignment.json"])
    files = {}
    for entry in tree.split(b"\0"):
        if not entry:
            continue
        meta, name = entry.split(b"\t", 1)
        mode, kind, blob = meta.decode().split()
        name = name.decode()
        if not (name.endswith(".py") or name == "configs/experiments/default_assignment.json"):
            continue
        path = code / name
        if kind != "blob" or mode not in {"100644", "100755"} or path.resolve() != path:
            raise ValueError(f"Unsafe frozen snapshot file: {name}")
        data = path.read_bytes()
        actual = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if actual != blob:
            raise ValueError(f"Frozen snapshot file differs from Git: {name}")
        files[name] = blob
    actual_files = {p.relative_to(code).as_posix() for p in (code / "pointcloud_lab").rglob("*.py")}
    if actual_files != (files.keys() - {"configs/experiments/default_assignment.json"}) or len(files) < 2:
        raise ValueError("Frozen snapshot package contents differ from Git")
    return {"sha": expected, "verified_files": len(files)}


@contextmanager
def admitted(run, output, maintenance_id):
    maintenance.check_phase4(run)
    with ExitStack() as stack:
        dispatch, common = stack.enter_context(maintenance.run_locks(run, output))
        locks = [dispatch, common]
        for gpu in GPUS:
            locks.append(stack.enter_context(campaign.project_gpu_lock(output, diagnostic_gpu=gpu)))
        record = maintenance.read_marker(run)
        maintenance.check_pause_receipt(run, maintenance_id, record)
        archived = read_json(maintenance.marker_path(run).parent / "maintenance" / (maintenance_id + ".json"))
        if archived != record:
            raise ValueError("Maintenance marker differs from the archived pause receipt")
        yield [lock.fileno() for lock in locks], record


def verify_worker_admission(admission):
    if sys.platform != "linux":
        raise ValueError("Evaluation workers require Linux inherited locks")
    import fcntl

    run = Path(admission["frozen_run"]).resolve()
    project = Path("/home/jovyan/zzx/pointcloud").resolve()
    lockfiles = (run / "controller.lock", project / ".gpu01.controller.lock",
                 project / ".gpu0.diagnostic.lock", project / ".gpu1.diagnostic.lock")
    fds = tuple(map(int, filter(None, os.environ.get("POINTCLOUD_EVAL_LOCK_FDS", "").split(","))))
    if len(fds) != len(lockfiles) or len(set(fds)) != len(lockfiles) or any(
            not os.path.samestat(os.fstat(fd), name.stat()) for fd, name in zip(fds, lockfiles)):
        raise ValueError("Evaluation workers must inherit the dispatch, project and both device locks")
    for fd in fds:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = maintenance.read_marker(run)
    status = read_json(run / "status.json")
    if (receipt.get("id") != admission["maintenance_id"] or receipt.get("status") != "paused"
            or status.get("maintenance_id") != admission["maintenance_id"]
            or status.get("status") != maintenance.PAUSED
            or receipt.get("queue_sha256") != admission["queue_sha256"]
            or sha256(run / "queue.json") != admission["queue_sha256"]):
        raise ValueError("Worker maintenance identity changed")


def source_inputs(run, plan, selected, *, verify=False, upstream=None):
    by_id = {row["id"]: row for row in read_json(run / "queue.json")["jobs"]}
    tokens = read_json(run / "tokens.json")
    if len(tokens) != plan["validation_frames"] or len(set(tokens)) != len(tokens) or any(
            not isinstance(token, str) or not ID.fullmatch(token) for token in tokens):
        raise ValueError("Expected the original ordered validation token list")
    paths = read_json(run / "paths.json")
    inputs, hashes, assets = {}, {}, {}
    for case in selected:
        registered = plan["cases"][case]
        train, evaluation = [by_id.get(registered[key], {}) for key in ("train", "eval")]
        if not train or train["kind"] != "train" or train["method"] != registered["method"] or (
                evaluation and (evaluation["kind"] != "eval" or evaluation.get("train_job") != train["id"]
                                or evaluation.get("method") != registered["method"])):
            raise ValueError(f"Unexpected frozen task identity for {case}")
        train_dir = safe_path(train["output"], run / "jobs")
        checkpoint = safe_path(train_dir / "model/model_last.pth", train_dir)
        out = safe_path(evaluation["output"], run / "jobs") if evaluation else None
        historical = campaign.optional_json(out / "provenance.json") if out else None
        official_status = campaign.optional_json(train_dir / "status.json") or {}
        evidence = {"frozen_evaluation_state": evaluation.get("status"), "historical_provenance": bool(historical),
                    "historical_summary": bool(out and (out / "summary.json").is_file()),
                    "historical_prediction_files": len(list((out / "result").glob("*_pred.npy"))) if out else 0,
                    "historical_tokens_match": bool(historical and historical.get("tokens") == tokens),
                    "historical_weight_path_match": bool(historical and
                        (historical.get("paths") or {}).get("weight") == str(checkpoint)),
                    "historical_prediction_origin": str(out / "result") if out else None}
        asset = str(checkpoint)
        reason = None
        if train.get("status") != "completed" or official_status.get("status") != "completed":
            reason = "training_receipt_not_completed"
        elif not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            reason = "retained_checkpoint_missing"
        experiment = campaign.optional_json(train_dir / "experiment.json")
        if not reason and (not experiment or experiment["method"] != registered["method"]
                           or experiment["protocol"]["seed"] != plan["seed"] or
                           (registered.get("epochs") and registered["epochs"] != experiment["protocol"]["epochs"])):
            raise ValueError(f"Retained training experiment protocol differs: {case}")
        condition = registered["condition"]
        proposal = bool(experiment and experiment["protocol"].get("proposal_inputs"))
        if evaluation and (evaluation.get("condition") != condition if proposal else
                           evaluation.get("camera_count") != 6 or evaluation.get("shift_x", 0) != 0):
            raise ValueError(f"Frozen evaluation condition differs: {case}")
        if not reason and verify and asset not in hashes:
            checkpoint_paths = dict(paths, weight=asset)
            receipt, _ = audit_upstream(checkpoint_paths, root_override=upstream, hash_weight=True)
            hashes[asset] = receipt["weight_sha256"]
            assets[asset] = dict(checkpoint_paths, ditr_root=receipt["root"],
                                 diagnostic_frozen_upstream_root=paths["ditr_root"],
                                 diagnostic_input_identity=receipt["inputs"])
        inputs[case] = {**registered, "train_dir": str(train_dir), "checkpoint": asset, "weight_sha256": hashes.get(asset),
                        "checkpoint_bytes": checkpoint.stat().st_size if checkpoint.is_file() else None,
                        "proposal": proposal, "blocked": reason, "history": evidence,
                        "training_experiment": experiment}
    return paths, tokens, inputs, assets


def job(case, label, options, *, deps=(), reference=None, phase="screen", gpu=None, solo=False):
    return {"id": f"{case}__{label}", "case": case, "label": label, "options": {**BASE_OPTIONS, **options},
            "deps": list(deps), "reference": reference, "phase": phase, "required_gpu": gpu, "solo": solo,
            "state": "pending", "attempts": []}


def initial_jobs(plan, inputs):
    jobs = []
    for case, values in inputs.items():
        native = job(case, "native", {"native": True})
        stream = job(case, "stream", {}, deps=[native["id"]], reference=native["id"])
        rows = [native, stream]
        for name, opts in [("host_cache", {"host_cache": True}), ("image_transfer", {"reuse_image_transfer": True}),
                           ("skip_views", {"skip_views": True}), ("frames_2", {"frame_batch": 2})]:
            rows.append(job(case, name, opts, deps=[stream["id"]], reference=native["id"]))
        previous = stream
        for size in plan["fragment_batches"]:
            previous = job(case, f"fragments_{size}", {"fragment_batch": size},
                           deps=[previous["id"]], reference=native["id"])
            rows.append(previous)
        if values["blocked"]:
            for row in rows:
                row.update(state="blocked", reason=values["blocked"])
        jobs.extend(rows)
    return jobs


def comparison(reference, candidate, threshold):
    left, right = reference.get("result"), candidate.get("result")
    if not left or not right:
        return {"equivalent": False, "reason": "missing_successful_receipt"}
    agreement = right.get("agreement") or {}
    equal = bool(agreement.get("same_original_points_and_tta") and agreement.get("different_points") == 0
                 and left["counts"] == right["counts"] and left["metrics"] == right["metrics"])
    baseline, optimized = left["timing"]["seconds"], right["timing"]["seconds"]
    gain = 1 - optimized / baseline if baseline > 0 and optimized > 0 else None
    return {"equivalent": equal, "gain": gain, "pass": bool(equal and gain is not None and gain >= threshold),
            "point_agreement_pct": agreement.get("point_agreement_pct")}


def gain_against(candidate, baseline, threshold):
    seconds = candidate["result"]["timing"]["seconds"]
    return seconds <= baseline["result"]["timing"]["seconds"] * (1 - threshold)


def advance(plan, queue, solo, history):
    by_id = {row["id"]: row for row in queue}
    minimum = plan["minimum_gain"]
    for case in plan["cases"]:
        rows = [row for row in queue if row["case"] == case]
        if not rows:
            continue
        known = {row["label"]: row for row in rows}
        native, stream = known["native"], known["stream"]
        if not all(row["state"] in TERMINAL for row in rows):
            continue
        if "winner_swap" not in known:
            eligible = []
            for row in rows:
                relative = comparison(native, row, minimum)
                if not row.get("result") or row["label"] == "native":
                    continue
                row["vs_native"] = relative
                if relative.get("pass") and (row is stream or (stream.get("result") and
                        gain_against(row, stream, minimum))):
                    eligible.append(row)
            if not eligible:
                continue
            singles = sorted(eligible, key=lambda row: row["result"]["timing"]["seconds"])
            if "combined" not in known:
                switches = [row for row in singles if row["label"] in {"host_cache", "image_transfer", "skip_views"}]
                # Camera compaction makes a host cache hit depend on the effective selection.
                pair = [row for row in switches if row["label"] != "skip_views"][:2]
                batches = [row for row in singles if row["label"].startswith(("fragments_", "frames_"))]
                if len(pair) < 2 and batches and switches and switches[0]["label"] != "skip_views":
                    pair = [batches[0], switches[0]]
                if len(pair) == 2:
                    settings = {key: value for row in pair for key, value in row["options"].items()
                                if value != BASE_OPTIONS[key]}
                    queue.append(job(case, "combined", settings, deps=[row["id"] for row in pair],
                                     reference=native["id"], phase="combination"))
                    continue
            single = next(row for row in singles if row["label"] != "combined")
            best = next((row for row in singles if row["label"] == "combined" and
                         gain_against(row, single, minimum)), single)
            other = str(1 - int(best["gpu"]))
            anchor = job(case, "native_swap", {"native": True}, deps=[native["id"], best["id"]],
                         reference=native["id"], gpu=other, solo=solo, phase="crossover")
            winner = job(case, "winner_swap", best["options"], deps=[anchor["id"]],
                         reference=anchor["id"], gpu=other, solo=solo, phase="crossover")
            winner["screen_winner"] = best["id"]
            queue.extend((anchor, winner))
            continue
        swap = known["winner_swap"]
        if "full_winner" in known or not comparison(known["native_swap"], swap, minimum).get("pass"):
            continue
        if not comparison(native, by_id[swap["screen_winner"]], minimum).get("pass"):
            continue
        if case in history:
            full = job(case, "full_winner", swap["options"], deps=[swap["id"]], phase="full")
            full["history_case"] = case
            queue.append(full)
        else:
            anchor = job(case, "full_native", {"native": True}, deps=[swap["id"]], phase="full")
            queue.extend((anchor, job(case, "full_winner", swap["options"], deps=[anchor["id"]],
                                     reference=anchor["id"], gpu=swap["gpu"], phase="full")))
            anchor["required_gpu"] = swap["gpu"]


def ready_jobs(rows, active):
    by_id = {row["id"]: row for row in rows}
    available = []
    for row in rows:
        if row["state"] != "pending":
            continue
        parents = [by_id[key] for key in row["deps"]]
        failed = next((parent for parent in parents if parent["state"] in TERMINAL - {"completed"}), None)
        if failed:
            row.update(state="blocked", reason=f"dependency:{failed['id']}:{failed['state']}:{failed.get('reason', '')}")
        elif all(parent["state"] == "completed" for parent in parents):
            available.append(row)
    if any(row["solo"] for row in active.values()):
        return []
    return available


def historical_reference(path, case, identity, tokens, base):
    # An optional evidence bundle archived independently of these candidate inferences.
    path = safe_path(path, base)
    proof = read_json(path)
    if proof["schema"] != "ditr_eval_study_reference_v1" or proof["identity"] != identity:
        raise ValueError(f"Historical provenance does not establish matched weight, data and evaluation for {case}")
    frames, predictions = [safe_path(proof[key], base) for key in ("frames", "predictions")]
    if sha256(frames) != proof["frames_sha256"]:
        raise ValueError(f"Historical frame audit has changed for {case}")
    logs = read_json(frames)["frames"]
    if ([row["token"] for row in logs] != tokens
            or any(not (predictions / f"{token}_pred.npy").is_file() for token in tokens)):
        raise ValueError(f"Historical prediction set is incomplete for {case}")
    for row in logs:
        if not all(re.fullmatch("[a-f0-9]{64}", row.get(field, "")) for field in
                   ("prediction_sha256", "raw_sha256", "tta_sha256")):
            raise ValueError(f"Historical frame audit lacks prediction or input checksums for {case}")
    return {"frames": str(frames), "predictions": str(predictions), "manifest": str(path),
            "manifest_sha256": sha256(path), "counts": proof["counts"], "metrics": proof["metrics"]}


def physical_devices(sample):
    if sample.get("error"):
        raise ValueError("Cannot resolve physical GPU 0/1 to device UUIDs")
    devices = {}
    for row in sample.get("rows", ()):
        index, uuid = (part.strip() for part in row.split(",", 2)[:2])
        if index in devices or not re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", uuid):
            raise ValueError("Invalid physical GPU UUID inventory")
        devices[index] = uuid
    if set(devices) != set(GPUS) or len(set(devices.values())) != 2:
        raise ValueError("Expected distinct UUIDs for exactly physical GPU 0 and 1")
    return devices


def token_digest(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def comparison_identity(case, evidence, training, data):
    return {"case": case, "method": evidence["method"], "condition": evidence["condition"],
            "train": evidence["train"], "training_experiment": training, "weight_sha256": evidence["weight_sha256"],
            **data, "tta": "native sequential full TTA in original point order", "metrics": "nuScenes lidarseg16 plus routing and range"}


def register_paths(output, assets, cases):
    checkpoint_paths = {checkpoint: str(output / f"paths_{index}.json")
                        for index, checkpoint in enumerate(assets)}
    for case in cases.values():
        if not case["blocked"]:
            case["paths"] = checkpoint_paths[case["checkpoint"]]


def seed_state(output, identity, plan, cases, assets, historical, tokens, solo):
    queue = initial_jobs(plan, cases)
    campaign.atomic_json(output / "request.json", identity)
    write_json(output / "screen_tokens.json", tokens[:plan["screen_frames"]])
    write_json(output / "full_tokens.json", tokens)
    for index, asset in enumerate(assets.values()):
        write_json(output / f"paths_{index}.json", asset)
    state = {"jobs": queue, "cases": cases, "history": historical, "solo": solo}
    campaign.atomic_json(output / "queue.json", state)
    return state


def dependency_reference(row, by_id, state):
    if row.get("history_case"):
        return state["history"][row["history_case"]]
    if not row["reference"]:
        return None
    parent = by_id[row["reference"]]
    root = Path(parent["attempts"][-1]["output"])
    return {"frames": str(root / "frames.json"), "predictions": str(root / "result")}


def start_job(row, gpu, output, state, by_id, plan, lock_fds, checkout):
    case = state["cases"][row["case"]]
    location = output / "jobs" / row["id"]
    location.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix=f"attempt_{len(row['attempts']) + 1:03}_", dir=location))
    target = attempt / "evaluation"
    reference = dependency_reference(row, by_id, state)
    request = read_json(output / "request.json")
    level = "full" if row["phase"] == "full" else "screen"
    uuid = request["physical_devices"][gpu]
    spec = {"identity": case["identity"], "options": row["options"], "reference": reference,
            "physical_gpu": gpu, "device_uuid": uuid, "token_digest": request["token_digest"][level],
            "admission": {key: request[key] for key in ("frozen_run", "maintenance_id", "queue_sha256")}}
    write_json(attempt / "spec.json", spec)
    command = validation_command(case["paths"], case["train_dir"], output / f"{level}_tokens.json", gpu, target,
                                 plan["validation_frames" if level == "full" else "screen_frames"],
                                 checkout / "configs/experiments/default_assignment.json")
    command.extend(("--eval-study-spec", str(attempt / "spec.json"), "--io-workers", str(plan["io_workers"]),
                    "--prefetch-frames", str(plan["prefetch_frames"])))
    if case["proposal"]:
        command.extend(("--proposal-condition", case["condition"]))
    event = dict(output=str(target), physical_gpu=gpu, device_uuid=uuid, started_at=timestamp(), command=command)
    row["attempts"].append(event)
    row.update(state="running", gpu=gpu)
    campaign.atomic_json(output / "queue.json", state)
    if not campaign.gpu_idle(gpu):
        raise RuntimeError(f"Physical GPU {gpu} became busy before dispatch")
    env = trial_environment(attempt, gpu)
    env.update(CUDA_VISIBLE_DEVICES=uuid, DITR_DIAGNOSTIC_GPU_UUID=uuid,
               POINTCLOUD_EVAL_LOCK_FDS=",".join(map(str, lock_fds)))
    with (attempt / "console.log").open("x", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, "-c", LOCKED_TRIAL, *command], cwd=checkout, env=env,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, pass_fds=lock_fds)
    event["supervisor_pid"] = proc.pid
    campaign.atomic_json(output / "queue.json", state)
    return proc


def finish_job(row, state, code):
    attempt = row["attempts"][-1]
    output = Path(attempt["output"])
    receipt = campaign.optional_json(output / "status.json") or {}
    attempt.update(ended_at=timestamp(), exit_code=code, observed=receipt.get("status"))
    summary = campaign.optional_json(output / "summary.json")
    if code == 0 and receipt.get("status") == "completed" and summary:
        if (summary["study_identity"] != state["cases"][row["case"]]["identity"]
                or summary["requested"] != row["options"]):
            raise ValueError("Evaluation receipt does not match the dispatched identity")
        row["result"] = summary
        agreement = summary.get("agreement")
        if agreement and (not agreement["same_original_points_and_tta"] or agreement["different_points"] != 0):
            row.update(state="incompatible", reason="original_point_predictions_or_TTA_differ")
        else:
            row.update(state="completed")
    else:
        reason = receipt.get("error")
        log = output.parent / "console.log"
        if not reason and log.is_file():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 4096))
                lines = stream.read().decode("utf-8", "replace").strip().splitlines()
            reason = lines[-1] if lines else None
        reason = reason or f"worker exit {code}"
        named = ("native PTv3 draws serialization permutations", "non-Flash attention dynamically derives",
                 "camera compaction is unverified")
        row.update(state="incompatible" if any(value in reason for value in named) else "failed", reason=reason)


def recover(state):
    # Admission still requires both GPUs idle and every inherited lock released.
    # Incomplete telemetry cannot silently become a benchmark result.
    for row in state["jobs"]:
        if row["state"] == "running":
            attempt = row["attempts"][-1]
            output = Path(attempt["output"])
            observed = (campaign.optional_json(output / "status.json") or {}).get("status")
            attempt.update(recovery="interrupted_controller_retained", observed=observed, recovered_at=timestamp())
            row["state"] = "pending"


def drive(output, state, plan, lock_fds, checkout, *, poll=5):
    active = {}
    rows = state["jobs"]
    with (output / "resources.jsonl").open("a", encoding="utf-8", buffering=1) as telemetry:
        telemetry.write("\n")  # A prior process may have exited during its final JSONL append.
        while True:
            before = tuple(row["state"] for row in rows)
            for gpu, (row, proc) in list(active.items()):
                if (status := proc.poll()) is not None:
                    finish_job(row, state, status)
                    del active[gpu]
            current = {gpu: row for gpu, (row, _) in active.items()}
            ready_jobs(rows, current)
            advance(plan, rows, state["solo"], state["history"])
            available = ready_jobs(rows, current)
            persisted = {row["id"]: row for row in rows}
            # A ready isolated test stops new dispatch until the peer finishes.
            isolated = next((row for row in available if row["solo"]), None)
            if isolated:
                available = [] if active else [isolated]
            for gpu in GPUS:
                if gpu in active:
                    continue
                row = next((candidate for candidate in available if candidate["required_gpu"] in (None, gpu)), None)
                if row:
                    available.remove(row)
                    active[gpu] = (row, start_job(row, gpu, output, state, persisted, plan, lock_fds, checkout))
                    if row["solo"]:
                        break
            sample = inventory(include_gpu=bool(active))
            sample["active"] = {gpu: row["id"] for gpu, (row, _) in active.items()}
            sample["idle_reason"] = {gpu: ("isolated_crossover" if isolated or any(
                row["solo"] for row, _ in active.values()) else "no_ready_job_for_device")
                                     for gpu in GPUS if gpu not in active}
            telemetry.write(json.dumps(sample) + "\n")
            if tuple(row["state"] for row in rows) != before:
                campaign.atomic_json(output / "queue.json", state)
            if not active:
                if all(row["state"] in TERMINAL for row in rows):
                    break
                if not available:
                    raise RuntimeError("Study has unsatisfied task dependencies")
            if active:
                time.sleep(poll)


def overlap(row, other):
    if row["gpu"] == other["gpu"]:
        return 0.
    first = (row.get("result") or {}).get("timing") or row["attempts"][-1]
    second = (other.get("result") or {}).get("timing") or other["attempts"][-1]
    start = max(first["started_at"], second["started_at"])
    end = min(first["ended_at"], second["ended_at"])
    return max(0., (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds())


def contention(path):
    result, malformed = {}, 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            for key in sample["active"].values():
                row = result.setdefault(key, {"samples": 0, "concurrent_samples": 0,
                                             "max_avg10_pressure": {}, "min_available_bytes": None})
                row["samples"] += 1
                row["concurrent_samples"] += len(sample["active"]) > 1
                available = (sample.get("memory") or {}).get("conservative_available_bytes")
                if available is not None:
                    old = row["min_available_bytes"]
                    row["min_available_bytes"] = available if old is None else min(old, available)
                for metric in ("cpu_pressure", "memory_pressure", "io_pressure"):
                    value = sample.get(metric) or ""
                    found = re.search(r"^some avg10=([0-9.]+)", value, re.MULTILINE)
                    if found:
                        window = row["max_avg10_pressure"]
                        window[metric] = max(window.get(metric, 0.), float(found.group(1)))
    return {"tasks": result, "incomplete_samples": malformed}


def finalize(output, state, plan):
    report = {"state": "finished", "created_at": timestamp(), "cases": {}}
    ready = [row for row in state["jobs"] if row.get("attempts") and "ended_at" in row["attempts"][-1]]
    resources = output / "resources.jsonl"
    report["resource_contention"] = contention(resources) if resources.is_file() else {}
    for case, entry in state["cases"].items():
        rows = [row for row in state["jobs"] if row["case"] == case]
        known = {row["label"]: row for row in rows}
        for row in rows:
            if row in ready:
                row["peer_tasks"] = {other["id"]: seconds for other in ready if (seconds := overlap(row, other))}
        full = known.get("full_winner", {})
        native = known.get("full_native")
        historical = full.get("history_case")
        verdict = None
        if full.get("result") and historical:
            ref, result = state["history"][case], full["result"]
            vote = result["agreement"]
            equal = (vote["same_original_points_and_tta"] and vote["different_points"] == 0
                     and ref["counts"] == result["counts"] and ref["metrics"] == result["metrics"])
            verdict = {"equivalent": equal, "pass": equal, "full_wall_speedup_measured": False,
                       "reference": "historical correctness only; speed from fresh short and crossover baseline"}
        elif full and native:
            verdict = comparison(native, full, plan["minimum_gain"])
        def shape(task):
            return {k: v for k, v in task.items() if k != "command"}
        report["cases"][case] = {"identity": entry["identity"], "frozen_eval_id": entry["eval"],
                                 "historical_inventory": entry["history"], "acceptance": verdict,
                                 "accepted_options": full["options"] if verdict and verdict["pass"] else None,
                                 "tasks": [{**row, "attempts": [shape(a) for a in row["attempts"]]} for row in rows]}
    campaign.atomic_json(output / "queue.json", state)
    campaign.atomic_json(output / "acceptance.json", report)
    # Inputs and historical predictions are never removed. Retire only study-owned reference arrays.
    for row in ready:
        target = Path(row["attempts"][-1]["output"]) / "result"
        if target.is_dir() and not target.is_symlink() and target.resolve().is_relative_to(output / "jobs"):
            shutil.rmtree(target)
    return report


def execute(args, plan, selected):
    base = Path("/home/jovyan/zzx").resolve()
    run = safe_path(args.run, base)
    output = safe_path(args.out, base)
    checkout = campaign.ROOT.resolve()
    campaign.validate_server_output(checkout)
    if (not maintenance.SAFE_ID.fullmatch(args.maintenance_id) or output == base or output.is_relative_to(run)
            or checkout.is_relative_to(run) or output.is_relative_to(checkout)):
        raise ValueError("Use a safe maintenance ID and an independent study directory")
    checked = git_state(checkout)
    if not checked["sha"] or checked["dirty"] != "":
        raise ValueError("Use a clean independent checkout for the study")
    with admitted(run, output, args.maintenance_id) as (fds, record):
        frozen = frozen_source(run, checkout, plan["frozen_sha"])
        devices = physical_devices(gpu_info())
        paths, tokens, cases, assets = source_inputs(run, plan, selected, verify=True, upstream=args.upstream_root)
        historical = read_json(args.history) if args.history else {}
        if historical.keys() - cases.keys():
            raise ValueError("Historical references must name registered study cases")
        data = {"info_sha256": sha256(paths["info"]), "tokens_sha256": sha256(run / "tokens.json"),
                "config_sha256": sha256(paths["config"]), "upstream_sha": paths["expected_upstream_commit"]}
        refs = {}
        for key, case in cases.items():
            case["identity"] = comparison_identity(key, case, case["training_experiment"], data)
            if key in historical:
                if case["blocked"]:
                    raise ValueError("Historical correctness cannot replace a missing trained checkpoint")
                refs[key] = historical_reference(historical[key], key, case["identity"], tokens, base)
        request = {"frozen_run": str(run), "frozen": frozen, "maintenance_id": args.maintenance_id,
                   "queue_sha256": record["queue_sha256"], "pause_receipt_sha256": sha256(maintenance.marker_path(run)),
                   "checkout": checked, "plan": plan, "selected_cases": selected, "solo": args.solo_crossover,
                   "physical_devices": devices,
                   "data": data, "token_digest": {"full": token_digest(tokens),
                                                   "screen": token_digest(tokens[:plan["screen_frames"]])},
                   "case_identity": {key: case["identity"] for key, case in cases.items()},
                   "assets": assets, "history": refs}
        if args.resume:
            if campaign.optional_json(output / "request.json") != request:
                raise ValueError("Cannot resume with a different pause, code, checkpoint, data or study protocol")
            state = campaign.optional_json(output / "queue.json")
            if state is None:
                register_paths(output, assets, cases)
                state = seed_state(output, request, plan, cases, assets, refs, tokens, args.solo_crossover)
            if (output / "acceptance.json").is_file():
                report = finalize(output, state, plan)
                campaign.atomic_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
                return report
            recover(state)
            campaign.atomic_json(output / "queue.json", state)
        else:
            fresh_dir(output)
            register_paths(output, assets, cases)
            state = seed_state(output, request, plan, cases, assets, refs, tokens, args.solo_crossover)
        try:
            campaign.atomic_json(output / "status.json", {"status": "running", "started_at": timestamp()})
            drive(output, state, plan, tuple(fds), checkout)
            report = finalize(output, state, plan)
            campaign.atomic_json(output / "status.json", {"status": "completed", "ended_at": timestamp()})
            return report
        except BaseException as error:
            campaign.atomic_json(output / "status.json", {"status": "interrupted", "error": str(error),
                                                          "ended_at": timestamp()})
            raise


def version(args):
    output = args.out.resolve(strict=True)
    campaign.validate_server_output(output)
    receipt = output / "acceptance.json"
    report = read_json(receipt)
    case = report["cases"][args.case]
    if not case.get("accepted_options"):
        raise ValueError("A version can be selected only after a passed full validation")
    if not args.authorize or not ID.fullmatch(args.id):
        raise ValueError("Record a unique authorized version decision")
    with campaign.controller_lock(output, "version.lock"):
        history = output / "versions" / args.case
        history.mkdir(parents=True, exist_ok=True)
        policy = campaign.optional_json(history / "current.json")
        if args.rollback and (not policy or policy["decision"] != "independent_acceptance"):
            raise ValueError("No selected independent evaluation to roll back")
        file = history / f"{args.id}.json"
        decision = {"decision": "frozen_default" if args.rollback else "independent_acceptance",
                    "scope": case["frozen_eval_id"], "identity": case["identity"],
                    "options": None if args.rollback else case["accepted_options"],
                    "acceptance_sha256": sha256(receipt), "source": read_json(output / "request.json")["checkout"],
                    "authorized_id": args.id, "at": timestamp(), "rollback_of": policy["authorized_id"] if
                    args.rollback else None}
        if args.rollback and policy["identity"] != case["identity"]:
            raise ValueError("Rollback must refer to the same evaluation identity")
        with file.open("x", encoding="utf-8") as stream:
            json.dump(decision, stream, indent=2)
        campaign.atomic_json(history / "current.json", decision)
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT)
    sub = parser.add_subparsers(dest="action", required=True)
    preview = sub.add_parser("preview", help="List requested arms without server or GPU access")
    audit = sub.add_parser("audit", help="Read existing frozen receipts and file inventory without GPUs or writes")
    run = sub.add_parser("run", help="Execute exclusively during the matching authorized maintenance pause")
    for command in (preview, audit, run):
        command.add_argument("--case", action="append")
    for command in (audit, run):
        command.add_argument("--run", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--maintenance-id", required=True)
    run.add_argument("--authorize", action="store_true", required=True)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--upstream-root", type=Path)
    run.add_argument("--history", type=Path, help="Optional JSON mapping cases to verified historical manifests")
    run.add_argument("--solo-crossover", action="store_true")
    switch = sub.add_parser("version", help="Publish or withdraw an independent evaluation decision")
    switch.add_argument("--out", type=Path, required=True)
    switch.add_argument("--case", required=True)
    switch.add_argument("--id", required=True)
    switch.add_argument("--authorize", action="store_true", required=True)
    switch.add_argument("--rollback", action="store_true")
    args = parser.parse_args()
    if args.action == "version":
        result = version(args)
    else:
        plan = validate_plan(read_json(args.plan))
        selected = args.case or list(plan["cases"])
        if len(set(selected)) != len(selected) or set(selected) - plan["cases"].keys():
            parser.error("Select registered cases exactly once")
        if args.action == "preview":
            result = {"physical_gpus": GPUS, "screen_frames": plan["screen_frames"],
                      "validation_frames": plan["validation_frames"], "jobs": initial_jobs(
                          plan, {case: {"blocked": None} for case in selected})}
        elif args.action == "audit":
            prior = args.run.resolve(strict=True)
            maintenance.check_phase4(prior)
            result = {"frozen": frozen_source(prior, campaign.ROOT, plan["frozen_sha"]),
                      "cases": source_inputs(prior, plan, selected)[2]}
        else:
            report = execute(args, plan, selected)
            result = {"acceptance": str(args.out / "acceptance.json"),
                      "accepted": [name for name, row in report["cases"].items() if row["accepted_options"]]}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
