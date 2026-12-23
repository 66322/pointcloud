"""Unit/integration tests for the GSRC dual-GPU queue controller (no GPU, no nvidia-smi, no real launches).

All processes, GPU probes, project locks and the clock are fakes.  Training/eval
artifacts are tiny synthetic files written by the fake launcher so the *real*
completion verifiers (verify_training_run / verify_eval_run with a stub weight
hasher) run end to end.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve()
FULL_TRAINING = HERE.parents[4]
REPO = FULL_TRAINING.parent
for _path in (str(FULL_TRAINING), str(REPO)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from experiments.alignment.gsrc import controller as Q  # noqa: E402
from experiments.alignment.gsrc import protocol as P  # noqa: E402

E02_RUN_ID = "E02_s1_f05a_v3_r01"
E02_PROTO = "e02-protocol-hash"
E02_HASHES = {"best": "hash-model_best.pth", "last": "hash-model_last.pth"}
B0_NON_REUSED = {("last", "yaw_p1"), ("last", "yaw_m1"), ("best", "yaw_p1"), ("best", "yaw_m1")}


def fake_weight_hash(path):
    return "hash-" + Path(path).name


def wjson(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


class Clock:
    def __init__(self, start=1_900_000_000.0):
        self.t = float(start)

    def now(self):
        return self.t


# =========================================================================== synthetic artifacts
def write_training_artifacts(run_dir, run_id, protocol_hash, *, epochs=50, hashes=None):
    run_dir = Path(run_dir)
    hashes = hashes or {"best": "hash-model_best.pth", "last": "hash-model_last.pth"}
    (run_dir / "model").mkdir(parents=True, exist_ok=True)
    for role in ("best", "last"):
        (run_dir / "model" / f"model_{role}.pth").write_bytes(("weights-" + role).encode())
    rows = ["epoch,updates,step,samples"] + [f"{e},{e * 10},{e * 10},{e * 48}" for e in range(1, epochs + 1)]
    (run_dir / "epochs.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    np.savez(run_dir / "scene_confusion.npz",
             **{f"epoch_{e:02d}_clean": np.zeros((1, 16), dtype=np.int64) for e in range(1, epochs + 1)})
    completion = {
        "schema": "v3_completion_v1", "status": "completed", "run_id": run_id,
        "protocol_hash": protocol_hash, "full_protocol": True, "completed_epochs": epochs,
        "roles": {role: {"file": f"model/model_{role}.pth", "role": role, "epoch": epochs,
                         "weight_hash": hashes[role]} for role in ("best", "last")},
        "best_weight_hash": hashes["best"], "last_weight_hash": hashes["last"],
    }
    wjson(run_dir / "completion.json", completion)
    return completion


def write_eval_artifacts(fused_dir, *, weight_run_id, role, condition, protocol_hash, weight_hash,
                         frames=6019, tta=1, heads=Q.HEADS, status="completed", identity=True,
                         forced_lambda_zero=False, skipped_vision=False):
    fused_dir = Path(fused_dir)
    written = []
    for head in heads:
        directory = fused_dir if head == "fused" else fused_dir.parent / head
        directory.mkdir(parents=True, exist_ok=True)
        wjson(directory / "status.json", {
            "status": status, "head": head, "role": role, "tta": tta, "condition": condition,
            "frames": frames, "blocks_total": 150, "frames_completed": frames if status == "completed" else 0,
            "weight_hash": weight_hash, "protocol_hash": protocol_hash,
            "forced_lambda_zero": bool(forced_lambda_zero), "skipped_vision": bool(skipped_vision),
        })
        if status == "completed":
            wjson(directory / "summary.json", {
                "head": head, "role": role, "tta": tta, "frames": frames,
                "forced_lambda_zero": bool(forced_lambda_zero), "skipped_vision": bool(skipped_vision),
                "v3_weight": {"run_id": weight_run_id, "role": role, "tta": tta,
                              "protocol_hash": protocol_hash, "weight_hash": weight_hash},
            })
            if identity:
                wjson(directory / ".v3_eval_identity.json", {
                    "schema": "v3_eval_output_v1",
                    "identity": {"run_id": weight_run_id, "role": role, "tta": tta, "protocol_hash": protocol_hash},
                })
        written.append(str(directory))
    return written


# =========================================================================== synthetic matrix plan
def run_gpu(run_id, gpus):
    index = [item["run_id"] for item in P.RUNS].index(run_id)
    return str(gpus[index % len(gpus)])


def e02_dir_for(run_root):
    return Path(run_root).parent / "v3" / E02_RUN_ID


def baseline_info(run_root, state):
    e02 = e02_dir_for(run_root)
    return {
        "state": state, "reusable": state == "reusable", "run_id": E02_RUN_ID,
        "run_dir": str(e02), "config_path": str(e02.parent / "configs" / f"{E02_RUN_ID}.json"),
        "protocol_hash": E02_PROTO,
        "weight_hashes": dict(E02_HASHES) if state == "reusable" else {},
        "existing_receipts": {},
        "missing_conditions": {"last": ["yaw_p1", "yaw_m1"], "best": ["yaw_p1", "yaw_m1"]} if state == "reusable" else {},
        "reasons": [] if state in ("reusable", "absent") else [f"baseline is {state}"], "warnings": [],
    }


def make_e02_receipts(run_root, *, conditions=None, protocol_hash=E02_PROTO):
    """Create a synthetic reusable E02 baseline (completion + weights + validated receipts)."""
    run_root = Path(run_root)
    e02 = e02_dir_for(run_root)
    conditions = conditions or [("last", c) for c in P.STANDARD_CONDITIONS] + \
        [("best", c) for c in P.STANDARD_CONDITIONS] + [("last", c) for c in P.STRESS_CONDITIONS]
    write_training_artifacts(e02, E02_RUN_ID, protocol_hash, hashes=E02_HASHES)
    wjson(e02.parent / "configs" / f"{E02_RUN_ID}.json", {"id": E02_RUN_ID, "synthetic": True})
    for role, condition in conditions:
        fused = e02 / "eval" / role / "tta1" / condition / "fused"
        write_eval_artifacts(fused, weight_run_id=E02_RUN_ID, role=role, condition=condition,
                             protocol_hash=protocol_hash, weight_hash=E02_HASHES[role])
    return e02


def eval_keys_for(run_id):
    """(role, condition) pairs for one run: 18 for stress runs (B0/F9/D5 s1), else 10."""
    keys = [("last", c) for c in P.STANDARD_CONDITIONS] + [("best", c) for c in P.STANDARD_CONDITIONS]
    if run_id in P.STRESS_RUNS:
        keys += [("last", c) for c in P.STRESS_CONDITIONS]
    return keys


def build_plan(run_root, *, runs=None, gpus=("0", "1"), b0="absent", eval_filter=None,
               include_declarative=False, train_command_override=None):
    """Synthetic matrix_plan matching configgen's real schema (timestamps/order included)."""
    run_root = Path(run_root)
    runs = list(runs) if runs is not None else [item["run_id"] for item in P.RUNS]
    e02 = e02_dir_for(run_root)
    paths = "configs/paths.local.json"
    plans, nodes = [], []
    stage_index = {item["run_id"]: index + 1 for index, item in enumerate(P.RUNS)}
    for run_id in runs:
        run = P.RUN_BY_ID[run_id]
        gpu = run_gpu(run_id, gpus)
        port = P.PORT_BY_GPU[gpu]
        run_dir = run_root / run_id
        config_path = run_root / "configs" / f"{run_id}.json"
        protocol_hash = f"proto-{run_id}"
        output_dirs = {"weights": {"best": str(run_dir / "model" / "model_best.pth"),
                                   "last": str(run_dir / "model" / "model_last.pth"),
                                   "resume": str(run_dir / "model" / "model_resume.pth")},
                       "eval_root": str(run_dir / "eval")}
        b0_special = run_id == "GSRC-B0-s1" and b0 in ("reusable", "running", "incomplete", "repair_needed", "weights_ready")
        train_command = None if b0_special else [
            "torchrun", "--nnodes=1", "--nproc_per_node=1", "--master_addr=127.0.0.1",
            "--master_port", str(port), "experiments/alignment/gsrc/train.py",
            "--paths", paths, "--config", str(config_path), "--out", str(run_dir)]
        if train_command_override is not None and not b0_special:
            train_command = train_command_override(run_id, gpu, str(run_dir))
        env = {"CUDA_VISIBLE_DEVICES": gpu, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "OMP_NUM_THREADS": "1"}
        plans.append({
            "run_id": run_id, "variant": run["variant"], "model": P.VARIANTS[run["variant"]]["model"],
            "seed_name": run["seed_name"], "seed": P.SEEDS[run["seed_name"]], "role": run["role"],
            "tier": run["tier"], "j_training": run["j_training"], "run_dir": str(run_dir),
            "config_path": str(config_path), "output_dirs": output_dirs, "protocol_hash": protocol_hash,
            "layout": {"world_size": 1, "per_gpu_batch": 12, "global_batch": 12},
            "physical_gpus": [gpu], "endpoint": {"master_addr": "127.0.0.1", "master_port": int(port)},
            "train_command": train_command, "train_shell": None, "env": env, "cwd": str(FULL_TRAINING),
        })
        if b0_special:
            if b0 == "reusable":
                nodes.append({
                    "id": "train:GSRC-B0-s1", "kind": "reuse_baseline", "run_id": run_id, "state": "completed",
                    "tier": "core", "priority": 1, "dependencies": [], "gpu_preferred": None,
                    "command": None, "env": {}, "cwd": str(FULL_TRAINING), "output_dir": str(run_dir),
                    "protocol_hash": protocol_hash, "baseline_run_id": E02_RUN_ID, "baseline_run_dir": str(e02),
                    "baseline_config_path": str(e02.parent / "configs" / f"{E02_RUN_ID}.json"),
                    "weights": {"best": str(e02 / "model" / "model_best.pth"), "last": str(e02 / "model" / "model_last.pth")},
                })
            else:
                nodes.append({
                    "id": "train:GSRC-B0-s1", "kind": "blocked_external", "run_id": run_id, "state": b0,
                    "tier": "core", "priority": 1, "dependencies": [], "gpu_preferred": None,
                    "command": None, "env": {}, "cwd": str(FULL_TRAINING), "output_dir": str(run_dir),
                    "protocol_hash": protocol_hash, "baseline_run_id": E02_RUN_ID, "baseline_run_dir": str(e02),
                    "reason": b0, "blocked": True,
                })
        else:
            nodes.append({
                "id": f"train:{run_id}", "kind": "train", "run_id": run_id, "tier": run["tier"],
                "priority": stage_index[run_id], "dependencies": [], "gpu_preferred": gpu,
                "command": train_command, "env": env, "cwd": str(FULL_TRAINING), "output_dir": str(run_dir),
                "run_dir": str(run_dir), "config_path": str(config_path), "protocol_hash": protocol_hash,
                "master_addr": "127.0.0.1", "master_port": int(port), "output_dirs": output_dirs,
                "shell": "cd full_training && " + " ".join(train_command),
            })
        for role, condition in eval_keys_for(run_id):
            if eval_filter is not None and not eval_filter(run_id, role, condition):
                continue
            fused_dir = run_dir / "eval" / role / "tta1" / condition / "fused"
            epriority = (1000 if role == "last" else 1050) + 100 * stage_index[run_id] + P.STANDARD_CONDITIONS.index(condition) \
                if condition in P.STANDARD_CONDITIONS else 2000 + 100 * stage_index[run_id] + P.STRESS_CONDITIONS.index(condition)
            tier = "stress" if (run_id in P.STRESS_RUNS and condition in P.STRESS_CONDITIONS) else run["tier"]
            eval_key = f"{run_id}|{role}|tta1|{condition}|fused"
            if b0_special and b0 == "reusable":
                if (role, condition) in B0_NON_REUSED:
                    weight = str(e02 / "model" / f"model_{role}.pth")
                    command = ["python", "experiments/alignment/gsrc/evaluate.py", "--paths", paths,
                               "--config", str(e02.parent / "configs" / f"{E02_RUN_ID}.json"),
                               "--weight", weight, "--weight-role", role, "--out", str(run_dir / "eval"),
                               "--condition", condition, "--tta", "1", "--gpu", "0", "--head", "fused"]
                    e_env = dict(env, CUDA_VISIBLE_DEVICES="0")
                    nodes.append({
                        "id": f"eval:{run_id}:{role}:tta1:{condition}", "kind": "eval", "run_id": run_id,
                        "weight_run_id": E02_RUN_ID, "role": role, "tta": 1, "condition": condition,
                        "baseline_reused": True, "source_run_id": E02_RUN_ID,
                        "head": "fused", "heads": list(Q.HEADS), "weight": weight,
                        "config": str(e02.parent / "configs" / f"{E02_RUN_ID}.json"),
                        "output_dir": str(fused_dir), "out_root": str(run_dir / "eval"), "run_dir": str(run_dir),
                        "cwd": str(FULL_TRAINING), "env": e_env, "command": command,
                        "command_line": " ".join(command), "shell": " ".join(command),
                        "protocol_hash": E02_PROTO, "dependencies": ["train:GSRC-B0-s1"],
                        "gpu_preferred": "0", "tier": tier, "priority": epriority, "label": f"{role}/tta1/{condition}/fused",
                    })
                else:
                    receipt_dir = e02 / "eval" / role / "tta1" / condition / "fused"
                    receipt_paths = {head: {"summary": str(receipt_dir / "summary.json") if head == "fused" else str(receipt_dir.parent / head / "summary.json"),
                                            "status": str(receipt_dir / "status.json") if head == "fused" else str(receipt_dir.parent / head / "status.json")}
                                     for head in Q.HEADS}
                    nodes.append({
                        "id": f"reuse:{run_id}:{role}:tta1:{condition}", "kind": "reuse_receipt", "run_id": run_id,
                        "state": "completed", "source_run_id": E02_RUN_ID, "role": role, "tta": 1,
                        "condition": condition, "head": "fused", "heads": list(Q.HEADS),
                        "receipt_dir": str(receipt_dir), "receipt_paths": receipt_paths,
                        "weight": str(e02 / "model" / f"model_{role}.pth"), "weight_hash": E02_HASHES[role],
                        "protocol_hash": E02_PROTO, "output_dir": str(fused_dir), "out_root": str(run_dir / "eval"),
                        "run_dir": str(run_dir), "cwd": str(FULL_TRAINING), "env": {}, "command": None,
                        "dependencies": ["train:GSRC-B0-s1"], "gpu_preferred": None, "tier": tier,
                        "priority": epriority, "label": f"{role}/tta1/{condition}/fused",
                    })
                continue
            if b0_special:
                continue  # blocked external baseline: no B0 evals listed in the plan
            weight = str(run_dir / "model" / f"model_{role}.pth")
            command = ["python", "experiments/alignment/gsrc/evaluate.py", "--paths", paths,
                       "--config", str(config_path), "--weight", weight, "--weight-role", role,
                       "--out", str(run_dir / "eval"), "--condition", condition, "--tta", "1",
                       "--gpu", gpu, "--head", "fused"]
            nodes.append({
                "id": f"eval:{run_id}:{role}:tta1:{condition}", "kind": "eval", "run_id": run_id,
                "weight_run_id": run_id, "role": role, "tta": 1, "condition": condition,
                "head": "fused", "heads": list(Q.HEADS), "weight": weight, "config": str(config_path),
                "output_dir": str(fused_dir), "out_root": str(run_dir / "eval"), "run_dir": str(run_dir),
                "cwd": str(FULL_TRAINING), "env": env, "command": command,
                "command_line": " ".join(command), "shell": " ".join(command),
                "protocol_hash": protocol_hash, "dependencies": [f"train:{run_id}"],
                "gpu_preferred": gpu, "tier": tier, "priority": epriority,
                "label": f"{role}/tta1/{condition}/fused",
            })
    if include_declarative:
        for run_id in runs:
            stage = stage_index[run_id]
            deps = [n["id"] for n in nodes if n["run_id"] == run_id and n["kind"] in ("eval", "reuse_receipt")]
            nodes.append({"id": f"analysis:{run_id}", "kind": "analysis", "run_id": run_id, "handler": "analysis:run",
                          "tier": "analysis", "priority": 5000 + stage, "dependencies": deps, "gpu_preferred": None,
                          "command": None, "env": {}, "cwd": str(FULL_TRAINING), "output_dir": str(run_root / run_id / "analysis")})
        nodes.append({"id": "analysis:series", "kind": "analysis", "run_id": "GSRC", "handler": "analysis:series",
                      "tier": "analysis", "priority": 6000, "dependencies": [f"analysis:{r}" for r in runs],
                      "gpu_preferred": None, "command": None, "env": {}, "cwd": str(FULL_TRAINING),
                      "output_dir": str(run_root / "analysis")})
        nodes.append({"id": "probe:gsrc_zero_training", "kind": "probe", "run_id": "GSRC", "handler": "probe:zero_training",
                      "tier": "analysis", "priority": 0, "dependencies": [], "gpu_preferred": None,
                      "command": None, "env": {}, "cwd": str(FULL_TRAINING), "output_dir": str(run_root / "probes")})
    return {
        "mode": "matrix_plan", "launched": False, "series": "GSRC", "run_root": str(run_root),
        "config_dir": str(run_root / "configs"), "paths": paths, "gpus": [str(g) for g in gpus],
        "cwd": str(FULL_TRAINING), "baseline": baseline_info(run_root, b0), "plans": plans, "nodes": nodes,
        "counts": {}, "warnings": [], "resources": None, "code_commit": "test-sha",
    }


def reusable_b0_nodes(run_root, *, runs=("GSRC-B0-s1",)):
    """B0-s1-specific nodes from a reusable-baseline plan (what hooks.expand_plan would return)."""
    plan = build_plan(run_root, runs=runs, b0="reusable")
    return [node for node in plan["nodes"] if node["run_id"] == "GSRC-B0-s1" and node["kind"] in
            ("reuse_baseline", "reuse_receipt", "eval")]


# =========================================================================== fake processes / harness
class FakeProcess:
    def __init__(self, env, pid, node_id):
        self.env = env
        self.pid = pid
        self.node_id = node_id
        self.returncode = None
        self.closed = False

    def poll(self):
        if self.returncode is not None:
            return self.returncode
        env = self.env
        if self.node_id in env.manual and self.node_id not in env.manual_rc:
            return None
        if self.node_id in env.manual_rc:
            self.returncode = int(env.manual_rc.pop(self.node_id))
        else:
            self.returncode = int(env.exit_codes.get(self.node_id, 0))
        env.alive.discard(self.pid)
        return self.returncode

    def close(self):
        self.closed = True

    def terminate(self):
        raise AssertionError("the queue must never terminate a child")


class Env:
    """Fake world: clock, processes, GPU probe, project locks, notification sink."""

    def __init__(self, tmp, run_root):
        self.tmp = Path(tmp)
        self.run_root = Path(run_root)
        self.clock = Clock()
        self.sleep_count = 0
        self.stop_after_sleeps = None
        self.on_sleep = None
        self.launched = []
        self.procs = {}
        self.alive = set()
        self._pid = 50000
        self.exit_codes = {}
        self.logs = {}
        self.behaviors = {}
        self.manual = set()
        self.manual_rc = {}
        self.gpu_busy_pids = {}
        self.lock_busy = set()
        self.held = set()
        self.notifications = []
        self.verify_calls = []
        self.raw_nodes = {}
        self.probe_state = {"info": baseline_info(self.run_root, "absent")}
        self.expand_nodes = None
        self.auto_artifacts = True
        self.weight_hasher = fake_weight_hash
        self.extra = {}
        hooks = Q.make_hooks(self.run_root, test_mode=True)
        hooks.now = self.clock.now
        hooks.sleep = self.sleep
        hooks.probe_gpus = self.probe_gpus
        hooks.acquire_gpu_lock = self.acquire_gpu
        hooks.release_gpu_lock = self.release_gpu
        hooks.launch = self.launch
        hooks.process_start_token = lambda pid: f"tok-{pid}"
        hooks.process_alive = lambda pid, token, node: int(pid) in self.alive
        hooks.verify_training = lambda node: self.verify(node, True)
        hooks.verify_eval = lambda node: self.verify(node, False)
        hooks.notify = self.notify
        hooks.probe_baseline = lambda info, state: json.loads(json.dumps(self.probe_state["info"]))
        hooks.expand_plan = lambda info: {"nodes": self.expand_nodes or []}
        hooks.system_metrics = lambda: {"cpu_count": 8, "loadavg": [0.25, 0.5, 0.4],
                                        "memory": {"used_pct": 42.0, "available_gb": 500.0},
                                        "disk": {"free_gb": 1234.5, "used_pct": 50.0}, "watermarks": {}}
        self.hooks = hooks

    # ---- hooks
    def sleep(self, seconds):
        self.clock.t += float(seconds)
        self.sleep_count += 1
        if self.on_sleep is not None:
            self.on_sleep(self)
        if self.stop_after_sleeps is not None and self.sleep_count >= self.stop_after_sleeps:
            raise KeyboardInterrupt

    def probe_gpus(self, gpus):
        return {str(g): {"ok": True, "compute_pids": list(self.gpu_busy_pids.get(str(g), [])),
                         "utilization_gpu": 0.0, "power_draw_w": 0.0, "memory_used_mb": 0.0,
                         "memory_total_mb": 0.0, "error": None} for g in gpus}

    def acquire_gpu(self, gpu):
        gpu = str(gpu)
        if gpu in self.lock_busy:
            return False
        self.held.add(gpu)
        return True

    def release_gpu(self, gpu):
        self.held.discard(str(gpu))

    def notify(self, command, payload):
        self.notifications.append((command, payload))
        return {"ok": True}

    def verify(self, node, train):
        self.verify_calls.append(node["node_id"])
        if train:
            return Q.verify_training_run(node, weight_hasher=self.weight_hasher)
        return Q.verify_eval_run(node)

    # ---- default auto artifacts written by the fake launcher
    def _default_artifacts(self, payload):
        raw = self.raw_nodes.get(payload["node_id"])
        if not self.auto_artifacts or raw is None or payload["node_id"] in self.behaviors:
            return
        kind = raw.get("kind")
        if kind == "train":
            write_training_artifacts(raw.get("output_dir") or raw.get("run_dir"), raw["run_id"], raw["protocol_hash"])
        elif kind == "eval":
            role = raw["role"]
            write_eval_artifacts(raw["output_dir"], weight_run_id=raw.get("weight_run_id") or raw["run_id"],
                                 role=role, condition=raw["condition"], protocol_hash=raw["protocol_hash"],
                                 weight_hash=raw.get("weight_hash") or f"hash-model_{role}.pth")

    def launch(self, payload):
        node_id = payload["node_id"]
        self._pid += 1
        proc = FakeProcess(self, self._pid, node_id)
        log = Path(payload["log_path"])
        log.parent.mkdir(parents=True, exist_ok=True)
        if node_id in self.behaviors:
            self.behaviors[node_id](self, payload, proc)
        else:
            header = ("\n===== gsrc queue launch " + Q.iso(payload.get("now")) + " node=" + node_id + " "
                      "gpu=" + str(payload.get("gpu")) + " attempt=" + str(payload.get("attempt")) + " =====\n$ fake-launch\n")
            log.write_text(header + self.logs.get(node_id, ""), encoding="utf-8")
            self._default_artifacts(payload)
        self.launched.append(payload)
        self.procs[node_id] = proc
        self.alive.add(proc.pid)
        return proc

    def launches_of(self, node_id):
        return [payload for payload in self.launched if payload["node_id"] == node_id]


def make_controller(env, plan, *, gpus=("0", "1"), **kwargs):
    env.raw_nodes.update({node["id"]: node for node in plan["nodes"]})  # keep dynamically expanded nodes registered
    params = dict(paths="configs/paths.local.json", poll_seconds=10.0, state_interval=60.0, health_interval=45.0,
                  eval_concurrency=1, max_io_retries=2, retry_base_seconds=30.0, hooks=env.hooks,
                  code_commit="test-sha")
    params.update(kwargs)
    controller = Q.QueueController(plan, env.run_root, gpus=gpus, **params)
    controller._test_env = env  # type: ignore[attr-defined]
    return controller


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def state_of(run_root):
    return json.loads((Path(run_root) / "queue_state.json").read_text(encoding="utf-8"))


def quiet(fn, *args, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = fn(*args, **kwargs)
    return code, out.getvalue(), err.getvalue()


# =========================================================================== 1. pure helpers
class PureHelperTests(unittest.TestCase):
    def test_classify_failure_matrix(self):
        c = Q.classify_failure
        self.assertEqual(c(1, "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate"), "oom")
        self.assertEqual(c(1, "Traceback...\nRuntimeError: CUDA out of memory"), "oom")  # OOM wins over Traceback
        self.assertEqual(c(1, "非有限 loss at step 3"), "nonfinite")
        self.assertEqual(c(1, "ValueError: non-finite gradient detected"), "nonfinite")
        self.assertEqual(c(1, "Traceback (most recent call last):\nImportError: no module"), "code_error")
        self.assertEqual(c(1, "SyntaxError: invalid syntax"), "code_error")
        self.assertEqual(c(1, "RuntimeError: shape mismatch\nAssertionError: bad"), "code_error")
        self.assertEqual(c(1, "FileNotFoundError: [Errno 2] No such file or directory: 'x.npy'"), "missing_resource")
        self.assertEqual(c(1, "LocalEntryNotFoundError: missing cache for DINOv2"), "missing_resource")
        self.assertEqual(c(1, "OSError: [Errno 28] No space left on device"), "missing_resource")
        self.assertEqual(c(1, "Traceback (most recent call last):\nOSError: [Errno 104] Connection reset by peer"), "io_transient")
        self.assertEqual(c(1, "IOError: read timed out after 60s"), "io_transient")
        self.assertEqual(c(137, ""), "interrupted")
        self.assertEqual(c(-9, ""), "interrupted")
        self.assertEqual(c(143, "terminated"), "interrupted")
        self.assertEqual(c(1, "KeyboardInterrupt"), "interrupted")
        self.assertEqual(c(1, "Traceback...\nRuntimeError: boom"), "code_error")
        self.assertEqual(c(0, ""), "incomplete")
        self.assertEqual(c(3, "something odd"), "unknown")
        self.assertEqual(c(None, ""), "unknown")

    def test_retarget_command_rewrites_gpu_port_and_env(self):
        train = ["torchrun", "--nnodes=1", "--nproc_per_node=1", "--master_addr=127.0.0.1", "--master_port", "29531",
                 "train.py", "--config", "c.json", "--out", "/r/GSRC-X"]
        env = {"CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "1"}
        argv, out_env = Q.retarget_command(train, env, "0", preferred_gpu="0")
        self.assertEqual(argv, train)
        self.assertEqual(out_env["CUDA_VISIBLE_DEVICES"], "0")
        argv, out_env = Q.retarget_command(train, env, "1", preferred_gpu="0")
        self.assertEqual(argv[argv.index("--master_port") + 1], "29532")
        self.assertEqual(out_env["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(argv[-1], "/r/GSRC-X")
        # eval command carries --gpu and a different port mapping
        ev = ["python", "evaluate.py", "--weight-role", "last", "--out", "/r/GSRC-X/eval", "--gpu", "0", "--head", "fused"]
        argv, out_env = Q.retarget_command(ev, {"CUDA_VISIBLE_DEVICES": "0"}, "1", preferred_gpu="0")
        self.assertEqual(argv[argv.index("--gpu") + 1], "1")
        self.assertEqual(out_env["CUDA_VISIBLE_DEVICES"], "1")
        argv, out_env = Q.retarget_command(train + ["--gpu", "0"], {"CUDA_VISIBLE_DEVICES": "0", "MASTER_PORT": "29531"}, "1", preferred_gpu="0")
        self.assertEqual(out_env["MASTER_PORT"], "29532")
        self.assertEqual(argv[argv.index("--gpu") + 1], "1")
        # CPU-only job never sees a GPU
        argv, out_env = Q.retarget_command(["python", "report.py"], {"CUDA_VISIBLE_DEVICES": "0"}, None, preferred_gpu=None)
        self.assertEqual(out_env["CUDA_VISIBLE_DEVICES"], "")

    def test_plan_hash_stable_and_matrix_sensitive(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = build_plan(Path(tmp) / "rr")
            first = Q.compute_plan_hash(plan)
            self.assertEqual(first, Q.compute_plan_hash(json.loads(json.dumps(plan))))
            other = build_plan(Path(tmp) / "rr", b0="running")
            self.assertEqual(first, Q.compute_plan_hash(other))  # baseline state does not change matrix identity
            changed = build_plan(Path(tmp) / "other")
            self.assertNotEqual(first, Q.compute_plan_hash(changed))
            self.assertEqual(Q.safe_node_id("eval:GSRC-F9-s1:last:tta1:clean"), "eval_GSRC-F9-s1_last_tta1_clean")
            self.assertEqual(Q.parse_gpus("0,1"), ("0", "1"))
            with self.assertRaises(ValueError):
                Q.parse_gpus("0,0")
            with self.assertRaises(ValueError):
                Q.parse_gpus("a")

    def test_train_and_eval_progress_estimates(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = Env(tmp, Path(tmp) / "rr")
            plan = build_plan(Path(tmp) / "rr")
            controller = make_controller(env, plan)
            now = env.clock.t
            run_dir = Path(tmp) / "run"
            (run_dir).mkdir()
            rows = ["epoch,updates,step,samples"] + [f"{e},{e * 10},{e * 10},{e * 48}" for e in (1, 2)]
            (run_dir / "epochs.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
            wjson(run_dir / "status.json", {"status": "running"})
            node = {"node_id": "train:x", "run_dir": str(run_dir), "output_dir": str(run_dir),
                    "started_at": Q.iso(now - 2 * 3600), "kind": "train"}
            progress = controller._train_progress(node, now)
            self.assertEqual(progress["epoch"], 2)
            self.assertEqual(progress["step"], 20)
            self.assertAlmostEqual(progress["elapsed_hours"], 2.0, places=2)
            self.assertAlmostEqual(progress["throughput_epochs_per_hour"], 1.0, places=3)
            self.assertAlmostEqual(progress["eta_hours"], 48.0, places=2)
            self.assertEqual(progress["stage"], "training")
            self.assertEqual(progress["blocks"], None)
            # recent window: 1 -> 3 epochs in 30 minutes = 4 epochs/h -> 47/4 = 11.75 h
            rows = ["epoch,updates,step,samples"] + [f"{e},{e * 10},{e * 10},{e * 48}" for e in (1, 2, 3)]
            (run_dir / "epochs.csv").write_text(chr(10).join(rows) + chr(10), encoding="utf-8")
            history = [(now - 1800, 1), (now, 3)]
            controller.progress_history["train:y"] = history
            node2 = dict(node, node_id="train:y")
            progress = controller._train_progress(node2, now)
            self.assertAlmostEqual(progress["throughput_epochs_per_hour"], 4.0, places=3)
            self.assertAlmostEqual(progress["eta_hours"], 47 / 4.0, places=2)
            # eval progress from evaluator status.json (blocks_committed/frames_completed)
            fused = Path(tmp) / "eval" / "last" / "tta1" / "clean" / "fused"
            wjson(fused / "status.json", {"status": "running", "frames": 6019, "frames_completed": 120,
                                          "blocks_committed": 3, "blocks_total": 150, "updated_at": "x"})
            eval_node = {"node_id": "eval:x", "output_dir": str(fused), "kind": "eval",
                         "out_root": str(Path(tmp) / "eval")}
            progress = controller._eval_progress(eval_node, now)
            self.assertEqual(progress["frame"], 120)
            self.assertEqual(progress["blocks"], [3, 150])
            self.assertEqual(progress["frames_total"], 6019)
            self.assertIn("eta_hours", progress)

    def test_nvidia_smi_probe_parsing_and_failure(self):
        class Result:
            def __init__(self, stdout, rc=0):
                self.stdout, self.stderr, self.returncode = stdout, "", rc

        def fake_run(argv, **kwargs):
            if "--query-gpu=index,utilization.gpu,power.draw,memory.used,memory.total" in argv:
                return Result("0, 12, 300.5, 1000, 80000\n1, 0, 70.2, [N/A], 80000\n")
            gpu = argv[argv.index("-i") + 1]
            return Result("12345\n" if gpu == "0" else "")

        with patch.object(Q.subprocess, "run", side_effect=fake_run):
            info = Q.nvidia_smi_probe(("0", "1"))
        self.assertTrue(info["0"]["ok"])
        self.assertEqual(info["0"]["compute_pids"], [12345])
        self.assertEqual(info["1"]["compute_pids"], [])
        self.assertIsNone(info["1"]["memory_used_mb"])
        self.assertEqual(info["0"]["utilization_gpu"], 12.0)
        with patch.object(Q.subprocess, "run", side_effect=FileNotFoundError("nvidia-smi")):
            info = Q.nvidia_smi_probe(("0",))
        self.assertFalse(info["0"]["ok"])
        self.assertIn("unavailable", info["0"]["error"])


# =========================================================================== 2. completion verification
class VerificationTests(unittest.TestCase):
    def _train_node(self, tmp):
        run_dir = Path(tmp) / "GSRC-F9-s1"
        write_training_artifacts(run_dir, "GSRC-F9-s1", "proto-F9")
        return {"node_id": "train:GSRC-F9-s1", "run_id": "GSRC-F9-s1", "kind": "train", "run_dir": str(run_dir),
                "output_dir": str(run_dir), "protocol_hash": "proto-F9", "weights": {
                    "best": str(run_dir / "model" / "model_best.pth"), "last": str(run_dir / "model" / "model_last.pth")}}

    def test_training_completion_verified_and_tamper_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            node = self._train_node(tmp)
            run_dir = Path(node["run_dir"])
            result = Q.verify_training_run(node, weight_hasher=fake_weight_hash)
            self.assertTrue(result["ok"], result["problems"])
            self.assertEqual(result["receipt"]["completed_epochs"], 50)
            self.assertEqual(result["receipt"]["epochs_rows"], 50)
            self.assertEqual(result["receipt"]["scene_epochs"], 50)
            self.assertEqual(result["receipt"]["weight_hashes"]["best"], "hash-model_best.pth")
            # completion.json status/full_protocol/epochs/run_id/protocol_hash
            for key, value in (("status", "failed"), ("full_protocol", False), ("completed_epochs", 49),
                               ("run_id", "GSRC-OTHER"), ("protocol_hash", "other")):
                completion = json.loads((run_dir / "completion.json").read_text(encoding="utf-8"))
                original = completion[key]
                completion[key] = value
                wjson(run_dir / "completion.json", completion)
                self.assertFalse(Q.verify_training_run(node, weight_hasher=fake_weight_hash)["ok"], key)
                completion[key] = original
                wjson(run_dir / "completion.json", completion)
            # wrong weight hash
            before = (run_dir / "model" / "model_best.pth").read_bytes()
            (run_dir / "model" / "model_best.pth").write_bytes(b"tampered")
            result = Q.verify_training_run(node, weight_hasher=lambda path: "hash-" + Path(path).name if Path(path).name != "model_best.pth" else "other")
            self.assertFalse(result["ok"])
            self.assertTrue(any("weight hash" in item for item in result["problems"]))
            (run_dir / "model" / "model_best.pth").write_bytes(before)
            # missing last weight
            (run_dir / "model" / "model_last.pth").unlink()
            self.assertFalse(Q.verify_training_run(node, weight_hasher=fake_weight_hash)["ok"])
            (run_dir / "model" / "model_last.pth").write_bytes(b"weights-last")
            # epochs.csv missing row
            lines = (run_dir / "epochs.csv").read_text(encoding="utf-8").splitlines()
            (run_dir / "epochs.csv").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
            result = Q.verify_training_run(node, weight_hasher=fake_weight_hash)
            self.assertFalse(result["ok"])
            self.assertTrue(any("epochs.csv" in item for item in result["problems"]))
            (run_dir / "epochs.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
            # scene_confusion missing one epoch matrix
            keys = {f"epoch_{e:02d}_clean": np.zeros((1, 16), dtype=np.int64) for e in range(1, 50)}
            np.savez(run_dir / "scene_confusion.npz", **keys)
            result = Q.verify_training_run(node, weight_hasher=fake_weight_hash)
            self.assertFalse(result["ok"])
            self.assertTrue(any("scene_confusion" in item for item in result["problems"]))
            # missing completion.json
            (run_dir / "completion.json").unlink()
            self.assertFalse(Q.verify_training_run(node, weight_hasher=fake_weight_hash)["ok"])

    def _eval_node(self, tmp, *, kind="eval", weight_run_id="GSRC-F9-s1", protocol_hash="proto-F9",
                   weight_hash="hash-model_last.pth", allow_subset=False):
        run_dir = Path(tmp) / "GSRC-F9-s1"
        fused = run_dir / "eval" / "last" / "tta1" / "clean" / "fused"
        write_eval_artifacts(fused, weight_run_id=weight_run_id, role="last", condition="clean",
                             protocol_hash=protocol_hash, weight_hash=weight_hash)
        return {"node_id": "eval:GSRC-F9-s1:last:tta1:clean", "run_id": "GSRC-F9-s1", "kind": kind,
                "weight_run_id": weight_run_id, "role": "last", "tta": 1, "condition": "clean", "head": "fused",
                "heads": list(Q.HEADS), "output_dir": str(fused), "out_root": str(run_dir / "eval"),
                "protocol_hash": protocol_hash, "weight_hash": weight_hash, "allow_subset": allow_subset}

    def test_eval_three_head_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            node = self._eval_node(tmp)
            result = Q.verify_eval_run(node)
            self.assertTrue(result["ok"], result["problems"])
            self.assertEqual(result["receipt"]["frames"], 6019)
            self.assertEqual(result["receipt"]["head"], "fused")
            self.assertEqual(set(result["receipt"]["heads_detail"]), set(Q.HEADS))
            self.assertEqual(result["receipt"]["source"], "gsrc")
            fused = Path(node["output_dir"])
            # missing one head summary -> not completed
            (fused.parent / "closed_vision" / "summary.json").unlink()
            result = Q.verify_eval_run(node)
            self.assertFalse(result["ok"])
            self.assertTrue(any("closed_vision" in item for item in result["problems"]))
            write_eval_artifacts(fused, weight_run_id="GSRC-F9-s1", role="last", condition="clean",
                                 protocol_hash="proto-F9", weight_hash="hash-model_last.pth")
            # a head still running
            wjson(fused.parent / "point_head" / "status.json", {"status": "running", "head": "point_head", "role": "last",
                                                               "tta": 1, "condition": "clean"})
            self.assertFalse(Q.verify_eval_run(node)["ok"])
            write_eval_artifacts(fused, weight_run_id="GSRC-F9-s1", role="last", condition="clean",
                                 protocol_hash="proto-F9", weight_hash="hash-model_last.pth")
            # summary v3_weight mismatches: wrong weight hash / role / tta / run_id / protocol_hash
            for key, value in (("weight_hash", "other"), ("role", "best"), ("tta", 10), ("run_id", "E02_x"),
                               ("protocol_hash", "other")):
                summary_path = fused / "summary.json"
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                original = summary["v3_weight"][key]
                summary["v3_weight"][key] = value
                wjson(summary_path, summary)
                result = Q.verify_eval_run(node)
                self.assertFalse(result["ok"], key)
                summary["v3_weight"][key] = original
                wjson(summary_path, summary)
            self.assertTrue(Q.verify_eval_run(node)["ok"])
            # frames != 6019 unless allow_subset
            summary_path = fused / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["frames"] = 128
            wjson(summary_path, summary)
            self.assertFalse(Q.verify_eval_run(node)["ok"])
            self.assertTrue(Q.verify_eval_run(node, allow_subset=True)["ok"])
            subset_node = dict(node, allow_subset=True)
            self.assertTrue(Q.verify_eval_run(subset_node)["ok"])
            # identity marker mismatch
            summary["frames"] = 6019
            wjson(summary_path, summary)
            wjson(fused / ".v3_eval_identity.json", {"identity": {"run_id": "other", "role": "last", "tta": 1}})
            self.assertFalse(Q.verify_eval_run(node)["ok"])

    def test_reused_e02_receipt_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_root = Path(tmp) / "rr"
            e02 = make_e02_receipts(run_root)
            fused = e02 / "eval" / "last" / "tta1" / "yaw_p3" / "fused"
            node = {"node_id": "reuse:GSRC-B0-s1:last:tta1:yaw_p3", "run_id": "GSRC-B0-s1", "kind": "reuse_receipt",
                    "source_run_id": E02_RUN_ID, "weight_run_id": E02_RUN_ID, "role": "last", "tta": 1,
                    "condition": "yaw_p3", "head": "fused", "heads": list(Q.HEADS), "receipt_dir": str(fused),
                    "output_dir": str(run_root / "GSRC-B0-s1" / "eval" / "last" / "tta1" / "yaw_p3" / "fused"),
                    "protocol_hash": E02_PROTO, "weight_hash": E02_HASHES["last"],
                    "receipt_paths": {head: {"summary": str(fused / "summary.json") if head == "fused" else str(fused.parent / head / "summary.json"),
                                             "status": str(fused / "status.json") if head == "fused" else str(fused.parent / head / "status.json")}
                                      for head in Q.HEADS}}
            result = Q.verify_eval_run(node)
            self.assertTrue(result["ok"], result["problems"])
            self.assertEqual(result["receipt"]["source"], "e02_reused")
            self.assertEqual(result["receipt"]["weight_run_id"], E02_RUN_ID)
            self.assertEqual(result["receipt"]["reused_from"], str(fused))
            self.assertEqual(result["receipt"]["eval_key"], "GSRC-B0-s1|last|tta1|yaw_p3|fused")
            bad = dict(node, weight_hash="wrong")
            self.assertFalse(Q.verify_eval_run(bad)["ok"])

    def test_counterfactual_and_skip_vision_flags_never_accepted_as_formal(self):
        with tempfile.TemporaryDirectory() as tmp:
            node = self._eval_node(tmp)
            fused = Path(node["output_dir"])
            self.assertTrue(Q.verify_eval_run(node)["ok"])

            def rewrite(weight_run_id="GSRC-F9-s1", **flags):
                write_eval_artifacts(fused, weight_run_id=weight_run_id, role="last", condition="clean",
                                     protocol_hash="proto-F9", weight_hash="hash-model_last.pth", **flags)

            # old forced-lambda-zero ablation left in the formal directory: rejected
            rewrite(forced_lambda_zero=True)
            result = Q.verify_eval_run(node)
            self.assertFalse(result["ok"])
            self.assertTrue(any("forced_lambda_zero" in item for item in result["problems"]), result["problems"])
            # skip-vision output in the formal directory: rejected
            rewrite(skipped_vision=True)
            result = Q.verify_eval_run(node)
            self.assertFalse(result["ok"])
            self.assertTrue(any("skipped_vision" in item for item in result["problems"]), result["problems"])
            # a formal node asking for counterfactual switches is itself invalid, even with matching artifacts
            rewrite(forced_lambda_zero=True)
            self.assertFalse(Q.verify_eval_run(dict(node, forced_lambda_zero=True))["ok"])
            # missing frames are rejected without allow_subset
            rewrite(frames=6018)
            result = Q.verify_eval_run(node)
            self.assertFalse(result["ok"])
            self.assertTrue(any("frames" in item for item in result["problems"]), result["problems"])
            # old artifact for a different weight run id cannot be accepted for this run
            rewrite(weight_run_id=E02_RUN_ID)
            result = Q.verify_eval_run(node)
            self.assertFalse(result["ok"])
            self.assertTrue(any("v3_weight.run_id" in item for item in result["problems"]), result["problems"])
            # one head carrying a stale flag is enough to reject the whole logical eval
            rewrite()
            head_summary = fused.parent / "closed_vision" / "summary.json"
            payload = json.loads(head_summary.read_text(encoding="utf-8"))
            payload["forced_lambda_zero"] = True
            wjson(head_summary, payload)
            result = Q.verify_eval_run(node)
            self.assertFalse(result["ok"])
            self.assertTrue(any("closed_vision" in item and "forced_lambda_zero" in item
                                for item in result["problems"]), result["problems"])


# =========================================================================== 3. scheduling / locks / adoption
class SchedulingTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.rr = self.tmp / "rr"

    def tearDown(self):
        self._tmp.cleanup()

    def test_two_card_independent_scheduling_max_one_per_card_and_ports(self):
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-F9-s1", "GSRC-D5-s1", "GSRC-B0-s2", "GSRC-F9-s2"),
                          eval_filter=lambda run, role, cond: role == "last" and cond == "clean")
        controller = make_controller(env, plan)
        code = controller.run()
        self.assertEqual(code, 0)
        state = state_of(self.rr)
        self.assertEqual(state["schema"], "gsrc_queue_state_v1")
        self.assertEqual(state["controller"]["status"], "completed")
        self.assertEqual(state["plan_hash"], controller.plan_hash)
        # training: 4 runs, strictly max 2 at once, at most one per physical card, preferred GPU + port
        train_launches = [p for p in env.launched if p["node_id"].startswith("train:")]
        self.assertEqual(len(train_launches), 4)
        self.assertEqual({p["node_id"] for p in train_launches},
                         {"train:GSRC-F9-s1", "train:GSRC-D5-s1", "train:GSRC-B0-s2", "train:GSRC-F9-s2"})
        for payload in train_launches:
            gpu = payload["gpu"]
            self.assertEqual(payload["env"]["CUDA_VISIBLE_DEVICES"], gpu)
            argv = payload["argv"]
            self.assertEqual(str(argv[argv.index("--master_port") + 1]), str(P.PORT_BY_GPU[gpu]))
            self.assertEqual(payload["env"]["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        # preferred mapping: F9-s1->GPU1(29532), D5-s1->GPU0(29531), B0-s2->GPU1, F9-s2->GPU0
        by_node = {p["node_id"]: p for p in train_launches}
        self.assertEqual((by_node["train:GSRC-F9-s1"]["gpu"], by_node["train:GSRC-F9-s1"]["argv"][by_node["train:GSRC-F9-s1"]["argv"].index("--master_port") + 1]), ("1", "29532"))
        self.assertEqual((by_node["train:GSRC-D5-s1"]["gpu"], by_node["train:GSRC-D5-s1"]["argv"][by_node["train:GSRC-D5-s1"]["argv"].index("--master_port") + 1]), ("0", "29531"))
        self.assertEqual(env.held, set())  # all project locks released at the end
        # eval commands keep all three heads in one logical command, preferred GPU, --gpu flag consistent
        eval_launches = [p for p in env.launched if p["node_id"].startswith("eval:")]
        self.assertEqual(len(eval_launches), 4)
        for payload in eval_launches:
            argv = payload["argv"]
            gpu = payload["gpu"]
            self.assertEqual(payload["env"]["CUDA_VISIBLE_DEVICES"], gpu)
            self.assertEqual(argv[argv.index("--gpu") + 1], gpu)
            self.assertEqual(argv[argv.index("--head") + 1], "fused")
            self.assertEqual(argv[argv.index("--tta") + 1], "1")
        state = state_of(self.rr)
        for node in state["nodes"].values():
            self.assertIn(node["status"], ("completed", "pending"))
            if node["kind"] in ("train", "eval"):
                self.assertEqual(node["status"], "completed")
                self.assertTrue(Path(node["receipt_path"]).is_file())
                self.assertIsNone(node["failure_kind"])
                self.assertIsNotNone(node["pid"])
                self.assertIsNotNone(node["started_at"])
                self.assertIsNotNone(node["ended_at"])
        # event stream / summary / health / logs / receipts
        events = read_jsonl(self.rr / "queue_events.jsonl")
        kinds = [event["event"] for event in events]
        for expected in ("controller_started", "started", "completed", "heartbeat", "controller_finished"):
            self.assertIn(expected, kinds)
        self.assertEqual(sum(1 for k in kinds if k == "controller_finished"), 1)
        health = read_jsonl(self.rr / "queue_health.jsonl")
        self.assertGreaterEqual(len(health), 1)
        self.assertIn("0", health[-1]["gpus"])
        self.assertIn("system", health[-1])
        with open(self.rr / "queue_summary.csv", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), len(state["nodes"]))
        self.assertEqual({row["status"] for row in rows}, {"completed"})
        for payload in env.launched:
            self.assertTrue(Path(payload["log_path"]).is_file())
            self.assertTrue(Path(payload["log_path"]).read_text(encoding="utf-8").startswith("\n===== gsrc queue launch"))
        for receipt in (self.rr / "receipts").glob("*.json"):
            data = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(data["schema"], "gsrc_node_receipt_v1")
            self.assertTrue(data["verified"])
        self.assertEqual(list(self.rr.glob("*.tmp")), [])
        self.assertEqual(list(self.rr.glob(".*.tmp")), [])

    def test_busy_card_waits_only_for_that_card_compute_or_project_lock(self):
        # (a) compute process on GPU0 -> preferred-GPU0 job waits; GPU1 job runs; then retargets to GPU1 when free
        env = Env(self.tmp, self.rr)
        env.gpu_busy_pids["0"] = [99999]
        plan = build_plan(self.rr, runs=("GSRC-D5-s1",), eval_filter=lambda *a: False)  # D5-s1 preferred GPU0
        controller = make_controller(env, plan)
        controller.poll_seconds = 5.0
        self.assertEqual(controller.run(), 0)
        launches = env.launches_of("train:GSRC-D5-s1")
        self.assertEqual(len(launches), 1)
        self.assertEqual(launches[0]["gpu"], "1")  # GPU0 busy -> scheduled on the free authorized card, never waits forever
        argv = launches[0]["argv"]
        self.assertEqual(argv[argv.index("--master_port") + 1], "29532")
        self.assertEqual(launches[0]["env"]["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(state_of(self.rr)["nodes"]["train:GSRC-D5-s1"]["gpu_preferred"], "0")
        self.assertEqual(state_of(self.rr)["nodes"]["train:GSRC-D5-s1"]["gpu"], "1")

        # (b) project per-GPU lock held on GPU0 (stage1 diagnostics), no compute PID -> GPU0 busy, GPU1 free
        rr2 = self.tmp / "rr2"
        env = Env(self.tmp, rr2)
        env.lock_busy = {"0"}
        plan = build_plan(rr2, runs=("GSRC-F9-s1", "GSRC-D5-s1"), eval_filter=lambda *a: False)
        env.raw_nodes = {n["id"]: n for n in plan["nodes"]}
        observations = {}

        def on_sleep(e):
            if "snap" not in observations and e.launched:
                state = state_of(rr2)
                observations["snap"] = {nid: node["status"] for nid, node in state["nodes"].items()}
                e.lock_busy = set()  # release the external project lock -> GPU0 becomes free

        env.on_sleep = on_sleep
        controller = make_controller(env, plan)
        controller.poll_seconds = 5.0
        self.assertEqual(controller.run(), 0)
        self.assertEqual(observations["snap"]["train:GSRC-F9-s1"], "running")  # GPU1 job was launched while GPU0 was locked
        self.assertEqual(observations["snap"]["train:GSRC-D5-s1"], "pending")    # GPU0-preferred job waited only for GPU0
        launches = {p["node_id"]: p for p in env.launched}
        self.assertEqual(launches["train:GSRC-F9-s1"]["gpu"], "1")
        self.assertEqual(launches["train:GSRC-D5-s1"]["gpu"], "0")
        self.assertEqual(launches["train:GSRC-D5-s1"]["argv"][launches["train:GSRC-D5-s1"]["argv"].index("--master_port") + 1], "29531")
        self.assertEqual(env.held, set())

    def test_both_cards_busy_keeps_queue_alive_then_launches(self):
        env = Env(self.tmp, self.rr)
        env.gpu_busy_pids = {"0": [111], "1": [222]}
        plan = build_plan(self.rr, runs=("GSRC-F9-s1", "GSRC-D5-s1"), eval_filter=lambda *a: False)
        env.raw_nodes = {n["id"]: n for n in plan["nodes"]}
        polls = {"n": 0}

        def on_sleep(e):
            polls["n"] += 1
            if polls["n"] == 6:
                e.gpu_busy_pids = {}  # other users finished; nothing was stopped by the queue

        env.on_sleep = on_sleep
        controller = make_controller(env, plan)
        controller.poll_seconds = 5.0
        self.assertEqual(controller.run(), 0)
        events = read_jsonl(self.rr / "queue_events.jsonl")
        starts = [event for event in events if event["event"] == "started"]
        self.assertEqual(len(starts), 2)
        # no launch happened before the cards were free (clock: first 6 sleeps * 5s)
        self.assertGreaterEqual(polls["n"], 6)
        self.assertEqual({p["gpu"] for p in env.launched}, {"0", "1"})
        self.assertEqual(state_of(self.rr)["controller"]["status"], "completed")

    def test_controller_lock_prevents_duplicate_controller(self):
        self.rr.mkdir(parents=True, exist_ok=True)
        stream, held = Q._acquire_controller_lock(self.rr)
        self.assertFalse(held)
        self.assertIsNotNone(stream)
        try:
            second, held2 = Q._acquire_controller_lock(self.rr)
            self.assertTrue(held2)
            self.assertIsNone(second)
            # cmd_run refuses to start a duplicate while the lock is held
            args = Q.build_parser().parse_args(["run", "--run-root", str(self.rr), "--paths", "configs/paths.local.json", "--test-mode"])
            with patch.object(Q, "_controller_from_args", side_effect=AssertionError("must not construct a controller")):
                code, out, err = quiet(Q.cmd_run, args)
            self.assertEqual(code, 1)
            self.assertIn("another GSRC queue controller", err)
        finally:
            stream.close()
        third, held3 = Q._acquire_controller_lock(self.rr)
        self.assertFalse(held3)
        third.close()

    def test_adopt_live_pid_on_restart_then_resume_dead_child_with_resume_flag(self):
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-F9-s1",), eval_filter=lambda *a: False)
        env.raw_nodes = {n["id"]: n for n in plan["nodes"]}
        node_id = "train:GSRC-F9-s1"
        env.manual = {node_id}
        env.stop_after_sleeps = 2
        controller = make_controller(env, plan)
        first = controller.run()
        self.assertEqual(first, 130)  # interrupted controller: children are left running
        state = state_of(self.rr)
        node = state["nodes"][node_id]
        self.assertEqual(node["status"], "running")
        pid = node["pid"]
        self.assertIn(pid, env.alive)
        self.assertEqual(node["start_token"], f"tok-{pid}")
        self.assertEqual(state["controller"]["status"], "stopped")
        self.assertEqual(len(env.launched), 1)
        self.assertEqual(env.held, {"1"})  # lock released by the dying controller process? (fake lock still held in env)
        env.held.clear()  # simulate OS releasing the flock when the first controller process died

        # restart #1: child is alive -> adopt, never relaunch
        env.stop_after_sleeps = 2
        env.sleep_count = 0
        controller2 = make_controller(env, plan)
        second = controller2.run()
        self.assertEqual(second, 130)
        self.assertEqual(len(env.launched), 1, "live adopted child must not be relaunched")
        state = state_of(self.rr)
        self.assertTrue(state["nodes"][node_id]["adopted"])
        self.assertEqual(state["nodes"][node_id]["pid"], pid)
        self.assertEqual(state["nodes"][node_id]["status"], "running")
        events = read_jsonl(self.rr / "queue_events.jsonl")
        self.assertTrue(any(event["event"] == "adopted" and event.get("pid") == pid for event in events))

        # restart #2: child died without finishing; model_resume.pth exists -> interrupted -> pending with --resume
        env.alive.discard(pid)
        run_dir = self.rr / "GSRC-F9-s1"
        (run_dir / "model").mkdir(parents=True, exist_ok=True)
        (run_dir / "model" / "model_resume.pth").write_bytes(b"resume")
        (run_dir / "epochs.csv").write_text("epoch,updates\n1,10\n", encoding="utf-8")
        env.stop_after_sleeps = None
        env.sleep_count = 0
        env.manual.discard(node_id)  # the relaunched process is allowed to finish (default auto-artifacts)
        controller3 = make_controller(env, plan)
        third = controller3.run()
        self.assertEqual(third, 0)
        launches = env.launches_of(node_id)
        self.assertEqual(len(launches), 2, "dead resumable child is relaunched exactly once")
        self.assertEqual(launches[1]["argv"][-1], "--resume")
        self.assertNotEqual(launches[1]["argv"], launches[0]["argv"])
        state = state_of(self.rr)
        node = state["nodes"][node_id]
        self.assertEqual(node["status"], "completed")
        self.assertTrue(node["resumed"])
        self.assertEqual(node["failure_kind"], None)
        kinds = [event["event"] for event in read_jsonl(self.rr / "queue_events.jsonl")]
        for expected in ("reconcile_dead", "interrupted", "requeued_resume", "started", "completed"):
            self.assertIn(expected, kinds)
        self.assertEqual(env.held, set())

    def test_adopted_child_finishing_after_dead_marker_is_verified(self):
        # An adopted live child that finishes while the controller is gone is verified from artifacts (no exit code).
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-F9-s1",), eval_filter=lambda *a: False)
        node_id = "train:GSRC-F9-s1"
        env.raw_nodes = {n["id"]: n for n in plan["nodes"]}
        env.manual = {node_id}
        env.stop_after_sleeps = 1
        controller = make_controller(env, plan)
        self.assertEqual(controller.run(), 130)
        node = state_of(self.rr)["nodes"][node_id]
        pid = node["pid"]
        self.assertIn(pid, env.alive)
        # child finishes and writes full artifacts while the controller is gone
        write_training_artifacts(self.rr / "GSRC-F9-s1", "GSRC-F9-s1", node["protocol_hash"])
        env.alive.discard(pid)
        env.stop_after_sleeps = None
        env.sleep_count = 0
        controller2 = make_controller(env, plan)
        self.assertEqual(controller2.run(), 0)
        self.assertEqual(len(env.launches_of(node_id)), 1, "completed adopted child is not relaunched")
        final = state_of(self.rr)["nodes"][node_id]
        self.assertEqual(final["status"], "completed")
        self.assertIsNone(final["exit_code"])
        self.assertTrue(Path(final["receipt_path"]).is_file())


# =========================================================================== 4. failure handling
class FailureTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.rr = self.tmp / "rr"

    def tearDown(self):
        self._tmp.cleanup()

    def test_exit_zero_but_incomplete_receipt_is_not_completed(self):
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-F9-s1",), eval_filter=lambda *a: False)
        env.auto_artifacts = False
        controller = make_controller(env, plan)
        self.assertEqual(controller.run(), 1)
        node = state_of(self.rr)["nodes"]["train:GSRC-F9-s1"]
        self.assertEqual(node["status"], "failed")
        self.assertEqual(node["exit_code"], 0)
        self.assertEqual(node["failure_kind"], "incomplete")
        self.assertIn("no verified completion receipt", node["failure_reason"])
        self.assertFalse(Path(node["receipt_path"]).exists())
        self.assertEqual(node["retry_count"], 0)  # never auto-retried
        self.assertEqual(len(env.launched), 1)
        self.assertEqual(state_of(self.rr)["controller"]["status"], "incomplete")

    def test_repair_needed_and_claimed_completion_with_bad_artifacts(self):
        # completion.json status=repair_needed -> repair_needed
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-F9-s1",), eval_filter=lambda *a: False)
        node_id = "train:GSRC-F9-s1"
        env.raw_nodes = {n["id"]: n for n in plan["nodes"]}

        def repair_behavior(env_, payload, proc):
            run_dir = self.rr / "GSRC-F9-s1"
            wjson(run_dir / "completion.json", {"status": "repair_needed", "problems": ["missing epoch 7"]})
            wjson(run_dir / "model" / "model_resume.pth", {"not": "real"})
        env.behaviors[node_id] = repair_behavior
        code = make_controller(env, plan).run()
        self.assertEqual(code, 1)
        node = state_of(self.rr)["nodes"][node_id]
        self.assertEqual(node["status"], "repair_needed")
        self.assertEqual(node["exit_code"], 0)
        self.assertEqual(len(env.launched), 1)

        # completion claims completed but weight hash / epochs are wrong -> repair_needed verification_failed
        rr2 = self.tmp / "rr2"
        env2 = Env(self.tmp, rr2)
        plan2 = build_plan(rr2, runs=("GSRC-F9-s1",), eval_filter=lambda *a: False)
        node_id2 = "train:GSRC-F9-s1"
        env2.raw_nodes = {n["id"]: n for n in plan2["nodes"]}

        def bad_behavior(env_, payload, proc):
            write_training_artifacts(rr2 / "GSRC-F9-s1", "GSRC-F9-s1", "proto-GSRC-F9-s1", hashes={"best": "wrong-b", "last": "wrong-l"})
        env2.behaviors[node_id2] = bad_behavior
        self.assertEqual(make_controller(env2, plan2).run(), 1)
        node2 = state_of(rr2)["nodes"][node_id2]
        self.assertEqual(node2["status"], "repair_needed")
        self.assertEqual(node2["exit_code"], 0)
        self.assertEqual(node2["failure_kind"], "verification_failed")
        self.assertFalse(Path(node2["receipt_path"]).exists())

    def test_failure_isolation_dependent_blocked_independent_continues(self):
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-F9-s1", "GSRC-D5-s1"),
                          eval_filter=lambda run, role, cond: role == "last" and cond == "clean")
        env.raw_nodes = {n["id"]: n for n in plan["nodes"]}

        def oom(env_, payload, proc):
            Path(payload["log_path"]).write_text(
                "Traceback (most recent call last):\n  ...\nRuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB\n", encoding="utf-8")
            env_.exit_codes[payload["node_id"]] = 1
            env_.alive.discard(proc.pid)
        env.behaviors["train:GSRC-F9-s1"] = oom
        controller = make_controller(env, plan)
        code = controller.run()
        self.assertEqual(code, 1)
        state = state_of(self.rr)
        nodes = state["nodes"]
        self.assertEqual(nodes["train:GSRC-F9-s1"]["status"], "failed")
        self.assertEqual(nodes["train:GSRC-F9-s1"]["failure_kind"], "oom")
        self.assertEqual(nodes["train:GSRC-F9-s1"]["retry_count"], 0)
        self.assertEqual(nodes["eval:GSRC-F9-s1:last:tta1:clean"]["status"], "blocked")
        self.assertEqual(nodes["eval:GSRC-F9-s1:last:tta1:clean"]["failure_kind"], "dependency_failed")
        self.assertIn("train:GSRC-F9-s1", nodes["eval:GSRC-F9-s1:last:tta1:clean"]["failure_reason"])
        # independent run completed train + eval
        self.assertEqual(nodes["train:GSRC-D5-s1"]["status"], "completed")
        self.assertEqual(nodes["eval:GSRC-D5-s1:last:tta1:clean"]["status"], "completed")
        launched_ids = [p["node_id"] for p in env.launched]
        self.assertNotIn("eval:GSRC-F9-s1:last:tta1:clean", launched_ids)
        self.assertEqual(sorted(launched_ids), ["eval:GSRC-D5-s1:last:tta1:clean", "train:GSRC-D5-s1", "train:GSRC-F9-s1"])
        self.assertEqual(state["controller"]["status"], "incomplete")
        # alert + notification payload (env GSRC_NOTIFY_COMMAND path tested separately)
        alerts = read_jsonl(self.rr / "alerts.jsonl")
        self.assertTrue(any(alert["node_id"] == "train:GSRC-F9-s1" and alert["failure_kind"] == "oom" for alert in alerts))
        self.assertTrue(any(alert.get("event") == "queue_incomplete" for alert in alerts))

    def test_notify_command_invoked_with_json_payload_on_failure(self):
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-F9-s1",), eval_filter=lambda *a: False)
        node_id = "train:GSRC-F9-s1"

        def nonfinite(env_, payload, proc):
            Path(payload["log_path"]).write_text("check_finite_loss: 非有限 loss at epoch 3 step 7\n", encoding="utf-8")
            env_.exit_codes[node_id] = 1
            env_.alive.discard(proc.pid)
        env.behaviors[node_id] = nonfinite
        with patch.dict(os.environ, {"GSRC_NOTIFY_COMMAND": "notify-script --severity page"}):
            controller = make_controller(env, plan)
        self.assertEqual(controller.notify_command, "notify-script --severity page")
        self.assertEqual(controller.run(), 1)
        self.assertGreaterEqual(len(env.notifications), 1)
        command, payload = env.notifications[0]
        self.assertEqual(command, "notify-script --severity page")
        self.assertEqual(payload["schema"], Q.ALERT_SCHEMA)
        self.assertEqual(payload["node_id"], node_id)
        self.assertEqual(payload["failure_kind"], "nonfinite")
        self.assertEqual(payload["status"], "failed")
        self.assertIn("非有限 loss", payload["log_tail"])
        self.assertEqual(payload["exit_code"], 1)
        self.assertEqual([item[0] for item in env.notifications], ["notify-script --severity page"] * len(env.notifications))
        self.assertEqual(env.notifications[-1][1]["event"], "queue_incomplete")
        alerts = read_jsonl(self.rr / "alerts.jsonl")
        self.assertEqual(alerts[0]["failure_kind"], "nonfinite")
        self.assertEqual(alerts[0]["node_id"], node_id)
        self.assertTrue(any(alert.get("event") == "queue_incomplete" for alert in alerts))
        self.assertEqual(state_of(self.rr)["nodes"][node_id]["status"], "failed")

    def test_default_notify_runs_argv_safely_with_json(self):
        out = self.tmp / "notified.txt"
        script = "import sys, pathlib; pathlib.Path(sys.argv[1]).write_text(sys.argv[2], encoding='utf-8')"
        command = f"{Q.shlex.quote(sys.executable)} -c {Q.shlex.quote(script)} {Q.shlex.quote(str(out))}"
        payload = {"event": "node_failure", "node_id": "x; rm -rf /", "reason": 'quotes " and\nnewline', "value": 1.5}
        result = Q.default_notify(command, payload)
        self.assertTrue(result["ok"], result)
        got = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(got["node_id"], "x; rm -rf /")
        self.assertEqual(got["reason"], 'quotes " and\nnewline')
        self.assertFalse(Q.default_notify("", payload)["ok"])
        self.assertFalse(Q.default_notify("definitely-not-a-real-binary-xyz", payload)["ok"])

    def test_failure_classification_flow_all_kinds(self):
        cases = {
            "oom": ("train:GSRC-F9-s1", "RuntimeError: CUDA out of memory\n", 1, "failed", 1),
            "nonfinite": ("train:GSRC-D5-s1", "loss became non-finite (NaN) at step 4\n", 1, "failed", 1),
            "code_error": ("train:GSRC-B0-s2", "Traceback (most recent call last):\nImportError: No module named x\n", 1, "failed", 1),
            "missing_resource": ("train:GSRC-F9-s2", "FileNotFoundError: [Errno 2] No such file or directory: '/data/x.pkl'\n", 1, "blocked", 1),
        }
        for kind, (node_id, log, rc, expected_status, expected_launches) in cases.items():
            with self.subTest(kind=kind):
                rr = self.tmp / f"rr-{kind}"
                env = Env(self.tmp, rr)
                plan = build_plan(rr, runs=(node_id.split(":", 1)[1],), eval_filter=lambda *a: False)
                env.raw_nodes = {n["id"]: n for n in plan["nodes"]}

                def behavior(env_, payload, proc, _log=log, _rc=rc, _nid=node_id):
                    Path(payload["log_path"]).write_text(_log, encoding="utf-8")
                    env_.exit_codes[_nid] = _rc
                    env_.alive.discard(proc.pid)
                env.behaviors[node_id] = behavior
                code = make_controller(env, plan).run()
                self.assertEqual(code, 1 if expected_status == "failed" else 1)
                node = state_of(rr)["nodes"][node_id]
                self.assertEqual(node["status"], expected_status)
                self.assertEqual(node["failure_kind"], kind)
                self.assertEqual(len(env.launches_of(node_id)), expected_launches)
                self.assertEqual(node["retry_count"], 0, "non-IO failures must not be auto-retried")
                self.assertGreaterEqual(len(read_jsonl(rr / "alerts.jsonl")), 1)

    def test_io_transient_limited_exponential_retry_then_failed(self):
        rr = self.rr
        env = Env(self.tmp, rr)
        plan = build_plan(rr, runs=("GSRC-F9-s1",), eval_filter=lambda *a: False)
        node_id = "train:GSRC-F9-s1"
        env.raw_nodes = {n["id"]: n for n in plan["nodes"]}

        def flaky(env_, payload, proc):
            Path(payload["log_path"]).write_text(
                "Traceback (most recent call last):\nOSError: [Errno 104] Connection reset by peer\n", encoding="utf-8")
            env_.exit_codes[node_id] = 1
            env_.alive.discard(proc.pid)
        env.behaviors[node_id] = flaky
        controller = make_controller(env, plan, max_io_retries=2, retry_base_seconds=30.0, poll_seconds=10.0)
        self.assertEqual(controller.run(), 1)
        launches = env.launches_of(node_id)
        self.assertEqual(len(launches), 3, "initial attempt + 2 IO retries")
        # failure is detected one poll after launch; exponential backoff base 30s: +30s then +60s after detection
        t0 = launches[0]["now"]
        self.assertAlmostEqual(launches[1]["now"] - t0, 10.0 + 30.0, places=6)
        self.assertAlmostEqual(launches[2]["now"] - launches[1]["now"], 10.0 + 60.0, places=6)
        self.assertAlmostEqual(launches[0]["now"], env.clock.t - (env.clock.t - t0), places=6)  # t0 recorded by fake clock
        node = state_of(rr)["nodes"][node_id]
        self.assertEqual(node["status"], "failed")
        self.assertEqual(node["failure_kind"], "io_transient")
        self.assertIn("retries exhausted", node["failure_reason"])
        self.assertEqual(node["retry_count"], 2)
        self.assertEqual(len(node["retry_history"]), 3)
        events = [event["event"] for event in read_jsonl(rr / "queue_events.jsonl")]
        self.assertEqual(events.count("retry_scheduled"), 2)
        alerts = read_jsonl(rr / "alerts.jsonl")
        node_alerts = [alert for alert in alerts if alert.get("event") == "node_failure"]
        self.assertEqual(len(node_alerts), 1)  # scheduled retries do not alert; only the terminal failure does
        self.assertEqual(node_alerts[0]["failure_kind"], "io_transient")
        self.assertEqual(node_alerts[0]["retry_count"], 2)
        self.assertTrue(any(alert.get("event") == "queue_incomplete" for alert in alerts))

    def test_io_transient_success_after_retry_and_resume_when_checkpoint_exists(self):
        rr = self.rr
        env = Env(self.tmp, rr)
        plan = build_plan(rr, runs=("GSRC-F9-s1",), eval_filter=lambda *a: False)
        node_id = "train:GSRC-F9-s1"
        env.raw_nodes = {n["id"]: n for n in plan["nodes"]}
        attempts = {"n": 0}

        def flaky_then_ok(env_, payload, proc):
            attempts["n"] += 1
            if attempts["n"] == 1:
                run_dir = rr / "GSRC-F9-s1"
                (run_dir / "model").mkdir(parents=True, exist_ok=True)
                (run_dir / "model" / "model_resume.pth").write_bytes(b"resume")
                Path(payload["log_path"]).write_text("OSError: [Errno 5] Input/output error\n", encoding="utf-8")
                env_.exit_codes[node_id] = 1
                env_.alive.discard(proc.pid)
            else:
                Path(payload["log_path"]).write_text("ok\n", encoding="utf-8")
                env_.exit_codes[node_id] = 0
                env_.alive.discard(proc.pid)
                write_training_artifacts(rr / "GSRC-F9-s1", "GSRC-F9-s1", "proto-GSRC-F9-s1")
        env.behaviors[node_id] = flaky_then_ok
        controller = make_controller(env, plan, max_io_retries=2, retry_base_seconds=30.0, poll_seconds=10.0)
        self.assertEqual(controller.run(), 0)
        launches = env.launches_of(node_id)
        self.assertEqual(len(launches), 2)
        self.assertNotIn("--resume", launches[0]["argv"])
        self.assertEqual(launches[1]["argv"][-1], "--resume")  # resume checkpoint appeared -> retry resumes
        node = state_of(rr)["nodes"][node_id]
        self.assertEqual(node["status"], "completed")
        self.assertEqual(node["retry_count"], 1)

    def test_existing_dir_without_resume_is_repair_needed_never_fresh(self):
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-F9-s1",), eval_filter=lambda *a: False)
        run_dir = self.rr / "GSRC-F9-s1"
        run_dir.mkdir(parents=True)
        (run_dir / "epochs.csv").write_text("epoch,updates\n1,10\n", encoding="utf-8")  # partial, no resume checkpoint
        controller = make_controller(env, plan, notify_command="notify-me")
        self.assertEqual(controller.run(), 1)
        self.assertEqual(env.launched, [], "must never start fresh over an existing non-empty directory")
        node = state_of(self.rr)["nodes"]["train:GSRC-F9-s1"]
        self.assertEqual(node["status"], "repair_needed")
        self.assertEqual(node["failure_kind"], "existing_output_without_resume")
        self.assertTrue((run_dir / "epochs.csv").is_file())  # artifacts preserved
        self.assertGreaterEqual(len(env.notifications), 1)
        self.assertEqual(env.notifications[0][1]["node_id"], "train:GSRC-F9-s1")
        self.assertEqual(env.notifications[0][1]["failure_kind"], "existing_output_without_resume")

    def test_pending_node_with_resume_checkpoint_is_resumed_and_eval_partial_uses_resume(self):
        rr = self.rr
        env = Env(self.tmp, rr)
        plan = build_plan(rr, runs=("GSRC-F9-s1",), eval_filter=lambda run, role, cond: role == "last" and cond == "clean")
        run_dir = rr / "GSRC-F9-s1"
        (run_dir / "model").mkdir(parents=True)
        (run_dir / "model" / "model_resume.pth").write_bytes(b"resume")
        (run_dir / "epochs.csv").write_text("epoch,updates\n1,10\n", encoding="utf-8")
        fused = run_dir / "eval" / "last" / "tta1" / "clean" / "fused"
        fused.mkdir(parents=True)
        wjson(fused / ".v3_eval_identity.json", {"identity": {"run_id": "GSRC-F9-s1", "role": "last", "tta": 1, "condition": "clean"}})
        controller = make_controller(env, plan)
        self.assertEqual(controller.run(), 0)
        state = state_of(rr)["nodes"]
        self.assertEqual(state["train:GSRC-F9-s1"]["status"], "completed")
        self.assertEqual(state["eval:GSRC-F9-s1:last:tta1:clean"]["status"], "completed")
        train_argv = env.launches_of("train:GSRC-F9-s1")[0]["argv"]
        eval_argv = env.launches_of("eval:GSRC-F9-s1:last:tta1:clean")[0]["argv"]
        self.assertEqual(train_argv[-1], "--resume")
        self.assertEqual(eval_argv[-1], "--resume")
        events = [event["event"] for event in read_jsonl(rr / "queue_events.jsonl")]
        self.assertGreaterEqual(events.count("resume_detected"), 2)


# =========================================================================== 5. baseline reuse / adoption
class BaselineTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.rr = self.tmp / "rr"

    def tearDown(self):
        self._tmp.cleanup()

    def test_reusable_baseline_reuses_e02_receipts_and_schedules_missing_yaw(self):
        env = Env(self.tmp, self.rr)
        e02 = make_e02_receipts(self.rr)
        plan = build_plan(self.rr, runs=("GSRC-B0-s1", "GSRC-F9-s1"), gpus=("0", "1"), b0="reusable",
                          eval_filter=lambda run, role, cond: run == "GSRC-B0-s1" or (role == "last" and cond == "clean"))
        controller = make_controller(env, plan)
        self.assertEqual(controller.run(), 0)
        state = state_of(self.rr)
        nodes = state["nodes"]
        self.assertEqual(state["baseline"]["state"], "reusable")
        # reuse_baseline train node: completed/reused, no launch, receipt exists
        b0 = nodes["train:GSRC-B0-s1"]
        self.assertEqual(b0["status"], "completed")
        self.assertTrue(b0["reused"])
        self.assertEqual(b0["source"], "e02_reused")
        self.assertEqual(b0["reused_from"], str(e02))
        self.assertIsNone(b0["pid"])
        self.assertEqual(b0["exit_code"], None)
        self.assertTrue(Path(b0["receipt_path"]).is_file())
        self.assertEqual(b0["weight_identity"]["run_id"], E02_RUN_ID)
        # reuse_receipt nodes: completed/reused, never launched, receipts written under run_root/receipts
        reuse_nodes = [node for node in nodes.values() if node["kind"] == "reuse_receipt"]
        self.assertEqual(len(reuse_nodes), 14)
        for node in reuse_nodes:
            self.assertEqual(node["status"], "completed")
            self.assertTrue(node["reused"])
            self.assertEqual(node["source"], "e02_reused")
            self.assertEqual(node["reused_from"], node["receipt_dir"])
            self.assertTrue(Path(node["receipt_path"]).is_file())
            receipt = json.loads(Path(node["receipt_path"]).read_text(encoding="utf-8"))
            self.assertEqual(receipt["source"], "e02_reused")
            self.assertEqual(receipt["reused_from"], node["receipt_dir"])
            self.assertEqual(receipt["weight_run_id"], E02_RUN_ID)
            self.assertEqual(receipt["weight_hash"], E02_HASHES[node["role"]])
        launched_ids = [p["node_id"] for p in env.launched]
        self.assertFalse([nid for nid in launched_ids if nid.startswith("reuse:") or nid == "train:GSRC-B0-s1"])
        # the 4 missing yaw conditions run as GSRC evals with E02 config/weights, verified against E02 identity
        yaw_launches = [p for p in env.launched if p["node_id"].startswith("eval:GSRC-B0-s1:")]
        self.assertEqual(sorted(p["node_id"] for p in yaw_launches), sorted([
            "eval:GSRC-B0-s1:last:tta1:yaw_p1", "eval:GSRC-B0-s1:last:tta1:yaw_m1",
            "eval:GSRC-B0-s1:best:tta1:yaw_p1", "eval:GSRC-B0-s1:best:tta1:yaw_m1"]))
        for payload in yaw_launches:
            argv = payload["argv"]
            self.assertIn(str(e02.parent / "configs" / f"{E02_RUN_ID}.json"), argv)
            self.assertIn(str(e02 / "model" / ("model_last.pth" if "last" in payload["node_id"] else "model_best.pth")), argv)
            self.assertNotIn("--resume", argv)
        for node_id in ("eval:GSRC-B0-s1:last:tta1:yaw_p1", "eval:GSRC-B0-s1:best:tta1:yaw_m1"):
            node = nodes[node_id]
            self.assertEqual(node["status"], "completed")
            self.assertEqual(node["weight_run_id"], E02_RUN_ID)
            self.assertEqual(node["protocol_hash"], E02_PROTO)
            self.assertEqual(node["weight_hash"], E02_HASHES[node["role"]])
            self.assertFalse(node["reused"])
            summary = json.loads((Path(node["output_dir"]) / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["v3_weight"]["run_id"], E02_RUN_ID)
            self.assertEqual(summary["v3_weight"]["protocol_hash"], E02_PROTO)
        # other run unaffected
        self.assertEqual(nodes["train:GSRC-F9-s1"]["status"], "completed")
        self.assertEqual(nodes["eval:GSRC-F9-s1:last:tta1:clean"]["status"], "completed")
        # export: 124 evals, reused entries point at E02 summaries
        code, out, err = quiet(Q.cmd_export, Q.build_parser().parse_args(["export", "--run-root", str(self.rr)]))
        self.assertEqual(code, 0, err)
        manifest = json.loads((self.rr / "results_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], Q.MANIFEST_SCHEMA)
        self.assertEqual(len(manifest["evals"]), 124)
        by_key = {item["key"]: item for item in manifest["evals"]}
        reused = by_key["GSRC-B0-s1|last|tta1|yaw_p3|fused"]
        self.assertEqual(reused["status"], "reused")
        self.assertEqual(reused["source"], "e02_reused")
        self.assertEqual(reused["summary_path"], str(e02 / "eval" / "last" / "tta1" / "yaw_p3" / "fused" / "summary.json"))
        self.assertTrue(Path(reused["summary_path"]).is_file())
        self.assertEqual(reused["weight_hash"], E02_HASHES["last"])
        self.assertEqual(reused["protocol_hash"], E02_PROTO)
        missing = by_key["GSRC-B0-s1|last|tta1|yaw_p1|fused"]
        self.assertEqual(missing["status"], "completed")
        # missing yaw condition evaluated with E02 config/weights: baseline-sourced, not GSRC-trained weights
        self.assertEqual(missing["source"], "e02_reused")
        self.assertTrue(Path(missing["summary_path"]).is_file())
        self.assertEqual(missing["weight_hash"], E02_HASHES["last"])
        b0_run = next(run for run in manifest["runs"] if run["run_id"] == "GSRC-B0-s1")
        self.assertEqual(b0_run["source"], "e02_reused")
        self.assertEqual(b0_run["status"], "reused")
        self.assertTrue(b0_run["reused"])
        self.assertEqual(b0_run["evidence_run_dir"], str(e02))
        self.assertEqual(b0_run["completion_path"], str(e02 / "completion.json"))
        self.assertEqual(b0_run["weight_hashes"], E02_HASHES)
        self.assertEqual(manifest["counts"]["evals_by_status"].get("reused"), 14)
        self.assertEqual(manifest["counts"]["evals_by_status"].get("completed"), 5)   # 4 B0 yaw + F9 last/clean
        self.assertEqual(manifest["counts"]["evals_by_status"].get("pending"), 105)  # unplanned runs stay pending
        self.assertEqual(manifest["counts"]["evals_completed"], 19)
        self.assertEqual(manifest["counts"]["evals_reused_e02"], 14)

    def test_external_baseline_running_blocks_only_b0_then_adopts_on_completion(self):
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-B0-s1", "GSRC-F9-s1"), b0="running",
                          eval_filter=lambda run, role, cond: run == "GSRC-F9-s1" and role == "last" and cond == "clean")
        env.probe_state["info"] = baseline_info(self.rr, "running")
        env.expand_nodes = reusable_b0_nodes(self.rr)
        env.raw_nodes.update({node["id"]: node for node in env.expand_nodes})  # fake launcher writes artifacts for adopted nodes
        controller = make_controller(env, plan)

        # first poll(s): B0-s1 blocked external_baseline_running; F9-s1 proceeds while E02 is still running
        def on_sleep(e):
            state = state_of(self.rr)
            if state["nodes"]["train:GSRC-F9-s1"]["status"] == "completed":
                if not e.extra.get("e02_done"):
                    e.extra["e02_done"] = True
                    make_e02_receipts(self.rr)  # external job finishes and writes receipts
                    e.probe_state["info"] = baseline_info(self.rr, "reusable")
        env.on_sleep = on_sleep
        code = controller.run()
        self.assertEqual(code, 0)
        state = state_of(self.rr)
        nodes = state["nodes"]
        self.assertEqual(state["baseline"]["state"], "reusable")
        b0 = nodes["train:GSRC-B0-s1"]
        self.assertEqual(b0["status"], "completed")
        self.assertTrue(b0["reused"])
        self.assertEqual(b0["reused_from"], str(e02_dir_for(self.rr)))
        self.assertEqual(b0["failure_kind"], None)
        # F9-s1 was never blocked by the external E02 job
        self.assertEqual(nodes["train:GSRC-F9-s1"]["status"], "completed")
        # expansion added B0 reuse_receipt nodes + missing yaw evals, never launched reuse nodes
        reuse_nodes = [n for n in nodes.values() if n["kind"] == "reuse_receipt"]
        self.assertEqual(len(reuse_nodes), 14)
        self.assertTrue(all(n["status"] == "completed" and n["reused"] for n in reuse_nodes))
        yaw = [n for n in nodes.values() if n["kind"] == "eval" and n["run_id"] == "GSRC-B0-s1"]
        self.assertEqual(len(yaw), 4)
        self.assertTrue(all(n["status"] == "completed" for n in yaw))
        launched_ids = [p["node_id"] for p in env.launched]
        self.assertEqual(sum(1 for nid in launched_ids if nid.startswith("eval:GSRC-B0-s1:")), 4)
        self.assertFalse([nid for nid in launched_ids if nid.startswith("reuse:") or nid == "train:GSRC-B0-s1"])
        events = [event["event"] for event in read_jsonl(self.rr / "queue_events.jsonl")]
        for expected in ("baseline_blocked", "baseline_expanded", "baseline_adopted"):
            self.assertIn(expected, events)
        # adopt-once: rerunning the controller is idempotent and launches nothing new
        count_before = len(env.launched)
        env.sleep_count = 0
        env.extra["e02_done"] = True
        self.assertEqual(make_controller(env, plan).run(), 0)
        self.assertEqual(len(env.launched), count_before)

    def test_midrun_baseline_expansion_keeps_full_config_and_persists_compact(self):
        """P1: expand_plan must receive the raw reusable info (with config), not the compact summary."""
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-B0-s1", "GSRC-F9-s1"), b0="running",
                          eval_filter=lambda run, role, cond: run == "GSRC-F9-s1" and role == "last" and cond == "clean")
        env.probe_state["info"] = baseline_info(self.rr, "running")
        env.expand_nodes = reusable_b0_nodes(self.rr)
        env.raw_nodes.update({node["id"]: node for node in env.expand_nodes})
        seen = []

        def expand_plan(info):
            seen.append(info)
            self.assertIsInstance(info.get("config"), dict, "expand_plan lost the baseline config dict")
            self.assertEqual(info["config"].get("id"), E02_RUN_ID)
            return {"nodes": env.expand_nodes}

        env.hooks.expand_plan = expand_plan
        controller = make_controller(env, plan)

        def on_sleep(e):
            state = state_of(self.rr)
            if state["nodes"]["train:GSRC-F9-s1"]["status"] == "completed" and not e.extra.get("e02_done"):
                e.extra["e02_done"] = True
                make_e02_receipts(self.rr)
                full = baseline_info(self.rr, "reusable")
                full["config"] = {"id": E02_RUN_ID, "synthetic": True, "sections": {"large": "x" * 1024}}
                e.probe_state["info"] = full

        env.on_sleep = on_sleep
        self.assertEqual(controller.run(), 0)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["config"]["id"], E02_RUN_ID)
        state = state_of(self.rr)
        nodes = state["nodes"]
        self.assertEqual(state["baseline"]["state"], "reusable")
        self.assertNotIn("config", state["baseline"], "queue_state.json must persist the compact baseline only")
        self.assertNotIn("sections", state["baseline"])
        b0 = nodes["train:GSRC-B0-s1"]
        self.assertEqual(b0["status"], "completed")
        self.assertTrue(b0["reused"])
        self.assertEqual(b0["failure_kind"], None)
        self.assertFalse([p for p in env.launched if p["node_id"] == "train:GSRC-B0-s1"])
        self.assertEqual(sum(1 for n in nodes.values() if n["kind"] == "reuse_receipt" and n["status"] == "completed"), 14)
        self.assertEqual(len([n for n in nodes.values() if n["kind"] == "eval" and n["run_id"] == "GSRC-B0-s1"
                              and n["status"] == "completed"]), 4)
        events = [event["event"] for event in read_jsonl(self.rr / "queue_events.jsonl")]
        self.assertIn("baseline_expanded", events)
        self.assertNotIn("baseline_expand_failed", events)

    def test_baseline_repair_needed_and_incomplete_never_retrain(self):
        for state_name, expected_status, expected_kind in (
                ("repair_needed", "repair_needed", "baseline_repair_needed"),
                ("incomplete", "blocked", "baseline_incomplete"),
                ("weights_ready", "blocked", "external_baseline_weights_ready")):
            with self.subTest(state=state_name):
                rr = self.tmp / f"rr-{state_name}"
                env = Env(self.tmp, rr)
                plan = build_plan(rr, runs=("GSRC-B0-s1", "GSRC-F9-s1"), b0=state_name,
                                  eval_filter=lambda run, role, cond: run == "GSRC-F9-s1" and role == "last" and cond == "clean")
                env.probe_state["info"] = baseline_info(rr, state_name)
                env.expand_nodes = reusable_b0_nodes(rr)
                env.raw_nodes.update({node["id"]: node for node in env.expand_nodes})
                controller = make_controller(env, plan)
                if state_name in ("repair_needed", "incomplete"):
                    # other runs finish; B0-s1 stays held, controller exits nonzero without training it
                    code = controller.run()
                    self.assertEqual(code, 1, state_name)
                    node = state_of(rr)["nodes"]["train:GSRC-B0-s1"]
                    self.assertEqual(node["status"], expected_status)
                    self.assertEqual(node["failure_kind"], expected_kind)
                    self.assertFalse(any(p["node_id"] == "train:GSRC-B0-s1" for p in env.launched))
                    self.assertEqual(state_of(rr)["nodes"]["train:GSRC-F9-s1"]["status"], "completed")
                else:
                    # weights_ready may still become reusable: first polls keep waiting, then adopt
                    def on_sleep(e):
                        state = state_of(rr)
                        if state["nodes"]["train:GSRC-F9-s1"]["status"] == "completed" and not e.extra.get("done"):
                            e.extra["done"] = True
                            make_e02_receipts(rr)
                            e.probe_state["info"] = baseline_info(rr, "reusable")
                    env.on_sleep = on_sleep
                    self.assertEqual(controller.run(), 0)
                    node = state_of(rr)["nodes"]["train:GSRC-B0-s1"]
                    self.assertEqual(node["status"], "completed")
                    self.assertTrue(node["reused"])
                    self.assertFalse(any(p["node_id"] == "train:GSRC-B0-s1" for p in env.launched))

    def test_baseline_running_forever_keeps_controller_polling(self):
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-B0-s1", "GSRC-F9-s1"), b0="running",
                          eval_filter=lambda run, role, cond: run == "GSRC-F9-s1" and role == "last" and cond == "clean")
        env.probe_state["info"] = baseline_info(self.rr, "running")
        env.stop_after_sleeps = 38
        controller = make_controller(env, plan, poll_seconds=10.0)
        code = controller.run()
        self.assertEqual(code, 130)
        state = state_of(self.rr)
        self.assertEqual(state["nodes"]["train:GSRC-F9-s1"]["status"], "completed")
        self.assertEqual(state["nodes"]["eval:GSRC-F9-s1:last:tta1:clean"]["status"], "completed")
        b0 = state["nodes"]["train:GSRC-B0-s1"]
        self.assertEqual(b0["status"], "blocked")
        self.assertEqual(b0["failure_kind"], "external_baseline_running")
        self.assertEqual(b0["failure_reason"].split(":")[0], "external_baseline_running")
        self.assertFalse(any(p["node_id"] == "train:GSRC-B0-s1" for p in env.launched))
        self.assertGreater(env.sleep_count, 5)  # kept polling instead of exiting while other work was done


# =========================================================================== 6. pause / resume / retry
class ControlTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.rr = self.tmp / "rr"

    def tearDown(self):
        self._tmp.cleanup()

    def test_pause_stops_dispatch_keeps_running_children_then_exits_paused(self):
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-F9-s1", "GSRC-D5-s1", "GSRC-F9-s2"),
                          eval_filter=lambda *a: False)
        env.raw_nodes = {n["id"]: n for n in plan["nodes"]}
        for nid in ("train:GSRC-F9-s1", "train:GSRC-D5-s1"):
            env.manual.add(nid)
        controller = make_controller(env, plan)
        seen = {}

        def on_sleep(e):
            if "paused" not in seen:
                seen["paused"] = True
                (self.rr / "dispatch.pause").write_text('{"paused_at": "now"}\n', encoding="utf-8")
                seen["running_at_pause"] = sorted(nid for nid, node in state_of(self.rr)["nodes"].items() if node["status"] == "running")
                e.manual_rc["train:GSRC-F9-s1"] = 0   # child A finishes after pause was requested
            elif "train:GSRC-D5-s1" in e.manual_rc or "released_b" not in seen:
                state = state_of(self.rr)
                if state["nodes"]["train:GSRC-F9-s1"]["status"] == "completed" and "released_b" not in seen:
                    seen["released_b"] = True
                    seen["pending_before_b_done"] = state["nodes"]["train:GSRC-F9-s2"]["status"]
                    e.manual_rc["train:GSRC-D5-s1"] = 0  # child B finishes; no new launches while paused
        env.on_sleep = on_sleep
        code = controller.run()
        self.assertEqual(code, 0)
        state = state_of(self.rr)
        nodes = state["nodes"]
        self.assertEqual(state["controller"]["status"], "paused")
        self.assertEqual(sorted(seen["running_at_pause"]), ["train:GSRC-D5-s1", "train:GSRC-F9-s1"])
        self.assertEqual(nodes["train:GSRC-F9-s1"]["status"], "completed")
        self.assertEqual(nodes["train:GSRC-D5-s1"]["status"], "completed")
        self.assertEqual(nodes["train:GSRC-F9-s2"]["status"], "pending")  # never launched after pause
        self.assertEqual(seen["pending_before_b_done"], "pending")
        self.assertEqual(len(env.launched), 2, "no new launches after the pause flag appeared; children were not killed")
        self.assertTrue((self.rr / "dispatch.pause").exists())
        self.assertTrue(Path(nodes["train:GSRC-F9-s1"]["receipt_path"]).is_file())
        self.assertTrue(Path(nodes["train:GSRC-D5-s1"]["receipt_path"]).is_file())
        events = [event["event"] for event in read_jsonl(self.rr / "queue_events.jsonl")]
        self.assertIn("controller_finished", events)
        # pause flag present at start with no running child -> exits paused immediately, launches nothing
        rr2 = self.tmp / "rr2"
        env2 = Env(self.tmp, rr2)
        plan2 = build_plan(rr2, runs=("GSRC-F9-s1",), eval_filter=lambda *a: False)
        rr2.mkdir(parents=True, exist_ok=True)
        (rr2 / "dispatch.pause").write_text("paused\n", encoding="utf-8")
        self.assertEqual(make_controller(env2, plan2).run(), 0)
        self.assertEqual(env2.launched, [])
        self.assertEqual(state_of(rr2)["controller"]["status"], "paused")
        self.assertEqual(state_of(rr2)["nodes"]["train:GSRC-F9-s1"]["status"], "pending")
        # clearing the flag (as `resume`/`run` does after pause) lets a fresh controller launch pending work
        (rr2 / "dispatch.pause").unlink()
        env2.stop_after_sleeps = None
        self.assertEqual(make_controller(env2, plan2).run(), 0)
        self.assertEqual(state_of(rr2)["nodes"]["train:GSRC-F9-s1"]["status"], "completed")
        self.assertEqual(len(env2.launched), 1)

    def test_pause_and_resume_commands(self):
        self.rr.mkdir(parents=True, exist_ok=True)
        # pause writes the flag and leaves state untouched
        Q.atomic_json(self.rr / "queue_state.json", {"schema": Q.STATE_SCHEMA, "nodes": {"n": {"status": "pending"}},
                                                     "node_order": ["n"], "controller": {"status": "running", "pid": 999999}})
        before = (self.rr / "queue_state.json").read_bytes()
        args = Q.build_parser().parse_args(["pause", "--run-root", str(self.rr)])
        code, out, err = quiet(Q.cmd_pause, args)
        self.assertEqual(code, 0)
        self.assertTrue((self.rr / "dispatch.pause").is_file())
        self.assertIn("NOT killed", out)
        self.assertEqual((self.rr / "queue_state.json").read_bytes(), before)
        # stop-dispatch is an alias
        (self.rr / "dispatch.pause").unlink()
        code, _out, _err = quiet(Q.cmd_pause, Q.build_parser().parse_args(["stop-dispatch", "--run-root", str(self.rr)]))
        self.assertEqual(code, 0)
        self.assertTrue((self.rr / "dispatch.pause").is_file())
        # pause on missing run_root -> error, no dir created
        missing = self.tmp / "missing-root"
        code, _out, err = quiet(Q.cmd_pause, Q.build_parser().parse_args(["pause", "--run-root", str(missing)]))
        self.assertEqual(code, 1)
        self.assertFalse(missing.exists())

        # resume while a controller owns the lock: clears flag, prints, does not start a second controller
        lock, held = Q._acquire_controller_lock(self.rr)
        self.assertFalse(held)
        try:
            with patch.object(Q, "cmd_run", side_effect=AssertionError("must not start a second controller")):
                args = Q.build_parser().parse_args(["resume", "--run-root", str(self.rr), "--paths", "p", "--test-mode"])
                code, out, err = quiet(Q.cmd_resume, args)
            self.assertEqual(code, 0)
            self.assertFalse((self.rr / "dispatch.pause").exists())
            self.assertIn("already running", out)
        finally:
            lock.close()
        # resume with no controller: clears flag and enters the controller (cmd_run)
        (self.rr / "dispatch.pause").write_text("paused\n", encoding="utf-8")
        calls = []
        with patch.object(Q, "cmd_run", side_effect=lambda a: calls.append(a) or 0):
            args = Q.build_parser().parse_args(["resume", "--run-root", str(self.rr), "--paths", "p", "--test-mode"])
            code, out, err = quiet(Q.cmd_resume, args)
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 1)
        self.assertFalse((self.rr / "dispatch.pause").exists())
        self.assertIn("starting foreground controller", out)

    def test_retry_requeues_preserving_artifacts_and_history(self):
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-F9-s1",), eval_filter=lambda *a: False)
        node_id = "train:GSRC-F9-s1"
        env.raw_nodes = {n["id"]: n for n in plan["nodes"]}
        attempts = {"n": 0}

        def fail_then_ok(env_, payload, proc):
            attempts["n"] += 1
            if attempts["n"] == 1:
                Path(payload["log_path"]).write_text("Traceback (most recent call last):\nRuntimeError: bug\n", encoding="utf-8")
                env_.exit_codes[node_id] = 1
                env_.alive.discard(proc.pid)
                # artifacts that must survive retry untouched
                run_dir = self.rr / "GSRC-F9-s1"
                (run_dir / "model").mkdir(parents=True, exist_ok=True)
                (run_dir / "model" / "model_resume.pth").write_bytes(b"resume-bytes")
                (run_dir / "epochs.csv").write_text("epoch,updates\n1,10\n", encoding="utf-8")
                (run_dir / "config_snapshot.json").write_text('{"frozen": true}', encoding="utf-8")
            else:
                Path(payload["log_path"]).write_text("ok\n", encoding="utf-8")
                env_.exit_codes[node_id] = 0
                env_.alive.discard(proc.pid)
                # training resumes and finishes: synthesize full completion
                run_dir = self.rr / "GSRC-F9-s1"
                write_training_artifacts(run_dir, "GSRC-F9-s1", "proto-GSRC-F9-s1")
        env.behaviors[node_id] = fail_then_ok
        self.assertEqual(make_controller(env, plan).run(), 1)
        failed = state_of(self.rr)["nodes"][node_id]
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["failure_kind"], "code_error")
        log_before = Path(failed["log_path"]).read_bytes()
        config_before = (self.rr / "GSRC-F9-s1" / "config_snapshot.json").read_bytes()
        resume_before = (self.rr / "GSRC-F9-s1" / "model" / "model_resume.pth").read_bytes()
        self.assertEqual(len(env.launched), 1)

        # manual retry of a completed node is refused; unknown node is an error
        code, out, err = quiet(Q.cmd_retry, Q.build_parser().parse_args(["retry", "--run-root", str(self.rr), "--node", "nope"]))
        self.assertEqual(code, 1)
        self.assertIn("unknown node", err)

        # retry (all: no --node) requeues the failed node, resetting failure fields and retry_count, keeping history
        args = Q.build_parser().parse_args(["retry", "--run-root", str(self.rr)])
        code, out, err = quiet(Q.cmd_retry, args)
        self.assertEqual(code, 0, err)
        self.assertIn("requeued train:GSRC-F9-s1 as pending (resume)", out)
        state = state_of(self.rr)
        node = state["nodes"][node_id]
        self.assertEqual(node["status"], "pending")
        self.assertTrue(node["resume"])
        self.assertIsNone(node["failure_kind"])
        self.assertIsNone(node["failure_reason"])
        self.assertIsNone(node["exit_code"])
        self.assertEqual(node["retry_count"], 0)
        self.assertEqual(len(node["retry_history"]), 2)  # automatic code_error entry + manual entry
        manual = node["retry_history"][-1]
        self.assertTrue(manual["manual"])
        self.assertEqual(manual["failure_kind"], "code_error")
        self.assertEqual(manual["target"], "resume")
        # artifacts/logs/config untouched by retry
        self.assertEqual(Path(node["log_path"]).read_bytes(), log_before)
        self.assertEqual((self.rr / "GSRC-F9-s1" / "config_snapshot.json").read_bytes(), config_before)
        self.assertEqual((self.rr / "GSRC-F9-s1" / "model" / "model_resume.pth").read_bytes(), resume_before)
        events = read_jsonl(self.rr / "queue_events.jsonl")
        retry_event = [event for event in events if event["event"] == "manual_retry"]
        self.assertEqual(len(retry_event), 1)
        self.assertEqual(retry_event[0]["requeued"][0]["node_id"], node_id)
        with open(self.rr / "queue_summary.csv", newline="", encoding="utf-8") as handle:
            rows = {row["node_id"]: row for row in csv.DictReader(handle)}
        self.assertEqual(rows[node_id]["status"], "pending")
        # controller picks the node up with --resume and completes it
        self.assertEqual(make_controller(env, plan).run(), 0)
        launches = env.launches_of(node_id)
        self.assertEqual(len(launches), 2)
        self.assertNotIn("--resume", launches[0]["argv"])
        self.assertEqual(launches[1]["argv"][-1], "--resume")
        final = state_of(self.rr)["nodes"][node_id]
        self.assertEqual(final["status"], "completed")
        self.assertTrue(final["resumed"])
        self.assertEqual(len(final["retry_history"]), 2)

    def test_retry_refuses_fresh_restart_over_existing_dir_without_resume(self):
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-F9-s1",), eval_filter=lambda *a: False)
        node_id = "train:GSRC-F9-s1"
        env.raw_nodes = {n["id"]: n for n in plan["nodes"]}

        def missing(env_, payload, proc):
            Path(payload["log_path"]).write_text("FileNotFoundError: missing data\n", encoding="utf-8")
            env_.exit_codes[node_id] = 1
            env_.alive.discard(proc.pid)
            run_dir = self.rr / "GSRC-F9-s1"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "partial.txt").write_text("partial", encoding="utf-8")
        env.behaviors[node_id] = missing
        self.assertEqual(make_controller(env, plan).run(), 1)
        self.assertEqual(state_of(self.rr)["nodes"][node_id]["status"], "blocked")
        code, out, err = quiet(Q.cmd_retry, Q.build_parser().parse_args(["retry", "--run-root", str(self.rr), "--node", node_id]))
        self.assertEqual(code, 0, err)
        self.assertIn("kept train:GSRC-F9-s1 repair_needed", err)
        node = state_of(self.rr)["nodes"][node_id]
        self.assertEqual(node["status"], "repair_needed")
        self.assertEqual(node["failure_kind"], "existing_output_without_resume")
        self.assertEqual(len(node["retry_history"]), 2)  # auto missing_resource entry + manual refused entry
        self.assertTrue(node["retry_history"][1]["manual"])
        self.assertEqual(node["retry_history"][1]["result"], "refused_no_resume")
        self.assertTrue((self.rr / "GSRC-F9-s1" / "partial.txt").is_file())
        self.assertEqual(len(env.launched), 1)

    def test_retry_refused_while_controller_lock_held_and_for_completed_nodes(self):
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-F9-s1",), eval_filter=lambda *a: False)
        self.assertEqual(make_controller(env, plan).run(), 0)
        lock, held = Q._acquire_controller_lock(self.rr)
        self.assertFalse(held)
        try:
            code, out, err = quiet(Q.cmd_retry, Q.build_parser().parse_args(["retry", "--run-root", str(self.rr)]))
            self.assertEqual(code, 1)
            self.assertIn("controller is running", err)
        finally:
            lock.close()
        code, out, err = quiet(Q.cmd_retry, Q.build_parser().parse_args(["retry", "--run-root", str(self.rr), "--node", "train:GSRC-F9-s1"]))
        self.assertEqual(code, 1)
        self.assertIn("not retryable", err)
        self.assertEqual(state_of(self.rr)["nodes"]["train:GSRC-F9-s1"]["status"], "completed")
        # retry with no retryable nodes -> 0, nothing changes
        code, out, err = quiet(Q.cmd_retry, Q.build_parser().parse_args(["retry", "--run-root", str(self.rr)]))
        self.assertEqual(code, 0)
        self.assertIn("no failed/interrupted/repair_needed/blocked", out)
        # missing state -> exit 1
        code, out, err = quiet(Q.cmd_retry, Q.build_parser().parse_args(["retry", "--run-root", str(self.tmp / "nope")]))
        self.assertEqual(code, 1)
        self.assertIn("no queue state", err)


# =========================================================================== 7. status / export / report
class StatusExportReportTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.rr = self.tmp / "rr"

    def tearDown(self):
        self._tmp.cleanup()

    def _run_full(self, **kwargs):
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=[item["run_id"] for item in P.RUNS], include_declarative=True, **kwargs)
        controller = make_controller(env, plan)
        code = controller.run()
        return env, plan, controller, code

    def test_status_read_only_and_missing_state(self):
        code, out, err = quiet(Q.cmd_status, Q.build_parser().parse_args(["status", "--run-root", str(self.rr)]))
        self.assertEqual(code, 1)
        self.assertIn("no queue state", err)
        self.assertFalse(self.rr.exists())

        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-B0-s1", "GSRC-F9-s1"),
                          eval_filter=lambda run, role, cond: role == "last" and cond == "clean", include_declarative=True)
        controller = make_controller(env, plan)
        self.assertEqual(controller.run(), 0)
        state_path = self.rr / "queue_state.json"
        # the in-process fake controller's pid is this pytest process; point it at a dead pid so "alive" is testable
        seeded = state_of(self.rr)
        seeded["controller"]["pid"] = 999999
        seeded["controller"]["start_token"] = "dead"
        Q.atomic_json(state_path, seeded)
        before = state_path.read_bytes()
        args = Q.build_parser().parse_args(["status", "--run-root", str(self.rr), "--json"])
        code, out, err = quiet(Q.cmd_status, args)
        self.assertEqual(code, 0)
        payload = json.loads(out)
        self.assertEqual(payload["schema"], Q.STATUS_SCHEMA)
        self.assertFalse(payload["controller"]["alive"])  # fake current pid is not the recorded controller pid
        self.assertEqual(payload["controller"]["status"], "completed")
        self.assertEqual(payload["counts"]["completed"], 4)   # 2 trains + 2 evals
        self.assertEqual(payload["counts"]["pending"], 4)     # 3 analysis + 1 probe (declarative)
        self.assertEqual(payload["counts"]["declarative"], 4)
        self.assertEqual(payload["counts"]["total"], 8)
        self.assertEqual(len(payload["nodes"]), 8)
        for key in ("run_id", "job_id", "kind", "tier", "status", "code_sha", "protocol_hash", "progress",
                    "dependencies", "log_path", "receipt_path", "retry_count", "weight_identity", "input_protocol"):
            self.assertIn(key, payload["nodes"][0])
        self.assertEqual(state_path.read_bytes(), before, "status is read-only")

        code, out, err = quiet(Q.cmd_status, Q.build_parser().parse_args(["status", "--run-root", str(self.rr)]))
        self.assertEqual(code, 0)
        self.assertIn("controller:", out)
        self.assertIn("counts: pending=4", out)
        self.assertIn("train:GSRC-F9-s1 | GSRC-F9-s1 | train | core | 1 | completed", out)
        self.assertIn("[declarative]", out)
        self.assertIn("log", out)

    def test_full_run_export_manifest_124_evals_and_report_delegation(self):
        env, plan, controller, code = self._run_full()
        self.assertEqual(code, 0)
        state = state_of(self.rr)
        self.assertEqual(state["controller"]["status"], "completed")
        self.assertEqual(sum(1 for n in state["nodes"].values() if n["status"] == "completed"), 134)
        self.assertEqual(len(env.launched), 134)
        self.assertEqual(env.held, set())
        # declarative probe/analysis nodes were never executed
        self.assertNotIn("probe:gsrc_zero_training", [p["node_id"] for p in env.launched])
        self.assertFalse([p for p in env.launched if p["node_id"].startswith("analysis:")])
        for nid in ("analysis:series", "probe:gsrc_zero_training"):
            self.assertEqual(state["nodes"][nid]["status"], "pending")
            self.assertTrue(state["nodes"][nid]["declarative"])
        # a lightweight probe output is picked up by export
        (self.rr / "probes").mkdir(exist_ok=True)
        wjson(self.rr / "probes" / "zero_training.json", {"summary": "synthetic"})

        output_dir = self.tmp / "exported"
        code, out, err = quiet(Q.cmd_export, Q.build_parser().parse_args(["export", "--run-root", str(self.rr), "--output", str(output_dir)]))
        self.assertEqual(code, 0, err)
        manifest_path = self.rr / "results_manifest.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], "gsrc_results_manifest_v1")
        self.assertEqual(len(manifest["runs"]), 10)
        self.assertEqual(len(manifest["evals"]), 124)
        self.assertEqual(manifest["counts"]["evals"], 124)
        self.assertEqual(manifest["counts"]["expected_evals"], 124)
        self.assertEqual(manifest["counts"]["evals_by_status"], {"completed": 124})
        self.assertEqual(manifest["counts"]["evals_by_source"], {"gsrc": 124})
        self.assertEqual(manifest["counts"]["evals_completed"], 124)
        self.assertEqual(len(manifest["probes"]), 1)
        self.assertEqual(manifest["probes"][0]["relative_path"], "probes/zero_training.json")
        expected_keys = {f"{run_id}|{role}|tta1|{condition}|fused" for run_id, role, condition in P.all_eval_keys()}
        got_keys = [item["key"] for item in manifest["evals"]]
        self.assertEqual(len(got_keys), len(set(got_keys)))
        self.assertEqual(set(got_keys), expected_keys)
        self.assertEqual(len(expected_keys), 124)
        for run in manifest["runs"]:
            self.assertEqual(run["status"], "completed")
            self.assertEqual(run["source"], "gsrc")
            self.assertEqual(run["completed_epochs"], 50)
            self.assertTrue(run["full_protocol"])
            self.assertTrue(Path(run["completion_path"]).is_file())
            self.assertEqual(run["epochs"]["csv_rows"], 50)
            for role in ("best", "last"):
                self.assertTrue(run["weights"][role]["exists"])
                self.assertEqual(run["weight_hashes"][role], f"hash-model_{role}.pth")
                self.assertEqual(run["weights"][role]["weight_hash"], run["weight_hashes"][role])
            self.assertEqual(run["variant"], next(item["variant"] for item in P.RUNS if item["run_id"] == run["run_id"]))
        for item in manifest["evals"]:
            role = item["role"]
            self.assertEqual(item["status"], "completed")
            self.assertEqual(item["source"], "gsrc")
            self.assertEqual(item["head"], "fused")
            self.assertEqual(item["heads"], ["fused", "point_head", "closed_vision"])
            self.assertEqual(item["weight_hash"], f"hash-model_{role}.pth")
            self.assertEqual(item["frames"], 6019)
            self.assertTrue(Path(item["summary_path"]).is_file())
            self.assertEqual(item["summary_path"], str(Path(item["output_dir"]) / "summary.json"))
            self.assertTrue(item["protocol_hash"].startswith("proto-"))
        # timestamped copy + static copy in --output
        copies = sorted(output_dir.glob("results_manifest*.json"))
        self.assertGreaterEqual(len(copies), 2)
        self.assertEqual(json.loads(copies[0].read_text(encoding="utf-8"))["schema"], "gsrc_results_manifest_v1")
        # export is idempotent / read-only on state
        state_before = (self.rr / "queue_state.json").read_bytes()
        code, out, err = quiet(Q.cmd_export, Q.build_parser().parse_args(["export", "--run-root", str(self.rr)]))
        self.assertEqual(code, 0)
        self.assertEqual((self.rr / "queue_state.json").read_bytes(), state_before)
        self.assertEqual(len(json.loads(manifest_path.read_text(encoding="utf-8"))["evals"]), 124)

        # export without state -> nonzero, no manifest
        empty = self.tmp / "empty-root"
        code, out, err = quiet(Q.cmd_export, Q.build_parser().parse_args(["export", "--run-root", str(empty)]))
        self.assertEqual(code, 1)
        self.assertIn("no queue state", err)
        self.assertFalse((empty / "results_manifest.json").exists())

        # ---- report: missing manifest is exported first, then analysis.main(argv) is invoked
        recorded = {}
        fake_analysis = type("FakeAnalysis", (), {"main": staticmethod(lambda argv: recorded.setdefault("argv", argv) and 0 or 0)})()
        manifest_path.unlink()
        with patch.dict(sys.modules, {"experiments.alignment.gsrc.analysis": fake_analysis}):
            args = Q.build_parser().parse_args(["report", "--run-root", str(self.rr), "--out", str(self.tmp / "reports-out"), "--json"])
            code, out, err = quiet(Q.cmd_report, args)
        self.assertEqual(code, 0, err)
        self.assertTrue(manifest_path.is_file())
        argv = recorded["argv"]
        self.assertEqual(argv[0:2], ["--run-root", str(self.rr.resolve())])
        self.assertEqual(Path(argv[argv.index("--results-manifest") + 1]).resolve(), manifest_path.resolve())
        self.assertEqual(Path(argv[argv.index("--out") + 1]).resolve(), (self.tmp / "reports-out").resolve())
        self.assertIn("--json", argv)
        # default --out is <run_root>/reports/unified; existing manifest is reused
        recorded.clear()
        with patch.dict(sys.modules, {"experiments.alignment.gsrc.analysis": fake_analysis}):
            args = Q.build_parser().parse_args(["report", "--run-root", str(self.rr)])
            code, out, err = quiet(Q.cmd_report, args)
        self.assertEqual(code, 0, err)
        self.assertEqual(Path(recorded["argv"][recorded["argv"].index("--out") + 1]).resolve(), (self.rr / "reports" / "unified").resolve())
        self.assertNotIn("--json", recorded["argv"])
        # analysis.main returning nonzero is propagated
        failing = type("FailingAnalysis", (), {"main": staticmethod(lambda argv: 3)})()
        with patch.dict(sys.modules, {"experiments.alignment.gsrc.analysis": failing}):
            code, out, err = quiet(Q.cmd_report, Q.build_parser().parse_args(["report", "--run-root", str(self.rr)]))
        self.assertEqual(code, 3)
        # missing analysis module -> clear error, exit 2
        with patch.dict(sys.modules, {"experiments.alignment.gsrc.analysis": None}):
            code, out, err = quiet(Q.cmd_report, Q.build_parser().parse_args(["report", "--run-root", str(self.rr)]))
        self.assertEqual(code, 2)
        self.assertIn("analysis", err)
        # report with neither state nor manifest -> exit 1
        code, out, err = quiet(Q.cmd_report, Q.build_parser().parse_args(["report", "--run-root", str(empty)]))
        self.assertEqual(code, 1)

    def test_export_never_borrows_e02_hashes_for_non_reused_or_mismatched_runs(self):
        make_e02_receipts(self.rr)
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-B0-s1", "GSRC-D5-s1"), b0="reusable",
                          eval_filter=lambda run, role, cond: run == "GSRC-B0-s1")
        env.probe_state["info"] = baseline_info(self.rr, "reusable")
        env.exit_codes["train:GSRC-D5-s1"] = 1
        env.behaviors["train:GSRC-D5-s1"] = lambda e, payload, proc: None  # fails without producing artifacts
        controller = make_controller(env, plan)
        code = controller.run()
        self.assertIn(code, (0, 1))
        manifest = Q.build_results_manifest(self.rr)
        runs = {run["run_id"]: run for run in manifest["runs"]}
        b0 = runs["GSRC-B0-s1"]
        d5 = runs["GSRC-D5-s1"]
        self.assertTrue(b0["reused"])
        self.assertEqual(b0["source"], "e02_reused")
        self.assertEqual(b0["weight_hashes"], E02_HASHES)
        self.assertFalse(d5["reused"])
        self.assertEqual(d5["source"], "gsrc")
        self.assertEqual(d5["weight_hashes"], {"best": None, "last": None})
        for role in ("best", "last"):
            self.assertIsNone(d5["weights"][role]["weight_hash"])
        for item in manifest["evals"]:
            if item["run_id"] == "GSRC-D5-s1":
                self.assertIsNone(item["weight_hash"], item["key"])
            elif item["run_id"] == "GSRC-B0-s1" and item["source"] == "e02_reused":
                self.assertEqual(item["weight_hash"], E02_HASHES[item["role"]])
        # tamper the reuse train node identity: it must no longer inherit baseline hashes
        state = state_of(self.rr)
        state["nodes"]["train:GSRC-B0-s1"]["baseline_run_id"] = "E02_s1_f05a_v3_other"
        Q.atomic_json(self.rr / "queue_state.json", state)
        tampered = Q.build_results_manifest(self.rr)
        b0_bad = next(run for run in tampered["runs"] if run["run_id"] == "GSRC-B0-s1")
        self.assertFalse(b0_bad["reused"])
        self.assertEqual(b0_bad["source"], "gsrc")
        self.assertEqual(b0_bad["weight_hashes"], {"best": None, "last": None})
        for item in tampered["evals"]:
            if item["run_id"] == "GSRC-B0-s1":
                self.assertIsNone(item["weight_hash"], item["key"])

    def test_export_refreshes_missing_receipt_only_when_verifiable(self):
        env = Env(self.tmp, self.rr)
        plan = build_plan(self.rr, runs=("GSRC-F9-s1",), eval_filter=lambda run, role, cond: role == "last" and cond == "clean")
        self.assertEqual(make_controller(env, plan).run(), 0)
        receipt = self.rr / "receipts" / "eval_GSRC-F9-s1_last_tta1_clean.json"
        self.assertTrue(receipt.is_file())
        receipt.unlink()  # simulate a missing receipt; export re-verifies via the default verifiers (real artifacts + hash stub not needed for eval)
        code, out, err = quiet(Q.cmd_export, Q.build_parser().parse_args(["export", "--run-root", str(self.rr)]))
        self.assertEqual(code, 0, err)
        self.assertTrue(receipt.is_file())
        manifest = json.loads((self.rr / "results_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["verification"]["receipts_refreshed"]), 1)
        self.assertEqual(manifest["verification"]["warnings"], [])
        # tampered completed eval -> re-verification fails, warning recorded, status stays from state (not upgraded)
        summary_path = self.rr / "GSRC-F9-s1" / "eval" / "last" / "tta1" / "clean" / "fused" / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["frames"] = 5
        wjson(summary_path, summary)
        receipt.unlink()
        code, out, err = quiet(Q.cmd_export, Q.build_parser().parse_args(["export", "--run-root", str(self.rr)]))
        self.assertEqual(code, 0)
        manifest = json.loads((self.rr / "results_manifest.json").read_text(encoding="utf-8"))
        self.assertFalse(receipt.exists())
        self.assertEqual(len(manifest["verification"]["warnings"]), 1)
        self.assertIn("re-verification failed", manifest["verification"]["warnings"][0])


# =========================================================================== 8. plan / dry-run / preflight
class PlanAndPreflightTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.rr = self.tmp / "rr"

    def tearDown(self):
        self._tmp.cleanup()

    def _fake_configgen(self, plan, calls):
        class FakeConfig:
            GSRCConfigError = type("GSRCConfigError", (ValueError,), {})

            @staticmethod
            def matrix_plan(run_root, *, paths="configs/paths.local.json", gpus=("0", "1"), baseline=None,
                            code_commit=None, **kwargs):
                calls.append(("matrix_plan", {"run_root": str(run_root), "paths": paths, "gpus": tuple(gpus),
                                              "baseline": baseline, "code_commit": code_commit}))
                return json.loads(json.dumps(plan))

            @staticmethod
            def generate_config(run_id, out_dir=None, *, seed=None, code_commit=None, **kwargs):
                calls.append(("generate_config", {"run_id": run_id, "out_dir": str(out_dir), "code_commit": code_commit}))
                path = Path(out_dir) / f"{run_id}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"id": run_id, "synthetic": True}), encoding="utf-8")
                return path

        return FakeConfig

    def test_plan_writes_nothing_by_default_and_is_nominal_and_clear(self):
        rr = self.tmp / "plan-root"
        raw = build_plan(rr, runs=("GSRC-F9-s1", "GSRC-D5-s1"), eval_filter=lambda run, role, cond: role == "last" and cond == "clean",
                         include_declarative=True)
        calls = []
        fake = self._fake_configgen(raw, calls)
        args = Q.build_parser().parse_args(["plan", "--run-root", str(rr), "--gpus", "0,1"])
        with patch.object(Q, "_configgen", return_value=fake), patch.object(Q, "git_commit", return_value="abc123"):
            code, out, err = quiet(Q.cmd_plan, args, mode="plan")
        self.assertEqual(code, 0, err)
        self.assertEqual([name for name, _ in calls], ["matrix_plan"], "plan must not generate configs without --write-configs")
        self.assertFalse(rr.exists(), "plan must not create run_root, configs, state or run dirs")
        self.assertIn("configs not written", out)
        self.assertIn("--write-configs", out)
        self.assertIn("launched=false", out)
        self.assertIn("COMMANDS (launched=false)", out)
        self.assertIn("NOT measurements", out)
        self.assertIn("not guaranteed", out)
        self.assertIn("no speedup", out.lower())
        self.assertIn("ESTIMATES (nominal", out)
        self.assertIn("train (GPU 1, port 29532)", out)
        self.assertIn("train:GSRC-F9-s1 | train | core | 1", out)
        self.assertIn("eval:GSRC-F9-s1:last:tta1:clean", out)
        self.assertIn("4 declarative (command=None: never executed by the queue", out)
        self.assertIn("analysis:GSRC-F9-s1", out)
        self.assertNotIn("Traceback", out)
        self.assertEqual(calls[0][1]["code_commit"], "abc123")
        self.assertEqual(calls[0][1]["gpus"], ("0", "1"))

        # --json prints pure JSON with launched=false everywhere
        args = Q.build_parser().parse_args(["plan", "--run-root", str(rr), "--gpus", "0,1", "--json"])
        with patch.object(Q, "_configgen", return_value=fake), patch.object(Q, "git_commit", return_value="abc123"):
            code, out, err = quiet(Q.cmd_plan, args, mode="plan")
        view = json.loads(out)
        self.assertEqual(view["schema"], Q.PLAN_VIEW_SCHEMA)
        self.assertFalse(view["launched"])
        self.assertFalse(view["configs"]["written"])
        self.assertEqual(view["configs"]["message"], "configs not written")
        self.assertTrue(all(command["launched"] is False for command in view["commands"]))
        self.assertEqual(len(view["matrix"]), 2)
        self.assertFalse(rr.exists())
        est = view["estimates"]
        self.assertEqual(est["train_runs_planned"], 2)
        self.assertEqual(est["logical_evals_planned"], 2)
        self.assertEqual(est["train_gpu_hours_nominal"], [100.0, 120.0])
        self.assertEqual(est["eval_gpu_hours_nominal_naive"], [3.0, 4.0])
        self.assertIsNone(est["speedup_claimed"])
        self.assertIn("goal", est["optimized_goal"])

    def test_plan_write_configs_only_for_training_runs(self):
        rr = self.tmp / "wc-root"
        raw = build_plan(rr, runs=("GSRC-B0-s1", "GSRC-F9-s1"), b0="reusable",
                         eval_filter=lambda run, role, cond: run == "GSRC-F9-s1" and role == "last" and cond == "clean")
        calls = []
        fake = self._fake_configgen(raw, calls)
        args = Q.build_parser().parse_args(["plan", "--run-root", str(rr), "--gpus", "0,1", "--write-configs"])
        with patch.object(Q, "_configgen", return_value=fake), patch.object(Q, "git_commit", return_value="abc123"):
            code, out, err = quiet(Q.cmd_plan, args, mode="plan")
        self.assertEqual(code, 0, err)
        generated = [entry for name, entry in calls if name == "generate_config"]
        self.assertEqual([entry["run_id"] for entry in generated], ["GSRC-F9-s1"], "reuse baseline run needs no new config")
        self.assertTrue((rr / "configs" / "GSRC-F9-s1.json").is_file())
        self.assertFalse((rr / "configs" / "GSRC-B0-s1.json").exists())
        self.assertIn("configs written", out)
        self.assertIn(str(rr / "configs"), out)
        self.assertNotIn("configs not written", out)
        self.assertFalse((rr / "queue_state.json").exists())
        self.assertFalse((rr / "GSRC-F9-s1").exists())
        self.assertFalse((rr / "GSRC-B0-s1").exists())

    def test_dry_run_single_run_never_writes_and_config_errors_exit_2(self):
        rr = self.tmp / "dry-root"
        raw = build_plan(rr, runs=("GSRC-B0-s1", "GSRC-F9-s1"), eval_filter=lambda run, role, cond: role == "last" and cond == "clean")
        calls = []
        fake = self._fake_configgen(raw, calls)
        args = Q.build_parser().parse_args(["dry-run", "--run-root", str(rr), "--gpus", "0,1", "--run-id", "GSRC-F9-s1", "--json"])
        with patch.object(Q, "_configgen", return_value=fake), patch.object(Q, "git_commit", return_value="abc123"):
            code, out, err = quiet(Q.cmd_plan, args, mode="dry-run")
        self.assertEqual(code, 0, err)
        view = json.loads(out)
        self.assertEqual(view["mode"], "dry-run")
        self.assertFalse(view["launched"])
        self.assertEqual([row["run_id"] for row in view["matrix"]], ["GSRC-F9-s1"])
        self.assertEqual([node["run_id"] for node in view["nodes"]], ["GSRC-F9-s1"] * len(view["nodes"]))
        self.assertTrue(view["commands"])
        self.assertTrue(all(command["launched"] is False for command in view["commands"]))
        self.assertTrue(all(command["node_id"] != "train:GSRC-B0-s1" for command in view["commands"]))
        self.assertFalse(rr.exists())
        self.assertEqual([name for name, _ in calls], ["matrix_plan"])
        # --write-configs with dry-run is rejected
        args = Q.build_parser().parse_args(["dry-run", "--run-root", str(rr), "--write-configs"])
        with patch.object(Q, "_configgen", return_value=fake):
            code, out, err = quiet(Q.cmd_plan, args, mode="dry-run")
        self.assertEqual(code, 2)
        self.assertIn("never writes", err)
        self.assertFalse(rr.exists())
        # unknown run id -> config error exit 2
        args = Q.build_parser().parse_args(["dry-run", "--run-root", str(rr), "--run-id", "GSRC-NOPE"])
        with patch.object(Q, "_configgen", return_value=fake), patch.object(Q, "git_commit", return_value="abc123"):
            code, out, err = quiet(Q.cmd_plan, args, mode="dry-run")
        self.assertEqual(code, 2)
        self.assertIn("config error", err)

        class BrokenConfig:
            @staticmethod
            def matrix_plan(*a, **k):
                raise ValueError("bad matrix config")

        args = Q.build_parser().parse_args(["plan", "--run-root", str(rr), "--gpus", "0,1"])
        with patch.object(Q, "_configgen", return_value=BrokenConfig()), patch.object(Q, "git_commit", return_value="abc123"):
            code, out, err = quiet(Q.cmd_plan, args, mode="plan")
        self.assertEqual(code, 2)
        self.assertIn("bad matrix config", err)
        self.assertFalse(rr.exists())

        # generate_config failure -> exit 2
        class BrokenGenerate:
            @staticmethod
            def matrix_plan(*a, **k):
                return json.loads(json.dumps(raw))

            @staticmethod
            def generate_config(*a, **k):
                raise RuntimeError("cannot write config")

        args = Q.build_parser().parse_args(["plan", "--run-root", str(rr), "--gpus", "0,1", "--write-configs"])
        with patch.object(Q, "_configgen", return_value=BrokenGenerate()), patch.object(Q, "git_commit", return_value="abc123"):
            code, out, err = quiet(Q.cmd_plan, args, mode="plan")
        self.assertEqual(code, 2)
        self.assertIn("cannot write config", err)

    def test_dry_run_baseline_blocked_and_reusable_plans(self):
        # blocked external baseline: B0-s1 shown as baseline-managed, no train command, no B0 evals
        rr = self.tmp / "blocked-root"
        raw = build_plan(rr, runs=("GSRC-B0-s1", "GSRC-F9-s1"), b0="running")
        calls = []
        fake = self._fake_configgen(raw, calls)
        args = Q.build_parser().parse_args(["dry-run", "--run-root", str(rr), "--gpus", "0,1", "--json"])
        with patch.object(Q, "_configgen", return_value=fake), patch.object(Q, "git_commit", return_value="abc123"):
            code, out, err = quiet(Q.cmd_plan, args, mode="dry-run")
        self.assertEqual(code, 0, err)
        view = json.loads(out)
        self.assertEqual(view["baseline"]["state"], "running")
        row = next(item for item in view["matrix"] if item["run_id"] == "GSRC-B0-s1")
        self.assertEqual(row["train_mode"], "blocked_external")
        self.assertIsNone(row["train_command"])
        self.assertEqual(row["eval_planned"], 0)
        self.assertTrue(all(command["node_id"] != "train:GSRC-B0-s1" for command in view["commands"]))
        self.assertFalse(rr.exists())
        # human output shows it as baseline-managed (no train command, no launch)
        fake2 = self._fake_configgen(raw, [])
        with patch.object(Q, "_configgen", return_value=fake2), patch.object(Q, "git_commit", return_value="abc123"):
            code, text, err = quiet(Q.cmd_plan, Q.build_parser().parse_args(["dry-run", "--run-root", str(rr), "--gpus", "0,1"]), mode="dry-run")
        self.assertEqual(code, 0, err)
        self.assertIn("baseline-managed", text)
        self.assertIn("launched=false", text)
        self.assertFalse(rr.exists())

    def test_preflight_checks_read_only_blockers_and_writing(self):
        base = self.tmp / "preflight-env"
        ditr_root = base / "ditr"; config_file = base / "ditr" / "cfg.py"; data_root = base / "data"; hf_home = base / "hf"
        hub = hf_home / "hub"; info = base / "info.pkl"; sample = data_root / "v1.0-trainval" / "sample.json"
        for directory in (ditr_root, data_root, (data_root / "v1.0-trainval"), hub):
            directory.mkdir(parents=True, exist_ok=True)
        config_file.write_text("cfg = {}\n", encoding="utf-8")
        info.write_bytes(b"info")
        sample.write_text("[]", encoding="utf-8")
        weight = hub / "models--timm--vit_large_patch14_reg4_dinov2.lvd142m" / "snapshots" / "abc" / "model.safetensors"
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_bytes(b"fake-weights")
        paths_file = base / "paths.local.json"
        paths_file.write_text(json.dumps({
            "ditr_root": str(ditr_root), "config": str(config_file), "data_root": str(data_root),
            "hf_cache": str(hf_home), "info": str(info), "expected_upstream_commit": "f66d1da",
        }), encoding="utf-8")
        rr = base / "rr"
        gpu_probe = lambda gpus: {str(g): {"ok": True, "compute_pids": [], "utilization_gpu": 3.0, "power_draw_w": 90.0,
                                           "memory_used_mb": 100.0, "memory_total_mb": 80000.0, "error": None} for g in gpus}
        calls = {"hf": [], "baseline": 0}

        def cache_lookup(repo, filename, cache_dir=None):
            calls["hf"].append((repo, filename, cache_dir))
            return str(weight) if filename == "model.safetensors" and Path(cache_dir).resolve() == hub.resolve() else None

        fake_hf = type("FakeHF", (), {"try_to_load_from_cache": staticmethod(cache_lookup)})()
        baseline_probe = lambda: calls.__setitem__("baseline", calls["baseline"] + 1) or baseline_info(rr, "absent")
        args = Q.build_parser().parse_args(["preflight", "--paths", str(paths_file), "--run-root", str(rr), "--gpus", "0,1"])
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf}), patch.object(Q, "git_commit", return_value="deadbeef"):
            code, payload = Q.run_preflight(args, gpu_probe=gpu_probe, baseline_probe=baseline_probe,
                                            env={"HF_HOME": "/wrong", "HF_HUB_CACHE": "/wrong", "HF_HUB_OFFLINE": "0"}, now=1234.0)
        self.assertEqual(code, 0, payload["blockers"])
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["schema"], Q.PREFLIGHT_SCHEMA)
        self.assertTrue(payload["read_only"])
        checks = {check["name"]: check for check in payload["checks"]}
        self.assertTrue(checks["paths.load"]["ok"])
        self.assertTrue(checks["paths.targets_exist"]["ok"])
        self.assertTrue(checks["paths.samples_file"]["ok"])
        self.assertTrue(checks["hf.dinov2_cache"]["ok"])
        self.assertFalse(checks["hf.env_binding"]["ok"])  # mismatch recorded as warning only
        self.assertEqual(checks["hf.env_binding"]["severity"], "warning")
        self.assertTrue(checks["gpu.nvidia_smi"]["ok"])
        self.assertTrue(checks["run_root.writable"]["ok"])
        self.assertTrue(checks["baseline.e02"]["ok"])
        self.assertEqual(payload["git"]["code_sha"], "deadbeef")
        self.assertEqual(Path(payload["hf_cache"]["hf_hub_cache"]).resolve(), hub.resolve())
        self.assertEqual(Path(payload["hf_cache"]["weight_path"]).resolve(), weight.resolve())
        self.assertEqual(payload["hf_cache"]["repo"], Q.DINO_REPO)
        self.assertEqual(calls["baseline"], 1)
        self.assertTrue(all(repo == "timm/vit_large_patch14_reg4_dinov2.lvd142m" for repo, _fn, _cd in calls["hf"]))
        self.assertFalse((rr / "preflight.json").exists(), "run_root absent without --write-preflight -> no file")
        # print mode: not written message; read-only (no dirs)
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf}), patch.object(Q, "git_commit", return_value="deadbeef"):
            code, out, err = quiet(Q.cmd_preflight, args)
        self.assertEqual(code, 0)
        self.assertIn("preflight.json not written", out)
        self.assertIn("PREFLIGHT OK", out)
        self.assertFalse(rr.exists())
        # --write-preflight creates run_root and writes preflight.json
        args_w = Q.build_parser().parse_args(["preflight", "--paths", str(paths_file), "--run-root", str(rr), "--gpus", "0,1", "--write-preflight"])
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf}), patch.object(Q, "git_commit", return_value="deadbeef"):
            code, out, err = quiet(Q.cmd_preflight, args_w)
        self.assertEqual(code, 0, out[-800:])
        self.assertTrue((rr / "preflight.json").is_file())
        self.assertEqual(json.loads((rr / "preflight.json").read_text(encoding="utf-8"))["schema"], Q.PREFLIGHT_SCHEMA)
        self.assertIn("preflight written", out)
        self.assertEqual(sorted(p.name for p in rr.iterdir()), ["preflight.json"])
        # existing run_root -> written automatically (and reports state/resume info)
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            code, payload = Q.run_preflight(args, gpu_probe=gpu_probe, baseline_probe=baseline_probe, env={}, now=2000.0)
        self.assertEqual(code, 0, payload["blockers"])
        self.assertTrue((rr / "preflight.json").is_file())
        self.assertFalse(payload["state"]["exists"])
        # blockers: missing DINO weight -> blocked, exit 1
        weight.unlink()
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf}), patch.object(Q, "git_commit", return_value=None):
            code, payload = Q.run_preflight(args, gpu_probe=gpu_probe, baseline_probe=baseline_probe, env={}, now=3000.0)
        self.assertEqual(code, 1)
        self.assertFalse(payload["ok"])
        self.assertTrue(any("hf.dinov2_cache" in item for item in payload["blockers"]))
        # missing paths file -> blocker
        args_bad = Q.build_parser().parse_args(["preflight", "--paths", str(base / "nope.json"), "--run-root", str(rr), "--gpus", "0,1"])
        code, payload = Q.run_preflight(args_bad, gpu_probe=gpu_probe, baseline_probe=baseline_probe, env={})
        self.assertEqual(code, 1)
        self.assertTrue(any("paths.load" in item for item in payload["blockers"]))
        # existing state is summarized read-only
        weight.write_bytes(b"fake-weights")
        env, plan, controller, run_code = None, None, None, None
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf}), patch.object(Q, "git_commit", return_value="deadbeef"):
            code, payload = Q.run_preflight(args, gpu_probe=gpu_probe, baseline_probe=baseline_probe, env={}, now=4000.0)
        self.assertEqual(code, 0)
        # explicit baseline that is not reusable -> blocker
        args_explicit = Q.build_parser().parse_args(["preflight", "--paths", str(paths_file), "--run-root", str(rr), "--gpus", "0,1",
                                                      "--baseline-run", "E02_s1_f05a_v3_r01"])
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            code, payload = Q.run_preflight(args_explicit, gpu_probe=gpu_probe,
                                            baseline_probe=lambda: baseline_info(rr, "repair_needed"), env={})
        self.assertEqual(code, 1)
        self.assertTrue(any("baseline.e02" in item for item in payload["blockers"]))
        # GPU probe failure is only a warning (queue waits) and is reported busily
        def failing_probe(gpus):
            return {str(g): {"ok": False, "error": "nvidia-smi unavailable", "compute_pids": []} for g in gpus}
        with patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            code, payload = Q.run_preflight(args, gpu_probe=failing_probe, baseline_probe=baseline_probe, env={})
        self.assertEqual(code, 0)
        self.assertTrue(all(info["busy"] for info in payload["gpu_report"].values()))
        self.assertTrue(any("gpu.nvidia_smi" in item for item in payload["warnings"]))


# =========================================================================== 9. real configgen integration
class RealConfiggenIntegrationTests(unittest.TestCase):
    def test_real_write_plan_configs_keeps_existing_when_only_code_commit_changed(self):
        from experiments.alignment.gsrc import configgen
        if not (P.PACKAGE / "configs" / "gsrc_base_50ep.json").is_file():
            self.skipTest("gsrc base config not present")
        with tempfile.TemporaryDirectory() as tmp:
            rr = Path(tmp) / "rr"
            configs = rr / "configs"
            first = configgen.matrix_plan(rr, paths="configs/paths.local.json", gpus=("0", "1"), code_commit="old-sha")
            plan_old = Q.normalize_plan(first, gpus=("0", "1"), run_root=rr)
            # generate the first training config with the old code commit
            train_entry = next(entry for entry in plan_old["plans"] if entry.get("train_command"))
            run_id = train_entry["run_id"]
            target = configgen.generate_config(run_id, out_dir=configs, code_commit="old-sha", seed=train_entry.get("seed"))
            before = Path(target).read_bytes()
            stored = json.loads(before.decode("utf-8"))
            self.assertTrue(stored["v3"]["protocol_hash"])
            # resume after a code update: the plan's protocol_hash is identical, only code_commit differs
            second = configgen.matrix_plan(rr, paths="configs/paths.local.json", gpus=("0", "1"), code_commit="new-sha")
            plan_new = Q.normalize_plan(second, gpus=("0", "1"), run_root=rr)
            new_entry = next(entry for entry in plan_new["plans"] if entry["run_id"] == run_id)
            self.assertEqual(new_entry["protocol_hash"], train_entry["protocol_hash"])
            result = Q.write_plan_configs(plan_new, run_root=rr, code_commit="new-sha")
            kept_ids = [item["run_id"] for item in result["kept"]]
            self.assertIn(run_id, kept_ids)
            self.assertEqual(Path(target).read_bytes(), before, "existing config kept byte-for-byte (not regenerated)")
            generated_ids = [item["run_id"] for item in result["written"]]
            self.assertNotIn(run_id, generated_ids)
            self.assertEqual(len(generated_ids), 9)
            # every generated config carries the new code commit and the same protocol hash
            other = next(item for item in result["written"] if item["run_id"] != run_id)
            other_json = json.loads(Path(other["path"]).read_text(encoding="utf-8"))
            self.assertEqual(other_json["v3"]["protocol_hash"], next(e["protocol_hash"] for e in plan_new["plans"] if e["run_id"] == other["run_id"]))
            # a plan with a different protocol_hash must refuse to touch the existing config
            tampered = json.loads(json.dumps(plan_new))
            for entry in tampered["plans"]:
                if entry["run_id"] == run_id:
                    entry["protocol_hash"] = "different-protocol-hash"
            with self.assertRaisesRegex(RuntimeError, "protocol_hash"):
                Q.write_plan_configs(tampered, run_root=rr, code_commit="new-sha")
            self.assertEqual(Path(target).read_bytes(), before)
            # after a code-commit-only update the controller resume path (write_plan_configs) would succeed:
            # generate_config itself refuses overwrite, which is exactly why write_plan_configs keeps the file first
            with self.assertRaises(Exception):
                configgen.generate_config(run_id, out_dir=configs, code_commit="new-sha", seed=train_entry.get("seed"))
            # human plan view reports kept configs clearly
            calls = []
            fake = PlanAndPreflightTests._fake_configgen(None, plan_new, calls)
            args = Q.build_parser().parse_args(["plan", "--run-root", str(rr), "--gpus", "0,1", "--write-configs"])
            with patch.object(Q, "_configgen", return_value=fake), patch.object(Q, "git_commit", return_value="new-sha"):
                code, out, err = quiet(Q.cmd_plan, args, mode="plan")
            self.assertEqual(code, 0, err)
            self.assertIn("configs written", out)
            self.assertIn("kept", out)
            self.assertEqual(Path(target).read_bytes(), before)

    def test_real_configgen_plan_matches_controller_normalization(self):
        try:
            from experiments.alignment.gsrc import configgen
        except Exception as error:  # pragma: no cover - integration is skipped only if configgen is absent
            self.skipTest(f"configgen not available: {error}")
        if not (P.PACKAGE / "configs" / "gsrc_base_50ep.json").is_file():
            self.skipTest("gsrc base config not present")
        with tempfile.TemporaryDirectory() as tmp:
            rr = Path(tmp) / "rr"
            raw = configgen.matrix_plan(rr, paths="configs/paths.local.json", gpus=("0", "1"), code_commit="itest")
            plan = Q.normalize_plan(raw, gpus=("0", "1"), run_root=rr)
            self.assertEqual(len(plan["plans"]), 10)
            self.assertEqual(len(plan["nodes"]), len(raw["nodes"]))
            view = Q.build_plan_view(plan, mode="plan")
            self.assertEqual(len(view["matrix"]), 10)
            self.assertFalse(view["launched"])
            self.assertFalse(Path(rr).exists())
            kinds = {}
            for node in view["nodes"]:
                kinds[node["kind"]] = kinds.get(node["kind"], 0) + 1
                self.assertEqual(set(node["dependencies"]) - {n["node_id"] for n in view["nodes"]}, set())
            baseline_state = view["baseline"]["state"]
            # every logical TTA1 evaluation is either executable (gsrc), reused from E02, or pending behind the baseline
            if baseline_state in ("absent", "reusable"):
                self.assertEqual(kinds.get("eval", 0) + kinds.get("reuse_receipt", 0), 124)
            self.assertEqual(kinds.get("train", 0) + kinds.get("reuse_baseline", 0) + kinds.get("blocked_external", 0), 10)
            for node in view["nodes"]:
                if node["kind"] in ("analysis", "probe"):
                    self.assertIsNone(node["command"])
                    self.assertFalse(node["executable"])
                    self.assertTrue(node["declarative"])
                if node["kind"] == "train":
                    self.assertTrue(node["command"])
                    self.assertTrue(node["executable"])
                    self.assertIn(node["gpu_preferred"], ("0", "1"))
                    argv = node["command"]
                    self.assertEqual(str(argv[argv.index("--master_port") + 1]), str(P.PORT_BY_GPU[node["gpu_preferred"]]))
                    self.assertEqual(node["env"]["CUDA_VISIBLE_DEVICES"], node["gpu_preferred"])
                if node["kind"] == "eval":
                    self.assertEqual(node["role"] in ("last", "best"), True)
                    self.assertEqual(node["condition"] in P.ALL_CONDITIONS, True)
                    self.assertEqual(node["tta"], 1)
                    self.assertEqual(Path(node["output_dir"]).parts[-4:], (node["role"], "tta1", node["condition"], "fused"))
            # retargeting a real configgen train argv to the other card keeps port and --gpu consistent
            train = next(node for node in view["nodes"] if node["kind"] == "train")
            other = "1" if train["gpu_preferred"] == "0" else "0"
            argv, env = Q.retarget_command(train["command"], train["env"], other, preferred_gpu=train["gpu_preferred"])
            self.assertEqual(str(argv[argv.index("--master_port") + 1]), str(P.PORT_BY_GPU[other]))
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], other)
            # a real eval node's completion verifier can be called on its (unrun) plan fields: must fail, never raise
            eval_node = next(node for node in view["nodes"] if node["kind"] == "eval")
            record = {"node_id": eval_node["node_id"], "run_id": eval_node["run_id"], "kind": "eval",
                      "role": eval_node["role"], "tta": 1, "condition": eval_node["condition"], "head": "fused",
                      "heads": eval_node["heads"], "output_dir": eval_node["output_dir"], "protocol_hash": eval_node["protocol_hash"],
                      "weight_hash": "h", "weight_run_id": eval_node["weight_run_id"]}
            result = Q.verify_eval_run(record)
            self.assertFalse(result["ok"])
            self.assertTrue(result["problems"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
