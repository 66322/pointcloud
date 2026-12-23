"""GSRC independent dual-GPU queue controller (no torch / pointcloud_lab import at import time).

Modes (``python -B -m experiments.alignment.gsrc.controller <mode>``, cwd = ``full_training``):

* ``plan``      print the 10-run matrix, nodes, GPU assignment, nominal estimates,
                commands and outputs.  Writes NOTHING by default; ``--write-configs``
                calls ``configgen.generate_config`` for training runs only.
* ``dry-run``   same view for the whole matrix or ``--run-id``; never writes anything,
                every command is printed with ``launched=false``.
* ``preflight`` read-only server/env checks (paths, DINOv2 offline cache, git, GPUs,
                run_root writability, existing state, E02 baseline).  Writes
                ``<run_root>/preflight.json`` only when run_root exists or
                ``--write-preflight`` is given.  Nonzero exit on blockers.
* ``run``       foreground controller (requires Linux for a real run; ``--test-mode``
                is a hidden hook for local smoke tests only).
* ``pause`` / ``stop-dispatch``  write ``<run_root>/dispatch.pause``; the controller
                stops launching but keeps monitoring/running children and exits with
                status ``paused`` once no child is running.  Children are never killed.
* ``resume``    clear the pause flag; run the controller if the controller lock is
                free, otherwise just clear the flag and print.
* ``retry``     requeue failed/interrupted/repair_needed/blocked nodes (manual only;
                artifacts, logs and protocol are never modified).
* ``status``    read-only summary from ``queue_state.json``.
* ``export``    refresh lightweight receipts and write ``results_manifest.json``
                (schema ``gsrc_results_manifest_v1``; 10 runs, 124 logical evals).
* ``report``    ensure the export exists and delegate to ``gsrc.analysis.main``.
* ``benchmark`` forward to ``experiments.alignment.gsrc.benchmark``.

Scheduling contract
-------------------
* One physical GPU hosts at most one job.  A card is free only when its project
  per-GPU lock (``pointcloud_lab.campaign.project_gpu_lock(run_root,
  diagnostic_gpu=gpu)``, the same lock stage-1 diagnostics take) is available AND
  ``nvidia-smi`` reports no compute process on it.  Utilization is never used as an
  occupancy signal.  A busy card only delays the jobs that cannot use another free
  authorized card; the queue never stops another process and never exits because a
  card is busy.
* Training runs single-card, global batch 12; a job planned for GPU0 uses port 29531
  and one planned for GPU1 uses 29532.  If the preferred card is busy the job is
  retargeted to another free authorized card (``--gpu``/``--master_port``/env).
* At most ``--eval-concurrency`` (default 1) I/O-heavy eval/probe jobs run at once;
  training may use both cards.  When only evals remain exactly one runs and the
  other card idles on purpose.
* Priority: (1) resume/requeue of interrupted jobs, (2) core training + core TTA1
  evals, (3) extension (F5, MidKey, J), (4) stress evals, (5) declarative
  probe/analysis nodes (command None: never executed by the queue; run ``report`` /
  the probe CLI explicitly).
* Exit code 0 never proves completion: training and evaluation are verified against
  receipts/weights/records before a node is marked completed.

State under ``<run_root>``: ``queue_state.json`` (atomic, schema
``gsrc_queue_state_v1``), ``queue_events.jsonl``, ``queue_summary.csv`` (atomic),
``queue_health.jsonl``, ``alerts.jsonl``, ``logs/<safe_node_id>.log``,
``receipts/<safe_node_id>.json``.

Recovery: platform shutdown / kill does not auto-restart anything.  A live child is
adopted by pid + ``/proc/<pid>/stat`` starttime + cmdline; a dead child is reconciled
from its artifacts (``model_resume.pth`` / ``_eval_state`` -> pending with
``--resume``; an existing non-empty directory without a usable checkpoint becomes
``repair_needed`` and is never restarted from scratch).  The operator re-runs
``resume`` (or ``run``) on the server after a shutdown.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import protocol as P

STATE_SCHEMA = "gsrc_queue_state_v1"
MANIFEST_SCHEMA = "gsrc_results_manifest_v1"
RECEIPT_SCHEMA = "gsrc_node_receipt_v1"
PLAN_VIEW_SCHEMA = "gsrc_queue_plan_view_v1"
PREFLIGHT_SCHEMA = "gsrc_preflight_v1"
STATUS_SCHEMA = "gsrc_queue_status_v1"
ALERT_SCHEMA = "gsrc_queue_alert_v1"
BENCHMARK_SCHEMA = "gsrc_benchmark_v1"

DONE = {"completed", "reused"}
BAD_TERMINAL = {"failed", "blocked", "repair_needed"}
RETRYABLE = {"failed", "interrupted", "repair_needed", "blocked"}
STATUSES = ("pending", "running", "completed", "failed", "blocked", "interrupted", "repair_needed")
TIER_ORDER = {"core": 0, "extension": 1, "stress": 2, "analysis": 3}
EVAL_KINDS = {"eval", "probe"}
REUSE_KINDS = {"reuse_baseline", "reuse_receipt", "reuse"}
BASELINE_KINDS = {"reuse_baseline", "reuse_receipt", "blocked_external", "reuse"}
TRAIN_KINDS = {"train"}
EXECUTABLE_KINDS = {"train", "eval", "probe", "analysis"}
HEADS = ("fused", "point_head", "closed_vision")
DINO_REPO = "timm/vit_large_patch14_reg4_dinov2.lvd142m"
DEFAULT_PATHS = "configs/paths.local.json"
SOFT_BLOCK_KINDS = {"external_baseline_running", "external_baseline_weights_ready",
                    "dependency_waiting_external_baseline"}
DEPENDENCY_BLOCK_KINDS = {"dependency_failed", "dependency_waiting_external_baseline"}

#: Nominal planning figures only -- taken from F05a/D0 history, never measurements.
NOMINAL_TRAIN_HOURS_PER_RUN = (50.0, 60.0)
NOMINAL_EVAL_HOURS_PER_LOGICAL = (1.5, 2.0)
NOMINAL_NOTE = ("Nominal planning estimates from F05a/D0 history (50-epoch single-card "
                "training ~50-60 GPU-hours; TTA1 logical eval ~1.5-2 h naive, 3 heads, "
                "6019 frames).  The 1.5-2x I/O-path optimization is a goal, not a "
                "guarantee; no measured speedup is claimed before benchmark.py runs on "
                "the server.")


# =========================================================================== basic utils
def iso(ts):
    """Epoch seconds (or None) -> UTC ISO-8601 string."""
    if ts is None:
        return None
    if isinstance(ts, str):
        return ts
    return datetime.fromtimestamp(float(ts), timezone.utc).isoformat(timespec="seconds")


def parse_iso(value):
    if value is None or isinstance(value, (int, float)):
        return None if value is None else float(value)
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:  # noqa: BLE001
            pass
    return str(value)


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=_json_default)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path, text):
    """Write via a unique sibling temp file + ``os.replace`` (same-directory atomic)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
        os.replace(tmp, path)  # atomic same-directory replace; fsync is skipped in the state hot path
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
    return path


def atomic_json(path, payload):
    # compact separators: the state (100+ nodes) is persisted on every transition; pretty-print
    # indentation made CPython's pure-Python encoder ~10x slower and is irrelevant for machines.
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=_json_default) + chr(10)
    return atomic_write_text(path, text)


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, allow_nan=False, default=_json_default) + "\n"
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, NotADirectoryError, json.JSONDecodeError, UnicodeDecodeError):
        return default


def read_text_tail(path, limit=4000):
    try:
        size = Path(path).stat().st_size
    except OSError:
        return ""
    try:
        with open(path, "rb") as handle:
            if size > limit:
                handle.seek(size - limit)
            data = handle.read()
    except OSError:
        return ""
    return data.decode("utf-8", errors="replace")


def safe_node_id(node_id):
    """Filesystem-safe node id used for ``logs/<id>.log`` and ``receipts/<id>.json``."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(node_id)).strip("._-")
    if not cleaned:
        cleaned = "node_" + sha256_text(str(node_id))[:10]
    return cleaned[:180]


def parse_gpus(value):
    if isinstance(value, (list, tuple)):
        parts = [str(item).strip() for item in value]
    else:
        parts = [part.strip() for part in str(value).split(",")]
    parts = [part for part in parts if part != ""]
    if not parts:
        raise ValueError("--gpus must name at least one physical GPU, e.g. 0,1")
    if len(set(parts)) != len(parts):
        raise ValueError(f"--gpus contains duplicates: {parts}")
    for part in parts:
        if not part.isdigit():
            raise ValueError(f"invalid GPU index {part!r}; expected non-negative integers (e.g. 0,1)")
    return tuple(parts)


def _int_or_none(value):
    try:
        if isinstance(value, bool):
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


# =========================================================================== plan / node normalization
def compute_plan_hash(plan):
    """Stable identity of the GSRC matrix for a run root (independent of baseline state)."""
    plans = plan.get("plans") or []
    matrix = []
    if plans:
        for item in plans:
            matrix.append({"run_id": item.get("run_id"), "variant": item.get("variant"),
                           "seed": item.get("seed"), "j_training": item.get("j_training")})
    else:
        matrix = [{"run_id": run["run_id"], "variant": run["variant"],
                   "seed": P.SEEDS.get(run["seed_name"]), "j_training": run["j_training"]}
                  for run in P.RUNS]
    run_root = plan.get("run_root")
    core = {"series": plan.get("series") or P.SERIES,
            "run_root": str(Path(run_root).resolve()) if run_root else "",
            "gpus": [str(gpu) for gpu in (plan.get("gpus") or [])],
            "matrix": matrix}
    return sha256_text(canonical_json(core))


def normalize_plan(raw, *, gpus=None, run_root=None):
    """Defensive normalization of ``configgen.matrix_plan`` output (schema drift tolerant)."""
    if not isinstance(raw, dict):
        raise ValueError("configgen.matrix_plan must return a dict")
    plan = dict(raw)
    plan["series"] = plan.get("series") or P.SERIES
    if run_root is not None:
        plan.setdefault("run_root", str(run_root))
    if gpus is not None:
        plan.setdefault("gpus", [str(item) for item in gpus])
    plan.setdefault("plans", [])
    plan.setdefault("nodes", [])
    plan.setdefault("baseline", {})
    plan.setdefault("warnings", [])
    plan.setdefault("counts", {})
    if not isinstance(plan["plans"], list):
        raise ValueError("plan['plans'] must be a list")
    if not isinstance(plan["nodes"], list):
        raise ValueError("plan['nodes'] must be a list")
    return plan


def normalize_baseline_state(value):
    text = str(value or "").strip().lower()
    if text in {"reusable", "reuse", "ready", "completed", "complete", "ok"}:
        return "reusable"
    if text in {"running", "active", "in_progress"}:
        return "running"
    if text in {"weights_ready", "weights-ready"}:
        return "weights_ready"
    if text in {"incomplete", "partial"}:
        return "incomplete"
    if text in {"repair_needed", "repair", "invalid", "mismatch", "corrupt"}:
        return "repair_needed"
    if text in {"absent", "missing", "none", ""}:
        return "absent"
    return text or "absent"


def compact_baseline(info):
    info = info if isinstance(info, dict) else {}
    keep = ("state", "reusable", "run_id", "run_dir", "config_path", "protocol_hash",
            "weight_hashes", "existing_receipts", "missing_conditions", "reasons", "warnings")
    out = {key: info.get(key) for key in keep}
    out["state"] = normalize_baseline_state(info.get("state"))
    out["reusable"] = bool(info.get("reusable")) or out["state"] == "reusable"
    if not isinstance(out.get("weight_hashes"), dict):
        out["weight_hashes"] = {}
    if not isinstance(out.get("existing_receipts"), dict):
        out["existing_receipts"] = {}
    return out


def _run_tier(run_id, condition=None, fallback=None):
    run = P.RUN_BY_ID.get(run_id)
    base = run["tier"] if run else (fallback or "core")
    if condition in P.STRESS_CONDITIONS and run_id in P.STRESS_RUNS:
        return "stress"
    return base


def normalize_node(raw, *, index=0, plans_by_run=None, plan=None):
    """Turn one configgen node into the queue's immutable node definition."""
    if not isinstance(raw, dict):
        raise ValueError(f"node #{index} is not a dict")
    plan = plan or {}
    plans_by_run = plans_by_run or {}
    node = dict(raw)
    node_id = str(node.get("id") or node.get("node_id") or "").strip()
    if not node_id:
        raise ValueError(f"node #{index} has no id")
    kind = str(node.get("kind") or "train")
    run_id = str(node.get("run_id") or (P.RUN_BY_ID and "GSRC-B0-s1"))
    # generic "reuse" -> the specific configgen kind
    if kind == "reuse":
        kind = "reuse_receipt" if (node.get("role") and node.get("condition")) else "reuse_baseline"
    command = node.get("command")
    if isinstance(command, (tuple, list)):
        command = [str(part) for part in command]
    else:
        command = None
    env = node.get("env") if isinstance(node.get("env"), dict) else {}
    env = {str(key): str(value) for key, value in env.items()}
    deps = node.get("dependencies")
    if deps is None:
        deps = node.get("depends_on") or []
    deps = [str(item) for item in deps]
    cwd = node.get("cwd") or plan.get("cwd") or str(P.ROOT)
    tier = node.get("tier")
    priority = _int_or_none(node.get("priority"))
    if priority is None:
        priority = 10000 + index
    gpu_preferred = node.get("gpu_preferred")
    if gpu_preferred is not None:
        gpu_preferred = str(gpu_preferred)
    out = {
        "node_id": node_id, "id": node_id, "raw_kind": raw.get("kind"), "kind": kind,
        "run_id": run_id, "tier": tier, "priority": priority, "dependencies": deps,
        "gpu_preferred": gpu_preferred, "command": command, "env": env, "cwd": str(cwd),
        "shell": node.get("shell"), "label": node.get("label"),
        "handler": node.get("handler"), "state": node.get("state"),
        "reason": node.get("reason"), "index": index,
        "allow_subset": bool(node.get("allow_subset", False)),
        "allowed_gpus": [str(g) for g in node["allowed_gpus"]] if isinstance(node.get("allowed_gpus"), (list, tuple)) else None,
        "pinned_gpu": str(node["pinned_gpu"]) if node.get("pinned_gpu") is not None else None,
    }
    plan_entry = plans_by_run.get(run_id) or {}
    if kind in ("train",):
        out["job_id"] = str(node.get("job_id") or run_id)
        out["tier"] = tier or _run_tier(run_id, fallback="core")
        output_dirs = node.get("output_dirs") or plan_entry.get("output_dirs") or {}
        weights = output_dirs.get("weights") if isinstance(output_dirs, dict) else {}
        weights = weights if isinstance(weights, dict) else {}
        run_dir = node.get("run_dir") or node.get("output_dir") or plan_entry.get("run_dir")
        best = weights.get("best") or node.get("best_weight") or (str(Path(run_dir) / "model" / "model_best.pth") if run_dir else None)
        last = weights.get("last") or node.get("last_weight") or (str(Path(run_dir) / "model" / "model_last.pth") if run_dir else None)
        resume = weights.get("resume") or node.get("resume_path") or (str(Path(run_dir) / "model" / "model_resume.pth") if run_dir else None)
        out.update({
            "run_dir": str(run_dir) if run_dir else None, "output_dir": str(run_dir) if run_dir else None,
            "output_dirs": {"weights": {"best": str(best) if best else None, "last": str(last) if last else None,
                                        "resume": str(resume) if resume else None}},
            "weights": {"best": str(best) if best else None, "last": str(last) if last else None},
            "resume_path": str(resume) if resume else None,
            "config_path": node.get("config_path") or plan_entry.get("config_path"),
            "protocol_hash": node.get("protocol_hash") or plan_entry.get("protocol_hash"),
            "executable": bool(command) and kind in EXECUTABLE_KINDS,
            "declarative": False, "managed": None,
            "weight_run_id": None, "role": None, "tta": None, "condition": None,
            "head": None, "heads": [], "weight": None, "weight_hash": None,
            "input_protocol": {"kind": "train", "train_view": "six", "epochs": P.EPOCHS,
                                "global_batch": P.GLOBAL_BATCH, "seed": plan_entry.get("seed"),
                                "variant": plan_entry.get("variant"), "layout": plan_entry.get("layout")},
        })
        out["config_identity"] = out["config_path"]
        out["weight_identity"] = {"run_id": run_id, "kind": "train",
                                   "config_path": out["config_path"], "protocol_hash": out["protocol_hash"]}
    elif kind in ("eval", "reuse_receipt"):
        role = str(node.get("role") or "")
        tta = _int_or_none(node.get("tta"))
        tta = 1 if tta is None else tta
        condition = str(node.get("condition") or "")
        head = str(node.get("head") or "fused")
        heads = node.get("heads") if isinstance(node.get("heads"), (list, tuple)) else list(HEADS)
        heads = [str(item) for item in heads]
        if kind == "reuse_receipt" and not heads:
            heads = list(HEADS)
        weight_run_id = str(node.get("weight_run_id") or node.get("source_run_id") or run_id)
        eval_key = f"{run_id}|{role}|tta{tta}|{condition}|{head}"
        out["job_id"] = str(node.get("job_id") or eval_key)
        out["tier"] = tier or _run_tier(run_id, condition if condition in P.STRESS_CONDITIONS else None, "core")
        fused_dir = node.get("output_dir")
        out_root = node.get("out_root") or (str(Path(fused_dir).parent.parent.parent) if fused_dir and head == "fused" else None)
        weight = node.get("weight")
        weight_hash = node.get("weight_hash")
        protocol_hash = node.get("protocol_hash") or plan_entry.get("protocol_hash")
        out.update({
            "role": role, "tta": tta, "condition": condition, "head": head, "heads": heads,
            "eval_key": eval_key, "weight_run_id": weight_run_id, "weight": weight,
            "weight_hash": weight_hash, "protocol_hash": protocol_hash,
            "output_dir": fused_dir, "out_root": out_root,
            "run_dir": node.get("run_dir") or plan_entry.get("run_dir"),
            "config_path": node.get("config") or node.get("config_path") or plan_entry.get("config_path"),
            "receipt_dir": node.get("receipt_dir"),
            "receipt_paths": node.get("receipt_paths") if isinstance(node.get("receipt_paths"), dict) else None,
            "source_run_id": node.get("source_run_id"),
            "executable": bool(command) and kind == "eval",
            "declarative": False,
            "managed": "baseline" if kind == "reuse_receipt" else None,
            "input_protocol": {"kind": "eval", "label_run_id": run_id, "run_id": weight_run_id,
                                "role": role, "tta": tta, "condition": condition, "head": head,
                                "heads": heads, "frames": P.VALIDATION_FRAMES,
                                "allow_subset": bool(node.get("allow_subset", False))},
        })
        out["config_identity"] = out["config_path"]
        out["weight_identity"] = {"run_id": weight_run_id, "role": role, "tta": tta,
                                   "condition": condition, "head": head, "weight_path": weight,
                                   "weight_hash": weight_hash, "protocol_hash": protocol_hash}
    else:
        # reuse_baseline / blocked_external / analysis / probe / unknown
        out["job_id"] = str(node.get("job_id") or run_id)
        if tier is not None:
            out["tier"] = tier
        elif kind in ("reuse_baseline", "blocked_external"):
            out["tier"] = _run_tier(run_id, fallback="core")
        else:
            out["tier"] = "analysis"
        baseline_run_dir = node.get("baseline_run_dir")
        baseline_run_id = node.get("baseline_run_id")
        out.update({
            "run_dir": node.get("run_dir") or node.get("output_dir") or node.get("baseline_run_dir") or plan_entry.get("run_dir"),
            "output_dir": node.get("output_dir") or node.get("run_dir") or node.get("baseline_run_dir"),
            "config_path": node.get("config_path") or node.get("baseline_config_path") or plan_entry.get("config_path"),
            "protocol_hash": node.get("protocol_hash") or plan_entry.get("protocol_hash"),
            "baseline_run_dir": baseline_run_dir, "baseline_run_id": baseline_run_id,
            "baseline_config_path": node.get("baseline_config_path"),
            "weights": node.get("weights") if isinstance(node.get("weights"), dict) else None,
            "weight_hash": node.get("weight_hash"),
            "executable": bool(command) and kind in EXECUTABLE_KINDS,
            "declarative": (not command) and kind not in BASELINE_KINDS,
            "managed": "baseline" if kind in BASELINE_KINDS else None,
            "weight_run_id": None, "role": None, "tta": None, "condition": None,
            "head": None, "heads": [], "weight": None,
            "input_protocol": {"kind": kind, "handler": node.get("handler")},
        })
        out["config_identity"] = out["config_path"]
        out["weight_identity"] = ({"run_id": baseline_run_id, "kind": "train",
                                    "baseline_run_dir": baseline_run_dir}
                                   if kind in ("reuse_baseline", "blocked_external") else None)
    return out


# =========================================================================== GPU retargeting
def _replace_port(argv, old_port, new_port):
    if old_port is None or new_port is None or old_port == new_port:
        return list(argv)
    old, new = str(old_port), str(new_port)
    result = []
    expect_value = False
    for token in argv:
        if expect_value:
            result.append(new if token == old else token)
            expect_value = False
            continue
        if token in ("--master_port", "--master-port", "--port", "--rdzv_port"):
            result.append(token)
            expect_value = True
        elif "=" in token and token.split("=", 1)[0] in ("--master_port", "--master-port", "--port", "--master-port"):
            key, value = token.split("=", 1)
            result.append(f"{key}={new}" if value == old else token)
        else:
            result.append(token)
    return result


def _replace_gpu_flag(argv, gpu):
    result = []
    expect_value = False
    for token in argv:
        if expect_value:
            result.append(str(gpu))
            expect_value = False
            continue
        if token in ("--gpu", "--cuda-device", "--device"):
            result.append(token)
            expect_value = True
        elif "=" in token and token.split("=", 1)[0] in ("--gpu", "--cuda-device"):
            key, _value = token.split("=", 1)
            result.append(f"{key}={gpu}")
        else:
            result.append(token)
    return result


def retarget_command(argv, env, gpu, *, preferred_gpu=None):
    """Return (argv, env) for the physically assigned ``gpu`` (None = CPU-only job).

    A job keeps its planned command when it lands on its preferred card.  When it is
    moved to another free authorized card the ``--gpu`` flag, static master port and
    ``CUDA_VISIBLE_DEVICES`` are rewritten consistently (GPU0 <-> 29531, GPU1 <-> 29532).
    """
    argv = [str(part) for part in (argv or [])]
    env = {str(key): str(value) for key, value in (env or {}).items()}
    if gpu is None:
        env["CUDA_VISIBLE_DEVICES"] = ""
        return argv, env
    gpu = str(gpu)
    old_pref = str(preferred_gpu) if preferred_gpu is not None else env.get("CUDA_VISIBLE_DEVICES")
    old_port = P.PORT_BY_GPU.get(old_pref) if old_pref is not None else None
    new_port = P.PORT_BY_GPU.get(gpu)
    if old_pref == gpu or old_pref is None:
        # planned for this card (or no preferred card): only force visibility and port if a port flag exists
        if env.get("CUDA_VISIBLE_DEVICES") not in (None, gpu):
            env["CUDA_VISIBLE_DEVICES"] = gpu
        if env.get("CUDA_VISIBLE_DEVICES") is None and "CUDA_VISIBLE_DEVICES" in (env if env else {}):
            env["CUDA_VISIBLE_DEVICES"] = gpu
        if env.get("MASTER_PORT") is not None and new_port is not None and old_pref is None:
            old_env_port = env["MASTER_PORT"]
            if old_env_port in {str(p) for p in P.PORT_BY_GPU.values()} and old_env_port != str(new_port):
                env["MASTER_PORT"] = str(new_port)
                argv = _replace_port(argv, old_env_port, str(new_port))
        argv = _replace_gpu_flag(argv, gpu)
        return argv, env
    # moved to a different card
    env["CUDA_VISIBLE_DEVICES"] = gpu
    if old_port is not None and new_port is not None:
        argv = _replace_port(argv, old_port, new_port)
        for key, value in list(env.items()):
            if key in ("MASTER_PORT", "PORT", "TORCHRUN_PORT", "GSRC_PORT") and value == str(old_port):
                env[key] = str(new_port)
    argv = _replace_gpu_flag(argv, gpu)
    return argv, env


# =========================================================================== failure classification
OOM_MARKERS = ("cuda out of memory", "outofmemoryerror", "cuda error: out of memory",
               "cuda error: memory allocation", "cublas_status_alloc_failed")
NONFINITE_MARKERS = ("非有限", "non-finite", "nonfinite", "non finite", "nan/inf", "nan or inf",
                     "loss is nan", "loss became nan", "loss became non-finite", "nan loss",
                     "nan detected", "non-finite loss", "non-finite gradient", "梯度非有限")
DISK_MARKERS = ("no space left on device", "disk full", "disk quota exceeded", "enospc",
                "not enough space on the disk")
MISSING_MARKERS = ("filenotfounderror", "localentrynotfounderror", "missing cache",
                   "no such file or directory", "does not exist", "missing data",
                   "missing path", "not found in the offline cache", "cannot find the file",
                   "could not find", "missing local file", "hf_hub_offline")
IO_MARKERS = ("oserror", "ioerror", "connection reset", "connection aborted", "connection refused",
              "connection error", "timed out", "timeouterror", "timeout expired", "temporarily unavailable",
              "temporary failure", "broken pipe", "transport endpoint", "read timed out",
              "input/output error", "eio", "eagain", "try again", "stale file handle")
SIGNAL_MARKERS = ("keyboardinterrupt", "sigterm", "sigint", "sighup", "terminated by signal",
                  "received signal", "process terminated", "killed by signal", "sigkill",
                  "exit code 137", "exit code 143", "exit code 130")
CODE_MARKERS = ("traceback (most recent call last)", "importerror", "modulenotfounderror",
                "syntaxerror", "assertionerror", "runtimeerror", "attributeerror", "typeerror",
                "valueerror", "keyerror", "indexerror", "nameerror", "filenotfounderror")


def _signal_exit(exit_code):
    if exit_code is None:
        return False
    try:
        code = int(exit_code)
    except (TypeError, ValueError):
        return False
    # POSIX negative return code = killed by signal; 128+N shells; 124 timeout; 137/143/130 kill/term/int
    return code < 0 or code in (124, 129, 130, 137, 143)


def _first_marker_line(text_lower, markers):
    for line in text_lower.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if any(marker in stripped for marker in markers):
            return stripped
    return None


def classify_failure(exit_code, log_tail=""):
    """Classify a failed attempt from exit code + log tail.

    Returns one of: ``oom``, ``nonfinite``, ``interrupted``, ``missing_resource``,
    ``io_transient``, ``code_error``, ``incomplete`` (exit 0 with no failure evidence),
    ``unknown``.  Callers map OOM/nonfinite/code_error to failed (no auto retry),
    missing_resource to blocked, io_transient to a bounded exponential retry and
    interrupted to the resume path.
    """
    text = (log_tail or "").lower()
    if _first_marker_line(text, OOM_MARKERS):
        return "oom"
    if _first_marker_line(text, NONFINITE_MARKERS):
        return "nonfinite"
    if _signal_exit(exit_code) or _first_marker_line(text, SIGNAL_MARKERS):
        return "interrupted"
    if _first_marker_line(text, DISK_MARKERS):
        return "missing_resource"
    if _first_marker_line(text, MISSING_MARKERS):
        return "missing_resource"
    if _first_marker_line(text, IO_MARKERS):
        return "io_transient"
    if _first_marker_line(text, CODE_MARKERS):
        return "code_error"
    if exit_code is None:
        return "unknown"
    try:
        code = int(exit_code)
    except (TypeError, ValueError):
        return "unknown"
    if code == 0:
        return "incomplete"
    return "unknown"


# =========================================================================== completion verification
def default_weight_hash(path):
    """Lazily compute the V3 state-dict SHA-256 of a checkpoint (imports torch only here)."""
    from experiments.v3 import checkpoint as v3ck

    payload = v3ck.read_checkpoint(path)
    return v3ck.state_dict_sha256(payload)


def resolve_weight_paths(node):
    """(best, last) absolute paths for a training node (from plan output_dirs or defaults)."""
    run_dir = Path(node.get("run_dir") or node.get("output_dir") or "")
    weights = node.get("weights") or {}
    if not weights and isinstance(node.get("output_dirs"), dict):
        weights = node["output_dirs"].get("weights") or {}
    best = weights.get("best") if isinstance(weights, dict) else None
    last = weights.get("last") if isinstance(weights, dict) else None
    best = Path(best) if best else run_dir / "model" / "model_best.pth"
    last = Path(last) if last else run_dir / "model" / "model_last.pth"
    return best, last


def resolve_resume_path(node):
    run_dir = Path(node.get("run_dir") or node.get("output_dir") or "")
    weights = {}
    if isinstance(node.get("output_dirs"), dict):
        weights = node["output_dirs"].get("weights") or {}
    resume = weights.get("resume") if isinstance(weights, dict) else None
    return Path(resume) if resume else run_dir / "model" / "model_resume.pth"


def _epochs_csv_problem(run_dir, expected_epochs):
    path = Path(run_dir) / "epochs.csv"
    if not path.is_file():
        return "epochs.csv missing", None
    try:
        with open(path, "r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        return f"epochs.csv unreadable: {type(error).__name__}: {error}", None
    if not rows:
        return "epochs.csv is empty", None
    header = [str(item).strip() for item in rows[0]]
    if "epoch" not in header:
        return "epochs.csv has no epoch column", None
    column = header.index("epoch")
    seen = []
    for line_number, values in enumerate(rows[1:], start=2):
        if not values or all(value == "" for value in values):
            continue
        if len(values) != len(header):
            return f"epochs.csv line {line_number} has {len(values)} columns != {len(header)}", None
        try:
            seen.append(int(values[column]))
        except (TypeError, ValueError):
            return f"epochs.csv line {line_number} has invalid epoch {values[column]!r}", None
    expected = set(range(1, int(expected_epochs) + 1))
    duplicates = sorted({value for value in seen if seen.count(value) > 1})
    missing = sorted(expected - set(seen))
    extra = sorted(set(seen) - expected)
    problems = []
    if duplicates:
        problems.append(f"epochs.csv duplicate epochs {duplicates}")
    if missing:
        problems.append(f"epochs.csv missing epochs {missing}")
    if extra:
        problems.append(f"epochs.csv has epochs beyond {expected_epochs}: {extra}")
    return ("; ".join(problems) if problems else None), len(seen)


_SCENE_KEY = re.compile(r"^epoch_(\d+)(?:_|$)")
_SCENE_ARCHIVE = re.compile(r"^epoch_(\d+)\.npz$")


def _scene_epochs(run_dir):
    import numpy as np  # lazy: verification only

    path = Path(run_dir) / "scene_confusion.npz"
    if not path.is_file():
        return None, "scene_confusion.npz missing"
    try:
        with np.load(path, allow_pickle=False) as saved:
            files = list(saved.files)
            present = set()
            for key in files:
                match = _SCENE_KEY.match(key)
                if match:
                    present.add(int(match.group(1)))
            if "epoch" in files:
                try:
                    latest = int(np.asarray(saved["epoch"]).reshape(-1)[0])
                except (TypeError, ValueError, IndexError):
                    latest = None
                if latest is not None and latest > 0:
                    present.add(latest)
    except Exception as error:  # noqa: BLE001 - corrupt npz is a verification problem
        return None, f"scene_confusion.npz unreadable: {type(error).__name__}: {error}"
    archive_dir = path.parent / "scenes"
    if archive_dir.is_dir():
        for archive in archive_dir.glob("epoch_*.npz"):
            match = _SCENE_ARCHIVE.match(archive.name)
            if match:
                present.add(int(match.group(1)))
    return present, None


def verify_training_run(node, *, weight_hasher=None, expected_epochs=P.EPOCHS):
    """Verify a training node's full completion from disk (never trusts exit code 0).

    Requires: ``completion.json`` status=completed, full_protocol=True,
    completed_epochs==50, run_id/protocol_hash match, best+last weights exist,
    ``epochs.csv`` has exactly epochs 1..50, ``scene_confusion.npz`` has epoch
    matrices 1..50 and both weight files hash to the completion roles' weight_hash.
    ``weight_hasher`` is injectable (synthetic tests); default lazily uses
    ``experiments.v3.checkpoint.state_dict_sha256``.
    """
    problems = []
    run_dir = Path(node.get("run_dir") or node.get("output_dir") or "")
    completion_path = run_dir / "completion.json"
    completion = read_json(completion_path)
    if not isinstance(completion, dict):
        return {"ok": False, "problems": [f"completion.json missing or unreadable: {completion_path}"],
                "receipt": {"completion_path": str(completion_path)}}
    if completion.get("status") != "completed":
        problems.append(f"completion.json status={completion.get('status')!r} (expected 'completed')")
    if completion.get("full_protocol") is not True:
        problems.append("completion.json full_protocol is not true")
    completed_epochs = _int_or_none(completion.get("completed_epochs"))
    if completed_epochs != int(expected_epochs):
        problems.append(f"completion.json completed_epochs={completion.get('completed_epochs')!r} != {int(expected_epochs)}")
    if node.get("run_id") and completion.get("run_id") != node.get("run_id"):
        problems.append(f"completion.json run_id={completion.get('run_id')!r} != node run_id={node.get('run_id')!r}")
    if node.get("protocol_hash") and completion.get("protocol_hash") != node.get("protocol_hash"):
        problems.append("completion.json protocol_hash does not match the planned protocol_hash")
    roles = completion.get("roles") if isinstance(completion.get("roles"), dict) else {}
    best, last = resolve_weight_paths(node)
    hashes = {}
    weight_files = {"best": best, "last": last}
    for role, path in weight_files.items():
        entry = roles.get(role) if isinstance(roles.get(role), dict) else {}
        expected_hash = entry.get("weight_hash")
        if not expected_hash:
            problems.append(f"completion.json has no roles.{role}.weight_hash")
        top_hash = completion.get(f"{role}_weight_hash")
        if top_hash is not None and expected_hash is not None and top_hash != expected_hash:
            problems.append(f"completion.json {role}_weight_hash != roles.{role}.weight_hash")
        if not path.is_file():
            problems.append(f"{role} weight file missing: {path}")
            continue
        if expected_hash:
            try:
                actual = (weight_hasher or default_weight_hash)(path)
            except Exception as error:  # noqa: BLE001 - unreadable weight is a verification problem
                problems.append(f"{role} weight unreadable for hashing: {type(error).__name__}: {error}")
                continue
            hashes[role] = actual
            if actual != expected_hash:
                problems.append(f"{role} weight hash {actual[:16]}... != completion roles.{role}.weight_hash {str(expected_hash)[:16]}...")
    csv_problem, csv_rows = _epochs_csv_problem(run_dir, expected_epochs)
    if csv_problem:
        problems.append(csv_problem)
    scene_problem = None
    scene_epochs = None
    try:
        scene_epochs, scene_problem = _scene_epochs(run_dir)
    except Exception as error:  # e.g. numpy unavailable
        scene_problem = f"scene_confusion.npz cannot be checked: {type(error).__name__}: {error}"
    if scene_problem:
        problems.append(scene_problem)
    elif scene_epochs is not None:
        missing_scene = sorted(set(range(1, int(expected_epochs) + 1)) - scene_epochs)
        if missing_scene:
            problems.append(f"scene_confusion.npz missing epoch matrices {missing_scene}")
    receipt = {
        "completion_path": str(completion_path),
        "completion_status": completion.get("status"),
        "full_protocol": completion.get("full_protocol") is True,
        "completed_epochs": completed_epochs,
        "expected_epochs": int(expected_epochs),
        "epochs_rows": csv_rows,
        "scene_epochs": len(scene_epochs) if scene_epochs is not None else None,
        "weight_hashes": {role: (roles.get(role) or {}).get("weight_hash") for role in ("best", "last")},
        "computed_weight_hashes": hashes,
        "weights": {"best": str(best), "last": str(last)},
        "run_dir": str(run_dir),
    }
    return {"ok": not problems, "problems": problems, "receipt": receipt}


def _eval_head_paths(node, head, receipt_paths):
    """Return (status_path, summary_path, head_dir) for one eval head."""
    override = receipt_paths.get(head) if isinstance(receipt_paths, dict) else None
    if isinstance(override, dict) and override.get("status") and override.get("summary"):
        status_path = Path(override["status"])
        return status_path, Path(override["summary"]), status_path.parent
    fused_dir = Path(node.get("output_dir") or "")
    if node.get("kind") == "reuse_receipt" and node.get("receipt_dir"):
        base = Path(node["receipt_dir"])
    else:
        base = fused_dir
    head_dir = base if head == "fused" else base.parent / head
    return head_dir / "status.json", head_dir / "summary.json", head_dir


def _check_identity_marker(head_dir, *, run_id, role, tta, protocol_hash, problems, head):
    for marker_name in (".v3_eval_identity.json", "eval_identity.json", ".gsrc_eval_identity.json"):
        marker = Path(head_dir) / marker_name
        if not marker.is_file():
            continue
        saved = read_json(marker)
        if not isinstance(saved, dict):
            problems.append(f"{head}: identity marker {marker_name} unreadable")
            continue
        identity = saved.get("identity") if isinstance(saved.get("identity"), dict) else saved
        for key, expected in (("run_id", run_id), ("role", role), ("tta", tta), ("protocol_hash", protocol_hash)):
            if key in identity and expected is not None and identity.get(key) != expected:
                problems.append(f"{head}: identity marker {marker_name} {key}={identity.get(key)!r} != {expected!r}")


def verify_eval_run(node, *, allow_subset=None):
    """Verify one logical TTA1 evaluation: all 3 heads completed with matching identity.

    Checks per head (fused / point_head / closed_vision): ``status.json`` status
    completed with head/role/tta/condition; ``summary.json`` ``v3_weight`` matching
    weight run_id (GSRC run, or E02 run_id for reused baseline weights), role, tta,
    protocol_hash and weight_hash; ``frames == 6019`` unless allow_subset; distinct
    per-head identity directories and consistent identity markers when present.
    """
    problems = []
    heads = [str(item) for item in (node.get("heads") or HEADS)]
    role = node.get("role")
    tta = _int_or_none(node.get("tta"))
    tta = 1 if tta is None else tta
    condition = node.get("condition")
    expected_run = str(node.get("weight_run_id") or node.get("source_run_id") or node.get("run_id"))
    node_run_id = str(node.get("run_id") or "")
    protocol_hash = node.get("protocol_hash")
    weight_hash = node.get("weight_hash")
    subset_ok = node.get("allow_subset", False) if allow_subset is None else allow_subset
    # Counterfactual/ablation runs must never be accepted as formal receipts.  Formal
    # nodes have both switches false; producer summaries/statuses must agree.
    expected_forced = bool(node.get("forced_lambda_zero", False))
    expected_skip = bool(node.get("skip_vision", False))
    is_reuse_receipt = node.get("kind") == "reuse_receipt"
    if expected_forced or expected_skip:
        problems.append("formal eval node requests forced_lambda_zero/skip_vision; counterfactual or "
                        "skip-vision runs must use an isolated directory and are not formal receipts")
    if is_reuse_receipt:
        if node.get("source_run_id") and str(node.get("source_run_id")) != expected_run:
            problems.append(f"reuse_receipt source_run_id={node.get('source_run_id')!r} != weight_run_id={expected_run!r}")
        if node_run_id and expected_run == node_run_id:
            problems.append("reuse_receipt weight_run_id must be the baseline run id, not this run")
    elif node.get("baseline_reused") or node.get("source_run_id"):
        if node_run_id and expected_run == node_run_id:
            problems.append("reused-baseline eval node must use the baseline weight_run_id")
    elif node_run_id and expected_run != node_run_id:
        problems.append(f"eval weight_run_id={expected_run!r} != run_id={node_run_id!r} without reuse identity")
    receipt_paths = node.get("receipt_paths") if isinstance(node.get("receipt_paths"), dict) else {}
    if node.get("kind") == "reuse_receipt":
        source = "e02_reused"
    elif node.get("source_run_id"):
        source = "e02_reused"
    else:
        source = "gsrc"
    head_receipts = {}
    fused_summary_path = None
    frames_seen = None
    seen_dirs = set()
    if not weight_hash:
        problems.append("expected weight_hash is not established for this eval node")
    for head in heads:
        status_path, summary_path, head_dir = _eval_head_paths(node, head, receipt_paths)
        if head == "fused" or fused_summary_path is None:
            fused_summary_path = str(summary_path)
        if not head_dir.is_dir():
            problems.append(f"{head}: output directory missing: {head_dir}")
            continue
        resolved_dir = str(head_dir.resolve())
        if resolved_dir in seen_dirs:
            problems.append(f"{head}: shares output directory with another head: {head_dir}")
        seen_dirs.add(resolved_dir)
        status = read_json(status_path)
        summary = read_json(summary_path)
        entry = {"status_path": str(status_path), "summary_path": str(summary_path), "dir": str(head_dir)}
        if not isinstance(status, dict):
            problems.append(f"{head}: status.json missing or unreadable: {status_path}")
        else:
            if status.get("status") != "completed":
                problems.append(f"{head}: status={status.get('status')!r} (expected 'completed')")
            for key, expected in (("head", head), ("role", role), ("tta", tta), ("condition", condition)):
                if expected is not None and status.get(key) != expected:
                    problems.append(f"{head}: status.json {key}={status.get(key)!r} != {expected!r}")
            for key, expected in (("forced_lambda_zero", expected_forced), ("skipped_vision", expected_skip)):
                if is_reuse_receipt and key not in status:
                    continue
                if status.get(key) is not expected:
                    problems.append(f"{head}: status.json {key}={status.get(key)!r} != {expected!r}")
            entry["status"] = status.get("status")
        if not isinstance(summary, dict):
            problems.append(f"{head}: summary.json missing or unreadable: {summary_path}")
            head_receipts[head] = entry
            continue
        identity = summary.get("v3_weight") if isinstance(summary.get("v3_weight"), dict) else {}
        for key, expected in (("forced_lambda_zero", expected_forced), ("skipped_vision", expected_skip)):
            if is_reuse_receipt and key not in summary:
                continue
            if summary.get(key) is not expected:
                problems.append(f"{head}: summary.json {key}={summary.get(key)!r} != {expected!r}")
        gsrc_summary = summary.get("gsrc") if isinstance(summary.get("gsrc"), dict) else None
        if gsrc_summary is not None and "forced_lambda_zero" in gsrc_summary \
                and gsrc_summary.get("forced_lambda_zero") is not expected_forced:
            problems.append(f"{head}: summary.gsrc.forced_lambda_zero={gsrc_summary.get('forced_lambda_zero')!r} "
                            f"!= {expected_forced!r}")
        for key, expected in (("run_id", expected_run), ("role", role), ("tta", tta),
                              ("protocol_hash", protocol_hash), ("weight_hash", weight_hash)):
            if expected is None:
                continue
            if identity.get(key) != expected:
                problems.append(f"{head}: summary v3_weight.{key}={identity.get(key)!r} != {expected!r}")
        frames = _int_or_none(summary.get("frames"))
        if frames is None:
            problems.append(f"{head}: summary.json has no integer frames")
        elif subset_ok:
            if frames <= 0:
                problems.append(f"{head}: summary.json frames={frames} is not positive")
        elif frames != P.VALIDATION_FRAMES:
            problems.append(f"{head}: summary.json frames={frames} != {P.VALIDATION_FRAMES} (allow_subset not set)")
        if head == "fused":
            frames_seen = frames
        entry.update({"weight_hash": identity.get("weight_hash"), "frames": frames})
        _check_identity_marker(head_dir, run_id=expected_run, role=role, tta=tta,
                               protocol_hash=protocol_hash, problems=problems, head=head)
        head_receipts[head] = entry
    eval_key = node.get("eval_key") or f"{node.get('run_id')}|{role}|tta{tta}|{condition}|fused"
    receipt = {
        "source": source, "eval_key": eval_key, "run_id": node.get("run_id"),
        "weight_run_id": expected_run, "role": role, "tta": tta, "condition": condition,
        "head": "fused", "heads": heads, "protocol_hash": protocol_hash,
        "weight_hash": weight_hash, "frames": frames_seen, "allow_subset": bool(subset_ok),
        "summary_path": fused_summary_path, "output_dir": node.get("output_dir"),
        "heads_detail": head_receipts,
    }
    if node.get("kind") == "reuse_receipt" or node.get("receipt_dir"):
        receipt["reused_from"] = node.get("receipt_dir")
        receipt["source_run_id"] = node.get("source_run_id") or expected_run
    return {"ok": not problems, "problems": problems, "receipt": receipt}


# =========================================================================== default hooks (process / GPU / notification / metrics)
def proc_start_token(pid):
    """Linux /proc/<pid>/stat field 22 (starttime) or None when unavailable."""
    try:
        raw = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        return None
    try:
        rest = raw.rsplit(")", 1)[1].split()
        return rest[19]
    except (IndexError, ValueError):
        return None


def default_process_alive(pid, start_token=None, node=None):
    """True when ``pid`` is alive, its /proc starttime matches and its cmdline names the job."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    current_token = proc_start_token(pid)
    if start_token and current_token and str(start_token) != str(current_token):
        return False
    cmdline_path = Path(f"/proc/{pid}/cmdline")
    if not cmdline_path.is_file():
        # non-Linux / hidepid: pid (+ start token when known) is the best evidence available
        return True
    try:
        raw = cmdline_path.read_bytes()
    except OSError:
        return True
    args = [os.fsdecode(part) for part in raw.split(b"\0") if part]
    if not args:
        return False
    node = node or {}
    markers = []
    for key in ("run_dir", "output_dir", "out_root", "config_path"):
        value = node.get(key)
        if value:
            markers.append(str(value))
    if not markers:
        return True
    joined = " ".join(args)
    return any(marker in joined or any(marker in arg for arg in args) for marker in markers)


class SubprocessHandle:
    """Thin Popen wrapper returned by the default launcher."""

    def __init__(self, proc, log_handle):
        self.proc = proc
        self.pid = proc.pid
        self._log = log_handle
        self.returncode = None

    def poll(self):
        code = self.proc.poll()
        if code is not None:
            self.returncode = code
        return code

    def close(self):
        with contextlib.suppress(Exception):
            self._log.close()

    def terminate(self):
        with contextlib.suppress(Exception):
            self.proc.terminate()


def default_launch(payload):
    """Popen a node: argv, merged env, cwd, stdout/stderr appended to the node log."""
    log_path = Path(payload["log_path"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({str(k): str(v) for k, v in (payload.get("env") or {}).items()})
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    handle = open(log_path, "ab")
    header = (f"\n===== gsrc queue launch {iso(payload.get('now'))} node={payload.get('node_id')} "
              f"gpu={payload.get('gpu')} attempt={payload.get('attempt')} =====\n"
              f"$ {shlex.join(payload['argv'])}\n").encode("utf-8")
    handle.write(header)
    handle.flush()
    kwargs = {"cwd": payload.get("cwd") or str(P.ROOT), "env": env, "stdout": handle,
              "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL}
    if os.name == "posix":
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(payload["argv"], **kwargs)
    except BaseException:
        handle.close()
        raise
    return SubprocessHandle(proc, handle)


def _parse_nvidia_csv_line(line):
    return [part.strip() for part in line.split(",")]


def _to_float_or_none(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if value == value else None  # NaN -> None


def nvidia_smi_probe(gpus):
    """Query compute PIDs + utilization/power/memory for the authorized GPUs (read-only).

    Returns ``{gpu: {"ok": bool, "compute_pids": [...], "utilization_gpu": pct|None,
    "power_draw_w": W|None, "memory_used_mb": MB|None, "memory_total_mb": MB|None,
    "error": str|None}}``.  ``ok=False`` means occupancy is unknown -> the card is
    treated as busy (never launched on) and an alert is raised.
    """
    result = {str(gpu): {"ok": True, "compute_pids": [], "utilization_gpu": None,
                         "power_draw_w": None, "memory_used_mb": None, "memory_total_mb": None,
                         "error": None} for gpu in gpus}
    try:
        stats = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,power.draw,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        for entry in result.values():
            entry["ok"] = False
            entry["error"] = f"nvidia-smi unavailable: {type(error).__name__}: {error}"
        return result
    if stats.returncode == 0:
        for line in stats.stdout.splitlines():
            parts = _parse_nvidia_csv_line(line)
            if len(parts) < 5 or parts[0] not in result:
                continue
            entry = result[parts[0]]
            entry["utilization_gpu"] = _to_float_or_none(parts[1])
            entry["power_draw_w"] = _to_float_or_none(parts[2])
            entry["memory_used_mb"] = _to_float_or_none(parts[3])
            entry["memory_total_mb"] = _to_float_or_none(parts[4])
    for gpu, entry in result.items():
        try:
            query = subprocess.run(
                ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=False)
        except (OSError, subprocess.SubprocessError) as error:
            entry["ok"] = False
            entry["error"] = f"nvidia-smi compute query failed: {type(error).__name__}: {error}"
            continue
        if query.returncode != 0:
            entry["ok"] = False
            entry["error"] = f"nvidia-smi compute query failed: {(query.stderr or '').strip()[:200]}"
            continue
        pids = []
        for line in query.stdout.splitlines():
            for token in re.findall(r"\d+", line):
                pids.append(int(token))
        entry["compute_pids"] = pids
        if not pids and entry["utilization_gpu"] is None and stats.returncode != 0:
            entry["ok"] = False
            entry["error"] = f"nvidia-smi stats query failed: {(stats.stderr or '').strip()[:200]}"
    return result


def _read_meminfo():
    info = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition(":")
            parts = rest.strip().split()
            if parts and parts[0].isdigit():
                info[key] = int(parts[0])  # kB
    except OSError:
        return None
    return info


def system_metrics(run_root):
    """CPU / memory / disk watermarks using os, /proc and shutil (no third-party deps)."""
    metrics = {"cpu_count": os.cpu_count(), "loadavg": None, "cpu_percent": None,
               "memory": None, "disk": None, "watermarks": {}}
    with contextlib.suppress(OSError, AttributeError):
        metrics["loadavg"] = [round(value, 3) for value in os.getloadavg()]
    meminfo = _read_meminfo()
    if meminfo:
        total = meminfo.get("MemTotal")
        available = meminfo.get("MemAvailable", meminfo.get("MemFree"))
        if total and available is not None:
            used_pct = round(100.0 * (total - available) / total, 2)
            metrics["memory"] = {"total_gb": round(total / 1048576.0, 2),
                                 "available_gb": round(available / 1048576.0, 2),
                                 "used_pct": used_pct}
    try:
        usage = shutil.disk_usage(str(run_root if Path(run_root).exists() else Path(run_root).parent))
        metrics["disk"] = {"path": str(run_root), "total_gb": round(usage.total / 1e9, 2),
                           "free_gb": round(usage.free / 1e9, 2),
                           "used_pct": round(100.0 * usage.used / usage.total, 2)}
    except OSError:
        pass
    watermarks = {}
    if metrics["memory"] and metrics["memory"]["used_pct"] >= 95.0:
        watermarks["memory_high"] = True
    if metrics["disk"] and metrics["disk"]["free_gb"] < 20.0:
        watermarks["disk_low"] = True
    metrics["watermarks"] = watermarks
    return metrics


def default_notify(command, payload):
    """Invoke ``--notify-command`` / GSRC_NOTIFY_COMMAND safely (argv, no shell) with JSON."""
    try:
        argv = shlex.split(str(command))
    except ValueError as error:
        return {"ok": False, "error": f"cannot parse notify command: {error}"}
    if not argv:
        return {"ok": False, "error": "empty notify command"}
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False, default=_json_default)
    try:
        completed = subprocess.run(argv + [body], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}
    return {"ok": completed.returncode == 0, "returncode": completed.returncode,
            "stdout_tail": (completed.stdout or "")[-500:], "stderr_tail": (completed.stderr or "")[-500:]}


@dataclass
class Hooks:
    """Injectable side effects and clock for the controller (tests replace any field)."""
    run_root: Path
    test_mode: bool = False
    now: object = time.time
    sleep: object = time.sleep
    probe_gpus: object = None
    acquire_gpu_lock: object = None
    release_gpu_lock: object = None
    launch: object = None
    process_alive: object = None
    process_start_token: object = proc_start_token
    read_log_tail: object = None
    verify_training: object = None
    verify_eval: object = None
    probe_baseline: object = None
    expand_plan: object = None
    notify: object = None
    system_metrics: object = None
    controller_lock: object = None
    controller_lock_held: object = None

    def __post_init__(self):
        self.run_root = Path(self.run_root)
        if self.read_log_tail is None:
            self.read_log_tail = lambda path, limit=4000: read_text_tail(path, limit)
        if self.verify_training is None:
            self.verify_training = lambda node: verify_training_run(node)
        if self.verify_eval is None:
            self.verify_eval = lambda node: verify_eval_run(node)
        if self.notify is None:
            self.notify = default_notify
        if self.process_alive is None:
            self.process_alive = default_process_alive
        if self.launch is None:
            self.launch = default_launch
        if self.system_metrics is None:
            self.system_metrics = lambda: system_metrics(self.run_root)


def _campaign():
    root = str(P.ROOT.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    from pointcloud_lab import campaign
    return campaign


def make_hooks(run_root, *, test_mode=False, notify_command=None):
    """Build default hooks; in test_mode GPU/project-lock probes are inert (no nvidia-smi)."""
    run_root = Path(run_root)
    hooks = Hooks(run_root=run_root, test_mode=bool(test_mode))
    held = {}
    if test_mode:
        hooks.probe_gpus = lambda gpus: {str(gpu): {"ok": True, "compute_pids": [],
                                                    "utilization_gpu": 0.0, "power_draw_w": 0.0,
                                                    "memory_used_mb": 0.0, "memory_total_mb": 0.0,
                                                    "error": None} for gpu in gpus}
        hooks.acquire_gpu_lock = lambda gpu: held.setdefault(str(gpu), True)
        hooks.release_gpu_lock = lambda gpu: held.pop(str(gpu), None)
    else:
        hooks.probe_gpus = nvidia_smi_probe

        def acquire(gpu):
            gpu = str(gpu)
            if gpu in held:
                return True
            try:
                stream = _campaign().project_gpu_lock(run_root, diagnostic_gpu=gpu)
            except RuntimeError:
                return False
            held[gpu] = stream
            return True

        def release(gpu):
            stream = held.pop(str(gpu), None)
            if stream is not None:
                with contextlib.suppress(Exception):
                    stream.close()

        hooks.acquire_gpu_lock = acquire
        hooks.release_gpu_lock = release
    return hooks


# =========================================================================== plan / config helpers
def _configgen():
    from . import configgen

    return configgen


def git_commit(cwd=None):
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(cwd or P.ROOT), capture_output=True,
                             text=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None


def resolve_baseline_arg(configgen, run_root, baseline_run=None, baseline_config=None):
    """Build the ``baseline=`` argument for matrix_plan from CLI flags (None = auto-discover)."""
    if not baseline_run and not baseline_config:
        return None
    return configgen.discover_baseline(run_root, explicit_run=baseline_run,
                                       explicit_config=baseline_config, verify_weights=True)


def build_raw_plan(*, run_root, paths=DEFAULT_PATHS, gpus=("0", "1"), baseline_run=None,
                   baseline_config=None, code_commit=None, configgen=None):
    cg = configgen or _configgen()
    run_root = Path(run_root).resolve()
    baseline = resolve_baseline_arg(cg, run_root, baseline_run, baseline_config)
    raw = cg.matrix_plan(run_root, paths=str(paths), gpus=tuple(gpus), baseline=baseline,
                         code_commit=code_commit)
    return normalize_plan(raw, gpus=gpus, run_root=run_root)


def write_plan_configs(plan, *, run_root, code_commit=None, configgen=None):
    """Write/keep training configs; resume-safe across code updates.

    For every plan that actually trains (baseline-reuse / blocked runs need no new
    config): if ``<config_dir>/<run_id>.json`` already exists and its
    ``v3.protocol_hash`` equals the planned ``protocol_hash``, the existing file is
    kept untouched (``code_commit`` is hash-excluded, so a controller resumed after a
    code update must not regenerate/refuse it); a missing file is generated via
    ``configgen.generate_config``; an existing file with a different protocol_hash is
    a hard config error (nothing is overwritten).
    """
    cg = configgen or _configgen()
    run_root = Path(run_root).resolve()
    config_dir = Path(plan.get("config_dir") or (run_root / "configs"))
    written, kept, skipped = [], [], []
    for entry in plan.get("plans", []):
        run_id = entry.get("run_id")
        if not run_id:
            continue
        if not entry.get("train_command"):
            skipped.append(run_id)  # baseline-reuse / blocked: no new GSRC config needed
            continue
        target_path = Path(entry.get("config_path") or (config_dir / f"{run_id}.json"))
        planned_hash = entry.get("protocol_hash")
        if target_path.is_file():
            existing = read_json(target_path)
            existing_hash = None
            if isinstance(existing, dict):
                existing_hash = (existing.get("v3") or {}).get("protocol_hash") or existing.get("protocol_hash")
            if existing_hash and planned_hash and existing_hash == planned_hash:
                kept.append({"run_id": run_id, "path": str(target_path), "protocol_hash": existing_hash,
                             "reason": "existing config protocol_hash matches the plan; kept (not rewritten)"})
                continue
            if existing_hash and planned_hash and existing_hash != planned_hash:
                raise RuntimeError(
                    f"existing config {target_path} has protocol_hash {str(existing_hash)[:16]}... but the plan "
                    f"expects {str(planned_hash)[:16]}... for {run_id}; refusing to overwrite/regenerate. "
                    "Use a fresh --run-root or re-plan (protocol/config changes are never silent).")
            # existing file unreadable or without a v3 hash: fall through to generate_config (it refuses overwrite)
        target = cg.generate_config(run_id, out_dir=config_dir, code_commit=code_commit, seed=entry.get("seed"))
        produced = Path(target) if target is not None else target_path
        if not produced.is_file():
            raise RuntimeError(f"generate_config did not create {produced}")
        if Path(produced).resolve() != target_path.resolve():
            raise RuntimeError(f"generated config {produced} differs from planned {target_path}")
        written.append({"run_id": run_id, "path": str(produced)})
    return {"written": written, "kept": kept, "skipped": skipped, "config_dir": str(config_dir)}


def nominal_estimates(plan, node_defs):
    train_runs = [entry for entry in plan.get("plans", []) if entry.get("train_command")]
    evals = [node for node in node_defs if node["kind"] == "eval"]
    reused = [node for node in node_defs if node["kind"] == "reuse_receipt"]
    n_train = len(train_runs)
    n_eval = len(evals)
    n_reuse = len(reused)
    n_gpus = max(1, len(plan.get("gpus") or ["0", "1"]))
    train_low = n_train * NOMINAL_TRAIN_HOURS_PER_RUN[0]
    train_high = n_train * NOMINAL_TRAIN_HOURS_PER_RUN[1]
    eval_low = n_eval * NOMINAL_EVAL_HOURS_PER_LOGICAL[0]
    eval_high = n_eval * NOMINAL_EVAL_HOURS_PER_LOGICAL[1]
    # Training can use all authorized cards; eval-concurrency=1 serializes I/O-heavy evals.
    wall_low = train_low / n_gpus + eval_low
    wall_high = train_high / n_gpus + eval_high
    return {
        "label": "nominal planning estimates only - NOT measurements",
        "basis": NOMINAL_NOTE,
        "train_runs_planned": n_train,
        "train_gpu_hours_nominal": [train_low, train_high],
        "logical_evals_planned": n_eval,
        "logical_evals_reused_from_e02": n_reuse,
        "logical_evals_expected_total": P.EXPECTED_STANDARD_EVALS + P.EXPECTED_STRESS_EVALS,
        "eval_gpu_hours_nominal_naive": [eval_low, eval_high],
        "eval_concurrency": 1,
        "two_card_wall_hours_nominal": [round(wall_low, 1), round(wall_high, 1)],
        "optimized_goal": "eval I/O path 1.5-2x is an optimization goal; not guaranteed and not measured",
        "speedup_claimed": None,
        "notes": [
            "Train: ~50-60 GPU-hours per 50-epoch single-card run (F05a/D0 history).",
            "Eval: ~1.5-2 h per logical TTA1 evaluation naive (3 heads, 6019 frames); evals are serialized by eval-concurrency=1.",
            "E02-reused receipts need no GPU time; missing yaw conditions are scheduled.",
            "No speedup is claimed until experiments.alignment.gsrc.benchmark runs on real GPUs.",
        ],
    }


def build_plan_view(plan, *, mode="plan", run_id=None, configs=None):
    """JSON-ready view of a plan/dry-run (no state, no launch)."""
    plans_by_run = {entry.get("run_id"): entry for entry in plan.get("plans", [])}
    node_defs = []
    for index, raw in enumerate(plan.get("nodes", [])):
        node = normalize_node(raw, index=index, plans_by_run=plans_by_run, plan=plan)
        if run_id is not None and node["run_id"] != run_id and node.get("weight_run_id") != run_id:
            # single-run dry-run: keep the run's train/eval/reuse/analysis nodes (analysis:series excluded)
            if node["node_id"] != f"analysis:{run_id}":
                continue
        node_defs.append(node)
    selected_plans = plan.get("plans", [])
    if run_id is not None:
        selected_plans = [entry for entry in selected_plans if entry.get("run_id") == run_id]
        if not selected_plans:
            raise ValueError(f"unknown run_id {run_id!r}; planned runs: {[e.get('run_id') for e in plan.get('plans', [])]}")
    matrix = []
    for entry in selected_plans:
        rid = entry.get("run_id")
        rid_node = next((node for node in node_defs if node["kind"] == "train" and node["run_id"] == rid), None)
        train_node = next((node for node in node_defs if node["kind"] in ("train", "reuse_baseline", "blocked_external")
                           and node["run_id"] == rid), rid_node)
        eval_nodes = [node for node in node_defs if node["kind"] == "eval" and node["run_id"] == rid]
        reuse_nodes = [node for node in node_defs if node["kind"] == "reuse_receipt" and node["run_id"] == rid]
        gpu = (train_node or {}).get("gpu_preferred")
        if gpu is None:
            gpu = (entry.get("physical_gpus") or [None])[0]
        matrix.append({
            "run_id": rid, "variant": entry.get("variant"), "model": entry.get("model"),
            "group": entry.get("group"), "seed_name": entry.get("seed_name"), "seed": entry.get("seed"),
            "role": entry.get("role"), "tier": entry.get("tier"), "j_training": entry.get("j_training"),
            "run_dir": entry.get("run_dir"), "config_path": entry.get("config_path"),
            "output_dirs": entry.get("output_dirs"), "protocol_hash": entry.get("protocol_hash"),
            "preferred_gpu": str(gpu) if gpu is not None else None,
            "master_port": (train_node or {}).get("master_port") or (entry.get("endpoint") or {}).get("master_port"),
            "train_mode": (train_node or {}).get("kind") if train_node else ("train" if entry.get("train_command") else "reuse"),
            "train_command": entry.get("train_command"), "train_shell": entry.get("train_shell"),
            "resume_command": entry.get("resume_command"),
            "eval_planned": len(eval_nodes), "eval_reused": len(reuse_nodes),
            "eval_commands": [node["command"] for node in eval_nodes if node["executable"]],
            "reuse_sources": sorted({str(node.get("source_run_id")) for node in reuse_nodes if node.get("source_run_id")}),
        })
    commands = []
    for node in node_defs:
        if not node["command"]:
            continue
        commands.append({
            "node_id": node["node_id"], "kind": node["kind"], "run_id": node["run_id"],
            "gpu": node["gpu_preferred"], "argv": node["command"],
            "shell": node.get("shell") or shlex.join(node["command"]),
            "launched": False,
            "env": {key: node["env"][key] for key in sorted(node["env"])} if node["env"] else {},
        })
    view = {
        "schema": PLAN_VIEW_SCHEMA, "mode": mode, "launched": False,
        "series": plan.get("series") or P.SERIES,
        "run_root": str(plan.get("run_root")), "gpus": [str(gpu) for gp in [plan.get("gpus") or []] for gpu in gp],
        "config_dir": str(plan.get("config_dir") or (Path(plan.get("run_root")) / "configs")),
        "paths": plan.get("paths"), "cwd": plan.get("cwd") or str(P.ROOT),
        "baseline": compact_baseline(plan.get("baseline")),
        "matrix": matrix, "plans": selected_plans,
        "nodes": [{key: node.get(key) for key in (
            "node_id", "kind", "run_id", "job_id", "tier", "priority", "dependencies",
            "gpu_preferred", "command", "env", "cwd", "shell", "output_dir", "run_dir",
            "config_path", "protocol_hash", "label", "role", "tta", "condition", "head", "heads",
            "weight", "weight_run_id", "weight_hash", "handler", "declarative", "executable",
            "eval_key", "state")} for node in node_defs],
        "commands": commands,
        "estimates": nominal_estimates(plan, node_defs),
        "configs": {
            "written": bool(configs and configs.get("written")),
            "kept": bool(configs and configs.get("kept")),
            "config_dir": str((configs or {}).get("config_dir") or plan.get("config_dir") or (Path(plan.get("run_root")) / "configs")),
            "written_files": (configs or {}).get("written", []),
            "kept_files": (configs or {}).get("kept", []),
            "skipped_reuse_runs": (configs or {}).get("skipped", []),
            "message": ("configs written" if configs and configs.get("written")
                        else "configs kept (existing protocol_hash matches; not rewritten)" if configs and configs.get("kept")
                        else "configs not written"),
        },
        "counts": plan.get("counts") or {}, "warnings": plan.get("warnings") or [],
        "resources": plan.get("resources"),
    }
    return view


def _format_plan_text(view, *, header):
    lines = [header, ""]
    lines.append(f"series={view['series']}  run_root={view['run_root']}  gpus={','.join(view['gpus'])}  "
                 f"baseline={view['baseline'].get('state')}"
                 + (f" ({view['baseline'].get('run_id')})" if view["baseline"].get("run_id") else ""))
    lines.append("")
    lines.append("MATRIX (10 runs; single-card 1x12, global batch 12)")
    lines.append("run_id | variant | model | seed | tier | role | J | GPU | train | evals(planned/reused) | run_dir")
    for row in view["matrix"]:
        train_mode = row["train_mode"]
        if train_mode == "train":
            train_text = f"train (GPU {row['preferred_gpu']}, port {row['master_port']})"
        elif train_mode == "reuse_baseline":
            train_text = "reuse E02 baseline (no train)"
        elif train_mode == "blocked_external":
            train_text = "baseline-managed (blocked, no train)"
        else:
            train_text = str(train_mode)
        lines.append(f"{row['run_id']} | {row['variant']} | {row['model']} | {row['seed_name']}={row['seed']} | "
                     f"{row['tier']} | {row['role']} | {row['j_training']} | {row['preferred_gpu']} | {train_text} | "
                     f"{row['eval_planned']}/{row['eval_reused']} | {row['run_dir']}")
    lines.append("")
    exe = [node for node in view["nodes"] if node.get("executable")]
    decl = [node for node in view["nodes"] if node.get("declarative")]
    lines.append(f"NODES: {len(view['nodes'])} total, {len(exe)} executable, {len(decl)} declarative "
                 f"(command=None: never executed by the queue; run `report`/probe CLI explicitly)")
    lines.append("node_id | kind | tier | preferred GPU | deps | output")
    for node in view["nodes"]:
        deps = ",".join(node["dependencies"]) if node["dependencies"] else "-"
        lines.append(f"{node['node_id']} | {node['kind']} | {node['tier']} | {node['gpu_preferred'] or '-'} | "
                     f"{deps} | {node['output_dir']}")
    lines.append("")
    lines.append("COMMANDS (launched=false)")
    if not view["commands"]:
        lines.append("  (no executable commands in this plan view)")
    for item in view["commands"]:
        lines.append(f"[launched=false] [{item['kind']}] [GPU {item['gpu'] if item['gpu'] is not None else 'cpu'}] "
                     f"{item['node_id']}: {item['shell']}")
    lines.append("")
    est = view["estimates"]
    lines.append("ESTIMATES (nominal planning numbers from F05a/D0 history; NOT measurements, no speedup claimed)")
    lines.append(f"  train runs planned: {est['train_runs_planned']} -> {est['train_gpu_hours_nominal'][0]:.0f}-"
                 f"{est['train_gpu_hours_nominal'][1]:.0f} GPU-hours (50-60 h each)")
    lines.append(f"  logical evals planned: {est['logical_evals_planned']} (+{est['logical_evals_reused_from_e02']} reused from E02; "
                 f"expected total {est['logical_evals_expected_total']}) -> naive "
                 f"{est['eval_gpu_hours_nominal_naive'][0]:.0f}-{est['eval_gpu_hours_nominal_naive'][1]:.0f} GPU-hours "
                 "at eval-concurrency=1")
    lines.append(f"  nominal two-card wall: {est['two_card_wall_hours_nominal'][0]:.0f}-{est['two_card_wall_hours_nominal'][1]:.0f} h "
                 f"(~{est['two_card_wall_hours_nominal'][0]/24:.1f}-{est['two_card_wall_hours_nominal'][1]/24:.1f} days)")
    lines.append("  optimized goal: eval I/O path 1.5-2x is a goal, not guaranteed; measured speedups require real benchmark runs.")
    lines.append("")
    cfg = view["configs"]
    if cfg["written"] or cfg.get("kept"):
        kept = cfg.get("kept_files") or []
        lines.append(f"CONFIGS: configs written to {cfg['config_dir']} ({len(cfg['written_files'])} generated, "
                     f"{len(kept)} kept because existing v3.protocol_hash matches; "
                     f"reuse runs skipped: {', '.join(cfg['skipped_reuse_runs']) or 'none'})")
        for item in cfg["written_files"]:
            lines.append(f"  - {item['path']}")
        for item in kept:
            lines.append(f"  - kept {item['path']} ({item.get('reason')})")
    else:
        lines.append("CONFIGS: configs not written (plan only; no configs/state/run dirs created). "
                     f"Pass --write-configs to generate training configs under {cfg['config_dir']} "
                     "(baseline-reuse nodes need no new config).")
    if view["warnings"]:
        lines.append("")
        lines.append("WARNINGS:")
        for warning in view["warnings"]:
            lines.append(f"  - {warning}")
    return "\n".join(lines) + "\n"


# =========================================================================== queue controller
class QueueController:
    """Foreground scheduler for the GSRC matrix.  All side effects go through ``hooks``."""

    def __init__(self, plan, run_root, *, gpus, paths=DEFAULT_PATHS, poll_seconds=15.0,
                 state_interval=60.0, health_interval=45.0, eval_concurrency=1,
                 max_io_retries=2, retry_base_seconds=30.0, notify_command=None,
                 baseline_run=None, baseline_config=None, hooks=None, test_mode=False,
                 code_commit=None, run_id_filter=None):
        self.plan = normalize_plan(plan, gpus=gpus, run_root=run_root)
        self.run_root = Path(run_root).resolve()
        self.gpus = tuple(str(gpu) for gpu in gpus)
        self.paths = str(paths)
        self.poll_seconds = float(poll_seconds)
        self.state_interval = float(state_interval)
        self.health_interval = float(health_interval)
        self.eval_concurrency = max(1, int(eval_concurrency))
        self.max_io_retries = max(0, int(max_io_retries))
        self.retry_base_seconds = max(0.0, float(retry_base_seconds))
        self.notify_command = notify_command or os.environ.get("GSRC_NOTIFY_COMMAND")
        self.baseline_run = baseline_run
        self.baseline_config = baseline_config
        self.test_mode = bool(test_mode)
        self.run_id_filter = run_id_filter
        self.hooks = hooks or make_hooks(self.run_root, test_mode=self.test_mode)
        self.code_commit = code_commit
        self.pid = os.getpid()
        self.start_token = self.hooks.process_start_token(self.pid)
        self.state_path = self.run_root / "queue_state.json"
        self.events_path = self.run_root / "queue_events.jsonl"
        self.alerts_path = self.run_root / "alerts.jsonl"
        self.health_path = self.run_root / "queue_health.jsonl"
        self.summary_path = self.run_root / "queue_summary.csv"
        self.logs_dir = self.run_root / "logs"
        self.receipts_dir = self.run_root / "receipts"
        self.pause_flag = self.run_root / "dispatch.pause"
        self.plan_hash = compute_plan_hash(self.plan)
        self.plans_by_run = {entry.get("run_id"): entry for entry in self.plan.get("plans", [])}
        self.state = None
        self.procs = {}
        self.held_locks = set()
        self.node_defs = {}
        self.progress_history = {}
        self.last_state_write = 0.0
        self.last_health_write = 0.0
        self.last_heartbeat_event = 0.0
        self.dirty = False
        self.started_at = None
        self.finished_status = None
        self.exit_code = 0
        self._next_baseline_check = 0.0
        self._gpu_probe_alerted = False
        self._baseline_poll_state = None
        self._exit_requested = False

    # ------------------------------------------------------------ state helpers
    @property
    def nodes(self):
        return self.state["nodes"]

    def _now(self):
        return float(self.hooks.now())

    def _event(self, event, now, *, node=None, **detail):
        record = {"ts": iso(now), "event": event, "controller_pid": self.pid, "schema": "gsrc_queue_event_v1"}
        if node is not None:
            record["node_id"] = node.get("node_id")
            record["run_id"] = node.get("run_id")
            record["kind"] = node.get("kind")
            if "from" not in detail and node.get("status") is not None:
                record["status"] = node.get("status")
        record.update(detail)
        append_jsonl(self.events_path, record)

    def _log(self, message):
        print(f"[queue {iso(self._now())}] {message}", flush=True)

    def _prepare_dirs(self):
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.receipts_dir.mkdir(parents=True, exist_ok=True)

    def _make_node_defs(self, raw_nodes):
        defs = []
        for index, raw in enumerate(raw_nodes or []):
            try:
                node = normalize_node(raw, index=index, plans_by_run=self.plans_by_run, plan=self.plan)
            except ValueError as error:
                self._log(f"ignoring invalid node #{index}: {error}")
                continue
            defs.append(node)
        return defs

    def _matrix_summary(self):
        matrix = []
        for entry in self.plan.get("plans", []):
            rid = entry.get("run_id")
            train_node = next((node for node in self.node_defs.values()
                               if node["kind"] in ("train", "reuse_baseline", "blocked_external") and node["run_id"] == rid), None)
            gpu = (train_node or {}).get("gpu_preferred")
            matrix.append({
                "run_id": rid, "variant": entry.get("variant"), "model": entry.get("model"),
                "seed_name": entry.get("seed_name"), "seed": entry.get("seed"),
                "role": entry.get("role"), "tier": entry.get("tier"), "j_training": entry.get("j_training"),
                "run_dir": entry.get("run_dir"), "config_path": entry.get("config_path"),
                "output_dirs": entry.get("output_dirs"), "protocol_hash": entry.get("protocol_hash"),
                "preferred_gpu": str(gpu) if gpu is not None else None,
                "train_mode": (train_node or {}).get("kind") or ("train" if entry.get("train_command") else "reuse"),
            })
        return matrix

    def _new_record(self, ndef, now):
        numeric = lambda value: _int_or_none(value)  # noqa: E731
        record = {
            "node_id": ndef["node_id"], "run_id": ndef["run_id"], "job_id": ndef.get("job_id"),
            "kind": ndef["kind"], "tier": ndef.get("tier") or "core",
            "priority": numeric(ndef.get("priority")) if numeric(ndef.get("priority")) is not None else 10000,
            "dependencies": list(ndef.get("dependencies") or []),
            "status": "pending", "gpu": None, "gpu_preferred": ndef.get("gpu_preferred"),
            "pid": None, "start_token": None, "started_at": None, "ended_at": None, "exit_code": None,
            "attempts": 0, "adopted": False, "resumed": False, "resume": bool(ndef.get("resume", False)),
            "code_sha": ndef.get("code_sha") or self.code_commit,
            "upstream_version": ndef.get("upstream_version"),
            "config_identity": ndef.get("config_identity"), "config_path": ndef.get("config_path"),
            "protocol_hash": ndef.get("protocol_hash"),
            "weight_identity": ndef.get("weight_identity"), "weight_hash": ndef.get("weight_hash"),
            "input_protocol": ndef.get("input_protocol"),
            "progress": {"epoch": None, "step": None, "frame": None, "blocks": None},
            "heartbeat_at": None, "stage": None, "eta_hours": None,
            "failure_kind": None, "failure_reason": None,
            "retry_count": 0, "retry_history": [], "next_retry_at": None,
            "log_path": str(self.logs_dir / f"{safe_node_id(ndef['node_id'])}.log"),
            "receipt_path": str(self.receipts_dir / f"{safe_node_id(ndef['node_id'])}.json"),
            "receipt": None,
            "output_dir": ndef.get("output_dir"), "run_dir": ndef.get("run_dir"), "out_root": ndef.get("out_root"),
            "command": list(ndef["command"]) if ndef.get("command") else None,
            "planned_command": list(ndef["command"]) if ndef.get("command") else None,
            "effective_command": None, "env": dict(ndef.get("env") or {}), "cwd": ndef.get("cwd"),
            "shell": ndef.get("shell"), "label": ndef.get("label"),
            "executable": bool(ndef.get("executable")), "declarative": bool(ndef.get("declarative")),
            "managed": ndef.get("managed"), "handler": ndef.get("handler"),
            "source": None, "reused": False, "reused_from": None,
            "role": ndef.get("role"), "tta": ndef.get("tta"), "condition": ndef.get("condition"),
            "head": ndef.get("head"), "heads": list(ndef.get("heads") or []), "eval_key": ndef.get("eval_key"),
            "weight_run_id": ndef.get("weight_run_id"), "weight_path": ndef.get("weight"),
            "weight_paths": {"best": None, "last": None, "resume": None},
            "receipt_dir": ndef.get("receipt_dir"), "receipt_paths": ndef.get("receipt_paths"),
            "source_run_id": ndef.get("source_run_id"),
            "baseline_run_dir": ndef.get("baseline_run_dir"), "baseline_run_id": ndef.get("baseline_run_id"),
            "baseline_config_path": ndef.get("baseline_config_path"),
            "weights": ndef.get("weights"), "output_dirs": ndef.get("output_dirs"),
            "allow_subset": bool(ndef.get("allow_subset", False)),
            "allowed_gpus": ndef.get("allowed_gpus"), "pinned_gpu": ndef.get("pinned_gpu"),
            "state": ndef.get("state"), "created_at": iso(now),
        }
        weight_paths = record["weight_paths"]
        if ndef["kind"] == "train":
            weight_paths.update({"best": (ndef.get("weights") or {}).get("best"),
                                 "last": (ndef.get("weights") or {}).get("last"),
                                 "resume": ndef.get("resume_path")})
        elif ndef["kind"] in ("reuse_baseline",):
            weight_paths.update({"best": (ndef.get("weights") or {}).get("best"),
                                 "last": (ndef.get("weights") or {}).get("last"), "resume": None})
        return record

    def _load_or_init_state(self, now):
        self.node_defs = {node["node_id"]: node for node in self._make_node_defs(self.plan.get("nodes", []))}
        existing = read_json(self.state_path) if self.state_path.is_file() else None
        if existing is not None:
            if not isinstance(existing, dict) or existing.get("schema") != STATE_SCHEMA:
                raise RuntimeError(f"{self.state_path} is not a {STATE_SCHEMA} state file; refusing to overwrite")
            stored_hash = existing.get("plan_hash")
            if stored_hash and stored_hash != self.plan_hash:
                raise RuntimeError(
                    f"existing queue state at {self.state_path} belongs to a different plan "
                    f"(plan_hash {str(stored_hash)[:12]}... != {self.plan_hash[:12]}...). "
                    "Use the same --run-root/--gpus or a fresh run root.")
            self.state = existing
            nodes = self.state.setdefault("nodes", {})
            for node_id, ndef in self.node_defs.items():
                if node_id in nodes:
                    record = nodes[node_id]
                    # fill fields added by newer controller versions without touching live state
                    for key, value in self._new_record(ndef, now).items():
                        record.setdefault(key, value)
                else:
                    nodes[node_id] = self._new_record(ndef, now)
            self.state.setdefault("node_order", [])
            for node_id in nodes:
                if node_id not in self.state["node_order"]:
                    self.state["node_order"].append(node_id)
            for key, value in (("controller", {}), ("gpus", {}), ("baseline", {}), ("matrix", []),
                               ("series", self.plan.get("series") or P.SERIES), ("run_root", str(self.run_root)),
                               ("plan_hash", self.plan_hash)):
                self.state.setdefault(key, value)
            self.state["gpus_authorized"] = list(self.gpus)
            self.state["code_commit"] = self.code_commit or self.state.get("code_commit")
            self.state["resumed_controller"] = True
            return False
        state = {
            "schema": STATE_SCHEMA, "series": self.plan.get("series") or P.SERIES,
            "run_root": str(self.run_root), "plan_hash": self.plan_hash,
            "controller": {}, "nodes": {}, "node_order": [], "gpus": {},
            "gpus_authorized": list(self.gpus), "baseline": compact_baseline(self.plan.get("baseline")),
            "matrix": [], "code_commit": self.code_commit,
            "created_at": iso(now), "updated_at": iso(now), "plan": {
                "plans": [{key: entry.get(key) for key in (
                    "run_id", "variant", "model", "seed_name", "seed", "role", "tier", "j_training",
                    "run_dir", "config_path", "protocol_hash", "layout", "preferred_gpu")}
                    for entry in self.plan.get("plans", [])],
                "warnings": self.plan.get("warnings") or [],
            },
        }
        self.state = state
        for node in self.node_defs.values():
            state["nodes"][node["node_id"]] = self._new_record(node, now)
            state["node_order"].append(node["node_id"])
        self.state["matrix"] = self._matrix_summary()
        self.state["baseline"] = compact_baseline(self.plan.get("baseline"))
        self.state["resumed_controller"] = False
        return True

    def _write_summary(self, now):
        columns = ["node_id", "run_id", "job_id", "kind", "tier", "status", "gpu", "pid", "progress",
                   "heartbeat_at", "started_at", "ended_at", "exit_code", "failure_kind", "retry_count",
                   "log_path", "receipt_path"]
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for node_id in self.state.get("node_order", []):
            node = self.nodes.get(node_id)
            if node is None:
                continue
            progress = node.get("progress") or {}
            progress_text = (f"epoch={progress.get('epoch')};step={progress.get('step')};"
                             f"frame={progress.get('frame')};blocks={progress.get('blocks')}")
            writer.writerow({
                "node_id": node["node_id"], "run_id": node.get("run_id"), "job_id": node.get("job_id"),
                "kind": node.get("kind"), "tier": node.get("tier"), "status": node.get("status"),
                "gpu": node.get("gpu"), "pid": node.get("pid"), "progress": progress_text,
                "heartbeat_at": node.get("heartbeat_at"), "started_at": node.get("started_at"),
                "ended_at": node.get("ended_at"), "exit_code": node.get("exit_code"),
                "failure_kind": node.get("failure_kind") or "", "retry_count": node.get("retry_count", 0),
                "log_path": node.get("log_path"), "receipt_path": node.get("receipt_path"),
            })
        atomic_write_text(self.summary_path, buffer.getvalue())

    def _persist(self, now, *, heartbeat=False):
        self.state["updated_at"] = iso(now)
        if self.state.get("controller"):
            self.state["controller"]["last_heartbeat"] = iso(now)
        # Keep the full baseline object (including config) in memory for mid-run
        # expansion, but never persist the large config dict into queue_state.json.
        persisted = dict(self.state)
        persisted["baseline"] = compact_baseline(self.state.get("baseline"))
        atomic_json(self.state_path, persisted)
        self._write_summary(now)
        self.last_state_write = now
        self.dirty = False
        if heartbeat:
            counts = self._counts()
            running = [{"node_id": node["node_id"], "gpu": node.get("gpu"), "progress": node.get("progress"),
                        "eta_hours": node.get("eta_hours")}
                       for node in self.nodes.values() if node.get("status") == "running"]
            self._event("heartbeat", now, counts=counts, running=running,
                        controller_status=(self.state.get("controller") or {}).get("status"))
            self.last_heartbeat_event = now

    def _counts(self):
        counts = {status: 0 for status in STATUSES}
        for node in self.nodes.values():
            counts[node.get("status", "pending")] = counts.get(node.get("status", "pending"), 0) + 1
        counts["declarative"] = sum(1 for node in self.nodes.values() if node.get("declarative"))
        counts["executable"] = sum(1 for node in self.nodes.values() if node.get("executable"))
        counts["reused"] = sum(1 for node in self.nodes.values() if node.get("reused"))
        counts["total"] = len(self.nodes)
        return counts

    # ------------------------------------------------------------ receipts / completion
    def _write_receipt(self, node, verification, now, *, reused=False, source=None):
        payload = {
            "schema": RECEIPT_SCHEMA, "node_id": node["node_id"], "run_id": node.get("run_id"),
            "job_id": node.get("job_id"), "kind": node.get("kind"),
            "status": "completed", "verified": True, "reused": bool(reused),
            "source": source or ("e02_reused" if reused else "gsrc"),
            "at": iso(now), "controller_pid": self.pid,
            "gpu": node.get("gpu"), "plan_hash": self.plan_hash,
            "protocol_hash": node.get("protocol_hash"),
        }
        payload.update(verification.get("receipt") or {})
        payload["problems"] = []
        atomic_json(node["receipt_path"], payload)
        node["receipt"] = str(node["receipt_path"])
        return payload

    def _propagate_train_weights(self, train_node):
        """Give pending evals of a completed training run the expected weight hashes/identity."""
        hashes = train_node.get("weight_hashes") if isinstance(train_node.get("weight_hashes"), dict) else {}
        if not hashes and train_node.get("weight_hash"):
            hashes = {"last": train_node.get("weight_hash")}
        run_id = train_node.get("run_id")
        for other in self.nodes.values():
            if other.get("kind") != "eval" or other.get("weight_run_id") != run_id:
                continue
            if other.get("weight_hash"):
                continue
            value = hashes.get(other.get("role"))
            if not value:
                continue
            other["weight_hash"] = value
            identity = other.get("weight_identity")
            if isinstance(identity, dict):
                identity["weight_hash"] = value
                identity["protocol_hash"] = other.get("protocol_hash")
                identity["weight_path"] = other.get("weight_path")
            self.dirty = True

    def _annotate_eval_weights(self):
        """Re-derive expected eval weight hashes from already-completed training nodes (restart path)."""
        for node in self.nodes.values():
            if node.get("kind") in ("train", "reuse_baseline") and node.get("status") == "completed":
                if node.get("weight_hashes"):
                    self._propagate_train_weights(node)

    def _mark_completed(self, node, verification, now, *, reused=False, source=None, event="completed",
                        reason=None, gpu=None):
        node["status"] = "completed"
        # exit_code stays None for adopted/reused nodes where no exit status was observed (never fabricated)
        if node.get("ended_at") is None:
            node["ended_at"] = iso(now)
        if node.get("started_at") is None:
            node["started_at"] = iso(now)
        node["heartbeat_at"] = iso(now)
        node["gpu"] = gpu if gpu is not None else node.get("gpu")
        node["failure_kind"] = None
        node["failure_reason"] = None
        node["next_retry_at"] = None
        node["reused"] = bool(reused)
        node["source"] = source or ("e02_reused" if reused else "gsrc")
        node["reused_from"] = verification.get("receipt", {}).get("reused_from") or node.get("reused_from")
        node["progress"] = dict(node.get("progress") or {}, stage="completed", eta_hours=0.0)
        if node.get("kind") == "train":
            receipt_data = verification.get("receipt") or {}
            node["weight_hash"] = (receipt_data.get("weight_hashes") or {}).get("last")
            node["weight_hashes"] = dict(receipt_data.get("weight_hashes") or {})
            node["weight_paths"] = {"best": (receipt_data.get("weights") or {}).get("best"),
                                    "last": (receipt_data.get("weights") or {}).get("last"),
                                    "resume": node.get("weight_paths", {}).get("resume")}
            node["progress"].update({"epoch": receipt_data.get("completed_epochs") or P.EPOCHS, "step": None,
                                     "frame": None, "blocks": None})
            self._propagate_train_weights(node)
        else:
            receipt_data = verification.get("receipt") or {}
            node["weight_hash"] = receipt_data.get("weight_hash") or node.get("weight_hash")
            frames = receipt_data.get("frames")
            blocks = [P.VALIDATION_SCENES, P.VALIDATION_SCENES] if frames == P.VALIDATION_FRAMES else None
            node["progress"] = {"epoch": None, "step": None, "frame": frames, "blocks": blocks,
                                "stage": "completed", "eta_hours": 0.0}
        self._write_receipt(node, verification, now, reused=reused, source=source)
        detail = {"from": "running" if event == "completed" else node.get("status"), "to": "completed",
                  "reused": bool(reused), "source": node["source"], "receipt": node["receipt_path"]}
        if reason:
            detail["reason"] = reason
        self._event(event, now, node=node, **detail)
        self.dirty = True

    # ------------------------------------------------------------ baseline management
    def _baseline_block_mapping(self, state):
        if state == "running":
            return "blocked", "external_baseline_running", "external_baseline_running"
        if state == "weights_ready":
            return "blocked", "external_baseline_weights_ready", "external_baseline_weights_ready"
        if state == "incomplete":
            return "blocked", "baseline_incomplete", "baseline_incomplete"
        if state == "repair_needed":
            return "repair_needed", "baseline_repair_needed", "baseline_repair_needed"
        if state == "absent":
            return "blocked", "baseline_absent", "baseline_absent"
        return None

    def _apply_baseline_state(self, info, now, *, initial=False):
        raw_info = info if isinstance(info, dict) else {}
        info = compact_baseline(raw_info)
        state = info["state"]
        b0 = self.nodes.get("train:GSRC-B0-s1")
        if state == "reusable":
            # Expansion needs the original object (with its config dict); compaction is
            # applied only when persisting queue_state.json.
            self._adopt_baseline(raw_info, now)
            return
        mapping = self._baseline_block_mapping(state)
        if mapping is None or b0 is None or b0.get("kind") not in ("blocked_external", "reuse_baseline"):
            self.state["baseline"] = info
            return
        status, kind, reason = mapping
        if b0.get("status") == "completed":
            self.state["baseline"] = info
            return
        old_status = b0.get("status")
        b0["status"] = status
        b0["failure_kind"] = kind
        b0["failure_reason"] = reason + (f": {'; '.join(info.get('reasons') or [])}" if info.get("reasons") else "")
        b0["heartbeat_at"] = iso(now)
        b0["gpu"] = None
        if old_status != status or initial:
            self._event("baseline_blocked" if status == "blocked" else "baseline_repair_needed", now, node=b0,
                        **{"from": old_status, "to": status, "failure_kind": kind,
                           "baseline_state": state, "reasons": info.get("reasons") or []})
            self.dirty = True
            if status == "repair_needed":
                self._alert(b0, now, tail="", failure_kind=kind)
        self.state["baseline"] = info

    def _adopt_baseline(self, info, now):
        """Baseline reusable: mark reuse nodes completed/reused; add missing B0-s1 nodes on transition."""
        raw_info = info if isinstance(info, dict) else {}
        info = compact_baseline(raw_info)
        self.state["baseline"] = raw_info if raw_info else info
        b0_id = "train:GSRC-B0-s1"
        b0 = self.nodes.get(b0_id)
        if b0 is not None and b0.get("kind") == "blocked_external":
            # The external E02 job finished after our plan was built: adopt its receipts and
            # add the B0-s1 reuse_receipt / missing-yaw eval nodes the reusable plan lists.
            expanded = None
            try:
                expanded = self.hooks.expand_plan(raw_info if raw_info else info)
            except Exception as error:  # noqa: BLE001 - expansion failure leaves baseline blocked, never retrains
                b0["status"] = "repair_needed"
                b0["failure_kind"] = "baseline_expand_failed"
                b0["failure_reason"] = f"baseline is reusable but expanding its B0-s1 nodes failed: {type(error).__name__}: {error}"
                b0["heartbeat_at"] = iso(now)
                self._event("baseline_expand_failed", now, node=b0, error=b0["failure_reason"])
                self._alert(b0, now, tail="", failure_kind="baseline_expand_failed")
                self.dirty = True
                return
            if isinstance(expanded, dict):
                raw_nodes = expanded.get("nodes") or []
                defs = []
                for index, raw in enumerate(raw_nodes):
                    if not isinstance(raw, dict):
                        continue
                    rid = raw.get("run_id")
                    if rid != "GSRC-B0-s1":
                        continue
                    try:
                        node = normalize_node(raw, index=index, plans_by_run=self.plans_by_run, plan=self.plan)
                    except ValueError:
                        continue
                    if node["kind"] in ("reuse_baseline", "reuse_receipt", "eval", "train"):
                        defs.append(node)
                if defs and any(node["kind"] == "reuse_baseline" for node in defs):
                    # replace blocked_external with the reusable-plan nodes of B0-s1
                    self._merge_node_defs(defs, now, replace_ids={b0_id})
                    self._event("baseline_expanded", now, node=self.nodes.get(b0_id),
                                added=[node["node_id"] for node in defs if node["node_id"] != b0_id])
                    self.dirty = True
                else:
                    b0["status"] = "repair_needed"
                    b0["failure_kind"] = "baseline_expand_failed"
                    b0["failure_reason"] = "baseline is reusable but the regenerated plan lists no reuse node for GSRC-B0-s1"
                    self._event("baseline_expand_failed", now, node=b0, error=b0["failure_reason"])
                    self._alert(b0, now, tail="", failure_kind="baseline_expand_failed")
                    self.dirty = True
                    return
        weight_hashes = info.get("weight_hashes") or {}
        for node_id in list(self.state["node_order"]):
            node = self.nodes.get(node_id)
            if node is None or node.get("run_id") != "GSRC-B0-s1":
                continue
            kind = node.get("kind")
            if kind == "reuse_baseline":
                if node.get("status") == "completed":
                    continue
                baseline_dir = node.get("baseline_run_dir") or info.get("run_dir")
                node["baseline_run_dir"] = baseline_dir
                best = (node.get("weights") or {}).get("best") or (weight_hashes.get("best") and str(Path(baseline_dir or "") / "model" / "model_best.pth"))
                last = (node.get("weights") or {}).get("last") or (weight_hashes.get("last") and str(Path(baseline_dir or "") / "model" / "model_last.pth"))
                node["weights"] = {"best": best, "last": last}
                node["weight_paths"] = {"best": best, "last": last, "resume": None}
                node["weight_hashes"] = {"best": weight_hashes.get("best"), "last": weight_hashes.get("last")}
                verification = {"ok": True, "problems": [], "receipt": {
                    "source": "e02_reused", "reused_from": baseline_dir,
                    "completion_path": str(Path(baseline_dir) / "completion.json") if baseline_dir else None,
                    "completed_epochs": P.EPOCHS, "full_protocol": True,
                    "weight_hashes": {"best": weight_hashes.get("best"), "last": weight_hashes.get("last")},
                    "weights": {"best": best, "last": last}, "baseline_run_id": info.get("run_id") or "E02_s1_f05a_v3_r01",
                    "baseline_run_dir": baseline_dir, "protocol_hash": info.get("protocol_hash"),
                }}
                node["reused_from"] = baseline_dir
                node["gpu"] = None
                node["started_at"] = node.get("started_at") or iso(now)
                node["ended_at"] = iso(now)
                self._mark_completed(node, verification, now, reused=True, source="e02_reused",
                                     event="baseline_adopted" if node.get("failure_kind") != "external_baseline_running" else "baseline_completed",
                                     reason="E02 baseline completed externally; B0-s1 adopted")
            elif kind == "reuse_receipt":
                if node.get("status") == "completed":
                    continue
                if node.get("source_run_id") and weight_hashes:
                    node["weight_hash"] = node.get("weight_hash") or weight_hashes.get(node.get("role"))
                verification = self.hooks.verify_eval(node)
                if verification.get("ok"):
                    self._mark_completed(node, verification, now, reused=True, source="e02_reused", event="reused",
                                         reason="existing E02 receipt verified; no launch")
                else:
                    node["status"] = "repair_needed"
                    node["failure_kind"] = "baseline_receipt_invalid"
                    node["failure_reason"] = "; ".join(verification.get("problems") or [])[:800]
                    node["heartbeat_at"] = iso(now)
                    self._event("baseline_receipt_invalid", now, node=node,
                                problems=verification.get("problems") or [])
                    self._alert(node, now, tail="", failure_kind="baseline_receipt_invalid")
                    self.dirty = True
            elif kind == "eval" and node.get("weight_run_id") and node.get("weight_run_id") != node.get("run_id"):
                # missing yaw conditions run with E02 config/weights
                node["weight_hash"] = node.get("weight_hash") or weight_hashes.get(node.get("role"))
                node["weight_paths"] = {"best": node.get("weights", {}).get("best") if isinstance(node.get("weights"), dict) else None,
                                        "last": node.get("weights", {}).get("last") if isinstance(node.get("weights"), dict) else None,
                                        "resume": None}
                if node.get("weight_identity") is not None and isinstance(node.get("weight_identity"), dict):
                    node["weight_identity"]["weight_hash"] = node["weight_hash"]
                if node.get("output_dir") is None and info.get("run_dir"):
                    pass
        self.state["baseline"] = raw_info if raw_info else info

    def _refresh_baseline(self, now):
        info = self.state.get("baseline") or {}
        state = normalize_baseline_state(info.get("state"))
        if state in ("absent", "reusable"):
            return
        if now < self._next_baseline_check:
            return
        try:
            fresh = self.hooks.probe_baseline(info, self.state)
        except Exception as error:  # noqa: BLE001 - transient probe failures keep waiting
            self._event("baseline_probe_error", now, error=f"{type(error).__name__}: {error}")
            self._next_baseline_check = now + max(self.poll_seconds, 30.0)
            return
        if not isinstance(fresh, dict):
            self._next_baseline_check = now + max(self.poll_seconds, 30.0)
            return
        fresh_state = normalize_baseline_state(fresh.get("state"))
        self._next_baseline_check = now + (self.poll_seconds if fresh_state == "running"
                                           else max(60.0, self.poll_seconds))
        old_state = state
        if fresh_state == "reusable":
            self._adopt_baseline(fresh, now)
            self._event("baseline_reusable", now, baseline_state=fresh_state, run_id=fresh.get("run_id"))
            self.dirty = True
            return
        if fresh_state != old_state or fresh_state != info.get("state"):
            self._apply_baseline_state(fresh, now)
            self._event("baseline_state_changed", now, **{"from": old_state, "to": fresh_state})

    # ------------------------------------------------------------ node bookkeeping
    def _merge_node_defs(self, defs, now, *, replace_ids=()):
        for ndef in defs:
            node_id = ndef["node_id"]
            record = self._new_record(ndef, now)
            if node_id in self.nodes and node_id not in replace_ids:
                continue
            if node_id in replace_ids and node_id in self.nodes:
                old = self.nodes[node_id]
                record["retry_history"] = list(old.get("retry_history") or [])
                record["created_at"] = old.get("created_at") or record["created_at"]
            self.nodes[node_id] = record
            if node_id not in self.state["node_order"]:
                self.state["node_order"].append(node_id)
            order = list(self.state["node_order"])  # snapshot: list.sort empties the list while sorting
            self.state["node_order"] = sorted(
                order, key=lambda nid: (self.nodes[nid].get("priority", 10000), order.index(nid)))
            self.dirty = True

    def _resumable_state(self, node):
        """Return (resumable, artifact_state, detail). artifact_state: resume|empty|nonempty."""
        kind = node.get("kind")
        if kind == "train":
            run_dir = Path(node.get("run_dir") or node.get("output_dir") or "")
            resume = resolve_resume_path(node)
            if run_dir and resume.is_file():
                return True, "resume", str(resume)
            if not run_dir.exists():
                return False, "empty", f"{run_dir} does not exist"
            try:
                entries = [entry for entry in run_dir.iterdir() if entry.name != "analysis"]
            except OSError:
                entries = []
            if not entries:
                return False, "empty", f"{run_dir} is empty"
            return False, "nonempty", f"{run_dir} exists without model_resume.pth ({len(entries)} entries)"
        if kind in ("eval", "reuse_receipt"):
            fused = Path(node.get("output_dir") or "")
            heads = node.get("heads") or list(HEADS)
            out_root = node.get("out_root") or (fused.parent.parent.parent if str(fused) else None)
            state_markers = []
            if out_root:
                state_markers.append(Path(out_root) / "_eval_state")
            if str(fused):
                state_markers.append(fused / "_eval_state")
                state_markers.append(fused.parent / "_eval_state")
            for marker in state_markers:
                if str(marker) and marker.exists():
                    return True, "resume", str(marker)
            partial_markers = (".v3_eval_identity.json", ".gsrc_eval_identity.json", "eval_identity.json",
                               "_eval_state", "status.json", "summary.json")
            any_dir = False
            partial = None
            for head in heads:
                head_dir = (fused if head == "fused" else fused.parent / head) if str(fused) else None
                if head_dir is None:
                    continue
                if head_dir.exists():
                    any_dir = True
                    try:
                        names = {entry.name for entry in head_dir.iterdir()}
                    except OSError:
                        names = set()
                    if any(name in names for name in partial_markers):
                        partial = str(head_dir)
            if partial:
                return True, "resume", partial
            if not any_dir:
                return False, "empty", "no eval output directory created yet"
            return False, "nonempty", "eval output directories exist without _eval_state or partial identity"
        return False, "empty", "not resumable"

    def _resume_command(self, node, gpu):
        """Effective argv for a launch on ``gpu``: retargeted + ``--resume`` when flagged."""
        argv = list(node.get("command") or [])
        env = dict(node.get("env") or {})
        preferred = node.get("gpu_preferred")
        argv, env = retarget_command(argv, env, gpu, preferred_gpu=preferred)
        if node.get("resume") or node.get("resumed"):
            if "--resume" not in argv:
                argv = argv + ["--resume"]
        return argv, env

    # ------------------------------------------------------------ pre-launch checks
    def _prelaunch_guard(self, node):
        """Never restart from scratch over an existing output directory (fresh launches only)."""
        if node.get("resume"):
            resumable, _, detail = self._resumable_state(node)
            if not resumable:
                self._block_repair(node, "resume_checkpoint_missing",
                                   f"resume requested but no usable checkpoint/state found: {detail}")
                return False
            return True
        kind = node.get("kind")
        if kind == "train":
            run_dir = Path(node.get("run_dir") or node.get("output_dir") or "")
            if not run_dir.exists():
                return True
            resumable, artifact, detail = self._resumable_state(node)
            if resumable:
                node["resume"] = True
                node["resumed"] = True
                self._event("resume_detected", self._now(), node=node, detail=detail)
                return True
            self._block_repair(node, "existing_output_without_resume",
                               f"refusing to start a fresh training run over existing directory {run_dir}: {detail}")
            return False
        if kind in ("eval", "reuse_receipt"):
            resumable, artifact, detail = self._resumable_state(node)
            if artifact == "empty":
                return True
            if resumable:
                node["resume"] = True
                node["resumed"] = True
                self._event("resume_detected", self._now(), node=node, detail=detail)
                return True
            self._block_repair(node, "existing_output_without_resume",
                               f"refusing to start a fresh eval over existing output directories: {detail}")
            return False
        return True

    def _block_repair(self, node, failure_kind, reason):
        now = self._now()
        node["status"] = "repair_needed"
        node["failure_kind"] = failure_kind
        node["failure_reason"] = reason
        node["heartbeat_at"] = iso(now)
        node["gpu"] = None
        node["pid"] = None
        self._event("repair_needed", now, node=node, failure_kind=failure_kind, reason=reason)
        self._alert(node, now, tail="", failure_kind=failure_kind)
        self.dirty = True

    # ------------------------------------------------------------ process lifecycle
    def _launch(self, node, gpu, now):
        argv, env = self._resume_command(node, gpu)
        node["attempts"] = int(node.get("attempts") or 0) + 1
        node["effective_command"] = argv
        node["effective_env"] = {key: env[key] for key in sorted(env)}
        node["gpu"] = str(gpu) if gpu is not None else None
        node["pid"] = None
        node["start_token"] = None
        node["started_at"] = iso(now)
        node["ended_at"] = None
        node["exit_code"] = None
        node["heartbeat_at"] = iso(now)
        node["adopted"] = False
        node["next_retry_at"] = None
        node["status"] = "running"
        node["stage"] = "starting"
        node["progress"] = {"epoch": None, "step": None, "frame": None, "blocks": None}
        node["retry_count"] = int(node.get("retry_count") or 0)
        payload = {"argv": argv, "env": env, "cwd": node.get("cwd") or str(P.ROOT),
                   "log_path": node["log_path"], "gpu": node["gpu"], "node_id": node["node_id"],
                   "attempt": node["attempts"], "now": now}
        try:
            handle = self.hooks.launch(payload)
        except FileNotFoundError as error:
            self._launch_failed(node, now, "missing_resource", f"launch executable not found: {error}")
            return False
        except OSError as error:
            self._launch_failed(node, now, "missing_resource", f"launch failed: {type(error).__name__}: {error}")
            return False
        except Exception as error:  # noqa: BLE001 - launcher bug: record failure, keep the queue alive
            self._launch_failed(node, now, "code_error", f"launch failed: {type(error).__name__}: {error}")
            return False
        self.procs[node["node_id"]] = handle
        node["pid"] = int(getattr(handle, "pid", 0) or 0) or None
        token = None
        getter = getattr(handle, "start_token", None)
        if callable(getter):
            with contextlib.suppress(Exception):
                token = getter()
        if token is None and node["pid"]:
            with contextlib.suppress(Exception):
                token = self.hooks.process_start_token(node["pid"]) if callable(self.hooks.process_start_token) else None
        node["start_token"] = str(token) if token is not None else None
        self.progress_history[node["node_id"]] = []
        self._event("started", now, node=node, **{"from": "pending", "to": "running"}, gpu=node["gpu"],
                    pid=node["pid"], attempt=node["attempts"], resume=bool(node.get("resume")),
                    command=argv)
        self._log(f"started {node['node_id']} on GPU {node['gpu']} pid={node['pid']} attempt={node['attempts']}")
        self.dirty = True
        return True

    def _launch_failed(self, node, now, failure_kind, reason):
        if failure_kind == "missing_resource":
            node["status"] = "blocked"
        else:
            node["status"] = "failed"
        node["failure_kind"] = failure_kind
        node["failure_reason"] = reason
        node["gpu"] = None
        node["pid"] = None
        node["ended_at"] = iso(now)
        node["exit_code"] = None
        self._event("launch_failed", now, node=node, failure_kind=failure_kind, reason=reason)
        self._alert(node, now, tail="", failure_kind=failure_kind)
        self.dirty = True

    def _release_gpu(self, gpu):
        if gpu is None:
            return
        if str(gpu) in self.held_locks:
            self.hooks.release_gpu_lock(str(gpu))
            self.held_locks.discard(str(gpu))

    def _finish_node(self, node, exit_code, now, *, adopted_dead=False):
        """The child is gone: verify completion first, then classify/retry/resume."""
        node_id = node["node_id"]
        handle = self.procs.pop(node_id, None)
        if handle is not None:
            with contextlib.suppress(Exception):
                handle.close()
        if exit_code is None and handle is not None:
            exit_code = handle.returncode
        self._release_gpu(node.get("gpu"))
        node["ended_at"] = iso(now)
        node["heartbeat_at"] = iso(now)
        node["exit_code"] = exit_code
        node["adopted"] = False

        # 1) completion is proven from artifacts, never from exit code 0
        verification = self._verify_node(node)
        if verification.get("ok"):
            self._mark_completed(node, verification, now, event="completed")
            self._log(f"completed {node_id} (verified receipt {node['receipt_path']})")
            return
        problems = "; ".join(verification.get("problems") or [])[:1200]

        # 2) exit code 0 but unverified -> never completed
        if exit_code == 0:
            completion = read_json(Path(node.get("run_dir") or node.get("output_dir") or "") / "completion.json") \
                if node.get("kind") == "train" else None
            if isinstance(completion, dict) and completion.get("status") == "repair_needed":
                self._finish_failure(node, now, "repair_needed", "repair_needed",
                                     f"completion.json reports repair_needed: {problems}", tail="")
            elif isinstance(completion, dict):
                self._finish_failure(node, now, "repair_needed", "verification_failed",
                                     f"exit code 0 but completion verification failed: {problems}", tail="")
            else:
                self._finish_failure(node, now, "failed", "incomplete",
                                     f"exit code 0 but no verified completion receipt: {problems}", tail="")
            return

        # 3) classify from exit code + log tail
        tail = self._tail(node)
        kind = classify_failure(exit_code, tail)
        if exit_code is None and kind in ("unknown", "incomplete"):
            kind = "interrupted"  # adopted child vanished without a usable exit code
        if kind == "interrupted":
            self._handle_interrupted(node, now, tail)
        elif kind == "io_transient":
            self._handle_io_transient(node, now, tail)
        elif kind == "missing_resource":
            self._finish_failure(node, now, "blocked", "missing_resource",
                                 f"missing resource: {_first_marker_line(tail.lower(), DISK_MARKERS + MISSING_MARKERS) or 'required file/data/cache missing'}", tail=tail)
        elif kind == "oom":
            self._finish_failure(node, now, "failed", "oom",
                                 "CUDA out of memory / OutOfMemoryError in log tail; not auto-retried, protocol unchanged", tail=tail)
        elif kind == "nonfinite":
            self._finish_failure(node, now, "failed", "nonfinite",
                                 "non-finite loss/gradient (NaN/Inf) in log tail; not auto-retried", tail=tail)
        elif kind == "code_error":
            self._finish_failure(node, now, "failed", "code_error",
                                 f"code error: {_first_marker_line(tail.lower(), CODE_MARKERS) or 'traceback/exception'}", tail=tail)
        else:
            self._finish_failure(node, now, "failed", "unknown",
                                 f"exit code {exit_code} without a recognized failure signature; inspect log", tail=tail)

    def _verify_node(self, node):
        try:
            if node.get("kind") == "train":
                result = self.hooks.verify_training(node)
            elif node.get("kind") in ("eval", "reuse_receipt"):
                result = self.hooks.verify_eval(node)
            else:
                result = {"ok": False, "problems": [f"no completion verifier for kind {node.get('kind')!r}"]}
        except Exception as error:  # noqa: BLE001 - verifier failure is never proof of completion
            return {"ok": False, "problems": [f"verifier raised {type(error).__name__}: {error}"]}
        if not isinstance(result, dict):
            return {"ok": False, "problems": ["verifier returned a non-dict result"]}
        return result

    def _tail(self, node):
        try:
            return self.hooks.read_log_tail(node.get("log_path")) or ""
        except Exception:  # noqa: BLE001
            return ""

    def _alert(self, node, now, *, tail="", failure_kind=None, extra=None):
        """Append alerts.jsonl and invoke the notify command (if configured) with JSON payload."""
        payload = {
            "schema": ALERT_SCHEMA, "ts": iso(now), "event": "node_failure",
            "severity": "error" if node.get("status") in ("failed", "repair_needed") else "warning",
            "run_root": str(self.run_root), "plan_hash": self.plan_hash,
            "controller_pid": self.pid, "node_id": node.get("node_id"), "run_id": node.get("run_id"),
            "job_id": node.get("job_id"), "kind": node.get("kind"), "status": node.get("status"),
            "failure_kind": failure_kind or node.get("failure_kind"),
            "failure_reason": node.get("failure_reason"), "exit_code": node.get("exit_code"),
            "retry_count": node.get("retry_count", 0), "gpu": node.get("gpu"),
            "log_path": node.get("log_path"), "receipt_path": node.get("receipt_path"),
            "log_tail": (tail or "")[-1500:],
        }
        if extra:
            payload.update(extra)
        append_jsonl(self.alerts_path, payload)
        self._event("alert", now, node=node, failure_kind=payload["failure_kind"], severity=payload["severity"])
        command = self.notify_command
        if not command:
            return
        try:
            result = self.hooks.notify(command, payload)
        except Exception as error:  # noqa: BLE001 - notification must never break the queue
            result = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        self._event("notify", now, node=node, ok=bool(isinstance(result, dict) and result.get("ok")),
                    result=result if isinstance(result, dict) else {"raw": str(result)[:300]})

    def _finish_failure(self, node, now, status, failure_kind, reason, *, tail="", alert=True):
        node["status"] = status
        node["failure_kind"] = failure_kind
        node["failure_reason"] = reason
        node["heartbeat_at"] = iso(now)
        node["next_retry_at"] = None
        history = list(node.get("retry_history") or [])
        history.append(self._retry_history_entry(node, now))
        node["retry_history"] = history
        self._event("failed" if status == "failed" else "blocked" if status == "blocked" else "repair_needed",
                    now, node=node, **{"from": "running", "to": status}, failure_kind=failure_kind, reason=reason)
        self._log(f"{status} {node['node_id']}: {failure_kind}: {reason}")
        if alert:
            self._alert(node, now, tail=tail, failure_kind=failure_kind)
        self.dirty = True

    def _retry_history_entry(self, node, now, *, manual=False):
        return {"at": iso(now), "exit_code": node.get("exit_code"), "failure_kind": node.get("failure_kind"),
                "failure_reason": node.get("failure_reason"), "retry_count": node.get("retry_count", 0),
                "manual": bool(manual), "gpu": node.get("gpu"), "pid": node.get("pid")}

    def _handle_io_transient(self, node, now, tail):
        marker = _first_marker_line(tail.lower(), IO_MARKERS)
        if int(node.get("retry_count") or 0) < self.max_io_retries:
            history = list(node.get("retry_history") or [])
            history.append(self._retry_history_entry(node, now))
            node["retry_history"] = history
            attempt = int(node.get("retry_count") or 0) + 1
            delay = self.retry_base_seconds * (2 ** (attempt - 1))
            resumable, artifact, detail = self._resumable_state(node)
            if artifact == "nonempty" and not resumable:
                node["retry_count"] = attempt
                self._finish_failure(node, now, "repair_needed", "existing_output_without_resume",
                                     f"IO-transient retry {attempt}/{self.max_io_retries} refused: {detail}; "
                                     "existing artifacts preserved", tail=tail)
                return
            node["retry_count"] = attempt
            node["status"] = "pending"
            node["failure_kind"] = "io_transient"
            node["failure_reason"] = f"IO transient ({marker or 'I/O error'}); retry {attempt}/{self.max_io_retries} in {delay:.0f}s"
            node["next_retry_at"] = now + delay
            node["resume"] = bool(resumable) or bool(node.get("resume"))
            if resumable:
                node["resumed"] = True
            node["gpu"] = None
            node["pid"] = None
            node["start_token"] = None
            node["started_at"] = None
            node["ended_at"] = None
            node["exit_code"] = None
            node["heartbeat_at"] = iso(now)
            self._event("retry_scheduled", now, node=node, attempt=attempt, delay_seconds=delay,
                        failure_kind="io_transient", resume=bool(resumable), detail=detail)
            self._log(f"io_transient {node['node_id']}: retry {attempt}/{self.max_io_retries} in {delay:.0f}s")
            self.dirty = True
            return
        self._finish_failure(node, now, "failed", "io_transient",
                             f"IO transient retries exhausted ({self.max_io_retries}); last: {marker or 'I/O error'}", tail=tail)

    def _handle_interrupted(self, node, now, tail="", reason=None):
        marker = _first_marker_line((tail or "").lower(), SIGNAL_MARKERS)
        resumable, artifact, detail = self._resumable_state(node)
        history = list(node.get("retry_history") or [])
        history.append(self._retry_history_entry(node, now))
        node["retry_history"] = history
        node["failure_kind"] = "interrupted"
        node["failure_reason"] = reason or f"interrupted ({marker or ('signal/exit ' + str(node.get('exit_code')))})"
        node["heartbeat_at"] = iso(now)
        self._event("interrupted", now, node=node, **{"from": "running", "to": "interrupted"},
                    detail=detail, resumable=bool(resumable), artifact_state=artifact)
        if resumable:
            node["status"] = "pending"
            node["resume"] = True
            node["resumed"] = True
            node["gpu"] = None
            node["pid"] = None
            node["start_token"] = None
            node["started_at"] = None
            node["ended_at"] = None
            node["exit_code"] = None
            node["next_retry_at"] = None
            self._event("requeued_resume", now, node=node, detail=detail)
            self._log(f"interrupted {node['node_id']}: resumable checkpoint found; requeued with --resume")
            self.dirty = True
            return
        if artifact == "empty":
            node["status"] = "pending"
            node["resume"] = False
            node["gpu"] = None
            node["pid"] = None
            node["start_token"] = None
            node["started_at"] = None
            node["ended_at"] = None
            node["exit_code"] = None
            node["next_retry_at"] = None
            self._event("requeued_fresh", now, node=node, detail=detail)
            self._log(f"interrupted {node['node_id']}: no artifacts written yet; requeued fresh")
            self.dirty = True
            return
        node["status"] = "repair_needed"
        node["failure_reason"] = (f"interrupted without a resumable checkpoint ({detail}); existing artifacts "
                                  "preserved, never restarted from scratch - inspect or use manual retry")
        self._event("repair_needed", now, node=node, **{"from": "interrupted", "to": "repair_needed"}, detail=detail)
        self._log(f"repair_needed {node['node_id']}: {detail}")
        self._alert(node, now, tail=tail, failure_kind="interrupted_no_resume")
        self.dirty = True

    # ------------------------------------------------------------ reconciliation at controller start
    def _reconcile(self, now):
        adopted = 0
        for node_id in list(self.state["node_order"]):
            node = self.nodes.get(node_id)
            if node is None:
                continue
            status = node.get("status")
            if status == "running":
                pid = node.get("pid")
                alive = False
                if pid:
                    try:
                        alive = bool(self.hooks.process_alive(int(pid), node.get("start_token"), node))
                    except Exception:  # noqa: BLE001 - unknown liveness is treated as dead
                        alive = False
                if alive:
                    node["adopted"] = True
                    node["heartbeat_at"] = iso(now)
                    self.procs.pop(node_id, None)
                    gpu = node.get("gpu")
                    if gpu is not None and str(gpu) in self.gpus and str(gpu) not in self.held_locks:
                        if self.hooks.acquire_gpu_lock(str(gpu)):
                            self.held_locks.add(str(gpu))
                    adopted += 1
                    self._event("adopted", now, node=node, pid=pid, start_token=node.get("start_token"),
                                gpu=gpu, gpu_lock_held=str(gpu) in self.held_locks)
                    self._log(f"adopted live child {node_id} pid={pid} on GPU {gpu} (not relaunched)")
                else:
                    self._event("reconcile_dead", now, node=node, pid=pid)
                    self._log(f"recorded child {node_id} pid={pid} is gone; reconciling from artifacts")
                    self._finish_node(node, None, now, adopted_dead=True)
            elif status == "pending" and node.get("executable"):
                # keep pending; prelaunch guard checks artifacts before any fresh launch
                continue
        # soft-blocked dependents are recomputed every poll; nothing else to do for terminal nodes
        return adopted

    # ------------------------------------------------------------ progress / heartbeat / health
    def _train_progress(self, node, now):
        run_dir = Path(node.get("run_dir") or node.get("output_dir") or "")
        progress = {"epoch": 0, "step": None, "frame": None, "blocks": None}
        csv_path = run_dir / "epochs.csv"
        rows = []
        if csv_path.is_file():
            try:
                with open(csv_path, "r", encoding="utf-8", newline="") as handle:
                    raw = list(csv.reader(handle))
                if raw:
                    header = [item.strip() for item in raw[0]]
                    for values in raw[1:]:
                        if not values or len(values) != len(header):
                            continue
                        rows.append(dict(zip(header, values)))
            except (OSError, UnicodeDecodeError, csv.Error):
                rows = []
        epochs = []
        for row in rows:
            value = _int_or_none(row.get("epoch"))
            if value is not None:
                epochs.append((value, row))
        epochs.sort(key=lambda pair: pair[0])
        completed = 0
        for value, _ in epochs:
            if value == completed + 1:
                completed = value
            elif value > completed + 1:
                break
        if epochs:
            last_epoch, last_row = epochs[-1]
            for key in ("updates", "step", "global_step", "optimizer_updates"):
                value = _int_or_none(last_row.get(key))
                if value is not None:
                    progress["step"] = value
                    break
            for key in ("samples", "frames", "images"):
                value = _int_or_none(last_row.get(key))
                if value is not None:
                    progress["frame"] = value
                    break
            if completed == 0 and last_epoch >= 1:
                completed = last_epoch
        progress["epoch"] = completed
        status = read_json(run_dir / "status.json") if run_dir else None
        stage = "training"
        if isinstance(status, dict):
            stage = str(status.get("stage") or "training")
            if status.get("status") == "failed":
                stage = "failed"
        progress["stage"] = stage
        progress["total_epochs"] = P.EPOCHS
        elapsed_h = None
        started = parse_iso(node.get("started_at"))
        if started is not None:
            elapsed_h = max(0.0, (now - started) / 3600.0)
            progress["elapsed_hours"] = round(elapsed_h, 3)
        history = self.progress_history.setdefault(node["node_id"], [])
        if not history or history[-1][1] != completed:
            history.append((now, completed))
        cutoff = now - 3600.0
        recent = [(ts, value) for ts, value in history if ts >= cutoff]
        if len(recent) >= 2 and recent[-1][1] > recent[0][1] and recent[-1][0] > recent[0][0]:
            rate = (recent[-1][1] - recent[0][1]) / ((recent[-1][0] - recent[0][0]) / 3600.0)
            progress["throughput_epochs_per_hour"] = round(rate, 4)
            remaining = max(0, P.EPOCHS - completed)
            progress["eta_hours"] = round(remaining / rate, 3) if rate > 0 else None
            node["eta_hours"] = progress["eta_hours"]
        elif elapsed_h and elapsed_h > 0 and completed > 0:
            rate = completed / elapsed_h
            progress["throughput_epochs_per_hour"] = round(rate, 4)
            progress["eta_hours"] = round((P.EPOCHS - completed) / rate, 3) if rate > 0 else None
            node["eta_hours"] = progress["eta_hours"]
        else:
            progress["throughput_epochs_per_hour"] = None
            progress["eta_hours"] = None
            node["eta_hours"] = None
        node["stage"] = stage
        return progress

    def _eval_progress(self, node, now):
        fused = Path(node.get("output_dir") or "")
        candidates = [fused / "status.json", fused / "progress.json"]
        out_root = node.get("out_root")
        if out_root:
            candidates.append(Path(out_root) / "progress.json")
        status = None
        for candidate in candidates:
            payload = read_json(candidate) if str(candidate) else None
            if isinstance(payload, dict):
                status = payload
                break
        progress = {"epoch": None, "step": None, "frame": 0, "blocks": None, "stage": "evaluating",
                    "frames_total": P.VALIDATION_FRAMES}
        frames_done = 0
        if isinstance(status, dict):
            nested = status.get("progress") if isinstance(status.get("progress"), dict) else status
            stage = status.get("stage") or nested.get("stage")
            if stage:
                progress["stage"] = str(stage)
            for key in ("frames_done", "frames_completed", "frames_finished", "frame", "frames", "done_frames"):
                value = _int_or_none(nested.get(key))
                if value is not None:
                    frames_done = value
                    break
            blocks_done = None
            for key in ("blocks_committed", "blocks_done", "scenes_done", "scene_index", "blocks_finished", "block"):
                value = _int_or_none(nested.get(key))
                if value is not None:
                    blocks_done = value
                    break
            blocks_total = None
            for key in ("blocks_total", "scenes_total", "total_scenes", "scene_count"):
                value = _int_or_none(nested.get(key))
                if value is not None:
                    blocks_total = value
                    break
            if blocks_done is not None:
                progress["blocks"] = [blocks_done, blocks_total if blocks_total is not None else P.VALIDATION_SCENES]
                progress["blocks_done"] = blocks_done
                progress["blocks_total"] = blocks_total if blocks_total is not None else P.VALIDATION_SCENES
            total = _int_or_none(nested.get("frames_total") or nested.get("total_frames"))
            if total:
                progress["frames_total"] = total
        progress["frame"] = frames_done
        history = self.progress_history.setdefault(node["node_id"], [])
        if not history or history[-1][1] != frames_done:
            history.append((now, frames_done))
        cutoff = now - 3600.0
        recent = [(ts, value) for ts, value in history if ts >= cutoff]
        if len(recent) >= 2 and recent[-1][1] > recent[0][1] and recent[-1][0] > recent[0][0]:
            rate = (recent[-1][1] - recent[0][1]) / ((recent[-1][0] - recent[0][0]) / 3600.0)
            progress["throughput_frames_per_hour"] = round(rate, 2)
            remaining = max(0, P.VALIDATION_FRAMES - frames_done)
            progress["eta_hours"] = round(remaining / rate, 3) if rate > 0 else None
            node["eta_hours"] = progress["eta_hours"]
        else:
            progress["throughput_frames_per_hour"] = None
            progress["eta_hours"] = None
            node["eta_hours"] = None
        node["stage"] = progress["stage"]
        return progress

    def _update_running(self, now):
        running = [node for node in self.nodes.values() if node.get("status") == "running"]
        for node in running:
            node["heartbeat_at"] = iso(now)
            try:
                if node.get("kind") == "train":
                    node["progress"] = self._train_progress(node, now)
                else:
                    node["progress"] = self._eval_progress(node, now)
            except Exception as error:  # noqa: BLE001 - progress must never kill the controller
                self._event("progress_error", now, node=node, error=f"{type(error).__name__}: {error}")

    def _sample_health(self, now):
        try:
            gpu_info = self.hooks.probe_gpus(self.gpus)
        except Exception as error:  # noqa: BLE001
            gpu_info = {str(gpu): {"ok": False, "error": f"{type(error).__name__}: {error}", "compute_pids": []} for gpu in self.gpus}
        gpus = {}
        running_gpu = {node.get("gpu"): node["node_id"] for node in self.nodes.values() if node.get("status") == "running" and node.get("gpu") is not None}
        for gpu in self.gpus:
            info = dict((gpu_info or {}).get(str(gpu)) or {})
            info.setdefault("ok", False)
            info.setdefault("compute_pids", [])
            info["queue_job"] = running_gpu.get(str(gpu))
            info["project_lock_held_by_queue"] = str(gpu) in self.held_locks
            gpus[str(gpu)] = info
        try:
            system = self.hooks.system_metrics()
        except Exception as error:  # noqa: BLE001
            system = {"error": f"{type(error).__name__}: {error}"}
        record = {"ts": iso(now), "schema": "gsrc_queue_health_v1", "controller_pid": self.pid,
                  "controller_status": (self.state.get("controller") or {}).get("status"),
                  "gpus": gpus, "system": system,
                  "running": [{"node_id": node["node_id"], "run_id": node.get("run_id"), "kind": node.get("kind"),
                               "gpu": node.get("gpu"), "stage": node.get("stage"), "progress": node.get("progress"),
                               "eta_hours": node.get("eta_hours")}
                              for node in self.nodes.values() if node.get("status") == "running"]}
        append_jsonl(self.health_path, record)
        self.state["gpus"] = gpus
        self.state["system"] = system
        self.last_health_write = now
        bad = [gpu for gpu, info in gpus.items() if not info.get("ok")]
        if bad and not self._gpu_probe_alerted:
            self._gpu_probe_alerted = True
            payload = {"schema": ALERT_SCHEMA, "ts": iso(now), "event": "gpu_probe_failed", "severity": "warning",
                       "run_root": str(self.run_root), "controller_pid": self.pid, "gpus": {gpu: gpus[gpu].get("error") for gpu in bad},
                       "message": "GPU occupancy probe failed; affected cards are treated as busy and not scheduled until probes recover"}
            append_jsonl(self.alerts_path, payload)
            self._event("alert", now, failure_kind="gpu_probe_failed", gpus=bad)
            if self.notify_command:
                with contextlib.suppress(Exception):
                    self.hooks.notify(self.notify_command, payload)
        elif not bad and self._gpu_probe_alerted:
            self._gpu_probe_alerted = False
            self._event("gpu_probe_recovered", now)

    # ------------------------------------------------------------ scheduling
    def _pause_requested(self):
        return self.pause_flag.exists()

    def _dep_statuses(self, node):
        return [self.nodes.get(dep_id) for dep_id in node.get("dependencies") or []]

    def _deps_done(self, node):
        deps = self._dep_statuses(node)
        return all(dep is not None and dep.get("status") in DONE for dep in deps)

    def _refresh_dependents(self, now):
        """Propagate failed/soft-blocked dependencies to dependents; unblock when deps complete."""
        for node_id in list(self.state["node_order"]):
            node = self.nodes.get(node_id)
            if node is None or not node.get("executable") or node.get("kind") in BASELINE_KINDS:
                continue
            if node.get("status") not in ("pending", "blocked"):
                continue
            deps = self._dep_statuses(node)
            if any(dep is None for dep in deps):
                continue  # unknown dependency: leave pending (will never launch)
            hard = next((dep for dep in deps if dep.get("status") not in DONE
                         and (dep.get("status") in ("failed", "repair_needed")
                              or (dep.get("status") == "blocked" and dep.get("failure_kind") not in SOFT_BLOCK_KINDS))), None)
            soft = next((dep for dep in deps if dep.get("status") == "blocked" and dep.get("failure_kind") in SOFT_BLOCK_KINDS), None)
            waiting = [dep for dep in deps if dep.get("status") not in DONE and dep is not hard and dep is not soft]
            current_kind = node.get("failure_kind")
            if hard is not None:
                reason = f"dependency {hard['node_id']} is {hard.get('status')} ({hard.get('failure_kind') or 'failed'})"
                if node.get("status") != "blocked" or current_kind != "dependency_failed" or node.get("failure_reason") != reason:
                    old = node.get("status")
                    node["status"] = "blocked"
                    node["failure_kind"] = "dependency_failed"
                    node["failure_reason"] = reason
                    node["heartbeat_at"] = iso(now)
                    node["gpu"] = None
                    self._event("blocked", now, node=node, **{"from": old, "to": "blocked"},
                                failure_kind="dependency_failed", reason=reason)
                    self.dirty = True
                continue
            if node.get("status") == "blocked":
                # either all deps are DONE or only soft/waiting deps remain -> release the hard block
                if current_kind in DEPENDENCY_BLOCK_KINDS:
                    old = node.get("status")
                    node["status"] = "pending"
                    node["failure_kind"] = None
                    node["failure_reason"] = None
                    self._event("unblocked", now, node=node, **{"from": old, "to": "pending"})
                    self.dirty = True
            if soft is not None and node.get("status") == "pending":
                reason = f"waiting for dependency {soft['node_id']} ({soft.get('failure_kind')})"
                node["status"] = "blocked"
                node["failure_kind"] = "dependency_waiting_external_baseline"
                node["failure_reason"] = reason
                node["heartbeat_at"] = iso(now)
                self._event("blocked", now, node=node, **{"from": "pending", "to": "blocked"},
                            failure_kind="dependency_waiting_external_baseline", reason=reason)
                self.dirty = True

    def _priority_key(self, node):
        resume_first = 0 if (node.get("resume") or node.get("resumed") or node.get("failure_kind") == "interrupted") else 1
        tier_rank = TIER_ORDER.get(node.get("tier") or "core", 9)
        priority = _int_or_none(node.get("priority"))
        return (resume_first, tier_rank, priority if priority is not None else 10000,
                self.state["node_order"].index(node["node_id"]) if node["node_id"] in self.state["node_order"] else 10 ** 9)

    def _is_gpu_job(self, node):
        if node.get("kind") in ("train", "eval", "probe"):
            return True
        return node.get("gpu_preferred") is not None or bool(node.get("env", {}).get("CUDA_VISIBLE_DEVICES"))

    def _choose_gpu(self, node, free, used):
        preferred = node.get("gpu_preferred")
        allowed = node.get("allowed_gpus") or list(self.gpus)
        pinned = node.get("pinned_gpu")
        if pinned is not None:
            return str(pinned) if (str(pinned) in self.gpus and free.get(str(pinned)) and str(pinned) not in used) else None
        order = []
        if preferred is not None and str(preferred) in allowed and str(preferred) in self.gpus:
            order.append(str(preferred))
        for gpu in self.gpus:
            if gpu in allowed and gpu not in order:
                order.append(gpu)
        for gpu in order:
            if free.get(gpu) and gpu not in used and gpu not in self.held_locks - {gpu}:  # held locks are ours
                if gpu in self.held_locks or free.get(gpu):
                    return gpu
        return None

    def _sample_and_claim(self, now):
        """Probe GPU occupancy; claim project locks for free cards we may launch on."""
        try:
            gpu_info = self.hooks.probe_gpus(self.gpus)
        except Exception as error:  # noqa: BLE001
            gpu_info = {str(gpu): {"ok": False, "error": f"{type(error).__name__}: {error}", "compute_pids": []} for gpu in self.gpus}
            self._event("gpu_probe_error", now, error=str(error))
        running = [node for node in self.nodes.values() if node.get("status") == "running"]
        occupied = {str(node.get("gpu")) for node in running if node.get("gpu") is not None}
        free = {}
        for gpu in self.gpus:
            info = (gpu_info or {}).get(str(gpu)) or {}
            if gpu in occupied:
                free[gpu] = False
                continue
            if not info.get("ok", False):
                free[gpu] = False
                continue
            if info.get("compute_pids"):
                free[gpu] = False
                continue
            if gpu in self.held_locks:
                free[gpu] = True
                continue
            try:
                acquired = bool(self.hooks.acquire_gpu_lock(gpu))
            except Exception as error:  # noqa: BLE001 - lock backend failure -> treat as busy
                self._event("gpu_lock_error", now, gpu=gpu, error=f"{type(error).__name__}: {error}")
                acquired = False
            if acquired:
                self.held_locks.add(gpu)
                free[gpu] = True
            else:
                free[gpu] = False
        return free

    def _schedule(self, now):
        if self._pause_requested():
            return 0
        free = self._sample_and_claim(now)
        running = [node for node in self.nodes.values() if node.get("status") == "running"]
        used = {str(node.get("gpu")) for node in running if node.get("gpu") is not None}
        eval_running = sum(1 for node in running if node.get("kind") in EVAL_KINDS and node.get("gpu") is not None)
        cpu_running = sum(1 for node in running if node.get("gpu") is None and node.get("executable"))
        candidates = []
        for node_id in self.state["node_order"]:
            node = self.nodes.get(node_id)
            if node is None or not node.get("executable"):
                continue
            if node.get("status") != "pending":
                continue
            if not self._deps_done(node):
                continue
            next_at = node.get("next_retry_at")
            if next_at is not None and now < float(next_at):
                continue
            candidates.append(node)
        candidates.sort(key=self._priority_key)
        launched = 0
        for node in candidates:
            if not self._deps_done(node) or node.get("status") != "pending":
                continue
            next_at = node.get("next_retry_at")
            if next_at is not None and now < float(next_at):
                continue
            if self._is_gpu_job(node):
                if node.get("kind") in EVAL_KINDS and eval_running >= self.eval_concurrency:
                    continue
                gpu = self._choose_gpu(node, free, used)
                if gpu is None:
                    continue
                if not self._prelaunch_guard(node):
                    continue
                if gpu not in self.held_locks:
                    # a card reported free but lock not held (e.g. pin/adopted edge): claim it now
                    try:
                        if not self.hooks.acquire_gpu_lock(gpu):
                            continue
                    except Exception:  # noqa: BLE001
                        continue
                    self.held_locks.add(gpu)
                if self._launch(node, gpu, now):
                    used.add(gpu)
                    free[gpu] = False
                    if node.get("kind") in EVAL_KINDS:
                        eval_running += 1
                    launched += 1
            else:
                if cpu_running >= 1:
                    continue
                if not self._prelaunch_guard(node):
                    continue
                if self._launch(node, None, now):
                    cpu_running += 1
                    launched += 1
        # release unneeded locks claimed during sampling (keep only cards hosting our jobs)
        for gpu in list(self.held_locks):
            if gpu not in used:
                self._release_gpu(gpu)
        return launched

    def _poll_running(self, now):
        for node_id in list(self.state["node_order"]):
            node = self.nodes.get(node_id)
            if node is None or node.get("status") != "running":
                continue
            handle = self.procs.get(node_id)
            if handle is not None:
                try:
                    rc = handle.poll()
                except Exception as error:  # noqa: BLE001 - treat as dead child, reconcile artifacts
                    self._event("poll_error", now, node=node, error=f"{type(error).__name__}: {error}")
                    rc = None
                if rc is None:
                    continue
                exit_code = handle.returncode if getattr(handle, "returncode", None) is not None else rc
                self._finish_node(node, exit_code, now)
            else:
                pid = node.get("pid")
                alive = False
                if pid:
                    try:
                        alive = bool(self.hooks.process_alive(int(pid), node.get("start_token"), node))
                    except Exception:  # noqa: BLE001
                        alive = False
                if alive:
                    continue
                self._finish_node(node, None, now, adopted_dead=True)

    def _should_exit(self, now, paused):
        running = [node for node in self.nodes.values() if node.get("status") == "running"]
        if running:
            return None
        if paused:
            return "paused"
        actionable = []
        soft = []
        for node in self.nodes.values():
            if node.get("declarative"):
                continue
            status = node.get("status")
            managed = node.get("managed") == "baseline"
            if node.get("executable") and status == "pending":
                actionable.append(node)
            elif status == "blocked" and node.get("failure_kind") in SOFT_BLOCK_KINDS and (node.get("executable") or managed):
                soft.append(node)
        if actionable or soft:
            return None
        bad = [node for node in self.nodes.values()
               if not node.get("declarative") and node.get("status") in ("failed", "blocked", "repair_needed", "interrupted")
               and (node.get("executable") or node.get("managed") == "baseline")]
        return "incomplete" if bad else "completed"

    # ------------------------------------------------------------ main loop
    def _read_plan_for_expansion(self, info):
        """Default ``hooks.expand_plan``: re-run matrix_plan with the reusable baseline."""
        return _configgen().matrix_plan(self.run_root, paths=self.paths, gpus=tuple(self.gpus),
                                         baseline=info, code_commit=self.code_commit)

    def _default_probe_baseline(self, info, state):
        cg = _configgen()
        return cg.discover_baseline(self.run_root, explicit_run=info.get("run_dir") or self.baseline_run,
                                    explicit_config=info.get("config_path") or self.baseline_config,
                                    verify_weights=True)

    def _wire_default_hooks(self):
        if self.hooks.probe_baseline is None:
            self.hooks.probe_baseline = self._default_probe_baseline
        if self.hooks.expand_plan is None:
            self.hooks.expand_plan = self._read_plan_for_expansion

    def _set_controller(self, status, now, **extra):
        controller = self.state.setdefault("controller", {})
        controller.update({"pid": self.pid, "start_token": self.start_token, "status": status,
                           "last_heartbeat": iso(now)})
        if status == "running" and not controller.get("started_at"):
            controller["started_at"] = iso(now)
        if extra:
            controller.update(extra)

    def run(self):
        """Run until completed / paused / incomplete; returns process exit code."""
        now = self._now()
        self._wire_default_hooks()
        self._prepare_dirs()
        self.started_at = now
        first = self._load_or_init_state(now)
        self._set_controller("running", now, started_at=self.state.get("controller", {}).get("started_at") or iso(now),
                             ended_at=None, exit_reason=None, hostname=os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME"))
        self._event("controller_started", now, resumed=not first, pid=self.pid, start_token=self.start_token,
                    gpus=list(self.gpus), plan_hash=self.plan_hash, test_mode=self.test_mode)
        self._log(f"controller pid={self.pid} run_root={self.run_root} gpus={','.join(self.gpus)} "
                  f"plan_hash={self.plan_hash[:12]} resumed_state={not first}")

        # baseline nodes: reuse completed immediately, running/incomplete/repair mapped to blocked/repair
        baseline_info = self.state.get("baseline") or compact_baseline(self.plan.get("baseline"))
        with contextlib.suppress(Exception):
            # On restart re-derive the baseline state with the hook only when it was not reusable/absent.
            if normalize_baseline_state(baseline_info.get("state")) in ("running", "weights_ready", "incomplete", "repair_needed"):
                try:
                    fresh = self.hooks.probe_baseline(baseline_info, self.state)
                    if isinstance(fresh, dict):
                        baseline_info = fresh
                except Exception as error:  # noqa: BLE001
                    self._event("baseline_probe_error", now, error=f"{type(error).__name__}: {error}")
        self._apply_baseline_state(baseline_info, now, initial=True)
        if normalize_baseline_state((self.state.get("baseline") or {}).get("state")) != "reusable":
            self._next_baseline_check = now
        self._refresh_baseline(now)
        self._refresh_dependents(now)
        self._annotate_eval_weights()

        adopted = self._reconcile(now)
        self._persist(now, heartbeat=True)
        self.last_health_write = 0.0
        self._sample_health(now)
        self._persist(now)

        status = "running"
        try:
            while True:
                now = self._now()
                self._poll_running(now)
                self._refresh_baseline(now)
                self._refresh_dependents(now)
                paused = self._pause_requested()
                if not paused:
                    self._schedule(now)
                self._update_running(now)
                if now - self.last_health_write >= self.health_interval:
                    self._sample_health(now)
                    self.dirty = True
                state_due = (now - self.last_state_write) >= self.state_interval
                if self.dirty or state_due:
                    self._persist(now, heartbeat=state_due)
                exit_status = self._should_exit(now, paused)
                if exit_status is not None:
                    status = exit_status
                    break
                self.hooks.sleep(self.poll_seconds)
        except KeyboardInterrupt:
            status = "stopped"
            self._log("controller interrupted by user; running children are NOT killed and keep running. "
                      "Re-run `resume` to adopt them.")
            now = self._now()
            self._update_running(now)
            if self.dirty or True:
                self._persist(now)
            self._set_controller("stopped", now, ended_at=iso(now),
                                 exit_reason="controller_interrupted_children_kept_running")
            atomic_json(self.state_path, self.state)
            self._event("controller_stopped", now, reason="keyboard_interrupt", children_kept_running=True)
            return 130

        now = self._now()
        final_status = {"completed": "completed", "paused": "paused", "incomplete": "incomplete"}.get(status, status)
        self._set_controller(final_status, now, ended_at=iso(now),
                             exit_reason=status, adopted_children=adopted)
        self._persist(now, heartbeat=True)
        self._event("controller_finished", now, status=status, counts=self._counts())
        self._log(f"controller finished: status={final_status} counts={self._counts()}")
        if status == "paused":
            pending = [node["node_id"] for node in self.nodes.values()
                       if node.get("executable") and node.get("status") in ("pending", "blocked")]
            self._log(f"pause flag present ({self.pause_flag}); no children running; pending/blocked left untouched: {pending}. "
                      "Re-run `resume` to continue.")
            return 0
        if status == "incomplete":
            bad = [node for node in self.nodes.values()
                   if not node.get("declarative") and node.get("status") in ("failed", "blocked", "repair_needed", "interrupted")
                   and (node.get("executable") or node.get("managed") == "baseline")]
            payload = {"schema": ALERT_SCHEMA, "ts": iso(now), "event": "queue_incomplete", "severity": "error",
                       "run_root": str(self.run_root), "controller_pid": self.pid,
                       "nodes": [{"node_id": node["node_id"], "status": node["status"], "failure_kind": node.get("failure_kind"),
                                  "failure_reason": node.get("failure_reason")} for node in bad]}
            append_jsonl(self.alerts_path, payload)
            if self.notify_command:
                with contextlib.suppress(Exception):
                    self.hooks.notify(self.notify_command, payload)
            return 1
        return 0


# =========================================================================== preflight
def run_preflight(args, *, hooks=None, gpu_probe=None, baseline_probe=None, env=None, now=None):
    """Read-only server/env preflight.  Returns (exit_code, payload)."""
    now = float(now if now is not None else time.time())
    run_root = Path(args.run_root).resolve()
    paths_file = Path(args.paths)
    if not paths_file.is_absolute():
        paths_file = (Path.cwd() / paths_file).resolve()
    gpus = parse_gpus(args.gpus)
    env = os.environ if env is None else env
    checks = []

    def add(name, ok, detail, severity="blocker"):
        checks.append({"name": name, "ok": bool(ok), "severity": severity, "detail": detail})

    # ---- paths
    resolved = None
    try:
        from experiments.fusion._ditr_base import paths as ditr_paths
        resolved = ditr_paths.load(paths_file)
        add("paths.load", True, f"loaded {paths_file}")
    except SystemExit as error:
        add("paths.load", False, str(error))
    except Exception as error:  # noqa: BLE001
        add("paths.load", False, f"{type(error).__name__}: {error}")
    if resolved is not None:
        missing = [key for key in ("ditr_root", "config", "data_root", "hf_cache", "info")
                   if not Path(str(resolved.get(key) or "")).exists()]
        add("paths.targets_exist", not missing, f"missing: {missing}" if missing else "ditr_root/config/data_root/hf_cache/info exist")
        try:
            samples = ditr_paths.samples_file(resolved)
            add("paths.samples_file", Path(samples).is_file(), str(samples))
        except BaseException as error:  # noqa: BLE001 - samples_file raises SystemExit
            add("paths.samples_file", False, str(error))

    # ---- git SHA / upstream commit
    git = {"code_sha": git_commit(P.ROOT), "upstream_sha": None, "expected_upstream_commit": None, "match": None}
    if resolved is not None:
        ditr_root = Path(str(resolved.get("ditr_root") or ""))
        git["expected_upstream_commit"] = resolved.get("expected_upstream_commit")
        if (ditr_root / ".git").exists():
            git["upstream_sha"] = git_commit(ditr_root)
        if git["expected_upstream_commit"] and git["upstream_sha"]:
            git["match"] = str(git["upstream_sha"]).startswith(str(git["expected_upstream_commit"]))
    add("git.code_sha", bool(git["code_sha"]), git["code_sha"] or "git rev-parse HEAD unavailable", severity="warning")
    if git["expected_upstream_commit"]:
        add("git.upstream_commit", git["match"] is not False,
            f"upstream={git['upstream_sha']} expected={git['expected_upstream_commit']} (record only)", severity="warning")

    # ---- DINOv2 HF cache (offline, no download)
    hf = {"hf_home": None, "hf_hub_cache": None, "hf_hub_offline_expected": "1",
          "env_hf_home": env.get("HF_HOME"), "env_hf_hub_cache": env.get("HF_HUB_CACHE"),
          "env_hf_hub_offline": env.get("HF_HUB_OFFLINE"), "repo": DINO_REPO, "weight_path": None,
          "bound": False, "cache_files": {}}
    if resolved is not None:
        home = Path(str(resolved.get("hf_cache") or ""))
        hub = home / "hub"
        hf.update({"hf_home": str(home), "hf_hub_cache": str(hub)})
        hf["bound"] = (str(env.get("HF_HOME")) == str(home) and str(env.get("HF_HUB_CACHE")) == str(hub)
                       and str(env.get("HF_HUB_OFFLINE")) == "1")
        add("hf.env_binding", hf["bound"],
            f"expected HF_HOME={home} HF_HUB_CACHE={hub} HF_HUB_OFFLINE=1; current "
            f"HF_HOME={env.get('HF_HOME')!r} HF_HUB_CACHE={env.get('HF_HUB_CACHE')!r} "
            f"HF_HUB_OFFLINE={env.get('HF_HUB_OFFLINE')!r} (trainer rebinds these; recorded for diagnosis)",
            severity="warning")
        add("hf.cache_dir_exists", hub.is_dir(), str(hub))
        found = None
        try:
            from huggingface_hub import try_to_load_from_cache
        except Exception as error:  # noqa: BLE001
            add("hf.huggingface_hub", False, f"huggingface_hub unavailable: {type(error).__name__}: {error}")
            try_to_load_from_cache = None
        if try_to_load_from_cache is not None:
            for filename in ("model.safetensors", "pytorch_model.bin"):
                try:
                    hit = try_to_load_from_cache(DINO_REPO, filename, cache_dir=str(hub))
                except Exception as error:  # noqa: BLE001
                    hf["cache_files"][filename] = f"error: {type(error).__name__}: {error}"
                    continue
                if isinstance(hit, str) and Path(hit).is_file():
                    hf["cache_files"][filename] = hit
                    if found is None:
                        found = hit
                else:
                    hf["cache_files"][filename] = None if hit is None else str(hit)
            hf["weight_path"] = found
            add("hf.dinov2_cache", bool(found),
                f"{DINO_REPO} weight found offline at {found}" if found else
                f"missing DINOv2 weight in {hub} for {DINO_REPO} (model.safetensors / pytorch_model.bin); "
                "populate the cache offline (no auto-download)")

    # ---- authorized GPUs
    probe = gpu_probe or nvidia_smi_probe
    gpu_report = {}
    try:
        gpu_report = probe(gpus) or {}
    except Exception as error:  # noqa: BLE001
        gpu_report = {str(gpu): {"ok": False, "error": f"{type(error).__name__}: {error}", "compute_pids": []} for gpu in gpus}
    gpu_ok = all(bool((gpu_report.get(str(gpu)) or {}).get("ok")) for gpu in gpus)
    detail_gpus = {str(gpu): {"ok": (gpu_report.get(str(gpu)) or {}).get("ok", False),
                              "compute_pids": (gpu_report.get(str(gpu)) or {}).get("compute_pids", []),
                              "utilization_gpu": (gpu_report.get(str(gpu)) or {}).get("utilization_gpu"),
                              "power_draw_w": (gpu_report.get(str(gpu)) or {}).get("power_draw_w"),
                              "memory_used_mb": (gpu_report.get(str(gpu)) or {}).get("memory_used_mb"),
                              "memory_total_mb": (gpu_report.get(str(gpu)) or {}).get("memory_total_mb"),
                              "busy": bool((gpu_report.get(str(gpu)) or {}).get("compute_pids"))
                              or not (gpu_report.get(str(gpu)) or {}).get("ok", False),
                              "error": (gpu_report.get(str(gpu)) or {}).get("error")} for gpu in gpus}
    add("gpu.nvidia_smi", gpu_ok,
        f"authorized GPUs {list(gpus)}: " + ", ".join(f"{gpu}={'free' if not info['busy'] else 'busy/unknown'}" for gpu, info in detail_gpus.items())
        + ("; nvidia-smi unavailable -> queue treats cards as busy and waits" if not gpu_ok else ""),
        severity="warning")

    # ---- run_root writability / disk
    exists = run_root.exists()
    target = run_root if exists else run_root.parent
    probe_dir = target
    while not probe_dir.exists() and probe_dir != probe_dir.parent:
        probe_dir = probe_dir.parent
    writable = probe_dir.exists() and os.access(probe_dir, os.W_OK)
    add("run_root.writable", writable, f"{'run_root' if exists else 'nearest existing parent'} {probe_dir} "
        + ("writable" if writable else "NOT writable"))
    disk = None
    try:
        usage = shutil.disk_usage(str(probe_dir))
        disk = {"path": str(probe_dir), "free_gb": round(usage.free / 1e9, 2), "total_gb": round(usage.total / 1e9, 2),
                "used_pct": round(100.0 * usage.used / usage.total, 2)}
        add("run_root.disk_free", usage.free >= 20 * 10 ** 9, f"{disk['free_gb']} GB free under {probe_dir}",
            severity="warning")
    except OSError as error:
        add("run_root.disk_free", False, f"disk usage unavailable: {error}", severity="warning")

    # ---- host memory estimate for GSRC depth prefetch buffers (warning only; measure on server)
    try:
        from experiments.alignment.gsrc import data as gsrc_data

        per_frame = int(gsrc_data.depth_buffer_bytes_per_frame())
        estimate = int(gsrc_data.estimate_train_prefetch_host_bytes(workers=16, prefetch_factor=2, batch_size=12))
        available = None
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    break
        except OSError:
            available = None
        pressure = bool(available is not None and estimate > 0.5 * available)
        detail = (f"depth tensors only: {per_frame / (1024 ** 2):.1f} MiB/frame; protocol defaults workers=16, "
                  f"prefetch_factor=2, batch=12 -> worst-case worker prefetch ~{estimate / (1024 ** 3):.1f} GiB host "
                  "(excludes images/points/collate copies)")
        if available is not None:
            detail += f"; MemAvailable~{available / (1024 ** 3):.1f} GiB"
        if pressure:
            detail += "; estimate exceeds 50% of available RAM: measure host memory and lower workers/prefetch via train.py overrides before a formal run"
        add("memory.gsrc_prefetch_estimate", not pressure, detail, severity="warning")
    except Exception as error:  # noqa: BLE001 - estimate must never hide the real blockers
        add("memory.gsrc_prefetch_estimate", False,
            f"cannot estimate GSRC depth prefetch host memory: {type(error).__name__}: {error}", severity="warning")

    # ---- existing queue state / resume
    state_info = {"exists": False, "path": str(run_root / "queue_state.json")}
    if state_info["path"] and Path(state_info["path"]).is_file():
        state = read_json(state_info["path"])
        if not isinstance(state, dict) or state.get("schema") != STATE_SCHEMA:
            add("queue.state", False, f"{state_info['path']} is not a readable {STATE_SCHEMA} state")
        else:
            controller = state.get("controller") or {}
            pid = controller.get("pid")
            alive = False
            if pid:
                with contextlib.suppress(Exception):
                    alive = bool(default_process_alive(int(pid), controller.get("start_token"), None))
            counts = {}
            for node in (state.get("nodes") or {}).values():
                counts[node.get("status", "pending")] = counts.get(node.get("status", "pending"), 0) + 1
            resumable = [node_id for node_id, node in (state.get("nodes") or {}).items()
                         if node.get("status") in ("pending", "running", "interrupted")]
            state_info.update({"exists": True, "schema": state.get("schema"), "plan_hash": state.get("plan_hash"),
                               "updated_at": state.get("updated_at"), "controller_status": controller.get("status"),
                               "controller_pid": pid, "controller_alive": alive, "counts": counts,
                               "resumable_nodes": len(resumable), "paused": (run_root / "dispatch.pause").exists()})
            add("queue.state", True, f"existing state: controller pid={pid} alive={alive} status={controller.get('status')!r} "
                f"counts={counts} resumable={len(resumable)} paused={state_info['paused']} (re-run `resume` to adopt/recover)",
                severity="info")
    else:
        state_info["paused"] = (run_root / "dispatch.pause").exists() if exists else False

    # ---- E02 baseline (read-only)
    baseline = {"state": "unknown", "reusable": False, "run_id": None, "run_dir": None}
    probe_base = baseline_probe
    if probe_base is None:
        try:
            cg = _configgen()
            probe_base = lambda: cg.discover_baseline(  # noqa: E731
                run_root, explicit_run=args.baseline_run, explicit_config=args.baseline_config, verify_weights=True)
        except Exception as error:  # noqa: BLE001
            add("baseline.e02", False, f"configgen unavailable: {type(error).__name__}: {error}", severity="warning")
    if probe_base is not None:
        try:
            info = probe_base() or {}
            baseline = compact_baseline(info)
            baseline["reasons"] = info.get("reasons") or []
            baseline["warnings"] = info.get("warnings") or []
            baseline_state = baseline["state"]
            explicit = bool(args.baseline_run or args.baseline_config)
            if baseline_state == "reusable":
                add("baseline.e02", True, f"E02 baseline reusable ({baseline.get('run_id')} at {baseline.get('run_dir')}); "
                    "B0-s1 reuses E02 receipts, missing yaw conditions are scheduled")
            elif baseline_state == "absent" and not explicit:
                add("baseline.e02", True, "no reusable E02 baseline found; independent GSRC-B0-s1 50-epoch training will be scheduled",
                    severity="info")
            elif explicit and baseline_state != "reusable":
                add("baseline.e02", False, f"explicit baseline is {baseline_state}, not reusable: "
                    f"{'; '.join(str(item) for item in baseline.get('reasons') or [])}")
            else:
                add("baseline.e02", True, f"E02 baseline state={baseline_state}; B0-s1 is held (blocked/repair_needed), "
                    "never auto-retrained; other runs proceed. " + "; ".join(str(item) for item in baseline.get("reasons") or []),
                    severity="warning")
        except Exception as error:  # noqa: BLE001
            baseline = {"state": "unknown", "error": f"{type(error).__name__}: {error}"}
            add("baseline.e02", False, f"baseline check failed: {type(error).__name__}: {error}", severity="warning")

    blockers = [check for check in checks if not check["ok"] and check["severity"] == "blocker"]
    warnings = [check for check in checks if not check["ok"] and check["severity"] == "warning"]
    payload = {
        "schema": PREFLIGHT_SCHEMA, "generated_at": iso(now), "read_only": True,
        "host": {"platform": sys.platform, "python": sys.version.split()[0], "cwd": str(Path.cwd()), "pid": os.getpid()},
        "run_root": str(run_root), "run_root_exists": exists, "paths_file": str(paths_file),
        "paths": resolved, "gpus": list(gpus), "gpu_report": detail_gpus,
        "git": git, "hf_cache": hf, "run_root_disk": disk, "state": state_info,
        "baseline": baseline, "checks": checks,
        "blockers": [f"{check['name']}: {check['detail']}" for check in blockers],
        "warnings": [f"{check['name']}: {check['detail']}" for check in warnings],
        "ok": not blockers,
    }
    return (0 if not blockers else 1), payload


def _format_preflight_text(payload, *, written_path=None, would_write_path=None):
    lines = [f"GSRC preflight (read-only) run_root={payload['run_root']} at {payload['generated_at']}", ""]
    for check in payload["checks"]:
        mark = "OK  " if check["ok"] else ("FAIL" if check["severity"] == "blocker" else "WARN")
        lines.append(f"[{mark}] {check['name']}: {check['detail']}")
    lines.append("")
    if payload["ok"]:
        lines.append("PREFLIGHT OK: no blockers.")
    else:
        lines.append(f"PREFLIGHT BLOCKED: {len(payload['blockers'])} blocker(s):")
        for blocker in payload["blockers"]:
            lines.append(f"  - {blocker}")
    if written_path:
        lines.append(f"preflight written: {written_path}")
    elif would_write_path:
        lines.append(f"preflight.json not written (run_root does not exist: {payload['run_root']}; pass --write-preflight to create it and write)")
    return "\n".join(lines) + "\n"


# =========================================================================== queue subcommands
def cmd_plan(args, *, mode="plan"):
    if mode == "dry-run" and getattr(args, "write_configs", False):
        print("[dry-run] --write-configs is not allowed: dry-run never writes configs/state/run dirs", file=sys.stderr)
        return 2
    gpus = parse_gpus(args.gpus)
    run_root = Path(args.run_root).resolve()
    code_commit = git_commit()
    try:
        plan = build_raw_plan(run_root=run_root, paths=args.paths, gpus=gpus,
                              baseline_run=args.baseline_run, baseline_config=args.baseline_config,
                              code_commit=code_commit)
        configs = None
        if mode == "plan" and args.write_configs:
            configs = write_plan_configs(plan, run_root=run_root, code_commit=code_commit)
        view = build_plan_view(plan, mode=mode, run_id=getattr(args, "run_id", None), configs=configs)
    except SystemExit as error:
        print(f"[{mode}] config error: {error}", file=sys.stderr)
        return 2
    except Exception as error:  # noqa: BLE001 - configuration/validation errors are exit 2
        print(f"[{mode}] config error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(view, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    if mode == "dry-run":
        header = (f"GSRC DRY-RUN (single run: {args.run_id})" if args.run_id else "GSRC DRY-RUN (whole matrix)")
        header += " - NOTHING executed; no configs, state or run directories written; launched=false"
    else:
        header = "GSRC PLAN - nothing launched; no state, no run directories"
    sys.stdout.write(_format_plan_text(view, header=header))
    return 0


def cmd_preflight(args):
    gpus = parse_gpus(args.gpus)
    run_root = Path(args.run_root).resolve()
    exit_code, payload = run_preflight(args)
    written_path = None
    would_write = None
    write_target = run_root / "preflight.json"
    if run_root.exists() or args.write_preflight:
        if not run_root.exists():
            run_root.mkdir(parents=True, exist_ok=True)
        atomic_json(write_target, payload)
        written_path = str(write_target)
    else:
        would_write = str(write_target)
    if args.json:
        out = dict(payload, preflight_written=bool(written_path), preflight_path=written_path)
        print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False, default=_json_default))
    else:
        sys.stdout.write(_format_preflight_text(payload, written_path=written_path, would_write_path=would_write))
    return exit_code


def _controller_from_args(args, *, baseline_info=None):
    gpus = parse_gpus(args.gpus)
    run_root = Path(args.run_root).resolve()
    code_commit = git_commit()
    plan = build_raw_plan(run_root=run_root, paths=args.paths, gpus=gpus,
                          baseline_run=args.baseline_run, baseline_config=args.baseline_config,
                          code_commit=code_commit, configgen=_configgen())
    if baseline_info is not None:
        plan["baseline"] = compact_baseline(baseline_info)
    return QueueController(
        plan, run_root, gpus=gpus, paths=args.paths,
        poll_seconds=getattr(args, "poll_seconds", 15.0), state_interval=getattr(args, "state_interval", 60.0),
        health_interval=getattr(args, "health_interval", 45.0),
        eval_concurrency=getattr(args, "eval_concurrency", 1), max_io_retries=getattr(args, "max_io_retries", 2),
        retry_base_seconds=getattr(args, "retry_base_seconds", 30.0),
        notify_command=getattr(args, "notify_command", None),
        baseline_run=getattr(args, "baseline_run", None), baseline_config=getattr(args, "baseline_config", None),
        test_mode=bool(getattr(args, "test_mode", False)), code_commit=code_commit)


def _acquire_controller_lock(run_root, hooks=None):
    """Non-blocking controller lock. Returns (stream|None, held_by_other: bool)."""
    run_root.mkdir(parents=True, exist_ok=True)
    try:
        stream = _campaign().controller_lock(run_root)
    except RuntimeError:
        return None, True
    return stream, False


def cmd_run(args):
    real = not bool(getattr(args, "test_mode", False))
    if real and sys.platform != "linux":
        print("[run] the real GSRC queue runs on the Linux GPU server only "
              "(use --test-mode for local CLI smoke tests; tests otherwise drive QueueController directly)",
              file=sys.stderr)
        return 1
    run_root = Path(args.run_root).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    try:
        stream, held = _acquire_controller_lock(run_root)
    except Exception as error:  # noqa: BLE001
        print(f"[run] cannot acquire controller lock: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    if held:
        print(f"[run] another GSRC queue controller already owns {run_root}; refusing to start a duplicate "
              "(use `status`, `pause` or `resume`)", file=sys.stderr)
        return 1
    try:
        try:
            controller = _controller_from_args(args)
            if real:
                configs = write_plan_configs(controller.plan, run_root=run_root, code_commit=controller.code_commit)
                print(f"[run] configs ready in {configs['config_dir']} ({len(configs['written'])} generated, "
                      f"{len(configs.get('kept', []))} kept with matching protocol_hash; "
                      f"skipped reuse: {', '.join(configs['skipped']) or 'none'})", flush=True)
        except SystemExit as error:
            print(f"[run] config error: {error}", file=sys.stderr)
            return 2
        except Exception as error:  # noqa: BLE001 - plan/config errors exit 2
            print(f"[run] config error: {type(error).__name__}: {error}", file=sys.stderr)
            return 2
        return controller.run()
    finally:
        with contextlib.suppress(Exception):
            stream.close()


def cmd_resume(args):
    """Clear the pause flag; if no controller owns the lock, run the controller in the foreground."""
    run_root = Path(args.run_root).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    pause_flag = run_root / "dispatch.pause"
    cleared = False
    if pause_flag.exists():
        with contextlib.suppress(FileNotFoundError):
            pause_flag.unlink()
        cleared = True
    events_path = run_root / "queue_events.jsonl"
    append_jsonl(events_path, {"ts": iso(time.time()), "event": "pause_cleared", "schema": "gsrc_queue_event_v1",
                               "run_root": str(run_root), "pid": os.getpid(), "cleared": cleared})
    stream, held = _acquire_controller_lock(run_root)
    if held:
        print(f"[resume] pause flag {'cleared' if cleared else 'already absent'}; a controller is already running for "
              f"{run_root} - it will pick up pending work on its next poll. Not starting a second controller.")
        return 0
    stream.close()
    print(f"[resume] pause flag {'cleared' if cleared else 'already absent'}; starting foreground controller.", flush=True)
    return cmd_run(args)


def cmd_pause(args):
    run_root = Path(args.run_root).resolve()
    if not run_root.exists():
        print(f"[pause] run_root does not exist: {run_root}", file=sys.stderr)
        return 1
    now = time.time()
    flag = run_root / "dispatch.pause"
    atomic_write_text(flag, json.dumps({"paused_at": iso(now), "by": "cli", "pid": os.getpid()}) + "\n")
    append_jsonl(run_root / "queue_events.jsonl",
                 {"ts": iso(now), "event": "pause_requested", "schema": "gsrc_queue_event_v1",
                  "run_root": str(run_root), "pid": os.getpid()})
    state = read_json(run_root / "queue_state.json")
    running = [node_id for node_id, node in ((state or {}).get("nodes") or {}).items() if node.get("status") == "running"]
    print(f"[pause] wrote {flag}. The controller stops launching new nodes, keeps monitoring running children "
          f"and exits with status 'paused' once none is running; running jobs are NOT killed.")
    if running:
        print(f"[pause] running children left untouched: {', '.join(running)}")
    return 0


def cmd_retry(args):
    run_root = Path(args.run_root).resolve()
    state_path = run_root / "queue_state.json"
    state = read_json(state_path)
    if not isinstance(state, dict) or state.get("schema") != STATE_SCHEMA:
        print(f"[retry] no queue state at {state_path}", file=sys.stderr)
        return 1
    # manual retry mutates state: require exclusive controller ownership
    run_root.mkdir(parents=True, exist_ok=True)
    stream, held = _acquire_controller_lock(run_root)
    if held:
        print("[retry] a controller is running for this run_root; pause it and wait for it to exit before retrying nodes "
              "(state is owned by the live controller)", file=sys.stderr)
        return 1
    try:
        state = read_json(state_path)  # re-read under the lock
        nodes = state.get("nodes") or {}
        order = state.get("node_order") or list(nodes)
        now = time.time()
        selected = list(args.node or [])
        explicit = bool(selected)
        if not selected:
            selected = [node_id for node_id in order
                        if node_id in nodes and nodes[node_id].get("status") in RETRYABLE
                        and nodes[node_id].get("executable")]
        if not selected:
            print("[retry] no failed/interrupted/repair_needed/blocked executable nodes to requeue")
            return 0
        errors = []
        requeued, refused = [], []
        events = []
        for node_id in selected:
            node = nodes.get(node_id)
            if node is None:
                errors.append(f"unknown node {node_id!r}")
                continue
            if not node.get("executable"):
                errors.append(f"{node_id}: not an executable node (kind={node.get('kind')}; baseline-managed nodes are "
                              "re-evaluated by the controller, declarative nodes are run via `report`/probe CLI)")
                continue
            status = node.get("status")
            if status not in RETRYABLE:
                errors.append(f"{node_id}: status={status!r} is not retryable (only {sorted(RETRYABLE)})")
                continue
            kind = node.get("kind")
            if kind == "train":
                resume_path = resolve_resume_path(node)
                run_dir = Path(node.get("run_dir") or node.get("output_dir") or "")
                if run_dir and resume_path.is_file():
                    target, detail = "resume", f"resume checkpoint {resume_path}"
                elif not run_dir.exists():
                    target, detail = "fresh", f"run directory {run_dir} was never created"
                else:
                    detail = (f"existing run directory {run_dir} has no model_resume.pth; refusing a fresh restart over "
                              "existing artifacts (repair_needed). Inspect/move the directory manually or resume from a checkpoint.")
                    history = list(node.get("retry_history") or [])
                    history.append({"at": iso(now), "manual": True, "requested_from_status": status,
                                    "failure_kind": node.get("failure_kind"), "failure_reason": node.get("failure_reason"),
                                    "retry_count": node.get("retry_count", 0), "result": "refused_no_resume"})
                    node["retry_history"] = history
                    node["status"] = "repair_needed"
                    node["failure_kind"] = "existing_output_without_resume"
                    node["failure_reason"] = detail
                    node["heartbeat_at"] = iso(now)
                    refused.append((node_id, detail))
                    continue
            else:
                resumable, artifact, info = QueueController._resumable_state(None, node)  # type: ignore[arg-type]
                if resumable:
                    target, detail = "resume", f"partial eval state {info}"
                elif artifact == "empty":
                    target, detail = "fresh", info
                else:
                    detail = (f"{info}; refusing a fresh restart over existing eval output directories "
                              "(repair_needed). Inspect/move them manually.")
                    history = list(node.get("retry_history") or [])
                    history.append({"at": iso(now), "manual": True, "requested_from_status": status,
                                    "failure_kind": node.get("failure_kind"), "failure_reason": node.get("failure_reason"),
                                    "retry_count": node.get("retry_count", 0), "result": "refused_no_resume"})
                    node["retry_history"] = history
                    node["status"] = "repair_needed"
                    node["failure_kind"] = "existing_output_without_resume"
                    node["failure_reason"] = detail
                    node["heartbeat_at"] = iso(now)
                    refused.append((node_id, detail))
                    continue
            history = list(node.get("retry_history") or [])
            history.append({"at": iso(now), "manual": True, "requested_from_status": status,
                            "failure_kind": node.get("failure_kind"), "failure_reason": node.get("failure_reason"),
                            "exit_code": node.get("exit_code"), "retry_count": node.get("retry_count", 0),
                            "target": target, "detail": detail})
            node["retry_history"] = history
            node["status"] = "pending"
            node["failure_kind"] = None
            node["failure_reason"] = None
            node["exit_code"] = None
            node["gpu"] = None
            node["pid"] = None
            node["start_token"] = None
            node["started_at"] = None
            node["ended_at"] = None
            node["next_retry_at"] = None
            node["heartbeat_at"] = iso(now)
            node["retry_count"] = 0
            node["resume"] = target == "resume"
            node["resumed"] = target == "resume"
            node["adopted"] = False
            node["attempts"] = 0
            requeued.append((node_id, target, detail))
            events.append({"node_id": node_id, "target": target})
        if requeued or refused:
            state["updated_at"] = iso(now)
            controller = state.setdefault("controller", {})
            if controller.get("status") in ("failed", "incomplete", "stopped", "completed", "paused"):
                controller["status"] = "offline_retry_requeued"
            atomic_json(state_path, state)
            # refresh summary csv from the mutated state
            buffer = io.StringIO(newline="")
            columns = ["node_id", "run_id", "job_id", "kind", "tier", "status", "gpu", "pid", "progress",
                       "heartbeat_at", "started_at", "ended_at", "exit_code", "failure_kind", "retry_count",
                       "log_path", "receipt_path"]
            writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
            writer.writeheader()
            for nid in order:
                item = nodes.get(nid)
                if item is None:
                    continue
                progress = item.get("progress") or {}
                writer.writerow({
                    "node_id": nid, "run_id": item.get("run_id"), "job_id": item.get("job_id"),
                    "kind": item.get("kind"), "tier": item.get("tier"), "status": item.get("status"),
                    "gpu": item.get("gpu"), "pid": item.get("pid"),
                    "progress": f"epoch={progress.get('epoch')};step={progress.get('step')};frame={progress.get('frame')};blocks={progress.get('blocks')}",
                    "heartbeat_at": item.get("heartbeat_at"), "started_at": item.get("started_at"),
                    "ended_at": item.get("ended_at"), "exit_code": item.get("exit_code"),
                    "failure_kind": item.get("failure_kind") or "", "retry_count": item.get("retry_count", 0),
                    "log_path": item.get("log_path"), "receipt_path": item.get("receipt_path"),
                })
            atomic_write_text(run_root / "queue_summary.csv", buffer.getvalue())
            append_jsonl(run_root / "queue_events.jsonl",
                         {"ts": iso(now), "event": "manual_retry", "schema": "gsrc_queue_event_v1",
                          "controller_pid": None, "requeued": events, "refused": [item[0] for item in refused],
                          "note": "manual retry: failure fields reset, retry_count reset to 0, history kept; "
                                  "protocol/config/weights/logs untouched"})
        for node_id, target, detail in requeued:
            print(f"[retry] requeued {node_id} as pending ({target}): {detail}")
        for node_id, detail in refused:
            print(f"[retry] kept {node_id} repair_needed: {detail}", file=sys.stderr)
        for error in errors:
            print(f"[retry] error: {error}", file=sys.stderr)
        return 1 if errors else 0
    finally:
        with contextlib.suppress(Exception):
            stream.close()


def load_state_for_read(run_root):
    run_root = Path(run_root).resolve()
    state_path = run_root / "queue_state.json"
    state = read_json(state_path)
    if not isinstance(state, dict) or state.get("schema") != STATE_SCHEMA:
        return None
    return state


def controller_alive(state):
    controller = (state or {}).get("controller") or {}
    pid = controller.get("pid")
    if not pid:
        return False
    try:
        return bool(default_process_alive(int(pid), controller.get("start_token"), None))
    except Exception:  # noqa: BLE001
        return False


def status_payload(run_root, state):
    run_root = Path(run_root).resolve()
    nodes = state.get("nodes") or {}
    order = state.get("node_order") or list(nodes)
    counts = {status: 0 for status in STATUSES}
    for node in nodes.values():
        counts[node.get("status", "pending")] = counts.get(node.get("status", "pending"), 0) + 1
    counts["declarative"] = sum(1 for node in nodes.values() if node.get("declarative"))
    counts["reused"] = sum(1 for node in nodes.values() if node.get("reused"))
    counts["total"] = len(nodes)
    alive = controller_alive(state)
    controller = dict(state.get("controller") or {})
    controller["alive"] = alive
    return {
        "schema": STATUS_SCHEMA, "run_root": str(run_root), "state_path": str(run_root / "queue_state.json"),
        "updated_at": state.get("updated_at"), "plan_hash": state.get("plan_hash"),
        "series": state.get("series"), "gpus": state.get("gpus"),
        "baseline": state.get("baseline"), "controller": controller,
        "paused": (run_root / "dispatch.pause").exists(), "counts": counts,
        "nodes": [nodes[node_id] for node_id in order if node_id in nodes],
    }


def _format_status_text(payload):
    controller = payload["controller"]
    lines = [f"GSRC queue status  run_root={payload['run_root']}  updated_at={payload['updated_at']}",
             f"controller: pid={controller.get('pid')} alive={controller.get('alive')} status={controller.get('status')!r} "
             f"started_at={controller.get('started_at')} last_heartbeat={controller.get('last_heartbeat')} "
             f"exit_reason={controller.get('exit_reason')}",
             f"paused={payload['paused']}  baseline={(payload.get('baseline') or {}).get('state')} "
             f"plan_hash={str(payload.get('plan_hash'))[:12]}",
             "counts: " + " ".join(f"{key}={value}" for key, value in payload["counts"].items()),
             "note: nodes with declarative=True (command=None) are never executed by the queue; run `report`/probe CLI explicitly.",
             ""]
    lines.append("node_id | run_id | kind | tier | gpu | status | progress | heartbeat | failure | log")
    for node in payload["nodes"]:
        progress = node.get("progress") or {}
        progress_text = f"ep={progress.get('epoch')},step={progress.get('step')},frame={progress.get('frame')},blocks={progress.get('blocks')}"
        if node.get("eta_hours") is not None:
            progress_text += f",eta_h={node.get('eta_hours')}"
        failure = node.get("failure_kind") or ""
        if node.get("failure_reason"):
            failure += f" ({str(node.get('failure_reason'))[:120]})"
        decl = " [declarative]" if node.get("declarative") else ""
        reused = " [reused]" if node.get("reused") else ""
        lines.append(f"{node['node_id']} | {node.get('run_id')} | {node.get('kind')}{decl}{reused} | {node.get('tier')} | "
                     f"{node.get('gpu') if node.get('gpu') is not None else '-'} | {node.get('status')} | {progress_text} | "
                     f"{node.get('heartbeat_at') or '-'} | {failure or '-'} | {node.get('log_path')}")
    return "\n".join(lines) + "\n"


def cmd_status(args):
    run_root = Path(args.run_root).resolve()
    state = load_state_for_read(run_root)
    if state is None:
        print(f"[status] no queue state at {run_root / 'queue_state.json'} (run `queue run` first)", file=sys.stderr)
        return 1
    payload = status_payload(run_root, state)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=_json_default))
    else:
        sys.stdout.write(_format_status_text(payload))
    return 0


# =========================================================================== export / report
def _iter_eval_nodes(state):
    index = {}
    for node in (state.get("nodes") or {}).values():
        if node.get("kind") not in ("eval", "reuse_receipt"):
            continue
        role = node.get("role")
        tta = _int_or_none(node.get("tta"))
        tta = 1 if tta is None else tta
        condition = node.get("condition")
        key = node.get("eval_key") or f"{node.get('run_id')}|{role}|tta{tta}|{condition}|fused"
        index[key] = node
    return index


def refresh_receipts(state, *, now, hooks=None):
    """Ensure every completed node has a verification receipt (lightweight; no heavy copies)."""
    hooks = hooks or Hooks(run_root=Path(state.get("run_root") or "."))
    run_root = Path(state.get("run_root") or ".")
    warnings = []
    refreshed = []
    for node in (state.get("nodes") or {}).values():
        if node.get("status") != "completed" or node.get("declarative"):
            continue
        receipt_path = Path(node.get("receipt_path") or "")
        if not str(receipt_path) or receipt_path.is_file():
            continue
        if node.get("kind") == "train" and node.get("reused"):
            # reused baseline train: lightweight receipt from recorded adopted identities
            receipt = {"schema": RECEIPT_SCHEMA, "node_id": node["node_id"], "run_id": node.get("run_id"),
                       "job_id": node.get("job_id"), "kind": node.get("kind"), "status": "completed",
                       "verified": True, "reused": True, "source": "e02_reused", "at": iso(now),
                       "reused_from": node.get("reused_from") or node.get("baseline_run_dir"),
                       "completion_path": str(Path(node.get("baseline_run_dir") or "") / "completion.json"),
                       "completed_epochs": P.EPOCHS, "full_protocol": True,
                       "weight_hashes": {role: node.get("weight_hash") for role in ("best", "last")} if node.get("weight_hash") else {},
                       "weights": node.get("weights") or node.get("weight_paths"),
                       "refreshed_by": "export"}
            atomic_json(receipt_path, receipt)
            refreshed.append(str(receipt_path))
            continue
        if not node.get("executable"):
            continue
        try:
            verification = hooks.verify_training(node) if node.get("kind") == "train" else hooks.verify_eval(node)
        except Exception as error:  # noqa: BLE001
            verification = {"ok": False, "problems": [f"verifier raised {type(error).__name__}: {error}"]}
        if verification.get("ok"):
            payload = {"schema": RECEIPT_SCHEMA, "node_id": node["node_id"], "run_id": node.get("run_id"),
                       "job_id": node.get("job_id"), "kind": node.get("kind"), "status": "completed",
                       "verified": True, "reused": bool(node.get("reused")),
                       "source": node.get("source") or ("e02_reused" if node.get("reused") else "gsrc"),
                       "at": iso(now), "refreshed_by": "export", "plan_hash": state.get("plan_hash"),
                       "protocol_hash": node.get("protocol_hash")}
            payload.update(verification.get("receipt") or {})
            payload["problems"] = []
            atomic_json(receipt_path, payload)
            refreshed.append(str(receipt_path))
        else:
            warnings.append(f"{node['node_id']}: receipt missing and re-verification failed: "
                            + "; ".join(verification.get("problems") or [])[:500])
    return {"refreshed": refreshed, "warnings": warnings}


def build_results_manifest(run_root, *, now=None, hooks=None, refresh=True):
    """Build ``gsrc_results_manifest_v1`` from queue state (+ receipts); lightweight only."""
    now = float(now if now is not None else time.time())
    run_root = Path(run_root).resolve()
    state = load_state_for_read(run_root)
    if state is None:
        raise FileNotFoundError(f"no queue state at {run_root / 'queue_state.json'}")
    hooks = hooks or Hooks(run_root=run_root)
    refresh_result = refresh_receipts(state, now=now, hooks=hooks) if refresh else {"refreshed": [], "warnings": []}
    nodes = state.get("nodes") or {}
    order = state.get("node_order") or list(nodes)
    matrix = state.get("matrix") or []
    matrix_by_run = {entry.get("run_id"): entry for entry in matrix}
    baseline = state.get("baseline") or {}

    # ---------------- runs (10 training runs)
    runs = []
    for run in P.RUNS:
        run_id = run["run_id"]
        entry = matrix_by_run.get(run_id) or {}
        train_node = next((nodes[nid] for nid in order if nid in nodes and nodes[nid].get("run_id") == run_id
                           and nodes[nid].get("kind") in ("train", "reuse_baseline", "blocked_external")), None)
        gsrc_run_dir = entry.get("run_dir") or (train_node or {}).get("run_dir")
        reused = bool(train_node and (train_node.get("reused") or train_node.get("kind") == "reuse_baseline"
                                      and train_node.get("status") == "completed"))
        baseline_id = str(baseline.get("run_id") or "")
        reuse_id = str((train_node or {}).get("baseline_run_id") or (train_node or {}).get("source_run_id") or "")
        reused_from = str((train_node or {}).get("reused_from") or (train_node or {}).get("baseline_run_dir") or "")
        if reused and baseline_id and reuse_id and reuse_id != baseline_id:
            reused = False
        if reused and baseline.get("run_dir") and reused_from and \
                Path(reused_from).resolve() != Path(baseline["run_dir"]).resolve():
            reused = False
        evidence_dir = Path(((train_node or {}).get("baseline_run_dir") if reused else None) or gsrc_run_dir or "")
        completion_path = evidence_dir / "completion.json" if str(evidence_dir) else None
        completion = read_json(completion_path) if completion_path is not None else None
        completion = completion if isinstance(completion, dict) else None
        weights = {"best": {}, "last": {}}
        node_weights = (train_node or {}).get("weights") or {}
        node_paths = (train_node or {}).get("weight_paths") or {}
        roles = (completion or {}).get("roles") if isinstance((completion or {}).get("roles"), dict) else {}
        for role in ("best", "last"):
            path = node_weights.get(role) or node_paths.get(role) or (str(evidence_dir / "model" / f"model_{role}.pth") if str(evidence_dir) else None)
            if reused and baseline.get("run_dir") and not node_weights.get(role):
                path = str(Path(baseline["run_dir"]) / "model" / f"model_{role}.pth")
            weight_hash = (roles.get(role) or {}).get("weight_hash")
            # Only a confirmed E02 reuse train node may inherit the baseline hashes; a
            # pending/failed normal run (e.g. D5-s1) has no own credentials -> null.
            if reused and baseline_id and reuse_id == baseline_id:
                weight_hash = weight_hash or (baseline.get("weight_hashes") or {}).get(role)
            if not weight_hash:
                extra_hashes = (train_node or {}).get("weight_hashes")
                if isinstance(extra_hashes, dict):
                    if not reused:
                        # Own train node hashes are only trusted for a normal train node
                        # of this run; a reuse_baseline/adopted node's hashes are E02's and
                        # must not leak when reuse identity is unconfirmed.
                        if (train_node.get("kind") == "train" and train_node.get("run_id") == run_id
                                and not train_node.get("reused") and not train_node.get("baseline_run_id")):
                            weight_hash = extra_hashes.get(role)
                    else:
                        weight_hash = extra_hashes.get(role)
            weights[role] = {"path": path, "exists": bool(path and Path(path).is_file()), "weight_hash": weight_hash}
        status = "pending"
        source = "gsrc"
        if train_node is not None:
            status = train_node.get("status") or "pending"
            if reused:
                source = "e02_reused"
                status = "reused" if status == "completed" else status
        epochs_rows = None
        if evidence_dir and (evidence_dir / "epochs.csv").is_file():
            try:
                with open(evidence_dir / "epochs.csv", "r", encoding="utf-8", newline="") as handle:
                    epochs_rows = max(0, sum(1 for _ in csv.reader(handle)) - 1)
            except OSError:
                epochs_rows = None
        runs.append({
            "run_id": run_id, "variant": run["variant"], "model": P.VARIANTS[run["variant"]]["model"],
            "seed_name": run["seed_name"], "seed": entry.get("seed", P.SEEDS.get(run["seed_name"])),
            "role": run["role"], "tier": run["tier"], "j_training": run["j_training"],
            "group": entry.get("group"), "run_dir": gsrc_run_dir, "evidence_run_dir": str(evidence_dir) if str(evidence_dir) else None,
            "config_path": entry.get("config_path") or (train_node or {}).get("config_path"),
            "protocol_hash": entry.get("protocol_hash") or (train_node or {}).get("protocol_hash"),
            "source": source, "reused": bool(reused), "reused_from": (train_node or {}).get("reused_from") or baseline.get("run_dir") if reused else None,
            "status": status, "training_status": status,
            "completion_path": str(completion_path) if completion_path is not None else None,
            "completion_status": (completion or {}).get("status"),
            "full_protocol": (completion or {}).get("full_protocol") if completion else None,
            "completed_epochs": (completion or {}).get("completed_epochs") if completion else None,
            "epochs": {"expected": P.EPOCHS, "completed": (completion or {}).get("completed_epochs") if completion else None,
                       "csv_rows": epochs_rows},
            "weights": weights, "weight_hashes": {role: weights[role]["weight_hash"] for role in ("best", "last")},
            "node_id": (train_node or {}).get("node_id"), "gpu": (train_node or {}).get("gpu"),
            "started_at": (train_node or {}).get("started_at"), "ended_at": (train_node or {}).get("ended_at"),
            "exit_code": (train_node or {}).get("exit_code"),
            "failure_kind": (train_node or {}).get("failure_kind"),
            "failure_reason": (train_node or {}).get("failure_reason"),
            "log_path": (train_node or {}).get("log_path"), "receipt_path": (train_node or {}).get("receipt_path"),
        })
    runs_by_id = {run["run_id"]: run for run in runs}

    # ---------------- evals (124 logical TTA1 fused entries)
    eval_nodes = _iter_eval_nodes(state)
    evals = []
    for run_id, role, condition in P.all_eval_keys():
        key = f"{run_id}|{role}|tta1|{condition}|fused"
        node = eval_nodes.get(key)
        run_info = runs_by_id.get(run_id) or {}
        expected_fused = str(Path(run_info.get("run_dir") or "") / "eval" / role / "tta1" / condition / "fused")
        weight_hash = run_info.get("weight_hashes", {}).get(role)
        protocol_hash = run_info.get("protocol_hash")
        entry = {
            "key": key, "run_id": run_id, "role": role, "tta": 1, "condition": condition,
            "head": "fused", "heads": list(HEADS),
            "status": "pending", "source": "gsrc",
            "summary_path": str(Path(expected_fused) / "summary.json"), "output_dir": expected_fused or None,
            "receipt_dir": None, "weight_hash": weight_hash, "protocol_hash": protocol_hash,
            "weight_run_id": run_id, "node_id": None, "frames": None,
        }
        if node is not None:
            weight_run_id = node.get("weight_run_id") or node.get("source_run_id") or run_id
            weight_run_id = str(weight_run_id)
            source = "e02_reused" if (
                node.get("kind") == "reuse_receipt" or node.get("source_run_id")
                or node.get("baseline_reused") or weight_run_id != run_id
            ) else "gsrc"
            baseline_run_id = str(baseline.get("run_id") or "")
            if source == "e02_reused":
                # E02 receipt reuse is only valid when the B0-s1 train node itself was
                # confirmed as the adopted E02 baseline.
                run_reuse_confirmed = (run_id != "GSRC-B0-s1") or bool(run_info.get("reused"))
                identity_ok = ((not baseline_run_id) or weight_run_id == baseline_run_id) and run_reuse_confirmed
            else:
                identity_ok = weight_run_id == run_id
            summary_path = None
            receipt_dir = None
            if source == "e02_reused" and node.get("kind") == "reuse_receipt":
                receipt_dir = node.get("receipt_dir") or str(Path(node.get("output_dir") or "").parent)
                receipt_paths = node.get("receipt_paths") if isinstance(node.get("receipt_paths"), dict) else {}
                fused_override = receipt_paths.get("fused") if isinstance(receipt_paths.get("fused"), dict) else {}
                summary_path = fused_override.get("summary") or str(Path(receipt_dir) / "summary.json")
            else:
                receipt_dir = node.get("receipt_dir")
                summary_path = str(Path(node.get("output_dir") or expected_fused) / "summary.json")
            status = node.get("status") or "pending"
            if node.get("reused") and status == "completed":
                status = "reused"
            summary = read_json(summary_path) if summary_path else None
            frames = _int_or_none(summary.get("frames")) if isinstance(summary, dict) else None
            node_weight_hash = node.get("weight_hash") if identity_ok else None
            entry.update({
                "status": status, "source": source if identity_ok else "gsrc", "summary_path": summary_path,
                "output_dir": node.get("output_dir") or expected_fused or None,
                "receipt_dir": receipt_dir,
                "weight_hash": (node_weight_hash or weight_hash) if identity_ok else None,
                "protocol_hash": node.get("protocol_hash") or protocol_hash,
                "weight_run_id": weight_run_id, "node_id": node.get("node_id"),
                "frames": frames, "log_path": node.get("log_path"), "receipt_path": node.get("receipt_path"),
                "started_at": node.get("started_at"), "ended_at": node.get("ended_at"),
                "exit_code": node.get("exit_code"), "failure_kind": node.get("failure_kind"),
                "failure_reason": node.get("failure_reason"),
            })
        evals.append(entry)

    # ---------------- probes / pairs (optional lightweight paths)
    def _scan(directory, kind):
        directory = run_root / directory
        found = []
        if directory.is_dir():
            for path in sorted(directory.rglob("*.json")):
                try:
                    stat = path.stat()
                except OSError:
                    continue
                found.append({"kind": kind, "path": str(path), "relative_path": path.relative_to(run_root).as_posix(),
                              "size_bytes": stat.st_size, "modified_at": iso(stat.st_mtime)})
        return found

    probes = _scan("probes", "probe")
    pairs = _scan("pairs", "pairs")
    evals_by_status = {}
    for item in evals:
        evals_by_status[item["status"]] = evals_by_status.get(item["status"], 0) + 1
    evals_by_source = {}
    for item in evals:
        evals_by_source[item["source"]] = evals_by_source.get(item["source"], 0) + 1
    manifest = {
        "schema": MANIFEST_SCHEMA, "series": state.get("series") or P.SERIES,
        "exported_at": iso(now), "run_root": str(run_root), "plan_hash": state.get("plan_hash"),
        "state_updated_at": state.get("updated_at"),
        "controller": {key: value for key, value in (state.get("controller") or {}).items()},
        "baseline": {"state": baseline.get("state"), "run_id": baseline.get("run_id"), "run_dir": baseline.get("run_dir"),
                     "reusable": baseline.get("reusable")},
        "runs": runs, "evals": evals, "pairs": pairs, "probes": probes,
        "counts": {
            "runs": len(runs), "evals": len(evals),
            "evals_by_status": evals_by_status, "evals_by_source": evals_by_source,
            "evals_completed": evals_by_status.get("completed", 0) + evals_by_status.get("reused", 0),
            "evals_reused_e02": evals_by_status.get("reused", 0),
            "evals_failed": evals_by_status.get("failed", 0),
            "evals_pending": sum(count for status, count in evals_by_status.items()
                                 if status in ("pending", "running", "blocked", "interrupted", "repair_needed")),
            "pairs": len(pairs), "probes": len(probes),
            "expected_evals": P.EXPECTED_STANDARD_EVALS + P.EXPECTED_STRESS_EVALS,
            "expected_runs": len(P.RUNS),
        },
        "verification": {"receipts_refreshed": refresh_result.get("refreshed", []),
                         "warnings": refresh_result.get("warnings", [])},
        "notes": [
            "Lightweight results manifest: paths, identities, statuses only; no weights, logs or point predictions copied.",
            "Eval keys are <run_id>|<role>|tta1|<condition>|fused; one logical entry per TTA1 evaluation (3 heads).",
            "source=e02_reused entries reuse existing E02 receipts (summary_path/receipt_dir point at E02 evidence).",
            "status is derived from queue state/receipts; missing entries are pending.",
        ],
    }
    return manifest


def cmd_export(args):
    run_root = Path(args.run_root).resolve()
    now = time.time()
    if load_state_for_read(run_root) is None:
        print(f"[export] no queue state at {run_root / 'queue_state.json'}", file=sys.stderr)
        return 1
    try:
        manifest = build_results_manifest(run_root, now=now)
    except FileNotFoundError as error:
        print(f"[export] {error}", file=sys.stderr)
        return 1
    manifest_path = run_root / "results_manifest.json"
    atomic_json(manifest_path, manifest)
    copies = []
    if args.output:
        out_dir = Path(args.output).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.fromtimestamp(now, timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        for name in (f"results_manifest_{stamp}.json", "results_manifest.json"):
            target = out_dir / name
            atomic_json(target, manifest)
            copies.append(str(target))
    counts = manifest["counts"]
    summary = (f"[export] results_manifest.json written: {manifest_path}\n"
               f"  runs={counts['runs']} evals={counts['evals']} (expected {counts['expected_evals']}) "
               f"by_status={counts['evals_by_status']} by_source={counts['evals_by_source']}\n"
               f"  receipts refreshed: {len(manifest['verification']['receipts_refreshed'])}; "
               f"verification warnings: {len(manifest['verification']['warnings'])}")
    if manifest["verification"]["warnings"]:
        summary += "\n  WARNINGS:\n" + "\n".join(f"    - {item}" for item in manifest["verification"]["warnings"])
    if copies:
        summary += "\n  copies: " + ", ".join(copies)
    print(summary)
    return 0


def cmd_report(args):
    run_root = Path(args.run_root).resolve()
    out_dir = Path(args.out).resolve() if args.out else run_root / "reports" / "unified"
    manifest_path = run_root / "results_manifest.json"
    if load_state_for_read(run_root) is None and not manifest_path.is_file():
        print(f"[report] no queue state at {run_root / 'queue_state.json'} and no results manifest; run the queue/export first",
              file=sys.stderr)
        return 1
    if not manifest_path.is_file():
        try:
            manifest = build_results_manifest(run_root, now=time.time())
        except FileNotFoundError as error:
            print(f"[report] {error}", file=sys.stderr)
            return 1
        atomic_json(manifest_path, manifest)
        print(f"[report] results manifest was missing; exported {manifest_path}", flush=True)
    try:
        # Resolve through the import system (sys.modules first) rather than only the
        # parent package attribute, so a test/embedder injecting a fake module works
        # even after the real analysis module was imported elsewhere.
        import importlib
        analysis = importlib.import_module("experiments.alignment.gsrc.analysis")
    except ModuleNotFoundError as error:
        if error.name in ("experiments.alignment.gsrc.analysis", "analysis"):
            print("[report] analysis module unavailable: experiments/alignment/gsrc/analysis.py is missing "
                  "(or failed to import its dependencies); run `export` and build reports once analysis.py exists",
                  file=sys.stderr)
            return 2
        print(f"[report] cannot import analysis: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    except Exception as error:  # noqa: BLE001
        print(f"[report] cannot import analysis: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    if not hasattr(analysis, "main"):
        print("[report] analysis module has no main(argv); cannot delegate", file=sys.stderr)
        return 2
    argv = ["--run-root", str(run_root), "--results-manifest", str(manifest_path), "--out", str(out_dir)]
    if getattr(args, "json", False):
        argv.append("--json")
    try:
        result = analysis.main(argv)
    except SystemExit as error:
        code = error.code if isinstance(error.code, int) else (0 if error.code is None else 2)
        return code
    except Exception as error:  # noqa: BLE001
        print(f"[report] analysis failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return int(result) if isinstance(result, int) else 0


# =========================================================================== CLI
def _add_controller_args(parser):
    parser.add_argument("--paths", default=DEFAULT_PATHS, help="paths.local.json (relative to cwd)")
    parser.add_argument("--run-root", required=True, help="queue state/run root (e.g. full_training/runs/gsrc)")
    parser.add_argument("--gpus", default="0,1", help="authorized physical GPUs, e.g. 0,1")
    parser.add_argument("--baseline-run", default=None, help="explicit E02 baseline run id or directory")
    parser.add_argument("--baseline-config", default=None, help="explicit E02 baseline config path")


def build_parser():
    parser = argparse.ArgumentParser(prog="python -B -m experiments.alignment.gsrc.controller", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("plan", "dry-run", "preflight", "benchmark", "run", "pause", "stop-dispatch",
                                         "resume", "retry", "status", "export", "report"))
    _add_controller_args(parser)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--write-configs", action="store_true", help="plan only: write training configs via configgen.generate_config")
    parser.add_argument("--run-id", default=None, help="dry-run: single run (e.g. GSRC-F9-s1)")
    parser.add_argument("--write-preflight", action="store_true", help="preflight: create run_root if needed and write preflight.json")
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument("--state-interval", type=float, default=60.0)
    parser.add_argument("--health-interval", type=float, default=45.0)
    parser.add_argument("--eval-concurrency", type=int, default=1)
    parser.add_argument("--max-io-retries", type=int, default=2)
    parser.add_argument("--retry-base-seconds", type=float, default=30.0)
    parser.add_argument("--notify-command", default=None, help="command prefix invoked with a JSON alert payload (argv, no shell)")
    parser.add_argument("--test-mode", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--node", action="append", default=None, help="retry: node id (repeatable; default all retryable)")
    parser.add_argument("--output", default=None, help="export: optional directory for a timestamped manifest copy")
    parser.add_argument("--out", default=None, help="report: output directory (default <run_root>/reports/unified)")
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.reconfigure(encoding="utf-8")
    if argv and argv[0] == "benchmark":
        from . import benchmark as gsrc_benchmark

        return gsrc_benchmark.main(argv[1:])
    parser = build_parser()
    args = parser.parse_args(argv)
    mode = args.mode
    try:
        if mode == "plan":
            return cmd_plan(args, mode="plan")
        if mode == "dry-run":
            if args.write_configs:
                print("[dry-run] --write-configs is not allowed: dry-run never writes configs/state/run dirs", file=sys.stderr)
                return 2
            return cmd_plan(args, mode="dry-run")
        if mode == "preflight":
            return cmd_preflight(args)
        if mode == "run":
            return cmd_run(args)
        if mode == "resume":
            return cmd_resume(args)
        if mode in ("pause", "stop-dispatch"):
            return cmd_pause(args)
        if mode == "retry":
            return cmd_retry(args)
        if mode == "status":
            return cmd_status(args)
        if mode == "export":
            return cmd_export(args)
        if mode == "report":
            return cmd_report(args)
    except KeyboardInterrupt:
        return 130
    except (ValueError, KeyError) as error:
        print(f"[{mode}] error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
