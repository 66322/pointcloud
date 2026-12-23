"""GSRC benchmark entry: honest training-update and evaluation-path measurements.

CLI (cwd = ``full_training``)::

    python -B -m experiments.alignment.gsrc.benchmark train --paths configs/paths.local.json \
        --config <effective gsrc config> [--weight model.pth] [--gpu 0] [--out DIR] [--dry-run]
        [--modes off,old,new] [--warmup 10] [--timed 50] [--first-updates 5]
    python -B -m experiments.alignment.gsrc.benchmark eval --paths configs/paths.local.json \
        --config <effective gsrc config> --weight model.pth [--weight-role last] [--gpu 0] \
        [--out DIR] [--dry-run] [--frames 500] [--warmup-frames 50] [--modes reference,optimized]
        [--eval-io-workers 4] [--eval-prefetch-depth 4] [--condition clean]

Real GPU work happens ONLY when the non-dry-run command is explicitly invoked on the
authorized server.  ``--dry-run`` imports no torch, touches no CUDA/data/weights and
runs no updates; it only prints/returns the plan (``launched=false``).  Local tests
use CPU fakes and synthetic numbers.  Nothing here is a formal evaluation metric or a
measured speedup claim until the JSON was produced by a real run.

``train``
---------
Drives ``experiments.v3.benchmark.UpdateBenchmark``: 10 warm-up *successful* optimizer
updates + 50 timed *successful* updates; AMP skips do not count toward either window
but stay in ``attempts``/``skipped`` and in wall time.  Each mode uses the same card,
initial weights, config, input stream and RNG via
``train.build_benchmark_context(paths, config, weight=None, gpu="0", modes=...)`` whose
``step(logging: bool, mode: str)`` executes one real forward/backward/optimizer
attempt and returns ``{"successful", "samples", "data_wait_s", "log_bytes", ...}``:

* ``off``  no telemetry (result scalars only),
* ``old``  existing V3 ``DeviceAccumulator`` scalar-only logging (F05a style),
* ``new``  V3 ``DeviceAccumulator`` + GSRC gate/GSRC histograms.

Measured per mode: wall, CUDA-event GPU time, peak allocated/reserved memory,
updates/s, samples/s, data-wait fraction, log bytes, attempts/skips.  Ratios are
computed only from real CUDA measurements (``evidence_scope=requested_device``);
CPU/fake runs are marked ``cpu_self_test_no_gpu_claim`` and carry no ratios.

``eval``
--------
Compares the reference path (``eval_io_workers=0``, ``eval_prefetch_depth=0``,
DINO cache off, device stats off) with the optimized path (workers/prefetch/DINO
frame cache on, device stats on) on the same card, weight, config, condition, frame
order and autocast.  Frames are loaded through the evaluator's own
``data.configure_dataset`` + ``evaluate.frame_outputs`` primitives in the same
fragment loop as the formal evaluator, but **no metrics are accumulated or written**:
this is a timing benchmark only, not a formal mIoU evaluation.

Per frame the driver records wall/wait/compute milliseconds, producer
``data_wait_s`` (raw read + CPU transform as measured by ``iter_prepared``), CUDA
event model-forward time when device stats are on, and (for optimized) DINO cache
call/hit/computation counters from ``FrameImageCache.stats``.  Report: FPS, P50/P95
frame ms, phase shares, peak allocated/reserved bytes, CPU-wait ratio, fragment
count, DINO counters.  Warm-up 50 frames are dropped; at least 500 timed frames are
required for ``formal_benchmark=true``.  ``--frames < 500`` or fewer available
frames, or a non-CUDA device, mark the run ``scope="debug_subset_not_formal"`` /
``no_gpu_claim``.

Raw driver hook (tests / integration): ``run_eval_benchmark(args, driver=...)`` where
``driver(plan)`` returns ``{"device": "cuda:0"|"cpu", "fingerprint": {...},
"frames_available": int, "warmup_frames": int, "modes": {mode: {"samples": [
{"wall_ms": float, "wait_ms":..., "compute_ms":..., "data_wait_ms":...,
"gpu_forward_ms":...}, ...], "peak_allocated_bytes":..., "peak_reserved_bytes":...,
"fragment_count":..., "dino": {...}, "counts": {...}}}}``.  The default driver
lazily imports gsrc evaluate/data/model and raises ``BenchmarkUnavailable`` (exit 2)
with a clear message when the server-side evaluator pieces are missing.

Outputs (``--out DIR``): ``benchmark.json`` (strict JSON, ``allow_nan=False``) and
``benchmark.md``.  Exit codes: 0 ok, 2 usage/config/unavailable, 1 runtime failure.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import shlex
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import protocol as P

BENCHMARK_SCHEMA = "gsrc_benchmark_v1"
TRAIN_KINDS = ("off", "old", "new")
EVAL_KINDS = ("reference", "optimized")
MIN_FORMAL_FRAMES = 500
MIN_FORMAL_WARMUP = 50
#: Reference / optimized evaluator-path switches compared by ``benchmark eval``.
EVAL_PATH_MODES = {
    "reference": {"eval_io_workers": 0, "eval_prefetch_depth": 0, "dino_cache": False, "device_stats": False},
    "optimized": {"eval_io_workers": 4, "eval_prefetch_depth": 4, "dino_cache": True, "device_stats": True},
}
DEFAULT_OUT = {"train": "runs/gsrc/benchmark/train", "eval": "runs/gsrc/benchmark/eval"}
PHASE_HINTS = ("raw_read_ms", "cpu_transform_ms", "transform_ms", "h2d_ms", "dino_call_ms",
               "dino_cache_ms", "model_forward_ms", "forward_ms", "stats_ms", "post_ms")


class BenchmarkUnavailable(RuntimeError):
    """The real GPU driver pieces are not available on this machine/checkout."""


# =========================================================================== strict JSON / formatting
def _default(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:  # noqa: BLE001
            pass
    return str(value)


def utc_iso(ts=None):
    return datetime.fromtimestamp(float(ts if ts is not None else time.time()), timezone.utc).isoformat(timespec="seconds")


def strict_json(payload):
    return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=_default) + "\n"


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            with contextlib.suppress(OSError):
                os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
    return path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite(value):
    """Return a finite float or None (never NaN/Inf in the report)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


# =========================================================================== statistics helpers
def percentile(values, q):
    """Linear-interpolated percentile (same convention as numpy's default); None on empty."""
    data = sorted(float(value) for value in values if _finite(value) is not None)
    if not data:
        return None
    if len(data) == 1:
        return _finite(data[0])
    q = max(0.0, min(100.0, float(q)))
    position = (len(data) - 1) * q / 100.0
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return _finite(data[lower])
    weight = position - lower
    return _finite(data[lower] * (1.0 - weight) + data[upper] * weight)


def summarize_values(values):
    """count / total / mean / p50 / p95 / min / max for a list of numbers (ms or counts)."""
    clean = [float(value) for value in values if _finite(value) is not None]
    total = sum(clean) if clean else None
    return {
        "count": len(clean),
        "total": _finite(total) if clean else None,
        "mean": _finite(total / len(clean)) if clean else None,
        "p50": percentile(clean, 50),
        "p95": percentile(clean, 95),
        "min": _finite(min(clean)) if clean else None,
        "max": _finite(max(clean)) if clean else None,
    }


def ratio(numerator, denominator):
    """Finite ratio or None when either side is missing / zero / non-finite."""
    num, den = _finite(numerator), _finite(denominator)
    if num is None or den is None or den == 0:
        return None
    return _finite(num / den)


def _device_is_cuda(device):
    return str(device or "").strip().lower().startswith("cuda")


def resolve_cuda_visible_gpu(gpu):
    """Return the in-process logical CUDA index for a requested card.

    ``CUDA_VISIBLE_DEVICES`` may already restrict this process to physical GPU 1
    only; in that case physical 1 (and the sole logical index 0) maps to logical 0.
    If the variable is unset it is bound *before* CUDA initialisation to ``gpu``.
    A listed physical id maps to its position; otherwise a numeric value in range
    is accepted as an already-logical index.  Unmapped ids raise a clear error.
    """
    requested = str(gpu if gpu is not None else "0").strip() or "0"
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None or raw.strip() == "":
        os.environ["CUDA_VISIBLE_DEVICES"] = requested
        return 0
    visible = [part.strip() for part in raw.split(",") if part.strip() != ""]
    if requested in visible:
        return visible.index(requested)
    if requested.isdigit() and int(requested) < len(visible):
        return int(requested)
    raise BenchmarkUnavailable(
        f"--gpu {gpu!r} is not listed in CUDA_VISIBLE_DEVICES={raw!r} and is not a valid "
        f"logical index 0..{max(0, len(visible) - 1)}")


# =========================================================================== eval report helpers
def summarize_eval_mode(mode_result):
    """Aggregate one mode's per-frame samples into wall/FPS/percentiles/phase metrics."""
    raw_samples = [item for item in (mode_result.get("samples") or []) if isinstance(item, dict)]
    # only samples with a finite wall time are valid measurements; partial/NaN rows are dropped entirely
    samples = [item for item in raw_samples if _finite(item.get("wall_ms")) is not None]
    wall = [float(item["wall_ms"]) for item in samples]
    wall_stats = summarize_values(wall)
    count = wall_stats["count"]
    wall_total_ms = wall_stats["total"]
    wall_total_s = (wall_total_ms / 1000.0) if wall_total_ms is not None else None
    fps = ratio(count, wall_total_s)
    summary = {
        "frames": count,
        "wall_seconds": _finite(wall_total_s),
        "fps": _finite(fps),
        "frame_ms": {key: wall_stats[key] for key in ("mean", "p50", "p95", "min", "max", "total")},
        "phases": {},
        "cpu_wait_ratio": None,
        "gpu_forward_ms": summarize_values([item.get("gpu_forward_ms") for item in samples]),
        "extras": {},
    }
    # numeric per-frame phases (wait/compute/data_wait/producer phases/gpu time), reported in ms
    wait_total = 0.0
    compute_total = 0.0
    has_wait = has_compute = False
    for key in ("wait_ms", "compute_ms", "data_wait_ms") + PHASE_HINTS:
        values = [item.get(key) for item in samples if _finite(item.get(key)) is not None]
        if not values:
            continue
        stats = summarize_values(values)
        summary["phases"][key] = {"total_ms": stats["total"], "mean_ms": stats["mean"],
                                   "p50_ms": stats["p50"], "p95_ms": stats["p95"]}
        if key == "wait_ms":
            wait_total = stats["total"] or 0.0
            has_wait = True
        elif key == "compute_ms":
            compute_total = stats["total"] or 0.0
            has_compute = True
    if wall_total_ms and wall_total_ms > 0 and has_wait:
        summary["cpu_wait_ratio"] = _finite(wait_total / wall_total_ms)
    if wall_total_ms and wall_total_ms > 0 and has_compute:
        summary["compute_ratio"] = _finite(compute_total / wall_total_ms)
    if wall_total_ms and wall_total_ms > 0 and "data_wait_ms" in summary["phases"]:
        summary["producer_wait_ratio"] = _finite((summary["phases"]["data_wait_ms"]["total_ms"] or 0.0) / wall_total_ms)
    # GPU time reported by CUDA events is only meaningful with device stats on; None otherwise
    if summary["gpu_forward_ms"]["count"] == 0:
        summary["gpu_forward_ms"] = None
    for key in ("peak_allocated_bytes", "peak_reserved_bytes", "fragment_count", "dino_calls", "dino_hits",
                "dino_computations", "peak_gpu_bytes"):
        value = mode_result.get(key)
        if value is not None:
            number = _finite(value)
            summary["extras"][key] = int(number) if number is not None and number == int(number) else number
    for key in ("dino", "counts", "cache"):
        value = mode_result.get(key)
        if isinstance(value, dict):
            clean = {}
            for name, item in value.items():
                if isinstance(item, bool) or item is None or isinstance(item, str):
                    clean[name] = item
                elif _finite(item) is not None:
                    clean[name] = int(item) if float(item) == int(item) else _finite(item)
            summary["extras"][key] = clean
    nested = summary["extras"].get("dino") if isinstance(summary["extras"].get("dino"), dict) else None
    if nested:
        for flat_key, nested_key in (("dino_calls", "calls"), ("dino_hits", "hits"),
                                     ("dino_computations", "computations"), ("dino_misses", "misses")):
            if flat_key not in summary["extras"] and nested.get(nested_key) is not None:
                summary["extras"][flat_key] = nested[nested_key]
    return summary


def compare_eval_modes(modes, *, allow_ratios):
    """compute optimized-vs-reference ratios only when the measurement is real (CUDA, formal)."""
    comparison = {"reference_mode": "reference", "optimized_mode": "optimized", "ratios": None,
                  "reason": None}
    reference = modes.get("reference")
    optimized = modes.get("optimized")
    if not isinstance(reference, dict) or not isinstance(optimized, dict):
        comparison["reason"] = "both reference and optimized modes are required for a comparison"
        return comparison
    if not allow_ratios:
        comparison["reason"] = ("ratios suppressed: evidence is not a real CUDA measurement "
                                "(cpu/fake/dry-run/debug-subset) - no speedup claimed")
        return comparison
    ref_fps, opt_fps = _finite(reference.get("fps")), _finite(optimized.get("fps"))
    ref_wall, opt_wall = _finite(reference.get("wall_seconds")), _finite(optimized.get("wall_seconds"))
    ratios = {
        "fps_ratio_optimized_over_reference": ratio(opt_fps, ref_fps),
        "wall_speedup_optimized_over_reference": ratio(ref_wall, opt_wall),
        "wall_seconds_ratio_optimized_over_reference": ratio(opt_wall, ref_wall),
        "p50_ms_ratio_optimized_over_reference": ratio((optimized.get("frame_ms") or {}).get("p50"),
                                                        (reference.get("frame_ms") or {}).get("p50")),
        "p95_ms_ratio_optimized_over_reference": ratio((optimized.get("frame_ms") or {}).get("p95"),
                                                        (reference.get("frame_ms") or {}).get("p95")),
    }
    comparison["ratios"] = ratios
    comparison["reason"] = "measured on this CUDA run only; single run, not a general performance guarantee"
    return comparison


def build_eval_report(plan, driver_result, *, now=None):
    """Turn a driver result (real or fake) into the strict ``gsrc_benchmark_v1`` eval report."""
    now = float(now if now is not None else time.time())
    driver_result = driver_result if isinstance(driver_result, dict) else {}
    device = str(driver_result.get("device") or "unknown")
    is_cuda = _device_is_cuda(device)
    raw_modes = driver_result.get("modes") if isinstance(driver_result.get("modes"), dict) else {}
    modes = {mode: summarize_eval_mode(raw_modes[mode]) for mode in plan["modes"] if isinstance(raw_modes.get(mode), dict)}
    missing_modes = [mode for mode in plan["modes"] if mode not in modes]
    frames_available = driver_result.get("frames_available")
    frames_available = int(frames_available) if isinstance(frames_available, (int, float)) and _finite(frames_available) is not None else None
    warmup_effective = driver_result.get("warmup_frames")
    warmup_effective = int(warmup_effective) if isinstance(warmup_effective, (int, float)) and _finite(warmup_effective) is not None else plan["warmup_frames"]
    timed_effective = min([mode["frames"] for mode in modes.values()]) if modes else 0
    formal = bool(
        is_cuda and not missing_modes and len(modes) == len(plan["modes"])
        and plan["timed_frames"] >= MIN_FORMAL_FRAMES and plan["warmup_frames"] >= MIN_FORMAL_WARMUP
        and warmup_effective >= plan["warmup_frames"]
        and all(mode["frames"] >= plan["timed_frames"] for mode in modes.values())
        and (frames_available is None or frames_available >= plan["warmup_frames"] + plan["timed_frames"])
    )
    if not is_cuda:
        evidence_scope = "cpu_or_fake_no_gpu_claim"
        scope = "no_gpu_claim"
    elif not formal:
        evidence_scope = "requested_device_debug_or_subset"
        scope = "debug_subset_not_formal"
    else:
        evidence_scope = "requested_device"
        scope = "real_gpu_benchmark_only_not_formal_metric"
    allow_ratios = bool(is_cuda and formal)
    report = {
        "schema": BENCHMARK_SCHEMA, "kind": "eval", "generated_at": utc_iso(now),
        "mode": "measured", "scope": scope, "evidence_scope": evidence_scope,
        "formal_benchmark": formal, "launched": True,
        "device": device, "gpu": plan.get("gpu"),
        "inputs": {
            "paths": plan.get("paths"), "config": plan.get("config"), "weight": plan.get("weight"),
            "weight_role": plan.get("weight_role"), "condition": plan.get("condition"), "tta": 1,
        },
        "controls": {
            "same_card": True, "same_weight": True, "same_config": True,
            "same_condition_and_frame_order": driver_result.get("same_frame_order", True),
            "same_rng_and_autocast": driver_result.get("same_rng_and_autocast", True),
            "fresh_dataset_and_reader_per_mode": driver_result.get("fresh_dataset_and_reader_per_mode", True),
            "frame_identity_sha256": driver_result.get("frame_identity_sha256"),
            "frame_identity_by_mode": driver_result.get("frame_identity_by_mode"),
            "fingerprint": driver_result.get("fingerprint") if isinstance(driver_result.get("fingerprint"), dict) else None,
        },
        "frames": {"warmup_requested": plan["warmup_frames"], "warmup_effective": warmup_effective,
                   "timed_requested": plan["timed_frames"], "timed_effective": timed_effective,
                   "available": frames_available},
        "modes": modes, "missing_modes": missing_modes,
        "mode_switches": plan.get("mode_switches"),
        "comparison": compare_eval_modes(modes, allow_ratios=allow_ratios),
        "notes": list(plan.get("notes") or []) + [
            "Timing benchmark only (fragment loop of the formal evaluator without metric accumulation); it is NOT a formal mIoU/TTA evaluation.",
            "Warm-up frames are excluded from all statistics; timed frames are contiguous from the configured start.",
            "CUDA-event model time is recorded only when device stats are enabled; producer data_wait is measured by iter_prepared.",
            "Each mode rebuilds a fresh upstream dataset/reader/transforms and resets RNG state; frame token and fragment identities are compared across modes before timings are accepted.",
        ],
        "limitations": [
            "Single run, single card, first N frames in dataset order - not a population-level speedup guarantee.",
            "Optimized path switches several flags together (workers, prefetch, DINO cache, device stats); the comparison is path-level, not per-flag attribution.",
            "Measures the forward/fragment path only; it excludes the formal evaluator's per-frame statistics accumulation, scene/state serialisation, checkpoint writes and post-run export, so it must not be extrapolated to end-to-end evaluation wall time.",
            "Ratios are reported only for a real CUDA run with >=500 timed frames and >=50 warm-up frames; otherwise they are None.",
        ],
    }
    if not is_cuda:
        report["notes"].append("Device is not CUDA: this is a fake/CPU self-test; no GPU speedup is claimed and no ratios are reported.")
    elif not formal:
        report["notes"].append("Run is a debug/subset benchmark (--frames<500, too few available frames, missing modes or warm-up<50): not a formal benchmark.")
    return report


# =========================================================================== train report helpers
def compare_train_modes(reports, *, allow_ratios):
    """Measured mode ratios (new/old vs off) for UpdateBenchmark reports; None unless real CUDA."""
    comparison = {"reference_mode": "off", "ratios": None, "reason": None}
    if not allow_ratios:
        comparison["reason"] = "ratios suppressed: not a real CUDA measurement (no_gpu_claim) - no speedup claimed"
        return comparison

    def timed(mode):
        report = reports.get(mode)
        return report.get("timed") if isinstance(report, dict) and isinstance(report.get("timed"), dict) else None

    base = timed("off")
    if base is None:
        comparison["reason"] = "off mode missing; cannot compare"
        return comparison
    ratios = {}
    for mode in ("old", "new"):
        other = timed(mode)
        if other is None:
            continue
        ratios[f"{mode}_vs_off"] = {
            "updates_per_s_ratio": ratio(other.get("updates_per_s"), base.get("updates_per_s")),
            "frames_per_s_ratio": ratio(other.get("frames_per_s"), base.get("frames_per_s")),
            "wall_seconds_ratio": ratio(other.get("wall_s"), base.get("wall_s")),
            "gpu_time_ms_ratio": ratio(other.get("gpu_time_ms"), base.get("gpu_time_ms")),
            "updates_per_s_delta_pct": None,
        }
        if other.get("updates_per_s") is not None and base.get("updates_per_s"):
            value = 100.0 * (float(other["updates_per_s"]) / float(base["updates_per_s"]) - 1.0)
            ratios[f"{mode}_vs_off"]["updates_per_s_delta_pct"] = _finite(value)
    if not ratios:
        comparison["reason"] = "no comparable modes ran"
        return comparison
    comparison["ratios"] = ratios
    comparison["reason"] = "measured on this CUDA run only (single run, one card); not a general guarantee"
    return comparison


# =========================================================================== plan builders (pure, no torch)
def _parse_modes(text, allowed):
    modes = [item.strip() for item in str(text).split(",") if item.strip()]
    if not modes:
        raise ValueError("at least one mode is required")
    unknown = [mode for mode in modes if mode not in allowed]
    if unknown:
        raise ValueError(f"unknown mode(s) {unknown}; allowed {list(allowed)}")
    if len(set(modes)) != len(modes):
        raise ValueError(f"duplicate modes in {modes}")
    return modes


def build_train_plan(args, *, now=None):
    """Pure train-benchmark plan (used by --dry-run and as the report header)."""
    modes = _parse_modes(args.modes, TRAIN_KINDS)
    warmup, timed, first = int(args.warmup), int(args.timed), int(args.first_updates)
    if warmup < 0 or first < 0 or timed < 1:
        raise ValueError("--warmup/--first-updates must be >=0 and --timed >=1")
    config = str(args.config)
    config_sha = sha256_file(config) if Path(config).is_file() else None
    out_dir = str(Path(args.out).resolve()) if args.out else str((Path.cwd() / DEFAULT_OUT["train"]).resolve())
    plan = {
        "schema": BENCHMARK_SCHEMA + "_plan", "kind": "train", "dry_run": True, "launched": False,
        "generated_at": utc_iso(now), "gpu": str(args.gpu), "device": f"cuda:{args.gpu}",
        "paths": str(args.paths), "config": config, "config_sha256": config_sha,
        "config_exists": Path(config).is_file(),
        "weight": str(args.weight) if args.weight else None,
        "out": out_dir, "artifacts": {"json": str(Path(out_dir) / "benchmark.json"), "markdown": str(Path(out_dir) / "benchmark.md")},
        "modes": modes,
        "mode_meaning": {
            "off": "no telemetry: GSRC result scalars only",
            "old": "existing V3 DeviceAccumulator scalar-only logging (F05a style)",
            "new": "V3 DeviceAccumulator + GSRC gate/GSRC histograms",
        },
        "protocol": {"warmup_updates": warmup, "timed_updates": timed, "first_updates": first,
                     "counts": "successful optimizer updates only; AMP skips count as attempts/skips and stay in wall time"},
        "driver": {"entry": "train.build_benchmark_context(paths, config, weight=None, gpu=..., modes=...)",
                   "step": "ctx.step(logging=(mode!='off'), mode=mode) -> {successful, samples, data_wait_s, log_bytes}",
                   "runner": "experiments.v3.benchmark.UpdateBenchmark.run"},
        "expected_evidence": "requested_device (real CUDA) only; CPU/fake runs are cpu_self_test_no_gpu_claim with no ratios",
        "notes": ["Nothing is executed in --dry-run: no torch/CUDA/data import, no weights read, no updates run.",
                  "Real GPU measurements require explicitly running this command on the authorized server; no speedup is claimed before that.",
                  "Training benchmark is a throughput/telemetry-overhead measurement, not an accuracy measurement."],
    }
    return plan


def _resolve_eval_switches(args, modes):
    switches = {}
    for mode in modes:
        base = dict(EVAL_PATH_MODES["optimized" if mode == "optimized" else "reference"])
        if mode == "optimized":
            base["eval_io_workers"] = int(args.eval_io_workers)
            base["eval_prefetch_depth"] = int(args.eval_prefetch_depth)
            base["dino_cache"] = bool(args.dino_cache)
            base["device_stats"] = True
        switches[mode] = base
    return switches


def build_eval_plan(args, *, now=None):
    """Pure eval-benchmark plan (used by --dry-run, driver input and report header)."""
    modes = _parse_modes(args.modes, EVAL_KINDS)
    timed, warmup = int(args.frames), int(args.warmup_frames)
    if timed < 1 or warmup < 0:
        raise ValueError("--frames must be >=1 and --warmup-frames >=0")
    if int(args.eval_io_workers) < 0 or int(args.eval_prefetch_depth) < 0:
        raise ValueError("--eval-io-workers/--eval-prefetch-depth must be >=0")
    config = str(args.config) if args.config else None
    weight = str(args.weight) if args.weight else None
    out_dir = str(Path(args.out).resolve()) if args.out else str((Path.cwd() / DEFAULT_OUT["eval"]).resolve())
    switches = _resolve_eval_switches(args, modes)
    plan = {
        "schema": BENCHMARK_SCHEMA + "_plan", "kind": "eval", "dry_run": True, "launched": False,
        "generated_at": utc_iso(now), "gpu": str(args.gpu), "device": f"cuda:{args.gpu}",
        "paths": str(args.paths), "config": config,
        "config_sha256": sha256_file(config) if config and Path(config).is_file() else None,
        "weight": weight, "weight_role": str(args.weight_role) if args.weight_role else None,
        "condition": str(args.condition), "tta": 1,
        "out": out_dir, "artifacts": {"json": str(Path(out_dir) / "benchmark.json"), "markdown": str(Path(out_dir) / "benchmark.md")},
        "modes": modes,
        "mode_switches": switches,
        "frames": {"warmup_requested": warmup, "timed_requested": timed, "start": 0,
                   "total_available_expected": P.VALIDATION_FRAMES},
        "warmup_frames": warmup, "timed_frames": timed,
        "formal_requirements": {"min_timed_frames": MIN_FORMAL_FRAMES, "min_warmup_frames": MIN_FORMAL_WARMUP,
                                "device": "cuda", "same_weight_config_frames": True},
        "driver": {"entry": "benchmark._default_eval_driver(plan) using evaluate.build_eval_model / frame_outputs, "
                            "data.configure_dataset / iter_prepared, pointcloud_lab.data_pipeline.FrameImageCache",
                   "scope": "timing only: mirrors the formal evaluator fragment loop without metric accumulation"},
        "expected_evidence": "requested_device with >=500 timed and >=50 warm-up CUDA frames; otherwise debug_subset_not_formal / no_gpu_claim",
        "notes": ["Nothing is executed in --dry-run: no torch/CUDA/data/weight access, no frames processed.",
                  "Benchmark-only timing driver: outputs are NOT a formal mIoU/TTA evaluation.",
                  "Optimized mode switches several flags together (workers, prefetch, DINO frame cache, device stats); the comparison is path-level.",
                  "Ratios are reported only for a real CUDA run with >=500 timed frames and >=50 warm-up frames."],
    }
    return plan


# =========================================================================== train benchmark
def _call_context_step(ctx, logging, mode):
    """Call a train benchmark context step with a consistent (logging, mode) convention."""
    import inspect

    step = getattr(ctx, "step", None)
    if not callable(step):
        raise BenchmarkUnavailable("train benchmark context has no callable step(logging, mode)")
    try:
        parameters = inspect.signature(step).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "mode" in parameters or any(item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters.values()):
        return step(bool(logging), mode=mode)
    return step(bool(logging))


def _context_supported_modes(ctx, requested):
    supported = getattr(ctx, "modes", None) or getattr(ctx, "supported_modes", None)
    if supported is None and isinstance(ctx, dict):
        supported = ctx.get("modes") or ctx.get("supported_modes")
    if supported is None:
        return list(requested), []
    supported = [str(mode) for mode in supported]
    runnable = [mode for mode in requested if mode in supported]
    skipped = [mode for mode in requested if mode not in supported]
    return runnable, skipped


def _close_context(ctx):
    for name in ("close", "shutdown", "cleanup"):
        method = getattr(ctx, name, None)
        if callable(method):
            with contextlib.suppress(Exception):
                method()
            return


def run_train_benchmark(args, *, context_factory=None, now=None):
    """Plan/dry-run or execute the real training-update benchmark; returns (exit_code, report)."""
    now = float(now if now is not None else time.time())
    plan = build_train_plan(args, now=now)
    if getattr(args, "dry_run", False):
        print(strict_json(plan), end="")
        return 0, plan
    # ---- real run: lazy heavy imports only here
    try:
        from experiments.v3.benchmark import UpdateBenchmark
    except Exception as error:  # noqa: BLE001
        print(f"[benchmark train] cannot import experiments.v3.benchmark: {type(error).__name__}: {error}", file=sys.stderr)
        return 2, plan
    try:
        if context_factory is None:
            # sys.modules-first resolution; makes an injected fake train module work
            # even when the real module was imported earlier in the same process.
            import importlib
            gsrc_train = importlib.import_module("experiments.alignment.gsrc.train")

            context_factory = getattr(gsrc_train, "build_benchmark_context", None)
            if not callable(context_factory):
                raise BenchmarkUnavailable(
                    "train.build_benchmark_context is not available; the real training-step benchmark "
                    "needs that hook in gsrc/train.py (see module docstring). --dry-run works without it.")
        ctx = context_factory(paths=plan["paths"], config=plan["config"], weight=plan["weight"],
                              gpu=plan["gpu"], modes=tuple(plan["modes"]))
        if isinstance(ctx, dict):
            describe = ctx.get("describe")
            describe = describe() if callable(describe) else ctx.get("describe")
            device = str(ctx.get("device") or "unknown")
        else:
            describe = ctx.describe() if callable(getattr(ctx, "describe", None)) else getattr(ctx, "describe", None)
            device = str(getattr(ctx, "device", "unknown"))
        runnable, skipped_modes = _context_supported_modes(ctx, plan["modes"])
        if not runnable:
            raise BenchmarkUnavailable(f"train benchmark context supports none of the requested modes {plan['modes']}")
        is_cuda = _device_is_cuda(device)
        protocol_cfg = plan["protocol"]
        reports, errors = {}, {}
        for mode in runnable:
            logging = mode != "off"

            def step(_logging, _mode=mode):
                return _call_context_step(ctx, logging=_logging, mode=_mode)

            benchmark = UpdateBenchmark(warmup_updates=protocol_cfg["warmup_updates"],
                                        timed_updates=protocol_cfg["timed_updates"],
                                        first_updates=protocol_cfg["first_updates"])
            try:
                report = benchmark.run(step, logging=logging, device=device,
                                       meta={"benchmark": "gsrc_train_update", "mode": mode, "gpu": plan["gpu"],
                                             "config": plan["config"], "weight": plan["weight"],
                                             "context": describe})
            except RuntimeError as error:
                # e.g. max_attempts exhausted by AMP skips: record, keep remaining modes
                errors[mode] = f"{type(error).__name__}: {error}"
                continue
            reports[mode] = report
        try:
            _close_context(ctx)
        except Exception:  # noqa: BLE001
            pass
    except BenchmarkUnavailable as error:
        print(f"[benchmark train] unavailable: {error}", file=sys.stderr)
        return 2, plan
    except Exception as error:  # noqa: BLE001 - driver/build failure: clear error
        print(f"[benchmark train] failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1, plan
    if not reports:
        print(f"[benchmark train] no mode completed: {errors}", file=sys.stderr)
        return 1, plan
    evidence_scope = "requested_device" if is_cuda else "cpu_self_test_no_gpu_claim"
    allow_ratios = bool(is_cuda)
    formal = bool(is_cuda and all(mode in reports for mode in plan["modes"])
                  and protocol_cfg["timed_updates"] >= 50 and protocol_cfg["warmup_updates"] >= 10)
    report = {
        "schema": BENCHMARK_SCHEMA, "kind": "train", "generated_at": utc_iso(now),
        "mode": "measured", "scope": "real_gpu_update_benchmark" if is_cuda else "cpu_self_test_no_gpu_claim",
        "evidence_scope": evidence_scope, "formal_benchmark": formal, "launched": True,
        "device": device, "gpu": plan["gpu"],
        "inputs": {"paths": plan["paths"], "config": plan["config"], "config_sha256": plan["config_sha256"],
                   "weight": plan["weight"]},
        "protocol": dict(protocol_cfg, modes_requested=plan["modes"], modes_run=runnable,
                         modes_skipped=skipped_modes, warmup_updates=protocol_cfg["warmup_updates"],
                         timed_updates=protocol_cfg["timed_updates"]),
        "context": describe,
        "modes": reports,
        "errors": errors,
        "comparison": compare_train_modes(reports, allow_ratios=allow_ratios),
        "notes": [
            "UpdateBenchmark: 10 warm-up successful updates then 50 timed successful updates; AMP skips do not consume update slots.",
            "Same card, initial weights, config and input stream are reused by the context for every mode; only logging work differs.",
            "gpu_time_ms and peak memory come from CUDA events / torch.cuda.max_memory_* at window boundaries; wall includes data wait.",
            "Ratios are reported only for real CUDA measurements; CPU self-tests carry cpu_self_test_no_gpu_claim and no ratios.",
        ],
        "limitations": [
            "Training benchmark measures step throughput/telemetry overhead, not accuracy or convergence.",
            "Single run per mode; no alternation/interleaving beyond the mode order in the plan - GPU clocks/thermal state may drift.",
            "Context builds a fresh optimizer/scheduler and runs from step 0 of the training plan; it does not consume checkpoints.",
        ],
    }
    if not is_cuda:
        report["notes"].append("Device is not CUDA: fake/CPU self-test only; no GPU speedup is claimed and no ratios are reported.")
    if errors:
        report["notes"].append(f"Some modes failed: {sorted(errors)}; see errors.")
    return _finish(report, plan["out"], kind="train")


# =========================================================================== eval benchmark
def run_eval_benchmark(args, *, driver=None, now=None):
    """Plan/dry-run or execute the eval timing benchmark; returns (exit_code, report)."""
    now = float(now if now is not None else time.time())
    plan = build_eval_plan(args, now=now)
    if getattr(args, "dry_run", False):
        print(strict_json(plan), end="")
        return 0, plan
    if driver is None:
        driver = _default_eval_driver
    try:
        result = driver(plan)
    except BenchmarkUnavailable as error:
        print(f"[benchmark eval] unavailable: {error}", file=sys.stderr)
        return 2, plan
    except Exception as error:  # noqa: BLE001
        print(f"[benchmark eval] failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1, plan
    if not isinstance(result, dict):
        print("[benchmark eval] driver returned a non-dict result", file=sys.stderr)
        return 1, plan
    if result.get("error"):
        print(f"[benchmark eval] driver error: {result['error']}", file=sys.stderr)
        return 1, plan
    report = build_eval_report(plan, result, now=now)
    return _finish(report, plan["out"], kind="eval")


# =========================================================================== default real eval driver (lazy, server only)
def _default_eval_driver(plan):
    """Standalone real-GPU eval timing driver built from the gsrc evaluator primitives.

    Lazily imports torch/pointcept/evaluate/data/model; raises ``BenchmarkUnavailable``
    if any required primitive is missing.  No metrics/artifacts are accumulated or
    written; only timing/counters are returned.  This path can only be verified on
    the authorized GPU server (it is untested locally by design).
    """
    gpu = str(plan.get("gpu", "0"))
    # Bind/translate the card before importing torch or touching CUDA so a process
    # restricted to physical GPU 1 uses logical device 0 correctly.
    logical_gpu = resolve_cuda_visible_gpu(gpu)
    try:
        import torch
    except Exception as error:  # noqa: BLE001
        raise BenchmarkUnavailable(f"torch is not available: {type(error).__name__}: {error}") from error
    if not torch.cuda.is_available():
        raise BenchmarkUnavailable("CUDA is not available; the real eval benchmark needs the authorized GPU server "
                                   "(local tests use --dry-run or a fake driver)")
    try:
        import importlib

        from . import data as gsrc_data
        from . import evaluate as ev
        from . import model as gsrc_model
        from experiments.fusion._ditr_base import paths as paths_module
        from experiments.fusion._ditr_base import setup as setup_mod
        from experiments.v3 import checkpoint as v3ck
    except Exception as error:  # noqa: BLE001
        raise BenchmarkUnavailable(f"gsrc evaluator primitives are not importable: {type(error).__name__}: {error}") from error
    required = ("build_eval_model", "frame_outputs", "build_frame_masks", "load_eval_weight")
    missing = [name for name in required if not callable(getattr(ev, name, None))]
    if missing:
        raise BenchmarkUnavailable(f"evaluate.py lacks benchmark primitives {missing}; cannot run the real eval benchmark")

    config_path = Path(plan["config"]).resolve() if plan.get("config") else None
    weight = Path(plan["weight"]).resolve() if plan.get("weight") else None
    if config_path is None or not config_path.is_file():
        raise BenchmarkUnavailable(f"config not found: {plan.get('config')}")
    if weight is None or not weight.is_file():
        raise BenchmarkUnavailable(f"weight not found: {plan.get('weight')}")
    protocol = json.loads(config_path.read_text(encoding="utf-8"))
    if not (protocol.get("v3") or {}).get("enabled"):
        raise BenchmarkUnavailable("eval benchmark needs an effective GSRC/V3 config (v3.enabled=true)")
    role = plan.get("weight_role") or "last"
    condition = plan.get("condition") or "clean"
    spec = P.CONDITION_SPECS[condition]
    paths = paths_module.load(str(plan["paths"]))
    out_dir = Path(plan["out"])
    tmp_root = out_dir / "_driver_state"
    tmp_root.mkdir(parents=True, exist_ok=True)

    # ---- weight + model (same for both modes; view/iterator are re-created per mode)
    try:
        preloaded_state, weight_meta = ev.load_eval_weight(weight, role, protocol, tta=1)
    except Exception as error:  # noqa: BLE001
        raise BenchmarkUnavailable(f"weight validation failed: {type(error).__name__}: {error}") from error
    paths_module.enter_upstream(paths)
    from pointcept.datasets import build_dataset
    from pointcept.engines.defaults import default_setup
    from pointcept.utils.env import set_seed

    if logical_gpu >= int(torch.cuda.device_count()):
        raise BenchmarkUnavailable(
            f"requested gpu {gpu!r} maps to logical cuda:{logical_gpu}, but this process sees "
            f"{torch.cuda.device_count()} CUDA device(s) under CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}")
    torch.cuda.set_device(logical_gpu)
    device = torch.device(f"cuda:{logical_gpu}")
    gpu_seed = int((protocol.get("protocol") or {}).get("seed", 0))

    def _new_dataset(tag):
        """Fresh upstream dataset/reader/transforms + fresh RNG state for one mode."""
        mode_cfg, _mode_audit = setup_mod.build_config(paths, protocol, tmp_root / f"eval_cfg_{tag}", evaluate=True)
        mode_cfg.data.test.test_cfg.aug_transform = [[]]
        mode_cfg = default_setup(mode_cfg)
        mode_cfg.data.test.test_cfg.aug_transform = [[]]
        set_seed(gpu_seed)
        return build_dataset(mode_cfg.data.test)

    probe_dataset = _new_dataset("probe")
    frames_available = int(len(probe_dataset))
    del probe_dataset
    validation_frames = int(protocol.get("validation_frames") or P.VALIDATION_FRAMES)
    variant = gsrc_model.normalize_gsrc_config(protocol.get("gsrc") or {"enabled": False, "variant": "B0"}).get("variant")
    image_api = importlib.import_module("pointcept.models.point_transformer_v3.point_transformer_v3m1_image")
    model_ctx = ev.build_eval_model(protocol, paths, tmp_root / "model", str(weight), weight_role=role,
                                    device=device, preloaded_state=preloaded_state, weight_meta=weight_meta,
                                    image_api=image_api, paths_module=paths_module)
    eval_model = model_ctx["model"]
    weights_module = getattr(gsrc_model, "f05a", None)

    requested_total = int(plan["warmup_frames"]) + int(plan["timed_frames"])
    total = min(frames_available, requested_total)
    indices = list(range(total))
    # warm-up frames first, timed frames after: drop the first warmup_effective frames
    warmup_effective = min(int(plan["warmup_frames"]), total)
    if frames_available < requested_total:
        # fewer frames than requested: keep as many timed frames as possible after warm-up
        warmup_effective = min(int(plan["warmup_frames"]), max(0, frames_available))
    config_sha = sha256_file(config_path)
    fingerprint = {
        "config": str(config_path), "config_sha256": config_sha,
        "weight": str(weight), "weight_hash": weight_meta.get("weight_hash"), "weight_role": role,
        "condition": condition, "tta": 1, "frames_available": frames_available,
        "frames_evaluated": total, "warmup_frames": warmup_effective,
        "frame_order": "dataset order, indices 0..N-1", "variant": variant,
        "device": str(device), "physical_gpu": gpu, "logical_gpu": logical_gpu,
        "autocast": "evaluator-default (same for both modes)",
    }
    modes_out = {}

    def _frame_identity(names, frame_index, frame, meta):
        """Lightweight per-frame/fragment identity (no outputs/metrics) for cross-mode checks."""
        parts = [str(names[frame_index]), int(len(meta.get("origin_coord") or []))]
        for frag in frame.get("fragment_list") or []:
            idx = frag.get("index")
            if hasattr(idx, "detach"):
                idx = idx.detach().cpu().reshape(-1).tolist()
            elif hasattr(idx, "reshape"):
                idx = idx.reshape(-1).tolist()
            else:
                idx = list(idx or [])
            values = [int(v) for v in idx]
            parts.append([len(values), sum(values), values[0] if values else -1, values[-1] if values else -1])
        return parts

    def _run_mode(mode, switches):
        # Each mode gets a fresh dataset, reader and transforms: configure_dataset mutates
        # the dataset in place and refuses to wrap an already wrapped instance twice.
        dataset = _new_dataset(mode)
        if int(len(dataset)) != frames_available:
            raise BenchmarkUnavailable(
                f"mode {mode}: rebuilt dataset has {len(dataset)} frames, expected {frames_available}")
        raw_get_data = dataset.get_data
        view = gsrc_data.configure_dataset(dataset, condition=condition, stress=spec["stress"], raw_fetch=None)
        try:
            names = [str(view.get_data_name(i)) for i in range(frames_available)]
        except AttributeError:
            names = [str(view.dataset.get_data_name(i)) for i in range(frames_available)]
        raw_pf = None
        cache = None
        original_get_image_feat = None
        if int(switches["eval_io_workers"]) > 0:
            make_pf = getattr(gsrc_data, "make_raw_prefetch", None)
            if callable(make_pf):
                raw_pf = make_pf(raw_get_data, indices, int(switches["eval_io_workers"]))
        if switches["dino_cache"] and variant != "D5-MidKey":
            try:
                from pointcloud_lab.data_pipeline import FrameImageCache

                original_get_image_feat = image_api.get_image_feat
                cache = FrameImageCache(original_get_image_feat)
                image_api.get_image_feat = cache
            except Exception:  # noqa: BLE001 - cache unavailable: record and continue uncached
                cache = None
                original_get_image_feat = None
        samples = []
        peak_allocated = peak_reserved = 0
        fragments_total = 0
        identity_hasher = hashlib.sha256()
        token_hasher = hashlib.sha256()
        try:
            # Reset every RNG stream after rebuilding the dataset/reader and before the
            # frame loop so both modes start from the same state and input order.
            set_seed(gpu_seed)
            iterator = ev._make_prepared_iterator(
                gsrc_data, view, indices, raw_prefetch=raw_pf,
                prefetch_depth=int(switches["eval_prefetch_depth"]), token_fn=lambda index, frame=None: names[index], names=names)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for frame_index in indices:
                wait_start = time.perf_counter()
                item = next(iterator)
                consume_start = time.perf_counter()
                if int(item.get("index", -1)) != frame_index:
                    raise BenchmarkUnavailable(f"prepared item index {item.get('index')} != expected frame {frame_index}")
                frame_raw = item["frame"]
                meta = item.get("meta") or frame_raw.get("gsrc_meta")
                if meta is None:
                    raise BenchmarkUnavailable(f"frame {frame_index} carries no gsrc_meta")
                frame = dict(frame_raw)
                frame["original_views"] = meta["origin_legal_views"]
                frame["original_mask"] = meta["original"][1]
                frame["camera_names"] = meta["camera_names"]
                if cache is not None:
                    cache.begin_frame(str(item.get("token") or names[frame_index]))
                outputs = ev.frame_outputs(eval_model, frame, device, skip_vision=False, collect_stats=True,
                                           camera_names=meta["camera_names"], return_probabilities=False,
                                           device_stats=bool(switches["device_stats"]))
                consume_end = time.perf_counter()
                sample = {"wall_ms": (consume_end - wait_start) * 1000.0,
                          "wait_ms": (consume_start - wait_start) * 1000.0,
                          "compute_ms": (consume_end - consume_start) * 1000.0,
                          "data_wait_ms": (float(item["data_wait_s"]) * 1000.0) if item.get("data_wait_s") is not None else None,
                          "gpu_forward_ms": _finite(outputs.get("gpu_forward_ms"))}
                for key in PHASE_HINTS:
                    if _finite(outputs.get(key)) is not None:
                        sample[key] = float(outputs[key])
                fragments_total += len(frame.get("fragment_list") or [])
                if frame_index >= warmup_effective:
                    samples.append(sample)
                # Identity is computed after the measured interval; it verifies frame/fragment
                # order without changing wall/compute timing.
                identity_hasher.update(json.dumps(_frame_identity(names, frame_index, frame, meta),
                                                  ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
                token_hasher.update((str(names[frame_index]) + "\n").encode("utf-8"))
                del outputs
        finally:
            if cache is not None and original_get_image_feat is not None:
                image_api.get_image_feat = original_get_image_feat
            if raw_pf is not None:
                with contextlib.suppress(Exception):
                    raw_pf.close()
        if device.type == "cuda":
            peak_allocated = int(torch.cuda.max_memory_allocated())
            peak_reserved = int(torch.cuda.max_memory_reserved())
        dino = None
        if cache is not None and getattr(cache, "stats", None) is not None:
            stats = cache.stats
            stats = dict(stats) if isinstance(stats, dict) else {key: getattr(stats, key) for key in
                                                                   ("calls", "hits", "computations", "misses") if hasattr(stats, key)}
            dino = stats
        mode_out = {"samples": samples, "peak_allocated_bytes": peak_allocated or None,
                    "peak_reserved_bytes": peak_reserved or None, "fragment_count": fragments_total if fragments_total else None,
                    "dino": dino, "switches": switches,
                    "frame_identity_sha256": identity_hasher.hexdigest(),
                    "frame_tokens_sha256": token_hasher.hexdigest()}
        return mode_out

    identity_by_mode = {}
    for mode in plan["modes"]:
        modes_out[mode] = _run_mode(mode, plan["mode_switches"][mode])
        identity_by_mode[mode] = {
            "frame_identity_sha256": modes_out[mode]["frame_identity_sha256"],
            "frame_tokens_sha256": modes_out[mode]["frame_tokens_sha256"],
        }
    reference_identity = identity_by_mode.get(plan["modes"][0]) if plan["modes"] else None
    same_identity = bool(reference_identity) and all(
        item == reference_identity for item in identity_by_mode.values())
    if not same_identity:
        raise BenchmarkUnavailable(
            "frame/fragment identity mismatch between benchmark modes; refusing to compare timings: "
            + json.dumps(identity_by_mode, ensure_ascii=False, sort_keys=True))
    fingerprint["frame_identity_sha256"] = (reference_identity or {}).get("frame_identity_sha256")
    return {"device": str(device), "fingerprint": fingerprint, "frames_available": frames_available,
            "warmup_frames": warmup_effective, "same_frame_order": True,
            "same_rng_and_autocast": True, "fresh_dataset_and_reader_per_mode": True,
            "frame_identity_sha256": (reference_identity or {}).get("frame_identity_sha256"),
            "frame_identity_by_mode": identity_by_mode, "modes": modes_out}


# =========================================================================== output writing
def render_markdown(report, plan=None):
    kind = report.get("kind")
    lines = [f"# GSRC benchmark - {kind}", "",
             f"- generated_at: {report.get('generated_at')}",
             f"- mode: {report.get('mode')}  scope: {report.get('scope')}  evidence_scope: {report.get('evidence_scope')}",
             f"- formal_benchmark: {report.get('formal_benchmark')}  device: {report.get('device')}  gpu: {report.get('gpu')}",
             ""]
    if report.get("mode") == "dry_run" or report.get("dry_run"):
        lines += ["## Dry-run plan (nothing executed)", "", "```json", strict_json(report).rstrip(), "```", ""]
        return "\n".join(lines) + "\n"
    if kind == "train":
        lines += ["## Training-update benchmark (UpdateBenchmark: warm-up successful updates + timed successful updates)", "",
                  "| Mode | Timed updates | Attempts | AMP skips | Samples | Wall s | GPU event ms | Updates/s | Samples/s | Data-wait frac | Log bytes | Peak alloc MB | Peak reserved MB |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for mode in report.get("protocol", {}).get("modes_run", list((report.get("modes") or {}).keys())):
            item = (report.get("modes") or {}).get(mode)
            if not isinstance(item, dict):
                continue
            timed = item.get("timed") or {}
            lines.append("| {mode} | {u} | {a} | {s} | {sm} | {wall} | {gpu} | {ups} | {fps} | {dw} | {lb} | {pa} | {pr} |".format(
                mode=mode, u=timed.get("updates"), a=timed.get("attempts"), s=timed.get("skipped"), sm=timed.get("samples"),
                wall=_fmt(timed.get("wall_s"), 3), gpu=_fmt(timed.get("gpu_time_ms"), 1), ups=_fmt(timed.get("updates_per_s"), 4),
                fps=_fmt(timed.get("frames_per_s"), 3), dw=_fmt(timed.get("data_wait_fraction"), 4), lb=timed.get("log_bytes"),
                pa=_fmt_mb(timed.get("peak_allocated_bytes")), pr=_fmt_mb(timed.get("peak_reserved_bytes"))))
        lines.append("")
        comparison = report.get("comparison") or {}
        lines += ["## Measured ratios (timed window)", ""]
        if comparison.get("ratios"):
            for name, values in comparison["ratios"].items():
                lines.append(f"- {name}: updates/s ratio {_fmt(values.get('updates_per_s_ratio'), 4)} "
                             f"(delta {_fmt(values.get('updates_per_s_delta_pct'), 2)}%), wall ratio {_fmt(values.get('wall_seconds_ratio'), 4)}, "
                             f"GPU-time ratio {_fmt(values.get('gpu_time_ms_ratio'), 4)}")
        else:
            lines.append(f"- none: {comparison.get('reason')}")
        lines.append("")
    elif kind == "eval":
        frames = report.get("frames") or {}
        lines += ["## Evaluation-path timing benchmark (NOT a formal metric)", "",
                  f"- frames: warm-up {frames.get('warmup_effective')} (requested {frames.get('warmup_requested')}), "
                  f"timed {frames.get('timed_effective')} (requested {frames.get('timed_requested')}), available {frames.get('available')}",
                  ""]
        lines += ["| Mode | Timed frames | Wall s | FPS | Frame ms mean | P50 ms | P95 ms | CPU wait ratio | Producer wait ratio | GPU fwd ms mean | Peak alloc MB | Peak reserved MB | DINO calls/hits/computations |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for mode, item in (report.get("modes") or {}).items():
            frame_ms = item.get("frame_ms") or {}
            extras = item.get("extras") or {}
            dino = extras.get("dino") if isinstance(extras.get("dino"), dict) else {}
            gpu_fwd = item.get("gpu_forward_ms") or {}
            lines.append("| {mode} | {n} | {wall} | {fps} | {mean} | {p50} | {p95} | {wait} | {pw} | {gpu} | {pa} | {pr} | {dino} |".format(
                mode=mode, n=item.get("frames"), wall=_fmt(item.get("wall_seconds"), 3), fps=_fmt(item.get("fps"), 4),
                mean=_fmt(frame_ms.get("mean"), 2), p50=_fmt(frame_ms.get("p50"), 2), p95=_fmt(frame_ms.get("p95"), 2),
                wait=_fmt(item.get("cpu_wait_ratio"), 4), pw=_fmt(item.get("producer_wait_ratio"), 4),
                gpu=_fmt(gpu_fwd.get("mean"), 2), pa=_fmt_mb(extras.get("peak_allocated_bytes")),
                pr=_fmt_mb(extras.get("peak_reserved_bytes")),
                dino=" / ".join(str(dino.get(key, extras.get(key))) for key in ("calls", "hits", "computations")) if dino or any(k in extras for k in ("dino_calls", "dino_hits", "dino_computations")) else "-"))
        lines.append("")
        switches = report.get("mode_switches") or {}
        if switches:
            lines += ["## Mode switches", ""]
            for mode, values in switches.items():
                lines.append(f"- {mode}: " + ", ".join(f"{key}={value}" for key, value in sorted(values.items())))
            lines.append("")
        comparison = report.get("comparison") or {}
        lines += ["## Measured ratios (timed frames)", ""]
        if comparison.get("ratios"):
            for name, value in comparison["ratios"].items():
                lines.append(f"- {name}: {_fmt(value, 4)}")
        else:
            lines.append(f"- none: {comparison.get('reason')}")
        lines.append("")
    lines += ["## Notes", ""] + [f"- {note}" for note in report.get("notes") or []]
    lines += ["", "## Limitations", ""] + [f"- {item}" for item in report.get("limitations") or []]
    return "\n".join(lines) + "\n"


def _fmt(value, digits=3):
    number = _finite(value)
    return "-" if number is None else f"{number:.{digits}f}"


def _fmt_mb(value):
    number = _finite(value)
    return "-" if number is None else f"{number / (1024.0 * 1024.0):.1f}"


def write_outputs(report, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "benchmark.json"
    md_path = out / "benchmark.md"
    atomic_write_text(json_path, strict_json(report))
    atomic_write_text(md_path, render_markdown(report))
    return json_path, md_path


def _finish(report, out_dir, *, kind):
    """Write benchmark.json + benchmark.md and print a short human summary; returns (code, report)."""
    try:
        json_path, md_path = write_outputs(report, out_dir)
    except (OSError, ValueError) as error:
        print(f"[benchmark {kind}] cannot write outputs under {out_dir}: {type(error).__name__}: {error}", file=sys.stderr)
        return 1, report
    report = dict(report, artifacts={"json": str(json_path), "markdown": str(md_path)})
    print(f"[benchmark {kind}] evidence_scope={report.get('evidence_scope')} formal={report.get('formal_benchmark')} "
          f"device={report.get('device')}")
    comparison = report.get("comparison") or {}
    if comparison.get("ratios"):
        print(f"[benchmark {kind}] measured ratios: {json.dumps(comparison['ratios'], ensure_ascii=False)}")
    else:
        print(f"[benchmark {kind}] ratios: none ({comparison.get('reason')})")
    print(f"[benchmark {kind}] wrote {json_path} and {md_path}")
    if report.get("mode") == "measured" and not report.get("evidence_scope") == "requested_device":
        print(f"[benchmark {kind}] NOTE: no GPU claim - this run is {report.get('evidence_scope')}; real measurements require the authorized CUDA server.")
    return 0, report


# =========================================================================== CLI
def build_parser():
    parser = argparse.ArgumentParser(prog="python -B -m experiments.alignment.gsrc.benchmark",
                                     description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="subcommand", required=True)
    train = sub.add_parser("train", help="training-update benchmark (off/old/new telemetry modes)")
    train.add_argument("--paths", default="configs/paths.local.json")
    train.add_argument("--config", required=True, help="effective GSRC config JSON")
    train.add_argument("--weight", default=None, help="optional initial weights (initialisation only)")
    train.add_argument("--gpu", default="0")
    train.add_argument("--out", default=None, help=f"output dir (default {DEFAULT_OUT['train']})")
    train.add_argument("--modes", default="off,old,new")
    train.add_argument("--warmup", type=int, default=10)
    train.add_argument("--timed", type=int, default=50)
    train.add_argument("--first-updates", type=int, default=5)
    train.add_argument("--dry-run", action="store_true", help="print plan only; no torch/CUDA/data/updates")
    evaluate = sub.add_parser("eval", help="evaluation-path timing benchmark (reference vs optimized)")
    evaluate.add_argument("--paths", default="configs/paths.local.json")
    evaluate.add_argument("--config", required=True, help="effective GSRC config JSON")
    evaluate.add_argument("--weight", default=None, help="model_best.pth / model_last.pth")
    evaluate.add_argument("--weight-role", choices=("best", "last"), default="last")
    evaluate.add_argument("--gpu", default="0")
    evaluate.add_argument("--out", default=None, help=f"output dir (default {DEFAULT_OUT['eval']})")
    evaluate.add_argument("--frames", type=int, default=MIN_FORMAL_FRAMES, help="timed frames (>=500 for formal)")
    evaluate.add_argument("--warmup-frames", type=int, default=MIN_FORMAL_WARMUP)
    evaluate.add_argument("--modes", default="reference,optimized")
    evaluate.add_argument("--condition", default="clean", choices=tuple(P.ALL_CONDITIONS))
    evaluate.add_argument("--eval-io-workers", type=int, default=EVAL_PATH_MODES["optimized"]["eval_io_workers"])
    evaluate.add_argument("--eval-prefetch-depth", type=int, default=EVAL_PATH_MODES["optimized"]["eval_prefetch_depth"])
    evaluate.add_argument("--dino-cache", dest="dino_cache", action="store_true", default=True,
                          help="enable DINO frame cache in the optimized mode (reference is always off)")
    evaluate.add_argument("--no-dino-cache", dest="dino_cache", action="store_false")
    evaluate.add_argument("--dry-run", action="store_true", help="print plan only; no torch/CUDA/data/frames")
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.subcommand == "train":
            code, _report = run_train_benchmark(args)
            return code
        if args.subcommand == "eval":
            if not getattr(args, "dry_run", False) and not args.weight:
                print("[benchmark eval] --weight is required for a real run (model_best.pth / model_last.pth)", file=sys.stderr)
                return 2
            code, _report = run_eval_benchmark(args)
            return code
    except ValueError as error:
        print(f"[benchmark {args.subcommand}] invalid arguments: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 2


if __name__ == "__main__":
    sys.exit(main())
