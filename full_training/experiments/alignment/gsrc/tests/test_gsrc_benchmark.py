"""Tests for the GSRC benchmark entry (no GPU, no nvidia-smi, no real data/training).

Covers: strict statistics helpers, train dry-run (no torch/CUDA/data/updates),
fake CPU UpdateBenchmark loop marked ``cpu_self_test_no_gpu_claim`` with AMP skips,
real-CUDA ratio helpers, eval dry-run, fake eval drivers (CPU no-claim, CUDA debug
subset, CUDA formal), default real-driver fallback (clear error when CUDA is absent),
controller -> benchmark delegation and output artifacts.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve()
FULL_TRAINING = HERE.parents[4]
REPO = FULL_TRAINING.parent
for _path in (str(FULL_TRAINING), str(REPO)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from experiments.alignment.gsrc import benchmark as B  # noqa: E402
from experiments.alignment.gsrc import controller as Q  # noqa: E402


def quiet(fn, *args, **kwargs):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        result = fn(*args, **kwargs)
    return result, out.getvalue(), err.getvalue()


def write_config(tmp):
    path = Path(tmp) / "gsrc_cfg.json"
    path.write_text(json.dumps({"id": "GSRC-F9-s1", "v3": {"enabled": True, "protocol_hash": "abc"}, "synthetic": True}), encoding="utf-8")
    return path


def train_args(tmp, *extra, config=None, out=None, modes="off,old,new", warmup="2", timed="3", first="1"):
    argv = ["train", "--config", str(config or write_config(tmp)), "--out", str(out or (Path(tmp) / "train_out")),
            "--paths", "configs/paths.local.json", "--gpu", "0", "--modes", modes, "--warmup", warmup,
            "--timed", timed, "--first-updates", first, *extra]
    return B.build_parser().parse_args(argv)


def eval_args(tmp, *extra, config=None, out=None, weight="model.pth", modes="reference,optimized", frames="500", warmup_frames="50"):
    argv = ["eval", "--config", str(config or write_config(tmp)), "--out", str(out or (Path(tmp) / "eval_out")),
            "--paths", "configs/paths.local.json", "--gpu", "0", "--modes", modes, "--frames", str(frames),
            "--warmup-frames", str(warmup_frames), "--condition", "clean", "--weight-role", "last", *extra]
    if weight is not None:
        argv += ["--weight", str(weight)]
    return B.build_parser().parse_args(argv)


class GpuBindingTests(unittest.TestCase):
    def test_resolve_cuda_visible_gpu_physical_and_logical_mapping(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            self.assertEqual(B.resolve_cuda_visible_gpu("1"), 0)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "1")  # bound before CUDA init
        for raw, requested, expected in (
                ("1", "1", 0), ("1", "0", 0), ("1", "1", 0),
                ("0,1", "1", 1), ("0,1", "0", 0), ("1,2", "2", 1), ("1,2", "0", 0)):
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": raw}, clear=False):
                self.assertEqual(B.resolve_cuda_visible_gpu(requested), expected, (raw, requested))
        for raw, requested in (("1", "2"), ("1,2", "3")):
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": raw}, clear=False):
                with self.assertRaises(B.BenchmarkUnavailable):
                    B.resolve_cuda_visible_gpu(requested)


class FakeTrainContext:
    """CPU fake matching train.build_benchmark_context's step(logging, mode) contract."""

    def __init__(self, *, supported=("off", "old", "new"), skip_every=0, device="cpu"):
        self.device = device
        self.modes = tuple(supported)
        self.calls = []
        self.skip_every = skip_every
        self._counts = {}

    def describe(self):
        return {"schema": "fake_train_benchmark_context", "device": self.device, "modes": list(self.modes)}

    def step(self, logging=True, mode="new"):
        index = self._counts.get(mode, 0)
        self._counts[mode] = index + 1
        self.calls.append((bool(logging), mode))
        skipped = self.skip_every and index == 0  # first attempt per mode is an AMP skip
        return {"successful": not skipped, "samples": 0 if skipped else 4,
                "data_wait_s": 0.0, "log_bytes": (32 if mode in ("old", "new") else 0) if logging else 0,
                "loss": 1.0 if not skipped else float("nan")}


class StatsHelperTests(unittest.TestCase):
    def test_percentile_and_summarize(self):
        self.assertIsNone(B.percentile([], 50))
        self.assertEqual(B.percentile([5.0], 95), 5.0)
        self.assertAlmostEqual(B.percentile([1, 2, 3, 4], 50), 2.5)
        self.assertAlmostEqual(B.percentile([1, 2, 3, 4], 95), 3.85)
        self.assertAlmostEqual(B.percentile([10, 20, 30], 0), 10.0)
        self.assertAlmostEqual(B.percentile([10, 20, 30], 100), 30.0)
        summary = B.summarize_values([1.0, float("nan"), 3.0, float("inf"), None, 5.0])
        self.assertEqual(summary["count"], 3)
        self.assertEqual(summary["total"], 9.0)
        self.assertEqual(summary["mean"], 3.0)
        self.assertEqual(summary["p50"], 3.0)
        self.assertEqual(summary["min"], 1.0)
        self.assertEqual(summary["max"], 5.0)
        self.assertIsNone(B.ratio(1.0, 0.0))
        self.assertIsNone(B.ratio(None, 2.0))
        self.assertIsNone(B.ratio(float("nan"), 2.0))
        self.assertEqual(B.ratio(3.0, 2.0), 1.5)

    def test_summarize_eval_mode_phases_and_ratios(self):
        samples = [
            {"wall_ms": 100.0, "wait_ms": 40.0, "compute_ms": 60.0, "data_wait_ms": 30.0, "gpu_forward_ms": 20.0, "h2d_ms": 5.0},
            {"wall_ms": 120.0, "wait_ms": 60.0, "compute_ms": 60.0, "data_wait_ms": 50.0, "gpu_forward_ms": 24.0, "h2d_ms": 7.0},
            {"wall_ms": 80.0, "wait_ms": 20.0, "compute_ms": 60.0, "data_wait_ms": 10.0, "gpu_forward_ms": 16.0},
            {"wall_ms": float("nan"), "wait_ms": 999.0},
        ]
        mode = B.summarize_eval_mode({"samples": samples, "peak_allocated_bytes": 1234.0, "peak_reserved_bytes": 4321.0,
                                      "fragment_count": 3, "dino": {"calls": 12, "hits": 9, "computations": 3}})
        self.assertEqual(mode["frames"], 3)
        self.assertAlmostEqual(mode["wall_seconds"], 0.3)
        self.assertAlmostEqual(mode["fps"], 10.0)
        self.assertEqual(mode["frame_ms"]["p50"], 100.0)
        self.assertAlmostEqual(mode["frame_ms"]["mean"], 100.0)
        self.assertAlmostEqual(mode["cpu_wait_ratio"], 120.0 / 300.0)
        self.assertAlmostEqual(mode["compute_ratio"], 180.0 / 300.0)
        self.assertAlmostEqual(mode["producer_wait_ratio"], 90.0 / 300.0)
        self.assertEqual(mode["phases"]["h2d_ms"]["total_ms"], 12.0)
        self.assertEqual(mode["gpu_forward_ms"]["count"], 3)
        self.assertEqual(mode["extras"]["peak_allocated_bytes"], 1234)
        self.assertEqual(mode["extras"]["peak_reserved_bytes"], 4321)
        self.assertEqual(mode["extras"]["fragment_count"], 3)
        self.assertEqual(mode["extras"]["dino_calls"], 12)
        self.assertEqual(mode["extras"]["dino_hits"], 9)
        self.assertEqual(mode["extras"]["dino_computations"], 3)
        # ratios only when explicitly allowed (real CUDA); otherwise None with a reason
        reference = {"frames": 500, "wall_seconds": 100.0, "fps": 5.0, "frame_ms": {"p50": 200.0, "p95": 220.0}}
        optimized = {"frames": 500, "wall_seconds": 80.0, "fps": 6.25, "frame_ms": {"p50": 160.0, "p95": 176.0}}
        blocked = B.compare_eval_modes({"reference": reference, "optimized": optimized}, allow_ratios=False)
        self.assertIsNone(blocked["ratios"])
        self.assertIn("no speedup claimed", blocked["reason"])
        allowed = B.compare_eval_modes({"reference": reference, "optimized": optimized}, allow_ratios=True)
        ratios = allowed["ratios"]
        self.assertAlmostEqual(ratios["fps_ratio_optimized_over_reference"], 1.25)
        self.assertAlmostEqual(ratios["wall_speedup_optimized_over_reference"], 1.25)
        self.assertAlmostEqual(ratios["wall_seconds_ratio_optimized_over_reference"], 0.8)
        self.assertAlmostEqual(ratios["p50_ms_ratio_optimized_over_reference"], 0.8)
        self.assertAlmostEqual(ratios["p95_ms_ratio_optimized_over_reference"], 176.0 / 220.0)
        self.assertIn("single run", allowed["reason"])
        missing = B.compare_eval_modes({"reference": reference}, allow_ratios=True)
        self.assertIsNone(missing["ratios"])
        self.assertIn("both reference and optimized", missing["reason"])

    def test_train_comparison_ratios_only_for_real_cuda(self):
        reports = {
            "off": {"timed": {"updates_per_s": 2.0, "frames_per_s": 24.0, "wall_s": 25.0, "gpu_time_ms": 20000.0}},
            "old": {"timed": {"updates_per_s": 1.9, "frames_per_s": 22.8, "wall_s": 26.3, "gpu_time_ms": 20500.0}},
            "new": {"timed": {"updates_per_s": 1.8, "frames_per_s": 21.6, "wall_s": 27.8, "gpu_time_ms": 21000.0}},
        }
        cpu = B.compare_train_modes(reports, allow_ratios=False)
        self.assertIsNone(cpu["ratios"])
        self.assertIn("no_gpu_claim", cpu["reason"])
        real = B.compare_train_modes(reports, allow_ratios=True)
        new = real["ratios"]["new_vs_off"]
        self.assertAlmostEqual(new["updates_per_s_ratio"], 0.9)
        self.assertAlmostEqual(new["updates_per_s_delta_pct"], -10.0)
        self.assertAlmostEqual(new["wall_seconds_ratio"], 27.8 / 25.0)
        self.assertAlmostEqual(new["frames_per_s_ratio"], 0.9)
        self.assertAlmostEqual(new["gpu_time_ms_ratio"], 1.05)
        self.assertAlmostEqual(real["ratios"]["old_vs_off"]["updates_per_s_ratio"], 0.95)
        partial = B.compare_train_modes({"off": reports["off"], "new": reports["new"]}, allow_ratios=True)
        self.assertIn("new_vs_off", partial["ratios"])
        self.assertNotIn("old_vs_off", partial["ratios"])
        self.assertIsNone(B.compare_train_modes({"new": reports["new"]}, allow_ratios=True)["ratios"])


class TrainBenchmarkTests(unittest.TestCase):
    def test_train_dry_run_plan_only_and_no_heavy_imports(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = write_config(tmp)
            out = Path(tmp) / "out"
            args = train_args(tmp, "--dry-run", config=cfg, out=out)
            result, text, err = quiet(B.run_train_benchmark, args)
            code, plan = result
            self.assertEqual(code, 0, err)
            data = json.loads(text)
            self.assertEqual(data["schema"], B.BENCHMARK_SCHEMA + "_plan")
            self.assertTrue(data["dry_run"])
            self.assertFalse(data["launched"])
            self.assertEqual(data["kind"], "train")
            self.assertEqual(data["modes"], ["off", "old", "new"])
            self.assertEqual(data["protocol"]["warmup_updates"], 2)
            self.assertEqual(data["protocol"]["timed_updates"], 3)
            self.assertEqual(data["protocol"]["first_updates"], 1)
            self.assertIn("train.build_benchmark_context", data["driver"]["entry"])
            self.assertIn("no speedup is claimed", " ".join(data["notes"]).lower())
            self.assertFalse(out.exists(), "dry-run must not create the output directory")
            # CLI main path writes the same pure JSON and exits 0
            code, text2, err2 = quiet(B.main, ["train", "--config", str(cfg), "--out", str(out), "--dry-run"])
            self.assertEqual(code, 0, err2)
            self.assertEqual(json.loads(text2)["launched"], False)
            self.assertFalse(out.exists())
            # subprocess: dry-run must not import torch or touch CUDA/data
            probe = ("import runpy, sys; sys.argv=['benchmark','train','--config',sys.argv[1],'--out',sys.argv[2],'--dry-run'];\n"
                     "try:\n runpy.run_module('experiments.alignment.gsrc.benchmark', run_name='__main__')\nexcept SystemExit as e:\n rc=e.code or 0\n"
                     "raise SystemExit(9 if 'torch' in sys.modules else rc)")
            proc = subprocess.run([sys.executable, "-B", "-c", probe, str(cfg), str(out)], cwd=str(FULL_TRAINING),
                                  capture_output=True, text=True, encoding="utf-8", timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
            self.assertFalse(out.exists())

    def test_fake_cpu_update_loop_marks_no_gpu_claim_and_counts_amp_skips(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "train_out"
            args = train_args(tmp, out=out, warmup="2", timed="3", first="1")
            ctx = FakeTrainContext(skip_every=True)
            result, text, err = quiet(B.run_train_benchmark, args, context_factory=lambda **kwargs: ctx)
            code, report = result
            self.assertEqual(code, 0, err)
            self.assertEqual(report["mode"], "measured")
            self.assertEqual(report["evidence_scope"], "cpu_self_test_no_gpu_claim")
            self.assertEqual(report["scope"], "cpu_self_test_no_gpu_claim")
            self.assertFalse(report["formal_benchmark"])
            self.assertEqual(report["device"], "cpu")
            self.assertEqual(set(report["modes"]), {"off", "old", "new"})
            for mode in ("off", "old", "new"):
                item = report["modes"][mode]
                self.assertEqual(item["table"], "update_benchmark")
                self.assertEqual(item["device"], "cpu")
                self.assertEqual(item["evidence_scope"], "cpu_self_test_no_gpu_claim")
                self.assertEqual(item["timed"]["updates"], 3)
                self.assertEqual(item["timed"]["attempts"], 3)  # the single AMP skip lands in the first warm-up window
                self.assertEqual(item["timed"]["skipped"], 0)
                self.assertEqual(item["timed"]["samples"], 12)
                self.assertEqual(item["first_updates"]["attempts"], 2)  # skip + 1 successful update
                self.assertEqual(item["first_updates"]["skipped"], 1)
                self.assertEqual(item["attempts_total"], 6)  # (skip + 2 warmup) + 3 timed
                self.assertEqual(item["skipped_total"], 1)
                self.assertIsNone(item["timed"]["gpu_time_ms"])
                self.assertIsNone(item["timed"]["peak_allocated_bytes"])
            self.assertEqual(report["modes"]["off"]["timed"]["log_bytes"], 0)
            self.assertEqual(report["modes"]["old"]["timed"]["log_bytes"], 32 * 3)
            self.assertEqual(report["modes"]["new"]["timed"]["log_bytes"], 32 * 3)
            self.assertIsNone(report["comparison"]["ratios"], "CPU self-test must not report speedup ratios")
            self.assertIn("no_gpu_claim", report["comparison"]["reason"])
            self.assertEqual(ctx.calls[0], (False, "off"))
            self.assertIn((True, "new"), ctx.calls)
            self.assertIn((True, "old"), ctx.calls)
            # outputs are strict JSON + markdown
            json_path, md_path = out / "benchmark.json", out / "benchmark.md"
            self.assertTrue(json_path.is_file() and md_path.is_file())
            raw = json_path.read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw)
            self.assertNotIn("Infinity", raw)
            loaded = json.loads(raw)
            self.assertEqual(loaded["evidence_scope"], "cpu_self_test_no_gpu_claim")
            md = md_path.read_text(encoding="utf-8")
            self.assertIn("# GSRC benchmark - train", md)
            self.assertIn("no_gpu_claim", md)
            self.assertIn("ratio", md.lower())
            self.assertIn("none:", md)

    def test_train_context_missing_or_unavailable_is_clear_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            args = train_args(tmp, out=out)

            def unavailable(**kwargs):
                raise B.BenchmarkUnavailable("train.build_benchmark_context is not available")
            result, text, err = quiet(B.run_train_benchmark, args, context_factory=unavailable)
            self.assertEqual(result[0], 2)
            self.assertIn("unavailable", err)
            self.assertIn("build_benchmark_context", err)
            self.assertFalse(out.exists())
            # fake train module without the hook -> BenchmarkUnavailable -> exit 2
            fake_train = SimpleNamespace()
            # `from . import train` first consults the parent package attribute.  In a
            # full-suite run test_gsrc_train.py has already imported the real module at
            # collection time, so patch both sys.modules and the package attribute.
            import experiments.alignment.gsrc as gsrc_pkg
            _had_attr = hasattr(gsrc_pkg, "train")
            _old_attr = getattr(gsrc_pkg, "train", None)
            gsrc_pkg.train = fake_train
            try:
                with patch.dict(sys.modules, {"experiments.alignment.gsrc.train": fake_train}):
                    result, text, err = quiet(B.run_train_benchmark, args)
            finally:
                if _had_attr:
                    gsrc_pkg.train = _old_attr
                else:
                    delattr(gsrc_pkg, "train")
            self.assertEqual(result[0], 2)
            self.assertIn("unavailable", err)
            # context that raises at build time -> exit 1 (runtime failure), not silently ignored
            def broken(**kwargs):
                raise RuntimeError("CUDA init failed")
            result, text, err = quiet(B.run_train_benchmark, args, context_factory=broken)
            self.assertEqual(result[0], 1)
            self.assertIn("CUDA init failed", err)

    def test_train_supported_modes_subset_and_errors_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            ctx = FakeTrainContext(supported=("off", "new"), skip_every=False)
            args = train_args(tmp, out=out, warmup="1", timed="2", first="1")
            result, text, err = quiet(B.run_train_benchmark, args, context_factory=lambda **k: ctx)
            code, report = result
            self.assertEqual(code, 0, err)
            self.assertEqual(set(report["modes"]), {"off", "new"})
            self.assertEqual(report["protocol"]["modes_skipped"], ["old"])
            self.assertIsNone(report["comparison"]["ratios"])

    def test_train_cuda_labelled_fake_never_masquerades_as_gpu_evidence(self):
        # UpdateBenchmark refuses device='cuda:0' when CUDA is unavailable; no CPU data may pose as GPU evidence.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            args = train_args(tmp, out=out, warmup="1", timed="2", first="1")
            ctx = FakeTrainContext(device="cuda:0", skip_every=False)
            result, text, err = quiet(B.run_train_benchmark, args, context_factory=lambda **k: ctx)
            code, report = result
            try:
                import torch
                cuda = bool(torch.cuda.is_available())
            except Exception:  # noqa: BLE001
                cuda = False
            if not cuda:
                self.assertEqual(code, 1)
                self.assertIn("no mode completed", err)
                self.assertFalse((out / "benchmark.json").exists())
            else:  # pragma: no cover - real GPU server
                self.assertEqual(code, 0, err)


class EvalBenchmarkTests(unittest.TestCase):
    def _fake_driver(self, *, device="cpu", frames_available=6019, warmup=50, timed=500, base_ref=100.0, base_opt=80.0, dino=True):
        def driver(plan):
            modes = {}
            for name in plan["modes"]:
                base = base_ref if name == "reference" else base_opt
                samples = []
                for index in range(timed):
                    samples.append({"wall_ms": base + (index % 10), "wait_ms": base * 0.4, "compute_ms": base * 0.6,
                                    "data_wait_ms": base * 0.3, "gpu_forward_ms": base * 0.25 if name == "optimized" else None,
                                    "h2d_ms": 4.0 + index % 3})
                mode = {"samples": samples, "peak_allocated_bytes": 1024 * 1024 * (300 if name == "optimized" else 200),
                        "peak_reserved_bytes": 1024 * 1024 * 400, "fragment_count": 27}
                if name == "optimized" and dino:
                    mode["dino"] = {"calls": 42, "hits": 30, "computations": 12}
                modes[name] = mode
            return {"device": device, "fingerprint": {"config_sha256": "cfgsha", "weight_hash": "wh", "frames_evaluated": timed},
                    "frames_available": frames_available, "warmup_frames": warmup, "same_frame_order": True, "modes": modes}
        return driver

    def test_eval_report_records_fresh_dataset_identity_and_excludes_end_to_end_claims(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "eval_out"
            args = eval_args(tmp, out=out, frames="5", warmup_frames="2")
            base_driver = self._fake_driver(device="cpu", timed=5, warmup=2)

            def driver(plan):
                result = base_driver(plan)
                result.update({
                    "fresh_dataset_and_reader_per_mode": True,
                    "same_rng_and_autocast": True,
                    "frame_identity_sha256": "identity-sha",
                    "frame_identity_by_mode": {mode: {"frame_identity_sha256": "identity-sha"} for mode in plan["modes"]},
                })
                return result

            result, _text, err = quiet(B.run_eval_benchmark, args, driver=driver)
            code, report = result
            self.assertEqual(code, 0, err)
            controls = report["controls"]
            self.assertTrue(controls["fresh_dataset_and_reader_per_mode"])
            self.assertEqual(controls["frame_identity_sha256"], "identity-sha")
            self.assertEqual(set(controls["frame_identity_by_mode"]), {"reference", "optimized"})
            notes = " ".join(report["notes"])
            limitations = " ".join(report["limitations"])
            self.assertIn("fresh upstream dataset/reader/transforms", notes)
            self.assertIn("fragment identities are compared", notes)
            self.assertIn("excludes the formal evaluator", limitations)
            self.assertIn("must not be extrapolated to end-to-end", limitations)

    def test_eval_dry_run_plan_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = write_config(tmp)
            out = Path(tmp) / "eval_out"
            args = eval_args(tmp, "--dry-run", config=cfg, out=out, weight=None)
            result, text, err = quiet(B.run_eval_benchmark, args)
            code, plan = result
            self.assertEqual(code, 0, err)
            data = json.loads(text)
            self.assertEqual(data["schema"], B.BENCHMARK_SCHEMA + "_plan")
            self.assertTrue(data["dry_run"])
            self.assertFalse(data["launched"])
            self.assertEqual(data["kind"], "eval")
            self.assertEqual(data["modes"], ["reference", "optimized"])
            self.assertEqual(data["mode_switches"]["reference"], {"eval_io_workers": 0, "eval_prefetch_depth": 0, "dino_cache": False, "device_stats": False})
            self.assertEqual(data["mode_switches"]["optimized"], {"eval_io_workers": 4, "eval_prefetch_depth": 4, "dino_cache": True, "device_stats": True})
            self.assertEqual(data["frames"], {"warmup_requested": 50, "timed_requested": 500, "start": 0, "total_available_expected": 6019})
            self.assertEqual(data["formal_requirements"]["min_timed_frames"], 500)
            self.assertIn("NOT a formal mIoU/TTA evaluation", " ".join(data["notes"]))
            self.assertFalse(out.exists())
            # default weight is not required for dry-run; CLI main exits 0 and prints pure JSON
            code, text2, err2 = quiet(B.main, ["eval", "--config", str(cfg), "--out", str(out), "--dry-run"])
            self.assertEqual(code, 0, err2)
            self.assertEqual(json.loads(text2)["launched"], False)
            self.assertFalse(out.exists())
            # real run without --weight -> exit 2 clear
            code, text3, err3 = quiet(B.main, ["eval", "--config", str(cfg), "--out", str(out)])
            self.assertEqual(code, 2)
            self.assertIn("--weight is required", err3)
            # dry-run via the controller's benchmark delegation
            code, text4, err4 = quiet(Q.main, ["benchmark", "eval", "--config", str(cfg), "--out", str(out), "--dry-run"])
            self.assertEqual(code, 0, err4)
            self.assertEqual(json.loads(text4)["kind"], "eval")
            self.assertFalse(out.exists())

    def test_eval_fake_cpu_driver_marks_no_gpu_claim_and_writes_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "eval_out"
            args = eval_args(tmp, out=out, frames="5", warmup_frames="2")
            driver = self._fake_driver(device="cpu", timed=5, warmup=2)
            seen = {}
            def capture(plan):
                seen["plan"] = plan
                return driver(plan)
            result, text, err = quiet(B.run_eval_benchmark, args, driver=capture)
            code, report = result
            self.assertEqual(code, 0, err)
            self.assertEqual(report["kind"], "eval")
            self.assertEqual(report["mode"], "measured")
            self.assertEqual(report["evidence_scope"], "cpu_or_fake_no_gpu_claim")
            self.assertEqual(report["scope"], "no_gpu_claim")
            self.assertFalse(report["formal_benchmark"])
            self.assertIsNone(report["comparison"]["ratios"])
            self.assertIn("no speedup claimed", report["comparison"]["reason"])
            self.assertEqual(report["frames"]["timed_effective"], 5)
            self.assertEqual(report["frames"]["warmup_effective"], 2)
            self.assertEqual(set(report["modes"]), {"reference", "optimized"})
            self.assertEqual(seen["plan"]["mode_switches"]["optimized"]["dino_cache"], True)
            opt = report["modes"]["optimized"]
            self.assertEqual(opt["frames"], 5)
            # wait_ms = 0.4 * (80 + i%10) constant per frame; wall_ms = 80 + i%10 for i=0..4
            self.assertAlmostEqual(opt["cpu_wait_ratio"], 0.4 * 80.0 / 82.0, places=4)
            self.assertEqual(opt["extras"]["dino_calls"], 42)
            self.assertEqual(opt["extras"]["dino_hits"], 30)
            self.assertEqual(opt["extras"]["dino_computations"], 12)
            self.assertEqual(opt["extras"]["fragment_count"], 27)
            self.assertEqual(report["modes"]["reference"]["gpu_forward_ms"], None)
            self.assertIsNotNone(opt["gpu_forward_ms"])
            self.assertIn("NOT a formal mIoU", " ".join(report["notes"]).lower() if False else " ".join(report["notes"]))
            raw = (out / "benchmark.json").read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw)
            loaded = json.loads(raw)
            self.assertEqual(loaded["evidence_scope"], "cpu_or_fake_no_gpu_claim")
            md = (out / "benchmark.md").read_text(encoding="utf-8")
            self.assertIn("# GSRC benchmark - eval", md)
            self.assertIn("NOT a formal metric", md)
            self.assertIn("no_gpu_claim", md)
            self.assertIn("none:", md)

    def test_eval_fake_cuda_formal_vs_debug_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            # formal: >=500 timed frames, >=50 warm-up, CUDA device, all modes
            out = Path(tmp) / "formal"
            args = eval_args(tmp, out=out, frames="500", warmup_frames="50")
            driver = self._fake_driver(device="cuda:0", timed=500, warmup=50)
            result, text, err = quiet(B.run_eval_benchmark, args, driver=driver)
            code, report = result
            self.assertEqual(code, 0, err)
            self.assertTrue(report["formal_benchmark"])
            self.assertEqual(report["evidence_scope"], "requested_device")
            self.assertEqual(report["scope"], "real_gpu_benchmark_only_not_formal_metric")
            self.assertEqual(report["frames"]["timed_effective"], 500)
            self.assertEqual(report["frames"]["warmup_effective"], 50)
            ref = report["modes"]["reference"]
            opt = report["modes"]["optimized"]
            self.assertEqual(ref["frames"], 500)
            self.assertEqual(opt["frames"], 500)
            # deterministic samples: reference walls 100..109 repeated, optimized 80..89
            ref_total = sum(100.0 + (i % 10) for i in range(500))
            opt_total = sum(80.0 + (i % 10) for i in range(500))
            ratio = report["comparison"]["ratios"]
            self.assertIsNotNone(ratio)
            self.assertAlmostEqual(ref["wall_seconds"], ref_total / 1000.0, places=6)
            self.assertAlmostEqual(opt["wall_seconds"], opt_total / 1000.0, places=6)
            self.assertAlmostEqual(ref["fps"], 500.0 / (ref_total / 1000.0), places=4)
            self.assertAlmostEqual(ratio["fps_ratio_optimized_over_reference"], (500.0 / (opt_total / 1000.0)) / (500.0 / (ref_total / 1000.0)), places=4)
            self.assertAlmostEqual(ratio["wall_speedup_optimized_over_reference"], ref_total / opt_total, places=5)
            self.assertAlmostEqual(ratio["wall_seconds_ratio_optimized_over_reference"], opt_total / ref_total, places=5)
            self.assertEqual(opt["frame_ms"]["p50"], B.percentile([80.0 + (i % 10) for i in range(500)], 50))
            # wait_ms = 40 per frame; wall = 100 + (i % 10), mean offset over 500 frames = 4.5
            self.assertAlmostEqual(ref["cpu_wait_ratio"], 0.4 * 100.0 / 104.5, places=4)
            self.assertEqual(opt["extras"]["dino_computations"], 12)
            self.assertGreater(ratio["fps_ratio_optimized_over_reference"], 1.0)
            loaded = json.loads((out / "benchmark.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["formal_benchmark"], True)
            self.assertIn("real_gpu_benchmark_only_not_formal_metric", loaded["scope"])
            md = (out / "benchmark.md").read_text(encoding="utf-8")
            self.assertIn("fps_ratio_optimized_over_reference", md)
            self.assertIn("NOT a formal metric", md)

            # debug subset: --frames 100 (<500) on CUDA -> not formal, ratios suppressed
            out2 = Path(tmp) / "debug"
            args2 = eval_args(tmp, out=out2, frames="100", warmup_frames="50")
            driver2 = self._fake_driver(device="cuda:0", timed=100, warmup=50)
            result, text, err = quiet(B.run_eval_benchmark, args2, driver=driver2)
            code, report2 = result
            self.assertEqual(code, 0, err)
            self.assertFalse(report2["formal_benchmark"])
            self.assertEqual(report2["evidence_scope"], "requested_device_debug_or_subset")
            self.assertEqual(report2["scope"], "debug_subset_not_formal")
            self.assertIsNone(report2["comparison"]["ratios"])
            self.assertIn("debug-subset", report2["comparison"]["reason"])
            self.assertIn("no speedup claimed", report2["comparison"]["reason"])

            # fewer available frames than requested -> debug subset, not formal
            out3 = Path(tmp) / "few"
            args3 = eval_args(tmp, out=out3, frames="500", warmup_frames="50")
            driver3 = self._fake_driver(device="cuda:0", timed=300, warmup=50, frames_available=350)
            result, text, err = quiet(B.run_eval_benchmark, args3, driver=driver3)
            code, report3 = result
            self.assertEqual(code, 0, err)
            self.assertFalse(report3["formal_benchmark"])
            self.assertEqual(report3["frames"]["available"], 350)
            self.assertEqual(report3["frames"]["timed_effective"], 300)
            self.assertIsNone(report3["comparison"]["ratios"])

    def test_eval_driver_error_and_default_driver_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            args = eval_args(tmp, out=out, frames="5", warmup_frames="2")
            # driver raising BenchmarkUnavailable -> exit 2 clear
            def unavailable(plan):
                raise B.BenchmarkUnavailable("evaluate primitives missing")
            result, text, err = quiet(B.run_eval_benchmark, args, driver=unavailable)
            self.assertEqual(result[0], 2)
            self.assertIn("unavailable", err)
            self.assertFalse(out.exists())
            # driver raising a runtime error -> exit 1
            def broken(plan):
                raise RuntimeError("kaboom")
            result, text, err = quiet(B.run_eval_benchmark, args, driver=broken)
            self.assertEqual(result[0], 1)
            self.assertIn("kaboom", err)
            # driver returning {"error": ...} -> exit 1
            result, text, err = quiet(B.run_eval_benchmark, args, driver=lambda plan: {"error": "driver failed"})
            self.assertEqual(result[0], 1)
            self.assertIn("driver failed", err)
            # default driver on a machine without CUDA fails clearly with exit 2 (no silent CPU fallback)
            try:
                import torch
                cuda = bool(torch.cuda.is_available())
            except Exception:  # noqa: BLE001
                cuda = False
            if not cuda:
                result, text, err = quiet(B.run_eval_benchmark, args)
                self.assertEqual(result[0], 2)
                self.assertIn("unavailable", err)
                self.assertIn("CUDA", err)
                self.assertFalse(out.exists())
            else:  # pragma: no cover - real GPU server: only exercise the plan, never run data here
                with self.assertRaises(B.BenchmarkUnavailable):
                    B._default_eval_driver(B.build_eval_plan(args))

    def test_eval_report_handles_nan_samples_strict_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            args = eval_args(tmp, out=out, frames="5", warmup_frames="2")

            def driver(plan):
                def result(name):
                    return {"samples": [{"wall_ms": 100.0, "wait_ms": 10.0, "compute_ms": 90.0},
                                        {"wall_ms": float("nan"), "wait_ms": float("inf")},
                                        {"wall_ms": 120.0, "wait_ms": 20.0, "compute_ms": 100.0}],
                            "peak_allocated_bytes": float("nan"), "dino": {"calls": 3, "hits": float("nan")}}
                return {"device": "cpu", "frames_available": 10, "warmup_frames": 2, "modes": {name: result(name) for name in plan["modes"]}}
            result, text, err = quiet(B.run_eval_benchmark, args, driver=driver)
            code, report = result
            self.assertEqual(code, 0, err)
            self.assertEqual(report["modes"]["reference"]["frames"], 2)
            self.assertIsNone(report["modes"]["reference"]["extras"].get("peak_allocated_bytes"))
            raw = (out / "benchmark.json").read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw)
            self.assertNotIn("Infinity", raw)
            json.loads(raw)  # strict parse


if __name__ == "__main__":
    unittest.main(verbosity=2)
