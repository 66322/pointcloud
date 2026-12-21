"""V3 短步基准与监控开关一致性工具。

只依赖 torch/numpy 与标准库，不依赖 pointcept；**本地只用微小 CPU 模型自测接口，
不产出也不承诺任何 GPU 数据**。真实 GPU 对照须在授权服务器上用同一份入口运行。

有效更新基准 ``run_update_benchmark`` / ``UpdateBenchmark``
-----------------------------------------------------------
- 默认 ``warmup_updates=10``、``timed_updates=50``、``first_updates=5``，全部按
  **成功 optimizer 更新** 计数：AMP 跳步/失败尝试不消耗名额，直到预热 10 次成功更新后
  才开始计时窗口；计时窗口内跑满 50 次成功更新为止（窗口内的跳步尝试次数单列
  ``skipped``，并计入墙钟与 ``attempts``；上限 ``max_attempts`` 防死循环）。
- ``step(logging: bool) -> dict`` 是调用方的一次训练**尝试**闭包：内部完成取数、前向、
  反向、optimizer/scheduler 更新，返回 ``{"successful": bool, "samples": int,
  "data_wait_s": float, "log_bytes": int}``（后三项可省，默认 0）。基准只传递
  ``logging`` 开关并统计，不碰模型/优化器/数据；``logging=True`` 时由调用方接入
  ``DeviceAccumulator``/``GradientProbe``/诊断落盘并回报本步实际新增日志字节数
  ``log_bytes``，``logging=False`` 时关闭全部新增观测。
- 只在窗口边界同步计墙钟：预热首 ``first_updates`` 次成功更新（计首 5 步额外开销）、
  预热其余更新、计时窗口各为一个子窗口，进入前/结束后各同步一次并读 ``perf_counter``；
  不在每步插入同步或显存查询。CUDA 设备下用窗口边界的 ``torch.cuda.Event`` 读窗口
  GPU 时间，计时窗口开始时 reset peak 并读 ``max_memory_allocated/reserved``；CPU 上
  ``gpu_time_ms``/``peak_allocated_bytes``/``peak_reserved_bytes`` 恒为 ``None``
  （报告里 ``device="cpu"``，不得当作 GPU 证据）。
- 输出报告（全部有限数或 null，可严格 JSON 落盘）::

    {
      "table": "update_benchmark", "version": ..., "device": "cpu", "logging": false,
      "config": {"warmup_updates":10, "timed_updates":50, "first_updates":5, "max_attempts":...},
      "first_updates": {phase} | null,
      "warmup": {phase}, "timed": {phase},
      "attempts_total": int, "skipped_total": int,
      "evidence_scope": "cpu_self_test_no_gpu_claim" | "requested_device",
      "meta": ...
    }

  ``phase = {"updates","attempts","skipped","samples","data_wait_s","wall_s",
  "updates_per_s","frames_per_s","data_wait_fraction","log_bytes","gpu_time_ms",
  "peak_allocated_bytes","peak_reserved_bytes"}``。``updates_per_s = updates/wall_s``
  （有效更新每秒，含窗口内跳步开销）；``frames_per_s = samples/wall_s``（无样本为 null）；
  ``warmup`` 为首段与余段之和，``first_updates`` 单列首 5 步。交替 AB/BA 复测由调用方
  按顺序调用两次并记录（本函数不自行交替）。

监控开关一致性 ``logging_consistency``
--------------------------------------
``run_once(logging: bool) -> {"params": {名字: 张量}, "losses": [float, ...],
"input_fingerprints": [str, ...]}`` 用同一随机种子重建同一个小模型/优化器/固定输入序列，
分别关闭与打开新增监控跑短程（例如 2–3 次成功更新），返回最终参数、逐步损失与输入
指纹。``logging_consistency`` 比较两者：参数 ``allclose``、损失 ``allclose``、输入指纹
列表完全相同；报告 ``consistent`` 与最大绝对差。监控（device 累积、梯度探针、诊断）只
读 detach 值，不应改变更新；若报告不一致，说明监控接线污染了模型/优化器/随机流。
``fingerprint_batch`` 提供固定的输入指纹（键排序 + dtype/shape/字节的 SHA-256）。
"""
from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

try:  # 包内导入
    from .telemetry import TELEMETRY_VERSION, json_safe, write_json
except ImportError:  # 直接把 experiments/v3 加入 sys.path
    from telemetry import TELEMETRY_VERSION, json_safe, write_json

BENCHMARK_VERSION = "v3_update_benchmark_v1"
WARMUP_UPDATES = 10
TIMED_UPDATES = 50
FIRST_UPDATES = 5


def fingerprint_batch(batch):
    """输入指纹：键排序后对 dtype/shape/原始字节做 SHA-256（torch/numpy/标量均可）。"""
    digest = hashlib.sha256()
    if torch.is_tensor(batch) or isinstance(batch, np.ndarray):
        items = [("__value__", batch)]
    elif isinstance(batch, Mapping):
        items = sorted(batch.items(), key=lambda pair: str(pair[0]))
    else:
        raise TypeError(f"fingerprint_batch 需要映射、张量或 ndarray，实际 {type(batch).__name__}")
    for key, value in items:
        digest.update(str(key).encode("utf-8"))
        digest.update(b"\x00")
        if torch.is_tensor(value):
            tensor = value.detach().cpu().contiguous()
            if tensor.dtype == torch.bfloat16:
                array = tensor.view(torch.uint8).numpy()
            else:
                array = tensor.numpy()
        elif isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value)
        else:
            digest.update(repr(value).encode("utf-8"))
            digest.update(b"\x00")
            continue
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(array.shape).encode("utf-8"))
        digest.update(b"\x00")
        digest.update(array.tobytes())
        digest.update(b"\x00")
    return digest.hexdigest()


def _as_tensor_list(params):
    if not isinstance(params, Mapping) or not params:
        raise ValueError("run_once 返回的 params 必须是非空 {名字: 张量} 映射")
    result = {}
    for name, value in params.items():
        if not torch.is_tensor(value):
            value = torch.as_tensor(value)
        result[str(name)] = value.detach().cpu().reshape(-1).to(torch.float64)
    return result


def _max_abs_diff(left, right):
    if left.numel() == 0:
        return 0.0
    difference = (left - right).abs()
    if not bool(torch.isfinite(difference).all()):
        return float("inf")
    return float(difference.max().item())


def logging_consistency(run_once, *, atol=1e-7, rtol=1e-6):
    """比较监控关闭/打开两次同种子短程运行的参数、损失与输入指纹。见模块说明。"""
    if not callable(run_once):
        raise TypeError("run_once 必须可调用：run_once(logging: bool) -> dict")
    off = run_once(False)
    on = run_once(True)
    for label, outcome in (("logging=False", off), ("logging=True", on)):
        if not isinstance(outcome, Mapping):
            raise TypeError(f"{label} 的 run_once 必须返回映射，实际 {type(outcome).__name__}")
        for key in ("params", "losses", "input_fingerprints"):
            if key not in outcome:
                raise ValueError(f"{label} 的 run_once 返回缺少 {key!r}")
    params_off = _as_tensor_list(off["params"])
    params_on = _as_tensor_list(on["params"])
    if set(params_off) != set(params_on):
        raise ValueError(f"两次运行的参数名集合不一致：{sorted(set(params_off) ^ set(params_on))}")
    max_param_diff = 0.0
    params_allclose = True
    params_bitwise_equal = True
    for name in params_off:
        left, right = params_off[name], params_on[name]
        if left.shape != right.shape:
            raise ValueError(f"参数 {name} 形状不一致：{tuple(left.shape)} vs {tuple(right.shape)}")
        max_param_diff = max(max_param_diff, _max_abs_diff(left, right))
        params_bitwise_equal = params_bitwise_equal and bool(torch.equal(left, right))
        params_allclose = params_allclose and bool(torch.allclose(left, right, atol=atol, rtol=rtol, equal_nan=False))
    losses_off = [float(value) for value in off["losses"]]
    losses_on = [float(value) for value in on["losses"]]
    if len(losses_off) != len(losses_on):
        raise ValueError(f"两次运行的损失条数不一致：{len(losses_off)} vs {len(losses_on)}")
    if losses_off:
        array_off = np.asarray(losses_off, dtype=np.float64)
        array_on = np.asarray(losses_on, dtype=np.float64)
        finite = np.isfinite(array_off) & np.isfinite(array_on)
        losses_allclose = bool(np.all(finite) and np.allclose(array_on, array_off, atol=atol, rtol=rtol))
        losses_max_abs_diff = float(np.max(np.abs(array_on - array_off))) if finite.all() else float("inf")
    else:
        losses_allclose = True
        losses_max_abs_diff = 0.0
    fingerprints_off = [str(item) for item in off["input_fingerprints"]]
    fingerprints_on = [str(item) for item in on["input_fingerprints"]]
    fingerprints_equal = fingerprints_off == fingerprints_on
    consistent = bool(params_allclose and losses_allclose and fingerprints_equal)
    return {
        "table": "logging_consistency", "version": BENCHMARK_VERSION,
        "consistent": consistent,
        "params_allclose": bool(params_allclose),
        "params_bitwise_equal": bool(params_bitwise_equal),
        "params_max_abs_diff": max_param_diff,
        "losses_allclose": bool(losses_allclose),
        "losses_max_abs_diff": losses_max_abs_diff,
        "losses_count": len(losses_off),
        "input_fingerprints_equal": bool(fingerprints_equal),
        "input_fingerprints_count": len(fingerprints_off),
        "atol": float(atol), "rtol": float(rtol),
    }


class UpdateBenchmark:
    """10 次预热 + 50 次计时有效更新的基准。``run(step, ...)`` 返回报告字典。"""

    def __init__(self, *, warmup_updates=WARMUP_UPDATES, timed_updates=TIMED_UPDATES,
                 first_updates=FIRST_UPDATES, max_attempts=None):
        for name, value in (("warmup_updates", warmup_updates), ("timed_updates", timed_updates),
                            ("first_updates", first_updates)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} 必须是整数，实际 {value!r}")
        warmup_updates, timed_updates, first_updates = int(warmup_updates), int(timed_updates), int(first_updates)
        if warmup_updates < 0:
            raise ValueError("warmup_updates 不能为负")
        if timed_updates < 1:
            raise ValueError("timed_updates 必须 >= 1")
        if first_updates < 0:
            raise ValueError("first_updates 不能为负")
        if max_attempts is None:
            max_attempts = (warmup_updates + timed_updates) * 20 + 100
        elif isinstance(max_attempts, (bool, np.bool_)) or not isinstance(max_attempts, (int, np.integer)):
            raise TypeError("max_attempts 必须是整数或 None")
        max_attempts = int(max_attempts)
        if max_attempts < warmup_updates + timed_updates:
            raise ValueError("max_attempts 不能小于 warmup_updates + timed_updates")
        self.warmup_updates = warmup_updates
        self.timed_updates = timed_updates
        self.first_updates = first_updates
        self.max_attempts = max_attempts

    @staticmethod
    def _validate_outcome(outcome, attempt):
        if not isinstance(outcome, Mapping):
            raise TypeError(f"step 第 {attempt} 次尝试必须返回映射，实际 {type(outcome).__name__}")
        if "successful" not in outcome:
            raise ValueError(f"step 第 {attempt} 次尝试的返回必须含 bool 'successful'")
        if not isinstance(outcome["successful"], (bool, np.bool_)):
            raise TypeError(f"step 第 {attempt} 次尝试的 successful 必须是 bool，"
                            f"实际 {type(outcome['successful']).__name__}")
        successful = bool(outcome["successful"])
        samples = outcome.get("samples", 0)
        if isinstance(samples, (bool, np.bool_)) or not isinstance(samples, (int, np.integer)) or samples < 0:
            raise ValueError(f"step 第 {attempt} 次尝试的 samples 必须是非负整数，实际 {samples!r}")
        data_wait = outcome.get("data_wait_s", 0.0)
        data_wait = float(data_wait)
        if not math.isfinite(data_wait) or data_wait < 0:
            raise ValueError(f"step 第 {attempt} 次尝试的 data_wait_s 必须是非负有限数，实际 {data_wait!r}")
        log_bytes = outcome.get("log_bytes", 0)
        if isinstance(log_bytes, (bool, np.bool_)) or not isinstance(log_bytes, (int, np.integer)) or log_bytes < 0:
            raise ValueError(f"step 第 {attempt} 次尝试的 log_bytes 必须是非负整数，实际 {log_bytes!r}")
        return successful, int(samples), data_wait, int(log_bytes)

    def _run_window(self, step, *, target_updates, logging, use_cuda, measure_peak):
        updates = attempts = skipped = samples = log_bytes = 0
        data_wait = 0.0
        reset_peak = measure_peak and use_cuda
        if reset_peak:
            torch.cuda.reset_peak_memory_stats()
        synchronize = torch.cuda.synchronize if use_cuda else (lambda: None)
        event_start = torch.cuda.Event(enable_timing=True) if use_cuda else None
        event_end = torch.cuda.Event(enable_timing=True) if use_cuda else None
        synchronize()
        wall_start = time.perf_counter()
        if event_start is not None:
            event_start.record()
        while updates < target_updates:
            if self._total_attempts >= self.max_attempts:
                raise RuntimeError(
                    f"达到 max_attempts={self.max_attempts} 仍未完成窗口目标 {target_updates} 次成功更新"
                    f"（已完成 updates={updates}, skipped={skipped}）；检查 AMP 跳步或上限设置")
            self._total_attempts += 1
            outcome = step(bool(logging))
            successful, step_samples, step_wait, step_bytes = self._validate_outcome(outcome, self._total_attempts)
            attempts += 1
            samples += step_samples
            data_wait += step_wait
            log_bytes += step_bytes
            if successful:
                updates += 1
            else:
                skipped += 1
        if event_end is not None:
            event_end.record()
        synchronize()
        wall_s = time.perf_counter() - wall_start
        gpu_time_ms = None
        if event_start is not None:
            gpu_time_ms = float(event_start.elapsed_time(event_end))
        peak_allocated = peak_reserved = None
        if measure_peak and use_cuda:
            peak_allocated = int(torch.cuda.max_memory_allocated())
            peak_reserved = int(torch.cuda.max_memory_reserved())
        return {
            "updates": int(updates), "attempts": int(attempts), "skipped": int(skipped),
            "samples": int(samples), "data_wait_s": float(data_wait), "wall_s": float(wall_s),
            "updates_per_s": (float(updates / wall_s) if (wall_s > 0 and updates > 0) else None),
            "frames_per_s": (float(samples / wall_s) if (wall_s > 0 and samples > 0) else None),
            "data_wait_fraction": (float(data_wait / wall_s) if wall_s > 0 else None),
            "log_bytes": int(log_bytes), "gpu_time_ms": gpu_time_ms,
            "peak_allocated_bytes": peak_allocated, "peak_reserved_bytes": peak_reserved,
        }

    @staticmethod
    def _combine(phases, *, peak=None):
        phases = [phase for phase in phases if phase is not None]
        updates = sum(p["updates"] for p in phases)
        attempts = sum(p["attempts"] for p in phases)
        skipped = sum(p["skipped"] for p in phases)
        samples = sum(p["samples"] for p in phases)
        data_wait = sum(p["data_wait_s"] for p in phases)
        wall = sum(p["wall_s"] for p in phases)
        log_bytes = sum(p["log_bytes"] for p in phases)
        gpu_values = [p["gpu_time_ms"] for p in phases if p["gpu_time_ms"] is not None]
        gpu_time = float(sum(gpu_values)) if gpu_values and len(gpu_values) == len(phases) and phases else None
        return {
            "updates": int(updates), "attempts": int(attempts), "skipped": int(skipped),
            "samples": int(samples), "data_wait_s": float(data_wait), "wall_s": float(wall),
            "updates_per_s": (float(updates / wall) if (wall > 0 and updates > 0) else None),
            "frames_per_s": (float(samples / wall) if (wall > 0 and samples > 0) else None),
            "data_wait_fraction": (float(data_wait / wall) if wall > 0 else None),
            "log_bytes": int(log_bytes), "gpu_time_ms": gpu_time,
            "peak_allocated_bytes": None if peak is None else int(peak[0]),
            "peak_reserved_bytes": None if peak is None else int(peak[1]),
        }

    def run(self, step, *, logging=False, device="cpu", report_path=None, meta=None):
        """运行基准。``device`` 只接受 ``"cpu"`` 或 CUDA 设备串；CUDA 不可用时明确报错。"""
        if not callable(step):
            raise TypeError("step 必须可调用：step(logging: bool) -> dict")
        if not isinstance(logging, (bool, np.bool_)):
            raise TypeError("logging 必须是 bool")
        logging = bool(logging)
        device = str(device)
        use_cuda = device.startswith("cuda")
        if use_cuda and not torch.cuda.is_available():
            raise RuntimeError(f"请求 device={device!r} 但当前无可用 CUDA；拒绝用 CPU 数据冒充 GPU 基准")
        self._total_attempts = 0
        first_target = min(self.first_updates, self.warmup_updates)
        first_phase = None
        if first_target > 0:
            first_phase = self._run_window(step, target_updates=first_target, logging=logging,
                                           use_cuda=use_cuda, measure_peak=False)
        tail_target = self.warmup_updates - first_target
        tail_phase = None
        if tail_target > 0:
            tail_phase = self._run_window(step, target_updates=tail_target, logging=logging,
                                          use_cuda=use_cuda, measure_peak=False)
        timed_phase = self._run_window(step, target_updates=self.timed_updates, logging=logging,
                                       use_cuda=use_cuda, measure_peak=True)
        warmup_phase = self._combine([first_phase, tail_phase])
        warmup_phase["updates"] = int(self.warmup_updates)
        report = {
            "table": "update_benchmark", "version": BENCHMARK_VERSION,
            "telemetry_version": TELEMETRY_VERSION,
            "device": device, "logging": logging,
            "config": {"warmup_updates": int(self.warmup_updates),
                       "timed_updates": int(self.timed_updates),
                       "first_updates": int(self.first_updates),
                       "max_attempts": int(self.max_attempts)},
            "first_updates": first_phase,
            "warmup": warmup_phase, "timed": timed_phase,
            "attempts_total": int(self._total_attempts),
            "skipped_total": int(warmup_phase["skipped"] + timed_phase["skipped"]),
            "evidence_scope": "requested_device" if use_cuda else "cpu_self_test_no_gpu_claim",
            "meta": None if meta is None else json_safe(meta),
        }
        if report_path is not None:
            write_json(Path(report_path), report)
        return report


def run_update_benchmark(step, *, warmup_updates=WARMUP_UPDATES, timed_updates=TIMED_UPDATES,
                         first_updates=FIRST_UPDATES, max_attempts=None, logging=False,
                         device="cpu", report_path=None, meta=None):
    """便捷入口：等价于 ``UpdateBenchmark(...).run(step, ...)``。"""
    return UpdateBenchmark(warmup_updates=warmup_updates, timed_updates=timed_updates,
                           first_updates=first_updates, max_attempts=max_attempts).run(
        step, logging=logging, device=device, report_path=report_path, meta=meta)


#: ``Benchmark`` 别名，供 root 以统一入口引用。
Benchmark = UpdateBenchmark
