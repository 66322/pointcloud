"""Opt-in, bounded measurements for the real training and TTA loops."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
import math
import os
from time import perf_counter
from unittest.mock import patch

from .common import timestamp, write_json


MODES = ("throughput", "modules", "torch", "nsys")
TRACE_BYTES = 128 * 1024 ** 2
OFF = nullcontext()


def distribution(values):
    values = sorted(values)
    if not values:
        return None

    def percentile(q):
        index = q * (len(values) - 1)
        lo, hi = math.floor(index), math.ceil(index)
        return values[lo] + (index - lo) * (values[hi] - values[lo])

    return {"count": len(values), "sum": sum(values), "mean": sum(values) / len(values),
            "p50": percentile(.50), "p95": percentile(.95), "max": values[-1]}


def add_arguments(parser):
    parser.add_argument("--performance-mode", choices=MODES)
    parser.add_argument("--performance-warmup", type=int, default=40)
    parser.add_argument("--performance-steps", type=int)
    parser.add_argument("--performance-record-shapes", action="store_true")


def validate_window(mode, warmup, steps, shapes=False):
    if mode is None:
        if steps is not None or shapes or warmup != 40:
            raise ValueError("Performance window options require an explicit mode")
        return None
    lower, upper = (120, 200) if mode == "throughput" else (5, 20)
    steps = lower if steps is None else steps
    if warmup < 20 or warmup % 20 or not lower <= steps <= upper:
        raise ValueError(f"Use warmup in multiples of 20 (minimum 20) and {lower}–{upper} measured units")
    if shapes and mode != "torch":
        raise ValueError("Shape recording requires PyTorch Profiler mode")
    return steps


def point_count(value):
    if isinstance(value, dict):
        value = value.get("coord")
    elif hasattr(value, "indices") and not hasattr(value, "layout"):
        value = value.indices
    shape = getattr(value, "shape", ())
    return shape[0] if shape else None


def set_visible_gpu(gpu, mode):
    uuid = os.environ.get("DITR_DIAGNOSTIC_GPU_UUID") if mode else None
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid or gpu


class PerformanceWindow:
    def __init__(self, torch, mode, warmup, steps, output, shapes=False):
        self.torch, self.mode = torch, mode
        self.warmup, self.steps, self.output = warmup, steps, output
        self.shapes = shapes
        self.active = False
        self.stack, self.spans, self.rows = [], [], []
        self.cpu_samples = defaultdict(list)
        self.peak_allocated = self.peak_reserved = 0
        self.capture = ExitStack()

    def close(self):
        self.active = False
        self.capture.close()

    def begin(self, index):
        if self.mode is None:
            return
        if index == self.warmup:
            cuda = self.torch.cuda
            cuda.synchronize()
            cuda.reset_peak_memory_stats()
            if self.mode == "torch":
                profiler = self.torch.profiler
                self.profiler = self.capture.enter_context(profiler.profile(
                    activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
                    record_shapes=self.shapes))
            elif self.mode == "nsys":
                cuda.profiler.start()
                self.capture.callback(cuda.profiler.stop)
            self.active = True
            self.started_at = timestamp()
            self.started = perf_counter()
        if self.active:
            self.step_started = perf_counter()

    def end(self, **counts):
        if not self.active:
            return
        self.rows.append({"host_wall_ms": (perf_counter() - self.step_started) * 1000, **counts})
        if len(self.rows) == self.steps:
            tail_started = perf_counter()
            with self.scope("window_tail_sync", cuda=False):
                self.torch.cuda.synchronize()
            self.tail_sync_ms = (perf_counter() - tail_started) * 1000
            self.wall_seconds = perf_counter() - self.started
            self.ended_at = timestamp()
            self.peak_allocated = max(self.peak_allocated, self.torch.cuda.max_memory_allocated())
            self.peak_reserved = max(self.peak_reserved, self.torch.cuda.max_memory_reserved())
            self.close()

    def scope(self, name, *, cuda=True, points=None, images=None):
        if not self.active or self.mode == "throughput":
            return OFF
        if self.mode == "torch":
            return self.torch.profiler.record_function(name)
        if self.mode == "nsys":
            return self.torch.cuda.nvtx.range(name)
        return self._module_scope(name, cuda, points, images)

    def _memory_boundary(self):
        cuda = self.torch.cuda
        peak = cuda.max_memory_allocated()
        self.peak_allocated = max(self.peak_allocated, peak)
        self.peak_reserved = max(self.peak_reserved, cuda.max_memory_reserved())
        for span in self.stack:
            span.peak = max(span.peak, peak)
        cuda.reset_peak_memory_stats()

    @contextmanager
    def _module_scope(self, name, on_cuda, points, images):
        from types import SimpleNamespace

        cuda = self.torch.cuda
        self._memory_boundary()
        stream = cuda.current_stream() if on_cuda else None
        event = cuda.Event(enable_timing=True) if on_cuda else None
        if event is not None:
            event.record(stream)
        span = SimpleNamespace(name=name, step=len(self.rows) + self.warmup + 1, points=points,
                               images=images, stream=stream, begin=event, end=None,
                               peak=cuda.memory_allocated(), children=[])
        if self.stack:
            self.stack[-1].children.append(span)
        self.stack.append(span)
        start = perf_counter()
        try:
            yield
        finally:
            span.host_ms = (perf_counter() - start) * 1000
            if event is not None:
                span.end = cuda.Event(enable_timing=True)
                span.end.record(stream)
            self._memory_boundary()
            self.stack.pop()
            self.spans.append(span)

    def cpu_samples_for_step(self, samples):
        if self.active and self.mode == "modules":
            for name, milliseconds in samples:
                self.cpu_samples[name].append(milliseconds)

    def _modules(self):
        values = defaultdict(lambda: defaultdict(list))
        by_step = defaultdict(lambda: defaultdict(float))
        points_by_step = defaultdict(lambda: defaultdict(int))

        def child_stream_intervals(span, stream):
            for child in span.children:
                if child.stream is not None and child.stream == stream:
                    yield child.cuda_ms
                else:
                    yield from child_stream_intervals(child, stream)

        # Children exit before parents. Subtract only immediate host ranges and
        # the nearest same-stream CUDA ranges in each branch.
        for span in self.spans:
            span.cuda_ms = span.begin.elapsed_time(span.end) if span.begin is not None else None
            group = values[span.name]
            group["host_inclusive_ms"].append(span.host_ms)
            group["host_exclusive_ms"].append(max(0., span.host_ms - sum(c.host_ms for c in span.children)))
            group["inclusive_peak_allocated_bytes"].append(span.peak)
            if span.cuda_ms is not None:
                group["stream_inclusive_ms"].append(span.cuda_ms)
                group["stream_exclusive_ms"].append(max(0., span.cuda_ms - sum(
                    child_stream_intervals(span, span.stream))))
                by_step[span.step][span.name] += span.cuda_ms
            for field in ("points", "images"):
                value = getattr(span, field)
                if value is not None:
                    group[f"input_{field}"].append(value)
                    if field == "points":
                        points_by_step[span.step][span.name] += value
        for ordinal, row in enumerate(self.rows, self.warmup + 1):
            row["unit_index"] = ordinal
            row["module_stream_inclusive_ms"] = dict(by_step[ordinal])
            row["module_input_points"] = dict(points_by_step[ordinal])
        return {name: {field: distribution(samples) for field, samples in group.items()}
                for name, group in values.items()}

    def _torch_profile(self):
        trace = self.output / "trace.json"
        error = None
        size = None
        try:
            self.profiler.export_chrome_trace(str(trace))
            size = trace.stat().st_size
        except (OSError, RuntimeError) as exc:
            error = str(exc)
        retained = size is not None and 0 < size < TRACE_BYTES
        if not retained:
            trace.unlink(missing_ok=True)
        averages = self.profiler.key_averages(group_by_input_shape=self.shapes)
        ops = [{"operator": row.key, "count": row.count, "input_shapes": row.input_shapes,
                "self_cpu_us": row.self_cpu_time_total, "self_device_us": row.self_device_time_total}
               for row in averages]
        focus = ("item", "localscalar", "synchroniz", "sort", "unique", "scatter", "gather", "indice",
                 "spconv", "flash", "gemm", "matmul", "aten::mm", "aten::bmm", "aten::to", "copy_")
        return {"trace_retained": retained, "export_bytes": size, "limit_bytes": TRACE_BYTES, "export_error": error,
                "top_self_cpu": sorted(ops, key=lambda row: row["self_cpu_us"], reverse=True)[:30],
                "top_self_device": sorted(ops, key=lambda row: row["self_device_us"], reverse=True)[:30],
                "focused_ops": [row for row in sorted(ops, key=lambda row: row["self_cpu_us"], reverse=True)
                                if any(key in row["operator"].lower() for key in focus)][:100]}

    def receipt(self):
        if self.active or len(self.rows) != self.steps:
            raise RuntimeError("Performance window did not finish")
        counts = {key: sum(row.get(key, 0) for row in self.rows)
                  for key in ("frames", "model_points", "raw_points", "fragments", "updates", "amp_skips",
                              "decoded_cache_hits", "decoded_cache_requests")
                  if key in self.rows[0]}
        result = {"mode": self.mode, "warmup": self.warmup, "units": len(self.rows),
                  "window_started_at": self.started_at, "window_ended_at": self.ended_at,
                  "wall_seconds": self.wall_seconds, "seconds_per_unit": self.wall_seconds / len(self.rows),
                  "host_wall_ms": distribution(row["host_wall_ms"] for row in self.rows),
                  "blocking_data_wait_ms": distribution(row["blocking_data_wait_ms"] for row in self.rows),
                  "periodic_cuda_sync_ms": distribution(row["periodic_cuda_sync_ms"] for row in self.rows
                                                       if row.get("periodic_cuda_sync_ms") is not None),
                  "benchmark_exit_log_sync_ms": distribution(row["benchmark_exit_log_sync_ms"] for row in self.rows
                                                            if row.get("benchmark_exit_log_sync_ms") is not None),
                  "window_tail_sync_ms": self.tail_sync_ms,
                  "counts": counts, "frames_per_second": counts["frames"] / self.wall_seconds,
                  "model_points_per_second": counts["model_points"] / self.wall_seconds,
                  "peak_allocated_bytes": self.peak_allocated, "peak_reserved_bytes": self.peak_reserved,
                  "rows": self.rows}
        if self.mode == "modules":
            result["modules"] = self._modules()
            result["worker_cpu_wall_ms"] = {name: distribution(vals) for name, vals in self.cpu_samples.items()}
        elif self.mode == "torch":
            result["torch_profiler"] = self._torch_profile()
        return result

    def install(self, stack, model, image_api, *, training=False, optimizer=None):
        if self.mode not in {"modules", "torch", "nsys"}:
            return
        from .training_setup import forward_phase_modules

        def wrap(owner, attribute, label, count=lambda _args: None):
            original = getattr(owner, attribute)

            @wraps(original)
            def timed(*args, **kwargs):
                with self.scope(label, points=count(args) if self.active and self.mode == "modules" else None):
                    return original(*args, **kwargs)

            stack.enter_context(patch.object(owner, attribute, timed))

        for name, layer in forward_phase_modules(model, detailed=True).items():
            # Wrap the actual forward, including instance-bound Gate overrides.
            if isinstance(layer, self.torch.nn.Module):
                original = layer.forward

                def instrument(original, name):
                    @wraps(original)
                    def timed(*args, **kwargs):
                        value = args[0] if args and self.active and self.mode == "modules" else None
                        points = point_count(value) if name != "image_encoder" else None
                        images = point_count(value) if name == "image_encoder" else None
                        with self.scope(name, points=points, images=images):
                            return original(*args, **kwargs)
                    return timed

                stack.enter_context(patch.object(layer, "forward", instrument(original, name)))
        wrap(image_api.Point, "serialization", "point_serialization", lambda args: point_count(args[0]))
        wrap(image_api.Point, "sparsify", "point_sparsify", lambda args: point_count(args[0]))
        if training:
            from .training_models import AssignmentPolicy

            wrap(AssignmentPolicy, "__call__", "cross_modal_assignment", lambda args: point_count(args[1]))
        else:
            wrap(image_api, "get_image_feat", "image_extraction_with_cache")
            wrap(image_api, "assign_image_feat", "cross_modal_assignment", lambda args: point_count(args[0]))
        if hasattr(model, "criteria"):
            wrap(type(model.criteria), "__call__", "loss", lambda args: point_count(args[1]))
        if optimizer is not None:
            wrap(optimizer, "step", "optimizer_step")

    def save(self, **details):
        write_json(self.output / "performance.json", {**self.receipt(), **details})
