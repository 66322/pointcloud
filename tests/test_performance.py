from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pointcloud_lab.common import read_json, write_json
from pointcloud_lab.performance import PerformanceWindow, validate_window
from pointcloud_lab.throughput import profiler_command, run_diagnostic, source_audit


class FakeCuda:
    def __init__(self):
        self.clock = self.allocated = self.peak = self.syncs = 0
        self.profiler = Mock()
        self.nvtx = SimpleNamespace(range=lambda _label: nullcontext())

    def synchronize(self):
        self.syncs += 1

    def current_stream(self):
        return 1

    def Event(self, *, enable_timing):
        event = SimpleNamespace()
        event.record = lambda _stream: setattr(event, "mark", self.clock)
        event.elapsed_time = lambda end: end.mark - event.mark
        return event

    def reset_peak_memory_stats(self):
        self.peak = self.allocated

    def memory_allocated(self):
        return self.allocated

    def max_memory_allocated(self):
        return self.peak

    def max_memory_reserved(self):
        return self.peak + 16

    def advance(self, milliseconds, allocation):
        self.clock += milliseconds
        self.allocated = allocation
        self.peak = max(self.peak, allocation)


class PerformanceTests(unittest.TestCase):
    def test_nested_events_count_only_their_direct_children_and_keep_memory_peak(self):
        cuda = FakeCuda()
        window = PerformanceWindow(SimpleNamespace(cuda=cuda), "modules", 40, 2, Path("."))
        window.begin(39)
        self.assertFalse(window.active)
        for step in (40, 41):
            window.begin(step)
            with window.scope("parent", points=8):
                cuda.advance(3, 10)
                with window.scope("cpu_child", cuda=False):
                    with window.scope("grandchild", points=4):
                        cuda.advance(5, 40)
                cuda.advance(2, 1)
            window.end(frames=6, model_points=8, updates=1, amp_skips=0, blocking_data_wait_ms=.4)
        report = window.receipt()
        self.assertEqual(cuda.syncs, 2)
        self.assertEqual(report["counts"]["model_points"], 16)
        self.assertEqual(report["peak_allocated_bytes"], 40)
        self.assertEqual(report["peak_reserved_bytes"], 56)
        parent = report["modules"]["parent"]
        self.assertEqual(parent["stream_inclusive_ms"]["p95"], 10)
        self.assertEqual(parent["stream_exclusive_ms"]["sum"], 10)
        self.assertEqual(parent["inclusive_peak_allocated_bytes"]["max"], 40)
        self.assertEqual(parent["input_points"]["count"], 2)
        self.assertNotIn("stream_inclusive_ms", report["modules"]["cpu_child"])

    def test_nsys_start_stop_are_post_warmup_and_cleanup_is_idempotent(self):
        cuda = FakeCuda()
        window = PerformanceWindow(SimpleNamespace(cuda=cuda), "nsys", 40, 1, Path("."))
        window.begin(39)
        cuda.profiler.start.assert_not_called()
        window.begin(40)
        with window.scope("forward"):
            pass
        window.end(frames=1, model_points=7, blocking_data_wait_ms=0)
        window.close()
        cuda.profiler.start.assert_called_once_with()
        cuda.profiler.stop.assert_called_once_with()
        args = profiler_command("nsys", ["python", "-m", "pointcloud_lab.train"], Path("report"))
        self.assertIn("--capture-range=cudaProfilerApi", args)
        self.assertIn("--sample=none", args)
        self.assertIn("--cpuctxsw=none", args)
        self.assertEqual(args[-3:], ["python", "-m", "pointcloud_lab.train"])

    def test_active_queue_fails_before_gpu_queries_or_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            run, output = root / "frozen", root / "diagnostic"
            run.mkdir()
            write_json(run / "queue.json", {"jobs": [{"status": "running"}]})
            write_json(run / "status.json", {"status": "running"})
            args = SimpleNamespace(warmup_steps=40, steps=120, eval_tokens=None)
            with patch("pointcloud_lab.throughput.campaign.validate_server_output"), patch(
                    "pointcloud_lab.throughput.source_audit",
                    return_value={"checkout_git": {"sha": "known", "dirty": ""}}), patch(
                    "pointcloud_lab.throughput.campaign.project_gpu_lock", return_value=nullcontext()), patch(
                    "pointcloud_lab.throughput.campaign.gpu_idle") as gpu, patch(
                    "pointcloud_lab.throughput.collect_trial") as launch:
                with self.assertRaisesRegex(RuntimeError, "must be terminal"):
                    run_diagnostic(args, run, output)
                gpu.assert_not_called()
                launch.assert_not_called()
            self.assertFalse(output.exists())
            self.assertEqual(read_json(run / "status.json")["status"], "running")

    def test_audit_compares_package_without_copying_or_rewriting(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            frozen = root / "frozen/code/pointcloud_lab"
            checkout = root / "checkout/pointcloud_lab"
            for path in (frozen, checkout):
                path.mkdir(parents=True)
                (path / "train.py").write_text("same", encoding="utf-8")
            (frozen / "adapter.py").write_text("old", encoding="utf-8")
            (checkout / "adapter.py").write_text("new", encoding="utf-8")
            (checkout / "performance.py").touch()
            result = source_audit(root / "frozen", root / "checkout")
            self.assertEqual(list(result["changed"]), ["pointcloud_lab/adapter.py"])
            self.assertEqual(result["checkout_only"], ["pointcloud_lab/performance.py"])
            self.assertFalse((frozen / "performance.py").exists())

    def test_capture_lengths_and_shape_toggle(self):
        self.assertEqual(validate_window("throughput", 40, None), 120)
        self.assertEqual(validate_window("torch", 40, None), 5)
        for mode, steps in (("throughput", 20), ("modules", 120), ("nsys", 21)):
            with self.assertRaises(ValueError):
                validate_window(mode, 40, steps)
        with self.assertRaises(ValueError):
            validate_window("modules", 40, 5, True)

    def test_streaming_tta_measures_only_registered_post_warmup_frames(self):
        import torch
        from pointcloud_lab.calibration import measure_tta

        with TemporaryDirectory() as directory:
            window = PerformanceWindow(SimpleNamespace(cuda=FakeCuda()), "throughput", 1, 2, Path(directory))
            tester = SimpleNamespace(cfg=SimpleNamespace(data=SimpleNamespace(num_classes=2)),
                                     test_loader=[None] * 3)
            tokens = ["warm", "first", "second"]

            def stream(_tester, *, performance):
                for ordinal, token in enumerate(tokens):
                    performance.eval_model_points = 7 + ordinal
                    performance.eval_fragments = 3
                    performance.eval_wait_ms = .1
                    label = 0 if ordinal else 1
                    yield ordinal, token, torch.tensor([[.9, .1]]), [label]

            with patch("pointcloud_lab.calibration.original_point_scores", side_effect=stream):
                result = measure_tta(tester, tokens, window, None)
            self.assertEqual(result["confusion"], [[2, 0], [0, 0]])
            self.assertEqual(read_json(Path(directory) / "performance.json")["counts"],
                             {"frames": 2, "model_points": 17, "raw_points": 2, "fragments": 6})

    def test_torch_profiler_exports_bounded_cpu_trace_and_summary(self):
        import warnings
        import torch

        with TemporaryDirectory() as directory, warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="CUDA is not available.*")
            window = PerformanceWindow(SimpleNamespace(cuda=FakeCuda(), profiler=torch.profiler),
                                       "torch", 0, 1, Path(directory), shapes=True)
            try:
                window.begin(0)
                with window.scope("toy_forward"):
                    torch.eye(3).sum().item()
                window.end(frames=1, model_points=1, blocking_data_wait_ms=0)
                trace = window.receipt()["torch_profiler"]
            finally:
                window.close()
            self.assertTrue(trace["trace_retained"])
            self.assertIn("aten::item", {row["operator"] for row in trace["focused_ops"]})
            with patch("pointcloud_lab.performance.TRACE_BYTES", 1):
                # A finished profiler can only export once, so use a mocked larger export.
                window.profiler = SimpleNamespace(
                    export_chrome_trace=lambda name: Path(name).write_text("too large", encoding="utf8"),
                    key_averages=lambda **_kwargs: [],
                )
                self.assertFalse(window.receipt()["torch_profiler"]["trace_retained"])
                self.assertFalse((Path(directory) / "trace.json").exists())

    def test_cpu_update_equivalence_with_injected_amp_overflow(self):
        import torch

        class Point(dict):
            def serialization(self):
                return self

            def sparsify(self):
                return self

        class Criteria:
            def __call__(self, value, label):
                return (value - label).square().mean()

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = torch.nn.Module()
                self.backbone.img_enc = torch.nn.Linear(2, 2)
                self.backbone.embedding = torch.nn.Linear(2, 1)
                self.criteria = Criteria()

            def forward(self, x):
                return self.backbone.embedding(self.backbone.img_enc(x))

        def run(instrument):
            torch.manual_seed(11)
            model = Model()
            optimizer = torch.optim.SGD(model.parameters(), lr=.1)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.1, total_steps=3)
            scaler = torch.amp.GradScaler("cpu", init_scale=2., growth_interval=1)
            cuda = FakeCuda()
            window = PerformanceWindow(SimpleNamespace(cuda=cuda, nn=torch.nn), instrument, 0, 3, Path("."))
            api = SimpleNamespace(Point=Point, get_image_feat=lambda value: value,
                                  assign_image_feat=lambda value: value)
            records = []
            with ExitStack() as stack:
                window.install(stack, model, api, optimizer=optimizer)
                for step in range(3):
                    window.begin(step)
                    optimizer.zero_grad()
                    x = torch.randn(4, 2)
                    value = model(x)
                    loss = model.criteria(value, torch.ones_like(value))
                    scaler.scale(loss).backward()
                    if step == 1:
                        next(model.parameters()).grad.fill_(float("inf"))
                    scaler.unscale_(optimizer)
                    old = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    success = scaler.get_scale() >= old
                    if success:
                        scheduler.step()
                    records.append((x.detach(), value.detach(), loss.detach(), success,
                                    optimizer.param_groups[0]["lr"]))
                    window.end(frames=1, model_points=len(x), blocking_data_wait_ms=0)
            return records, model.state_dict(), window

        baseline, weights, _ = run(None)
        instrumented, measured, window = run("modules")
        self.assertEqual([row[3] for row in instrumented], [True, False, True])
        for old, new in zip(baseline, instrumented):
            self.assertEqual(old[3:], new[3:])
            for a, b in zip(old[:3], new[:3]):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        for name in weights:
            torch.testing.assert_close(weights[name], measured[name], rtol=0, atol=0)
        self.assertEqual(window.receipt()["modules"]["optimizer_step"]["host_inclusive_ms"]["count"], 2)
