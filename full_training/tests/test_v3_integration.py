"""V3 集成边界：F05a-G 实际接线、未接线条件显式失败、dry-run/自检入口。"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
F05A = ROOT / "experiments" / "fusion" / "point_independent_correction"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(F05A) not in sys.path:
    sys.path.insert(0, str(F05A))

from experiments.v3 import configgen, protocol as v3_protocol, selfcheck as v3_selfcheck


class TrainingLayoutWiringTests(unittest.TestCase):
    def test_training_layout_preserves_checkpoint_identity(self):
        from experiments.fusion._ditr_base.setup import training_layout
        from experiments.v3.train_state import CheckpointLifecycle

        args = SimpleNamespace(probe_batch=None, resume=False, epochs=None)
        for slot in ("E01", "E02"):
            for world in (1, 2):
                with self.subTest(slot=slot, world=world), tempfile.TemporaryDirectory() as temp:
                    config = configgen.build_effective_config(slot, f"{slot}_layout_r01", nproc=world)
                    digest = config["v3"]["protocol_hash"]
                    training_layout(config, world, args)
                    self.assertEqual(v3_protocol.verify_config_protocol_hash(config), digest)
                    lifecycle = CheckpointLifecycle(temp, protocol=config, world=world)
                    self.assertEqual(lifecycle.identity["protocol_hash"], digest)
                    with self.assertRaises(SystemExit):
                        training_layout(config, 3 - world, args)

    def test_v3_probe_matches_registered_layout(self):
        from experiments.fusion._ditr_base.setup import training_layout

        config = configgen.build_effective_config("E01", "E01_probe_r01")
        args = SimpleNamespace(probe_batch=12, resume=False, epochs=None)
        training_layout(config, 1, args)
        v3_protocol.verify_config_protocol_hash(config)
        args.probe_batch = 6
        with self.assertRaises(SystemExit):
            training_layout(config, 1, args)


class GradientCutWiringTests(unittest.TestCase):
    def _inputs(self, seed=7, gradient_cut=False, delta_nonzero=True):
        torch.manual_seed(seed)
        from model import PointIndependentCorrection

        correction = PointIndependentCorrection(
            (8, 8, 8, 8), image_channels=4, width=4, hidden=6, classes=5,
            gradient_cut=gradient_cut)
        if delta_nonzero:
            with torch.no_grad():
                correction.delta.weight.normal_(0, 0.2)
                correction.delta.bias.normal_(0, 0.2)
        correction.train()
        feats = [torch.randn(4, 8, requires_grad=True) for _ in range(4)]
        cells = [torch.tensor([0, 0, 1, 1]), torch.tensor([0, 0, 1, 1]),
                 torch.tensor([0, 1, 0, 1]), torch.arange(4)]
        sizes = [2, 2, 2, 4]
        pooled = [torch.randn(size, 4) for size in sizes]
        observed = [torch.tensor([True, False]), torch.tensor([False, True]),
                    torch.tensor([True, True]), torch.tensor([True, False, True, False])]
        mask = observed[-1]
        view_counts = torch.tensor([2, 0, 1, 0])
        point_logits = feats[-1].sum(-1, keepdim=True).repeat(1, 5)
        return correction, feats, pooled, observed, cells, mask, view_counts, point_logits

    def test_gradient_cut_forward_identical_backward_differs(self):
        base = self._inputs(gradient_cut=False)
        cut = self._inputs(gradient_cut=True)
        # 相同参数初值
        cut[0].load_state_dict(base[0].state_dict())
        out_base = base[0](*base[1:])
        out_cut = cut[0](*cut[1:])
        self.assertTrue(torch.equal(out_base[0], out_cut[0]))
        self.assertTrue(torch.equal(out_base[1], out_cut[1]))
        self.assertTrue(torch.equal(out_base[2], out_cut[2]))
        for parts_base, parts_cut in zip(out_base[3]["point"], out_cut[3]["point"]):
            self.assertTrue(torch.equal(parts_base, parts_cut))

        # 修正路径：有无 G 都更新修正头参数；但 G 断开点特征 -> point_proj 的反向。
        loss_base = out_base[0].sum() + base[-1].sum()
        loss_cut = out_cut[0].sum() + cut[-1].sum()
        loss_base.backward()
        loss_cut.backward()
        for index in range(4):
            g_base = base[1][index].grad
            g_cut = cut[1][index].grad
            self.assertIsNotNone(g_base)
            if index == 3:
                # 保留经 z（point_logits）回传到最细层点特征的直通梯度。
                self.assertIsNotNone(g_cut)
                self.assertGreater(float(g_cut.abs().sum()), 0.0)
            else:
                # 断开后这些层不进入修正路径的计算图（或被零化）：grad 为 None 或全零。
                self.assertTrue(g_cut is None or float(g_cut.abs().sum()) == 0.0)
            self.assertGreater(float(g_base.abs().sum()), 0.0)
        for name, parameter in cut[0].point_proj.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertGreater(float(parameter.grad.abs().sum()), 0.0, name)
        self.assertIsNotNone(cut[0].delta.weight.grad)
        self.assertGreater(float(cut[0].delta.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(cut[0].hidden.weight.grad)

    def test_unknown_condition_is_rejected_by_install(self):
        from model import install

        with self.assertRaisesRegex(ValueError, "F05a-Z"):
            install(object(), object(), conditions=("F05a-Z",))


class EntrypointContractTests(unittest.TestCase):
    def _run(self, args):
        env = dict(os.environ)
        env.update({"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
        return subprocess.run([sys.executable, "-B", *args], cwd=ROOT, text=True,
                              encoding="utf-8", errors="replace", capture_output=True,
                              timeout=120, env=env)

    def test_generated_config_passes_root_selfcheck_and_benchmark_dry_run(self):
        from experiments.v3 import configgen
        with tempfile.TemporaryDirectory() as tmp:
            config = configgen.generate_config(
                "E02", "E02_s1_f05a_bench_r01", out_dir=Path(tmp) / "configs")
            passed = v3_selfcheck.check_training_config(
                config, expected_family="point_independent_correction", expected_group="F05a")
            self.assertIn("v3:slot-identity:E02:F05a-V3:seed=24549500:six/six_view", passed)
            proc = self._run([
                "-m", "experiments.v3.benchmark_f05a", "--config", str(config),
                "--out", str(Path(tmp) / "bench"), "--logging", "new", "--gpu", "1", "--dry-run"])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            plan = json.loads(proc.stdout)
            self.assertFalse(plan["launched"])
            self.assertEqual(plan["warmup_updates"], 10)
            self.assertEqual(plan["timed_updates"], 50)
            self.assertEqual(plan["env"]["CUDA_VISIBLE_DEVICES"], "1")
            self.assertEqual(Path(plan["cwd"]).resolve(), ROOT.resolve())

    def test_v3_evaluate_requires_explicit_role_before_touching_data(self):
        from experiments.v3 import configgen
        with tempfile.TemporaryDirectory() as tmp:
            config = configgen.generate_config(
                "E01", "E01_s1_d0_evalarg_r01", out_dir=Path(tmp) / "configs")
            proc = self._run([
                "experiments/fusion/_ditr_base/evaluate.py", "--config", str(config),
                "--paths", "configs/paths.local.json",
                "--weight", str(Path(tmp) / "run/model/model_best.pth"),
                "--out", str(Path(tmp) / "run/eval"), "--condition", "clean", "--tta", "1"])
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("--weight-role", proc.stderr + proc.stdout)

    def test_wrong_role_weight_rejected_and_eval_dirs_isolated(self):
        # 复用 ckpt 生命周期做最小真实检查：best 权重不得以 last 角色加载。
        from experiments.v3 import checkpoint as v3ck, configgen
        with tempfile.TemporaryDirectory() as tmp:
            config = configgen.generate_config(
                "E01", "E01_s1_d0_role_r01", out_dir=Path(tmp) / "configs")
            protocol = json.loads(Path(config).read_text(encoding="utf-8"))
            ident = v3ck.identity_from_protocol(protocol)
            model = torch.nn.Linear(2, 2)
            path = Path(tmp) / "run/model/model_best.pth"
            v3ck.save_best(path, model, protocol=protocol, epoch=3,
                           validation={"miou_pct": 1.0}, init={"initialization": "empty"})
            meta = v3ck.validate_weight_for_eval(path, "best", protocol, tta=1,
                                                 require_completion_ok=False)
            self.assertEqual(meta["role"], "best")
            with self.assertRaises(v3ck.EvalWeightError):
                v3ck.validate_weight_for_eval(path, "last", protocol, tta=1,
                                              require_completion_ok=False)
            out = v3ck.evaluation_output_dir(Path(tmp) / "run/eval", run_id=ident["run_id"],
                                             role="last", tta=1, condition="clean", head="main")
            self.assertEqual(out, Path(tmp) / "run/eval/last/tta1/clean/main")
            again = v3ck.evaluation_output_dir(Path(tmp) / "run/eval", run_id=ident["run_id"],
                                               role="last", tta=1, condition="clean", head="main")
            self.assertEqual(out, again)
            conflict_dir = Path(tmp) / "run/eval/last/tta1/only_front/main"
            conflict_dir.mkdir(parents=True)
            (conflict_dir / "summary.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(v3ck.EvalOutputConflictError):
                v3ck.evaluation_output_dir(Path(tmp) / "run/eval", run_id=ident["run_id"],
                                           role="last", tta=1, condition="only_front", head="main")


if __name__ == "__main__":
    unittest.main()
