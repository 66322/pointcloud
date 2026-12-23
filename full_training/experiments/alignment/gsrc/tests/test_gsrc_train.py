"""CPU unit tests for GSRC trainer helpers (optimizer grouping/schedule, validation)."""
from __future__ import annotations

import importlib
import math
import re
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
GSRC_DIR = HERE.parent
FULL_TRAINING = GSRC_DIR.parents[2]
if str(FULL_TRAINING) not in sys.path:
    sys.path.insert(0, str(FULL_TRAINING))

from experiments.alignment.gsrc import train as T  # noqa: E402


class _ConfigDict(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as error:
            raise AttributeError(key) from error

    def __setattr__(self, key, value):
        self[key] = value


class _TinyModel(nn.Module):
    def __init__(self, *, offset=True, frozen_extra=False):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.enc = nn.Module()
        self.backbone.enc.block0 = nn.Linear(4, 4)
        self.lab_correction = nn.Module()
        self.lab_correction.delta = nn.Linear(4, 2)
        self.lab_correction.gate = nn.Linear(2, 1)
        if offset:
            self.lab_gsrc = nn.Module()
            self.lab_gsrc.query = nn.Linear(4, 4)
            self.lab_gsrc.key_proj = nn.Conv2d(4, 4, 1)
            self.lab_gsrc.offset_predictor = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
        if frozen_extra:
            self.frozen = nn.Linear(4, 4)
            self.frozen.weight.requires_grad_(False)


def _fake_build_optimizer(cfg, model):
    """Mirror upstream build_optimizer regex matching without importing pointcept."""
    param_dicts = cfg.param_dicts
    groups = [{"params": [], "lr": cfg.optimizer.lr},
              {"params": [], "lr": param_dicts[0].lr}]
    for extra in param_dicts[1:]:
        groups.append({"params": [], "lr": extra.lr})
    regs = [re.compile(item.keyword) for item in param_dicts]
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            # upstream does not filter, but a frozen registered parameter is a protocol
            # error for GSRC; include it so the trainer's strict audit can catch it.
            pass
        index = 0
        for pos, regex in enumerate(regs):
            if regex.search(name):
                index = pos + 1
                break
        groups[index]["params"].append(parameter)
    if all(not group["params"] for group in groups):
        raise ValueError("no parameters")
    return torch.optim.AdamW([g for g in groups if g["params"]],
                             lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay)


def _body():
    return {
        "param_group_keyword": r"^(?!.*img_enc).*block",
        "block_lr": 0.0002, "max_lr": 0.002, "offset_lr": 0.0002,
        "offset_param_keyword": r".*lab_gsrc.*offset_predictor.*",
        "weight_decay": 0.005,
        "scheduler": {"type": "OneCycleLR", "anneal_strategy": "cos", "pct_start": 0.04,
                      "div_factor": 10, "final_div_factor": 100},
    }


def _cfg():
    cfg = types.SimpleNamespace()
    cfg.optimizer = _ConfigDict(lr=0.002, weight_decay=0.005)
    cfg.scheduler = _ConfigDict(type="OneCycleLR", max_lr=[0.002, 0.0002],
                                pct_start=0.04, div_factor=10, final_div_factor=100,
                                anneal_strategy="cos")
    return cfg


class OptimizerTests(unittest.TestCase):
    def _run(self, model, total_steps=1000):
        import setup as base_setup

        with mock.patch.object(base_setup, "build_training_optimizer", _fake_build_optimizer):
            return T._build_optimizer(_cfg(), model, _body(), total_steps, {})

    def test_d5_three_groups_peaks_initial_last(self):
        model = _TinyModel(offset=True)
        optimizer, scheduler, audit = self._run(model, 1000)
        self.assertEqual(len(optimizer.param_groups), 3)
        self.assertEqual(audit["configured_peak_lr"], [0.002, 0.0002, 0.0002])
        self.assertEqual(audit["offset_group_present"], True)
        # real group membership
        names = [set(group["names"]) for group in audit["groups"]]
        self.assertIn("lab_gsrc.offset_predictor.0.weight", names[2])
        self.assertIn("lab_gsrc.offset_predictor.1.weight", names[2])
        self.assertIn("lab_gsrc.query.weight", names[0])
        self.assertIn("lab_correction.delta.weight", names[0])
        self.assertIn("backbone.enc.block0.weight", names[1])
        # post-init LR is initial (peak/div_factor), NOT peak
        for actual, expected in zip(audit["initial_lr_after_scheduler_init"],
                                    [0.0002, 0.00002, 0.00002]):
            self.assertTrue(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-18))
        for actual, expected in zip([float(g["lr"]) for g in optimizer.param_groups],
                                    audit["initial_lr_after_scheduler_init"]):
            self.assertEqual(actual, expected)
        probe = audit["schedule_probe"]
        for actual, expected in zip(probe["step_0"], [0.0002, 0.00002, 0.00002]):
            self.assertTrue(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-18))
        self.assertEqual(probe["observed_peak_lr"], [0.002, 0.0002, 0.0002])
        for actual, expected in zip(probe["last_step_lr"], [0.000002, 0.0000002, 0.0000002]):
            self.assertTrue(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-18))
        self.assertLess(probe["step_0"][0], probe["observed_peak_lr"][0])
        self.assertTrue(math.isclose(probe["last_step_lr"][0], 0.002 / (10 * 100)))

    def test_no_offset_two_groups(self):
        model = _TinyModel(offset=False)
        optimizer, scheduler, audit = self._run(model, 100)
        self.assertEqual(len(optimizer.param_groups), 2)
        self.assertEqual(audit["configured_peak_lr"], [0.002, 0.0002])
        self.assertFalse(audit["offset_group_present"])
        for actual, expected in zip(audit["initial_lr_after_scheduler_init"], [0.0002, 0.00002]):
            self.assertTrue(math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-18))

    def test_frozen_registered_parameter_rejected(self):
        model = _TinyModel(offset=True, frozen_extra=True)
        with self.assertRaises(RuntimeError):
            self._run(model, 100)


class DeviceValidationTests(unittest.TestCase):
    def test_device_accumulation_matches_host_reference(self):
        from experiments.fusion._ditr_base import record

        def fake_collate(batch):
            out = {}
            for key in batch[0]:
                vals = [item[key] for item in batch]
                out[key] = torch.cat(vals, 0) if torch.is_tensor(vals[0]) else vals
            return out

        pc = types.ModuleType("pointcept")
        ds = types.ModuleType("pointcept.datasets")
        ut = types.ModuleType("pointcept.datasets.utils")
        ut.collate_fn = fake_collate
        ds.utils = ut
        pc.datasets = ds

        class Model(nn.Module):
            def forward(self, batch):
                x = batch["feat"]
                return {"seg_logits": x[:, :16], "point_logits": x[:, :16] * 0.8}

        generator = torch.Generator().manual_seed(0)
        samples = []
        for index in range(4):
            count = 5 + index
            samples.append((index, {
                "feat": torch.randn(count, 16, generator=generator),
                "segment": torch.randint(-1, 16, (count,), generator=generator),
                "offset": torch.tensor([count]),
            }))
        # include 255 as an ignore label
        samples[0][1]["segment"][0] = 255
        scene_rows = torch.tensor([0, 0, 1, 1])
        tokens = ["scene_a", "scene_b"]
        model = Model().eval()
        with mock.patch.dict(sys.modules, {"pointcept": pc, "pointcept.datasets": ds,
                                           "pointcept.datasets.utils": ut}):
            metrics, point_metrics, scene = T._validate_device(
                model, samples, torch.device("cpu"), scene_rows, 4, tokens, 1)
        matrix = np.zeros((16, 16), dtype=np.int64)
        point_matrix = np.zeros_like(matrix)
        scene_ref = np.zeros((2, 256), dtype=np.int64)
        ce_sum, ce_count = 0.0, 0
        for index, sample in samples:
            logits = sample["feat"][:, :16]
            plogits = logits * 0.8
            target = sample["segment"]
            valid = (target >= 0) & (target < 16)
            ce_sum += float(torch.nn.functional.cross_entropy(logits[valid], target[valid], reduction="sum"))
            ce_count += int(valid.sum())
            for pred, out_matrix in ((logits.argmax(-1), matrix), (plogits.argmax(-1), point_matrix)):
                for p, y in zip(pred[valid].tolist(), target[valid].tolist()):
                    out_matrix[y, p] += 1
            for p, y in zip(logits.argmax(-1)[valid].tolist(), target[valid].tolist()):
                scene_ref[index // 2, y * 16 + p] += 1
        ref = record.scores(matrix)
        ref_point = record.scores(point_matrix)
        self.assertEqual(metrics["miou_pct"], ref["miou_pct"])
        self.assertEqual(metrics["macc_pct"], ref["macc_pct"])
        self.assertEqual(metrics["oa_pct"], ref["oa_pct"])
        self.assertEqual(metrics["labelled_points"], ref["labelled_points"])
        self.assertEqual(point_metrics["miou_pct"], ref_point["miou_pct"])
        # Integer matrices are exact; CE is float32 reduction (ignore_index kernel vs
        # boolean-indexed subset) and differs only by fp32 summation order (<1e-6).
        self.assertAlmostEqual(metrics["loss"], ce_sum / ce_count, places=6)
        np.testing.assert_array_equal(scene, scene_ref)


class FreshProcessLossCheckTests(unittest.TestCase):
    def test_fresh_process_normal_nonfinite_and_first_update(self):
        """P0 regression: no global torch / benchmark bootstrap before first backward."""
        code = "\n".join([
            "import torch",
            "import experiments.alignment.gsrc.train as T",
            "assert not hasattr(T, 'torch'), 'train module unexpectedly has global torch'",
            "torch.manual_seed(7)",
            "model = torch.nn.Linear(3, 2)",
            "x = torch.randn(4, 3)",
            "target = torch.tensor([0, 1, 0, 1])",
            "loss = torch.nn.functional.cross_entropy(model(x), target)",
            "T.check_finite_loss(loss, 'fresh-normal')",
            "before = [p.detach().clone() for p in model.parameters()]",
            "loss.backward()",
            "torch.optim.SGD(model.parameters(), lr=0.1).step()",
            "assert any(not torch.equal(p.detach(), b) for p, b in zip(model.parameters(), before))",
            "assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())",
            "try:",
            "    T.check_finite_loss(torch.tensor(float('nan')), 'fresh-nan')",
            "except RuntimeError as error:",
            "    assert str(error) == 'non-finite loss: fresh-nan', str(error)",
            "else:",
            "    raise AssertionError('non-finite loss was not rejected')",
            "print('fresh-process-ok')",
        ])
        proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=str(FULL_TRAINING),
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        self.assertIn("fresh-process-ok", proc.stdout)


class PrefetchMemoryEstimateTests(unittest.TestCase):
    def test_depth_buffer_estimate_matches_tensor_shapes(self):
        from experiments.alignment.gsrc import data as D

        per_frame = D.depth_buffer_bytes_per_frame()
        self.assertEqual(per_frame, 6 * 2 * 378 * 672 * (4 + 8))
        self.assertAlmostEqual(per_frame / (1024 ** 2), 34.8837890625, places=6)
        estimate = D.estimate_train_prefetch_host_bytes(workers=16, prefetch_factor=2, batch_size=12)
        self.assertEqual(estimate, 16 * 2 * 12 * per_frame)
        self.assertGreater(estimate / (1024 ** 3), 13.0)
        self.assertEqual(D.estimate_train_prefetch_host_bytes(workers=0, prefetch_factor=2, batch_size=12), 0)


if __name__ == "__main__":
    unittest.main()
