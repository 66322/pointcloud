import copy
import random
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from pointcloud_lab.autonomous import load_c0
from pointcloud_lab.common import read_json, write_json
from pointcloud_lab.phase4_campaign import expand, het_variants
from pointcloud_lab.point_lineage import completed_point_receipt, point_inputs, validate_c0
from pointcloud_lab.training_checkpoint import restore_training_checkpoint, save_training_checkpoint
from pointcloud_lab.unified_runner import read_smoke_protocol, verify_mock_ditr_method
from scripts.prepare_ptv3 import STAGE, SUITE


ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "configs/training/phase5_autonomous_training.json"


class PurePointExecutionTest(unittest.TestCase):
    def test_documented_real_smoke_previews(self):
        for relative in ("docs/archive/NEXT_PHASE_EXECUTION_PLAN.md", "docs/PROPOSAL_RUNBOOK.md"):
            content = (ROOT / relative).read_text(encoding="utf-8").replace("\\\n", " ")
            commands = [line for line in content.splitlines() if
                        line.lstrip().startswith("python -m pointcloud_lab.unified_runner --mode real_ditr_smoke")
                        and "phase5_pure_point_smoke" in line]
            self.assertEqual(len(commands), 1, relative)
            for method in ("b9_fresh_lidar", "autonomy_lite_only"):
                args = shlex.split(commands[0].partition("||")[0].replace("$method", method))
                result = subprocess.run([sys.executable, *args[1:], "--preview"], cwd=ROOT,
                                        check=True, capture_output=True, text=True)
                self.assertIn('"method": "' + args[args.index("--method") + 1] + '"', result.stdout)
        with self.assertRaisesRegex(ValueError, "absent"):
            read_smoke_protocol(TRAINING, "b9_fresh_lidar")

    def test_solo_plan_generator_preserves_registered_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "solo.json"
            cmd = [sys.executable, "-m", "scripts.prepare_ptv3", "--out", str(path)]
            subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
            protocols, jobs, pending = expand(read_json(path), ROOT, path.parent / "run",
                                              [STAGE], method="b9_fresh_lidar")
            self.assertEqual([job["kind"] for job in jobs], ["train", "eval"])
            self.assertEqual(jobs[1]["dependencies"], [jobs[0]["id"]])
            self.assertEqual(next(iter(protocols.values()))["epochs"], 50)
            self.assertFalse(pending)
            self.assertNotEqual(subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode, 0)
        pair = next(stage for stage in read_json(SUITE)["stages"] if stage["id"] == "STAGE2-PT-01-FULL")
        self.assertTrue(pair["require_complete_pairs"])

    def test_mock_fresh_point_updates_reloads_and_ignores_image(self):
        result = verify_mock_ditr_method("b9_fresh_lidar")
        self.assertTrue(result["point_backbone_gradient_nonzero"])
        self.assertTrue(result["point_backbone_parameter_updated"])
        self.assertTrue(result["point_head_updated"])
        self.assertTrue(result["strict_reload"])
        self.assertFalse(result["visual_effect"])

    def test_real_checkpoint_helpers_continue_matching_random_optimizer_step(self):
        protocol = read_smoke_protocol(ROOT / "configs/training/phase5_pure_point_smoke.json", "b9_fresh_lidar")
        torch.manual_seed(20261101)
        random.seed(20261101)
        np.random.seed(20261101)

        def build():
            model = nn.Sequential(nn.Linear(4, 8), nn.Dropout(), nn.Linear(8, 3))
            optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.002, total_steps=8)
            policy = SimpleNamespace(generator=torch.Generator().manual_seed(1), calls=2, dropped=1)
            return model, optimizer, scheduler, policy

        def step(model, optimizer, scheduler, policy):
            optimizer.zero_grad()
            rgb_free = torch.randn(6, 4, generator=policy.generator)
            loss = model(rgb_free).square().mean() * (random.random() + np.random.rand())
            loss.backward()
            optimizer.step()
            scheduler.step()
            return loss.detach()

        method = "b9_fresh_lidar"
        model, optimizer, scheduler, policy = build()
        step(model, optimizer, scheduler, policy)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model_resume.pth"
            save_training_checkpoint(path, model, optimizer, scheduler, None, policy,
                                     method=method, protocol=protocol, epoch=0, next_batch=1, attempts=1, updates=1)
            expected = step(model, optimizer, scheduler, policy)
            reloaded, new_opt, new_schedule, new_policy = build()
            self.assertEqual(restore_training_checkpoint(path, reloaded, new_opt, new_schedule, None, new_policy,
                                                         method=method, protocol=protocol), (0, 1, 1, 1))
            self.assertEqual((new_policy.calls, new_policy.dropped), (2, 1))
            torch.testing.assert_close(step(reloaded, new_opt, new_schedule, new_policy), expected, rtol=0, atol=0)
            for saved, actual in zip(model.parameters(), reloaded.parameters()):
                torch.testing.assert_close(actual, saved, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "identical"):
                restore_training_checkpoint(path, reloaded, new_opt, new_schedule, None, new_policy,
                                            method=method, protocol=dict(protocol, seed=2))


class PointParentQualificationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.batch = base / "finished"
        self.run = self.batch / "jobs/STAGE2-PT-01__b9_fresh_lidar_train"
        (self.run / "model").mkdir(parents=True)
        (self.batch / "code").mkdir()
        (base / "data/info").mkdir(parents=True)
        self.train = base / "data/info/nuscenes_infos_10sweeps_train.pkl"
        self.val = base / "val.pkl"
        config = base / "config.py"
        for file in (self.train, self.val, config):
            file.write_bytes(file.name.encode())
        self.paths = dict(autonomy_c0_pt_run=str(self.run), data_root=str(base / "data"), info=str(self.val),
                          config=str(config), expected_upstream_commit="a" * 40)
        self.protocol = dict(read_json(TRAINING), methods=["control", "b9_fresh_lidar"])
        method = "b9_fresh_lidar"
        self.weight = self.run / "model/model_last.pth"
        self.model = nn.Module()
        self.model.backbone = nn.Linear(4, 4)
        self.model.seg_head = nn.Linear(4, 2)
        torch.save({"state_dict": copy.deepcopy(self.model.state_dict()), "epoch": 2,
                    "lab": dict(method=method, protocol=self.protocol, layout="weights_only_final")}, self.weight)
        inputs = point_inputs(self.paths)
        snapshot = {"source_git": {"sha": "b" * 40, "dirty": ""}}
        write_json(self.batch / "code/snapshot.json", snapshot)
        write_json(self.batch / "queue.json", {"jobs": [dict(id=self.run.name, kind="train", method=method,
                                                             status="completed", output=str(self.run))]})
        write_json(self.run / "status.json", {"status": "completed"})
        write_json(self.run / "experiment.json", dict(method=method, protocol=self.protocol))
        write_json(self.run / "provenance.json", dict(method=method, protocol=self.protocol, source_snapshot=snapshot,
                   initial_checkpoint=None, dino_trainable_elements=0, point_inputs=inputs,
                   diagnostic_upstream={"sha": "a" * 40, "tracked_clean": True},
                   point_initialization=dict(kind="random", seed=20261101, family="ptv3")))
        write_json(self.run / "summary.json", dict(method=method, kind="training_completed_pending_full_validation",
                   epochs=2, attempts=4, optimizer_updates=3, amp_skipped_steps=1, first_step_passed=True))
        write_json(self.run / "point_source.json", completed_point_receipt(self.weight, inputs, frames=12, steps=2))

    def test_same_parent_is_bound_and_verified_at_load(self):
        proof = validate_c0(self.paths, self.protocol)
        self.assertEqual(proof["train_id"], self.run.name)
        self.assertEqual(proof["optimizer_updates"], 3)
        with torch.no_grad():
            self.model.seg_head.weight.zero_()
        load_c0(self.model, dict(self.paths, c0_source=proof))
        self.assertTrue(self.model.seg_head.weight.any())
        payload = bytearray(self.weight.read_bytes())
        payload[-50] ^= 1
        self.weight.write_bytes(payload)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_c0(self.model, dict(self.paths, c0_source=proof))

    def test_reject_seed_update_budget_and_modified_split(self):
        for change in ({"seed": 42}, {"epochs": 50}, {"batch_size": 8}):
            with self.subTest(change), self.assertRaises(ValueError):
                validate_c0(self.paths, dict(self.protocol, **change))
        self.val.write_bytes(b"changed split")
        with self.assertRaisesRegex(ValueError, "split"):
            validate_c0(self.paths, self.protocol)

    def test_paired_expansion_rejects_unproven_source(self):
        stage = next(stage for stage in read_json(SUITE)["stages"] if stage["id"] == "STAGE2-C-TRANSFER")
        variants, missing = het_variants(stage, None, self.paths, spec=self.protocol)
        self.assertEqual({arm[0] for arm in variants}, {"autonomy_c_frozen", "autonomy_c_transfer"})
        self.train.write_bytes(b"changed split")
        variants, missing = het_variants(stage, None, self.paths, spec=self.protocol)
        self.assertFalse(variants)
        self.assertEqual(set(missing), {"autonomy_c_frozen", "autonomy_c_transfer"})
