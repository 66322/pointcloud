"""Offline regression tests for the Gemini queue. Run from the repository root."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "full_training"))
from experiments.next_stage import gpu0_queue as queue
from reproduction._shared.stage_result import next_action
from experiments.next_stage.common.litept_backbone import frame_windows
from experiments.next_stage.runtime import fast_data as data, trainer
from experiments.next_stage.runtime.gpu_env import verify_sam2_assets, enforce_gpu0_environment
from experiments.next_stage.sam2_contours.extract_sam2_cache import predict_masks
from experiments.next_stage.stage1_analysis.e02_and_baseline_audit import inspect_existing_e02_or_summaries
from experiments.next_stage.stage3_litept_region_ditr.models import mix3d_safe_scale_pool
from experiments.next_stage.stage4_point_teacher_distill.train import build_stage4_model


def fixture(root):
    (root / "raw").mkdir()
    (root / "info").mkdir()
    points = np.asarray([[0, 0, 3, 22, 0], [1, 0, 3, 10, 1], [0, 0, -1, 10, 2]], np.float32)
    points.tofile(root / "raw/k.bin")
    points[:1].tofile(root / "raw/p.bin")
    np.array([17, 23, 9], np.uint8).tofile(root / "raw/k.seg")
    transform = np.eye(4)
    transform[0, 3] = 2.0
    prev = dict(lidar_path="p.bin", transform_matrix=transform, time_lag=0.1)
    cam = dict(camera_intrinsics=np.array([[500, 0, 800], [0, 500, 450], [0, 0, 1]]),
               sensor2lidar_rotation=np.eye(3), sensor2lidar_translation=np.zeros(3), data_path="missing.jpg")
    entry = dict(lidar_path="k.bin", gt_segment_path="k.seg", token="t", scene_token="scene",
                 cams={name: cam for name in data.RING_CAMERAS},
                 sweeps=[prev, prev, dict(lidar_path="k.bin", transform_matrix=None, time_lag=0)])
    for split in ("train", "val"):
        rows = [dict(entry, lidar_token=str(i)) for i in range(8)]
        with (root / f"info/nuscenes_infos_10sweeps_{split}.pkl").open("wb") as stream:
            pickle.dump(rows, stream)
    paths = root / "paths.json"
    paths.write_text(json.dumps({"data_root": str(root)}), encoding="utf-8")
    return paths


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 16)

    def forward(self, batch):
        logits = self.fc(batch["feat"])
        return {"seg_logits": logits, "loss": nn.functional.cross_entropy(logits, batch["segment"])}


class TestGemini(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = fixture(self.root)

    def test_ditr_sweeps_and_camera_slices_without_jpegs(self):
        val = data.FastNuScenesDataset(self.root, "val", with_images=False, num_sweeps=10)
        sample = val[0]
        self.assertEqual(sample["raw_segment"].tolist(), [3, 9, 0, -1])
        self.assertEqual(sample["raw_clean_mask"][:, 0].tolist(), [True, True, False, True])
        self.assertEqual(int(sample["image_mask"].sum()), 0)
        self.assertNotIn("image", sample)
        self.assertAlmostEqual(float(sample["raw_coord"][-1, 0]), 2.0)
        self.assertAlmostEqual(float(sample["delta_t"][sample["raw_to_voxel"][-1]]), 0.1)
        with self.assertRaises(ValueError):
            val._bind_scenes([{"token": "no_scene"}], None, 1, 0)

    def test_seed_and_frozen_clean_teacher_input(self):
        dataset = data.FastNuScenesDataset(self.root, image_hw=(84, 140),
                                           camera_failure_aug="structured_hard_soft")
        fake = np.full((84, 140, 3), 112, dtype=np.uint8)
        with mock.patch.object(data, "_fast_imread_and_resize", return_value=(fake, (900, 1600))):
            a, b = dataset[0], dataset[0]
            dataset.epoch.fill_(1)
            c = dataset[0]
        self.assertTrue(torch.equal(a["coord"], b["coord"]))
        self.assertFalse(torch.equal(a["coord"], c["coord"]))
        self.assertEqual(tuple(a["teacher_rgb"].shape), (6, 84, 140, 3))
        self.assertEqual(data.fast_mix3d_collate_fn([a, b])["teacher_rgb"].shape[0], 2)

    def test_mixed_frames_and_padding(self):
        ids = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1])
        order, inv, mask = frame_windows(torch.arange(8), ids, 4)
        self.assertTrue(torch.equal(order[inv], torch.arange(8)))
        self.assertEqual(mask.sum(1).tolist(), [3, 4, 1])
        _, visible, _ = mix3d_safe_scale_pool(torch.ones(2, 1), torch.tensor([True, False]),
                                              torch.tensor([0, 0]), torch.tensor([0, 1]), 1)
        self.assertFalse(visible[0])

    def test_queue_device_and_no_e02(self):
        d = queue.GPU0SequentialQueue(queue.DEFAULT_QUEUE_FILE, paths_file=self.paths, run_root=self.root)
        self.assertEqual(d.base_env["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(d.base_env["GPUS"], "1")
        self.assertFalse(any("E02" in task["command"] for task in d.queue["tasks"]))
        self.assertEqual(sum(not task.get("conditional") for task in d.queue["tasks"]), 18)
        with self.assertRaises(ValueError):
            queue.GPU0SequentialQueue(queue.DEFAULT_QUEUE_FILE, gpu_id=1)
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1"}), self.assertRaises(RuntimeError):
            enforce_gpu0_environment()
        with mock.patch("pointcloud_lab.campaign.gpu_idle", return_value=False) as idle:
            with self.assertRaises(RuntimeError):
                d._require_idle_gpu()
            idle.assert_called_once_with("0")

    def test_official_retry_does_not_overwrite_partial_training(self):
        folder = self.root / "R01_litept" / "train_star"
        self.assertEqual(next_action(folder), "run")
        (folder / "model").mkdir(parents=True)
        (folder / "model/model_best.pth").write_bytes(b"checkpoint")
        csv = folder / "metrics.csv"
        csv.write_text("stage,epoch,val_miou\ntrain_star,1,70.0\n")
        with self.assertRaises(RuntimeError):
            next_action(folder)
        csv.write_text("stage,epoch,val_miou\n" + "".join(
            f"train_star,{i},70.0\n" for i in range(1, 51)))
        self.assertEqual(next_action(folder), "reuse")
        csv.write_text("stage,epoch,val_miou\ntrain_star,50,nan\n")
        with self.assertRaises(RuntimeError):
            next_action(folder)

    def test_receipt_needs_correct_config_and_full_evaluation(self):
        d = queue.GPU0SequentialQueue(queue.DEFAULT_QUEUE_FILE, paths_file=self.paths, run_root=self.root)
        tasks = d.queue["tasks"]
        self.assertEqual(sum(len(d._training_configs(t)) for t in tasks), 14)
        task = tasks[0]
        [(out, cfg)] = d._training_configs(task).items()
        receipt = out / "completion.json"
        done = dict(status="completed")
        queue.atomic_write_json(receipt, done)
        self.assertFalse(d.outputs_ready(task))
        (out / "model").mkdir()
        (out / "model/model_best.pth").write_bytes(b"checkpoint")
        done.update(experiment_id=cfg["id"], config=cfg, epochs_completed=50, best_epoch=7, total_updates=117200)
        queue.atomic_write_json(receipt, done)
        self.assertFalse(d.outputs_ready(task))
        ev = out / "eval/clean"
        metrics = dict(origin_miou=60.0, frames=6019, labelled_points=150248550)
        queue.atomic_write_json(ev / "status.json", dict(status="completed", origin_miou=60.0))
        queue.atomic_write_json(ev / "summary.json", dict(experiment_id=cfg["id"], tta=1,
                                condition="clean", metrics=metrics))
        counts = np.zeros((150, 16, 16), np.int64)
        counts[:, 0, 0] = 1001657
        np.savez(ev / "confusion_matrices.npz", scene_confusion=counts,
                 overall_confusion=counts.sum(0), scenes=np.arange(150))
        self.assertTrue(d.outputs_ready(task))
        done["epochs_completed"] = 49
        queue.atomic_write_json(receipt, done)
        self.assertFalse(d.outputs_ready(task))

    def test_skip_dependency_and_retry(self):
        qpath = self.root / "tasks.json"
        qpath.write_text(json.dumps({"queue_id": "test", "tasks": [
            {"id": name, "command": name, "order": i, "depends_on": ["a"] if i == 1 else [],
             "expected_outputs": [str(self.root / name / "completion.json")]}
            for i, name in enumerate(("a", "b", "c"))
        ]}), encoding="utf-8")
        log = []

        def fake(task, cmd, kind):
            log.append(cmd)
            queue.atomic_write_json(self.root / cmd / "completion.json",
                                    {"status": "failed" if len(log) == 1 else "completed"})
            return 0

        with mock.patch.object(queue.GPU0SequentialQueue, "gpu_guard", return_value=contextlib.nullcontext()), \
                mock.patch.object(queue.GPU0SequentialQueue, "_require_idle_gpu"), \
                mock.patch.object(queue.GPU0SequentialQueue, "_execute_shell", side_effect=fake):
            first = queue.GPU0SequentialQueue(qpath, run_root=self.root)
            self.assertEqual(first.run_all(), 1)
            self.assertEqual(log, ["a", "c"])
            self.assertEqual(first.state["tasks"]["b"]["status"], "skipped_dependency")
            retry = queue.GPU0SequentialQueue(qpath, run_root=self.root, retry_skipped=True)
            self.assertEqual(retry.run_all(), 0)
            self.assertEqual(log, ["a", "c", "a", "b"])

    def test_missing_e02_and_partial_sam2_do_not_pass(self):
        with self.assertRaises(ValueError):
            inspect_existing_e02_or_summaries({}, self.root)
        self.assertFalse((self.root / "completion.json").exists())
        (self.root / "manifest.json").write_text('{"source": "sam2_offline", "num_frames": 1}')
        with self.assertRaises(RuntimeError):
            verify_sam2_assets({"sam2_mask_cache": self.root})
        for count in (1, 3):
            predictor = mock.Mock()
            predictor.predict.return_value = (np.ones((count, 3, 8, 9)).squeeze(),
                                              np.tile([0.1, 0.8, 0.2], (count, 1)).squeeze(), None)
            masks, scores = predict_masks(predictor, np.zeros((count, 2)))
            self.assertEqual(masks.shape, (count, 8, 9))
            np.testing.assert_allclose(scores, 0.8)

    def test_budget_and_s4_checkpoint(self):
        self.assertEqual(trainer.training_budget(5, 2, {"epochs": 50}), (50, 150))
        self.assertEqual(trainer.training_budget(23, 1, {"target_updates": 15000}), (653, 15000))
        self.assertEqual(trainer.training_budget(231, 1, {"target_updates": 25000}), (109, 25000))
        model = build_stage4_model({}, {}, False)
        saved = trainer.save_training_state(model)
        self.assertNotIn("_train_only_aux.ema_center", model.state_dict())
        self.assertIn("_train_only_aux.ema_center", saved["state_dict"])
        other = build_stage4_model({}, {}, False)
        trainer.restore_training_state(other, saved)
        self.assertTrue(torch.equal(model._train_only_aux.ema_prototypes, other._train_only_aux.ema_prototypes))
        trainer.load_backbone(other, {"state_dict": model.state_dict()})
        with self.assertRaises(RuntimeError):
            other.load_state_dict({})

    def test_partial_resume_then_evaluation(self):
        cfg = {"id": "tiny", "protocol": {"epochs": 2, "batch_size": 2, "workers": 0,
               "val_workers": 0, "val_batch_size": 2, "seed": 7, "target_updates": 6}}
        job = trainer.UnifiedGPU0Trainer("tiny", cfg, lambda *_: Tiny(), require_dino=False,
                                        pure_point_inference=True)
        out = self.root / "tiny"
        args = argparse.Namespace(paths=str(self.paths), out=str(out), weight=None, resume=False,
                                  gpu=0, eval_only=False, self_check=False, probe_batch=None, epochs=1)
        with mock.patch.object(trainer, "enforce_gpu0_environment", return_value={"amp_dtype": "float32"}), \
                mock.patch.object(trainer, "check_validation"), mock.patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(job.train(args)["status"], "incomplete")
            self.assertFalse((out / "completion.json").exists())
            self.assertTrue((out / "model/model_resume.pth").exists())
            args.epochs = None
            done = job.train(args)
            self.assertEqual(done["total_updates"], 6)
            self.assertEqual(job.train(args), done)
            self.assertEqual(len((out / "epochs.csv").read_text().splitlines()), 3)
            with np.load(out / "scene_confusion.npz") as archive:
                self.assertEqual(set(archive.files), {"scenes", "epoch_001", "epoch_002"})


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
