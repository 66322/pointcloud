import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch import nn

from pointcloud_lab.common import write_json
from pointcloud_lab.eval_conditions import RING
from scripts.vino_online import require_finetune_qualification
from pointcloud_lab.vino_fusion import (FRAME_VISUAL, POINT_VISUAL, SIZE, OnlineVisualResidual,
                                       add_rgb_projection, configure_project_probe,
                                       strict_author_backbone, use_views)


class FakeDino(nn.Module):
    num_features = 2
    num_prefix_tokens = 1

    def __init__(self):
        super().__init__()
        self.batches = []

    def forward_features(self, images):
        self.batches.append(len(images))
        feature = images.mean(dim=(2, 3))[:, :self.num_features]
        return feature.unsqueeze(1).expand(-1, 1 + (SIZE // 14) ** 2, -1)


class VinoOnlineTests(unittest.TestCase):
    def test_native_checkpoint_strictly_reloads_all_backbone_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vino_outdoor_stage1.pth"
            model, restore = nn.Linear(3, 2), nn.Linear(3, 2)
            torch.save({"state_dict": {"module." + key: value for key, value in model.state_dict().items()}}, path)
            strict_author_backbone(restore, path)
            torch.testing.assert_close(model.weight, restore.weight, rtol=0, atol=0)
            torch.testing.assert_close(model.bias, restore.bias, rtol=0, atol=0)
            torch.save({"state_dict": {"weight": model.weight}}, path)
            with self.assertRaisesRegex(RuntimeError, "Missing key"):
                strict_author_backbone(restore, path)

    def test_projection_uses_original_indices_and_preserves_frame_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "raw").mkdir()
            Image.new("RGB", (8, 4), (255, 3, 5)).save(root / "raw" / "front.png")
            front = dict(data_path="front.png", sensor2lidar_rotation=np.eye(3),
                         sensor2lidar_translation=np.zeros(3), camera_intrinsics=np.eye(3))
            xyz = np.array([[0., 0., 1.], [6., 3., 1.], [0., 0., -1.]], dtype=np.float32)
            raw = add_rgb_projection(dict(coord=xyz, name="scan"), {"CAM_FRONT": front}, root, "only_front")
            self.assertTrue(set(POINT_VISUAL).issubset(raw["index_valid_keys"]))
            self.assertNotIn(FRAME_VISUAL, raw["index_valid_keys"])
            c = RING.index("CAM_FRONT")
            self.assertEqual(raw["lab_visible"][:, c].tolist(), [True, True, False])
            np.testing.assert_allclose(raw["lab_uv"][0, c], [13.5, 27.5])
            self.assertEqual(raw[FRAME_VISUAL][0, c, 0, 0, 0], 255)
            self.assertEqual(use_views("mixed", "scan"), use_views("mixed", "scan"))
            none = add_rgb_projection(dict(coord=xyz, name="scan"), {}, root, "none")
            self.assertFalse(none["lab_visible"].any())
            self.assertFalse(none[FRAME_VISUAL].any())

    def test_online_branch_uses_only_visible_views_and_is_exact_when_missing(self):
        encoder = FakeDino()
        model = OnlineVisualResidual(encoder, 4)
        points = torch.randn(5, 4)
        v = len(RING)
        data = dict(lab_rgb=torch.zeros(2, v, 3, SIZE, SIZE, dtype=torch.uint8),
                    lab_uv=torch.full((5, v, 2), (SIZE - 1.) / 2),
                    lab_visible=torch.zeros(5, v, dtype=torch.bool), offset=torch.tensor([2, 5]))
        torch.testing.assert_close(model(points, data), points, rtol=0, atol=0)
        self.assertEqual(encoder.batches, [])
        data["lab_rgb"][0, 0] = 255
        data["lab_rgb"][1, 2] = 200
        data["lab_visible"][0, 0] = True
        data["lab_visible"][3, 2] = True
        initial = model(points, data)
        torch.testing.assert_close(initial, points, rtol=0, atol=0)
        self.assertEqual(encoder.batches, [2])
        initial.sum().backward()
        self.assertGreater(model.project.weight.grad.abs().sum().item(), 0.)
        with torch.no_grad():
            model.project.weight.fill_(1.)
        result = model(points, data)
        torch.testing.assert_close(result[[1, 2, 4]], points[[1, 2, 4]], rtol=0, atol=0)
        self.assertFalse(torch.equal(result[[0, 3]], points[[0, 3]]))

    def test_train_val_and_tta_configs_keep_the_native_seven_channels(self):
        class Config(dict):
            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__

        def make():
            collect = lambda: dict(type="Collect", keys=("coord", "strength"), feat_keys=("strength", "normal"))
            return SimpleNamespace(data=Config(train=Config(transform=[collect()]),
                                               val=Config(transform=[collect()]),
                                               test=Config(test_cfg=Config(post_transform=[collect()]))),
                                   model=Config())
        for rgb, freeze in ((None, True), ("dino.pth", True), ("dino.pth", False)):
            cfg = make()
            configure_project_probe(cfg, data_root="native", output="out", point_weights=None, rgb_weights=rgb,
                                    camera_root="rgb", train_info="train", val_info="val", eval_views="only_front",
                                    freeze_backbone=freeze)
            self.assertEqual((cfg.batch_size, cfg.seed, cfg.data.train.loop), (6, 20261101, 2))
            self.assertEqual(cfg.model.freeze_backbone, freeze)
            for split in ("train", "val", "test"):
                entry = cfg.data[split]
                collect = (entry.test_cfg.post_transform if split == "test" else entry.transform)[0]
                self.assertEqual(collect["feat_keys"], ("strength", "normal"))
                self.assertEqual(tuple(collect["keys"][2:]), (*POINT_VISUAL, FRAME_VISUAL) if rgb else ())
                if rgb:
                    self.assertEqual(entry.camera_condition, "mixed" if split == "train" else "only_front")

    def test_finetune_qualification_binds_real_batch_and_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            inputs = {"project_git": {"sha": "test", "dirty": ""}, "author_commit": "author",
                      "arm": "point", "initialization": "stage1", "backbone_mode": "finetune",
                      "seed": 20261101, "batch_size": 6, "epochs": 2, "input_sha256": {"weights": "a"}}
            summary = {"status": "vino_first_update_ok", "frames": 6, "frozen_volt": False, "loss": .4,
                       "amp_update": True, "strict_reload": True, "peak_allocated_bytes": 100,
                       "views": {"point": {"finite_logits": True, "loss": .4}},
                       "updated_grad_l2": {"backbone.blocks.0.attn.qkv.weight": 1.,
                                           "backbone.blocks.11.attn.qkv.weight": 2.,
                                           "seg_heads.Default.weight": 1.}}
            write_json(directory / "probe_inputs.json", dict(inputs, gpu="NVIDIA H800"))
            write_json(directory / "status.json", {"status": "completed"})
            write_json(directory / "summary.json", summary)
            require_finetune_qualification(directory, inputs)
            with self.assertRaisesRegex(ValueError, "matching Batch-6 H800"):
                require_finetune_qualification(directory, dict(inputs, initialization="stage2"))
            write_json(directory / "summary.json", dict(summary, frames=1))
            with self.assertRaisesRegex(ValueError, "matching Batch-6 H800"):
                require_finetune_qualification(directory, inputs)
