from pathlib import Path
import tempfile
import unittest

import torch

from pointcloud_lab import campaign, core_pool, phase4_campaign
from pointcloud_lab.training_checkpoint import load_milestone, milestone_path, save_milestone
from pointcloud_lab.training_models import freeze_dino
from pointcloud_lab.unified_runner import mock_ditr


class AdaptationCheckpointTest(unittest.TestCase):
    def test_real_configuration_uses_one_horizon_per_arm_and_commands_select_epoch(self):
        plan, selection, jobs = core_pool.build("adaptation", Path("preview"))
        self.assertEqual(selection["counts"], {"train": 3, "eval": 36})
        protocols, _, _ = phase4_campaign.expand(plan, campaign.ROOT, Path("preview"))
        by_id = {job["id"]: job for job in jobs}
        for job in jobs:
            proto = protocols[job["phase"]]
            self.assertEqual((proto["epochs"], proto["checkpoint_epochs"], proto["batch_size"]), (20, [2, 5, 10], 6))
            if job["kind"] == "eval" and job.get("checkpoint_epoch") == 5:
                cmd = phase4_campaign.command(dict(job, gpu="1"), Path("preview"), by_id, 6019)
                self.assertEqual(cmd[cmd.index("--checkpoint-epoch") + 1], "5")
                self.assertIn(by_id[job["train_job"]]["output"], cmd)

    def test_milestone_restores_actual_parameters_without_duplicate_frozen_state(self):
        build, _ = mock_ditr()
        model = build()
        freeze_dino(model.backbone)
        optimizer = torch.optim.AdamW(model.seg_head.parameters(), lr=.0002)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, .0002, total_steps=20)
        protocol = {"epochs": 20, "checkpoint_epochs": [2, 5, 10]}
        experiment = {"method": "control", "protocol": protocol}
        for _ in range(2):
            optimizer.zero_grad()
            model.seg_head.weight.square().sum().backward()
            optimizer.step()
            scheduler.step()
        expected = model.seg_head.weight.detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            path = milestone_path(Path(directory), 2)
            path.parent.mkdir()
            save_milestone(path, model, **experiment, epoch=2, attempts=2, updates=2)
            state = torch.load(path, weights_only=True)
            self.assertFalse(any(key.startswith("backbone.img_enc.") for key in state["state_dict"]))
            with torch.no_grad():
                model.seg_head.weight.add_(1.)
            load_milestone(path, model, experiment=experiment, epoch=2)
            torch.testing.assert_close(model.seg_head.weight, expected)
            self.assertEqual(scheduler.last_epoch, 2)
            with self.assertRaisesRegex(ValueError, "training experiment and epoch"):
                load_milestone(path, model, experiment=experiment, epoch=5)
