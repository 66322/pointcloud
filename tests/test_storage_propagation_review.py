import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn

from pointcloud_lab.artifact_cleanup import preview_resume_retention
from pointcloud_lab.artifact_storage import disk_delta, disk_snapshot
from pointcloud_lab.common import read_json, write_json
from pointcloud_lab.het_coverage import propagation_transitions
from pointcloud_lab.inference_profile import projection_occupancy
from pointcloud_lab.propagation import BoundaryKPropagation, PrototypeCandidatePropagation
from scripts.collect_server_receipts import collect


class StoragePropagationReviewTests(unittest.TestCase):
    def test_disk_snapshot_deduplicates_hardlinks_and_uses_real_file_allocation(self):
        with TemporaryDirectory() as tmp:
            top = Path(tmp).resolve()
            run, inbox = top / "run", top / "inbox"
            pred = run / "jobs/score/result/frame_pred.npy"
            pred.parent.mkdir(parents=True)
            inbox.mkdir()
            with pred.open("wb") as stream:
                stream.seek(16 * 1024)
                stream.write(b"\x00")
            os.link(pred, pred.with_name("linked_pred.npy"))
            outside = top / "outside.pth"
            outside.write_bytes(b"outside")
            try:
                (run / "external.pth").symlink_to(outside)
            except OSError:
                pass
            jobs = [{"id": "score", "kind": "eval", "status": "running", "output": str(pred.parent.parent)}]
            write_json(run / "queue.json", {"jobs": jobs})
            before = (run / "queue.json").read_bytes()
            standard = collect(run, inbox)
            self.assertNotIn("disk_snapshot", read_json(standard / "progress.json"))
            receipt = collect(run, inbox, disk=True)
            scan = read_json(receipt / "progress.json")["disk_snapshot"]
            self.assertEqual(scan["hardlink_aliases_excluded"], 1)
            self.assertEqual(scan["evaluation_outputs"]["score"]["point_predictions"]["files"], 1)
            self.assertEqual(scan["unique_regular_files"]["logical_bytes"], len(before) + pred.stat().st_size)
            self.assertEqual(scan["forecast"]["modelled_artifacts"], {"dense_evaluation": 1})
            self.assertNotIn("model_weights", scan["categories"])
            old = disk_snapshot(run)
            (run / "new.log").write_bytes(bytes(5000))
            new = disk_snapshot(run)
            change = disk_delta(old, new)
            if hasattr(pred.stat(), "st_blocks"):
                self.assertEqual(change["allocated_bytes"], new["tree_allocated_bytes"] - old["tree_allocated_bytes"])
                self.assertEqual(change["logical_bytes"], 5000)
            else:
                self.assertIsNone(change)
            followup = collect(run, inbox, disk=True)
            received = read_json(followup / "progress.json")["disk_snapshot"]
            self.assertEqual(received.get("net_since_previous_valid"), change)
            self.assertEqual((run / "queue.json").read_bytes(), before)

    def test_resume_preview_protects_pause_and_active_run(self):
        with TemporaryDirectory() as tmp:
            runs = Path(tmp).resolve()
            run = runs / "run"
            current = run / "jobs/t/model/model_resume.pth"
            archived = run / "resources/pauses/p/outputs/t/model/model_last.pth"
            current.parent.mkdir(parents=True)
            archived.parent.mkdir(parents=True)
            current.write_bytes(b"resume")
            archived.write_bytes(b"resume and weights")
            write_json(run / "status.json", {"status": "running"})
            write_json(run / "queue.json", {"jobs": [
                {"id": "t", "kind": "train", "status": "running", "output": str(current.parents[1]),
                 "method": "control", "checkpoint_layout": "split", "dependencies": [],
                 "performance_pauses": [{"pause_id": "p", "archived_output": str(archived.parents[1])}]},
            ]})
            result = preview_resume_retention(run, runs)
            self.assertEqual(len(result["checkpoints"]), 2)
            self.assertTrue(all(not row["candidate"] for row in result["checkpoints"]))
            self.assertFalse((run / "retention_review.json").exists())
            self.assertTrue(archived.is_file())

    def test_boundary_controls_gradients_point_order_and_rejection(self):
        xyz = torch.tensor([[0., 0, 0], [0, .6, 0], [0, 1, 0], [0, .2, 0], [10, 0, 0]])
        feat = torch.arange(10, dtype=torch.float32).reshape(5, 2).requires_grad_()
        seen = torch.tensor([True, True, True, False, False])
        labels = torch.tensor([0, 1, 0, 1, 0])
        plain = BoundaryKPropagation(2, 8, "none", False).eval()
        hard = BoundaryKPropagation(2, 8, "geo_hard", False).eval()
        hard.load_state_dict(plain.state_dict())
        for m in (plain, hard):
            nn.init.eye_(m.proj.weight)
        b, _ = plain(feat, xyz, seen)
        a, _ = hard(feat, xyz, seen)
        torch.testing.assert_close(a[seen], feat[seen])
        torch.testing.assert_close(a[-1], feat[-1])
        self.assertFalse(torch.allclose(b[-1], feat[-1]))
        order = torch.tensor([3, 1, 0, 4, 2])
        shuffled, _ = plain(feat[order], xyz[order], seen[order])
        torch.testing.assert_close(shuffled, b[order])
        self.assertEqual(hard.statistics()["candidate_edges"], 6)
        soft = BoundaryKPropagation(2, 8, "sem_soft", True)
        nn.init.eye_(soft.proj.weight)
        output, supervision = soft(feat, xyz, seen, labels=labels)
        (output.sum() + supervision).backward()
        self.assertGreater(float(soft.edge[-1].weight.grad.norm()), 0)
        self.assertGreater(float(feat.grad.norm()), 0)
        soft.eval()
        first, _ = soft(feat, xyz, seen, labels=labels)
        second, _ = soft(feat, xyz, seen, labels=torch.roll(labels, 1))
        torch.testing.assert_close(first, second)
        empty, loss = soft(feat, xyz, torch.zeros_like(seen), labels=labels)
        torch.testing.assert_close(empty, feat)
        self.assertIsNone(loss)

    def test_prototype_candidates_and_wrong_confidence_accounting(self):
        features = torch.tensor([[1., 0], [1., 0], [0., 1], [0., 1], [1., .01]], requires_grad=True)
        visible = torch.tensor([True, True, True, True, False])
        scores = torch.tensor([[0., 8., 0], [0., 8., 0], [0., 0., 8.], [0., 0., 8.], [8., 3., 1.]])
        top = PrototypeCandidatePropagation(2, 3, "online", 3, 2, True).eval()
        coarse = PrototypeCandidatePropagation(2, 3, "super", 1, 2, True, superclasses=(0, 0, 1)).eval()
        for model in (top, coarse):
            nn.init.eye_(model.projection.weight)
            value = model(features, visible, scores)
            torch.testing.assert_close(value[visible], features[visible])
            self.assertGreater(float(value[-1, 0]), 1)
            self.assertEqual(model.statistics()["initial_class_absent"], [1, 0, 0])
            torch.testing.assert_close(model(features, torch.zeros_like(visible), scores), features)
            value.sum().backward(retain_graph=True)
            self.assertGreater(float(model.projection.weight.grad.norm()), 0)
        self.assertEqual(coarse.statistics()["superclass_accepted"], [1, 0, 0])
        before, after = np.zeros((3, 16)), np.zeros((3, 16))
        before[:, :2] = [[.7, .3], [.7, .3], [.5, .5]]
        after[:, :2] = [[.8, .2], [.3, .7], [.1, .9]]
        values = propagation_transitions(before, after, np.array([1, 1, 0]), np.ones(3, bool))
        self.assertEqual(values[2, 1], 1)
        self.assertEqual(values[3, 0], 1)
        self.assertEqual(values[6, 1], 1)

    def test_rectangular_roi_with_variable_camera_counts(self):
        mask = np.ones((2, 2), bool)
        coords = np.array([[[1, 1], [1, 1]], [[5, 1], [5, 4]]])
        report = projection_occupancy(mask, coords, 6, 6, 2, image_sizes=[(2, 6), (5, 6)])
        self.assertEqual(report["roi_boxes_xyxy_patch"], [[0, 0, 3, 1], [0, 0, 3, 3]])
        self.assertEqual(report["roi_patch_slots_estimate"], 12)
        empty = projection_occupancy(mask[:, :0], coords[:, :0], 6, 6, 2)
        self.assertEqual(empty["projection_nonempty_views"], 0)


if __name__ == "__main__":
    unittest.main()
