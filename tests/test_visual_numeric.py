from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from pointcloud_lab.common import read_json, write_json
from pointcloud_lab.first_update import grid_gradient_audit, trace_first_forward
from pointcloud_lab.phase4_campaign import command, expand
from pointcloud_lab.phase4_sampling import CorrespondenceAssignment
from pointcloud_lab.training_protocol import validate_protocol
from pointcloud_lab.visual_numeric import (FROZEN_REVISION, METHODS, STAGE, archive_frozen_sources, assignment_for_audit,
                                           compare_audits, mask_diagnostic_camera)
from scripts.check_visual_risk_queue import inspect


ROOT = Path(__file__).resolve().parents[1]


class DynamicOffsetTest(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(123)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(20261101)
            self.model = CorrespondenceAssignment("b12_dynamic", 3, 4, 3, chunk_size=1)
        self.maps = torch.randn((1, 2, 3, 9, 9), generator=generator)
        self.batch = {
            "coord": torch.zeros(2, 3),
            "feat": torch.randn((2, 4), generator=generator),
            "offset": torch.tensor([2]),
            "image_coord": torch.tensor([[[2.3, 2.7], [2.3, 2.7]], [[6.1, 5.2], [6.1, 5.2]]]),
            "image_mask": torch.tensor([[True, False], [False, False]]),
        }

    def gradients(self, model, maps, mask=None):
        model.zero_grad(set_to_none=True)
        data = dict(self.batch)
        if mask is not None:
            data["image_mask"] = mask
        maps = maps.detach().clone().requires_grad_()
        out = model(data, maps, 1, missing=maps.new_tensor([[.1, .2, .3]]))
        out.square().sum().backward()
        return out, data["lab_image_valid"], {
            **{name: param.grad for name, param in model.named_parameters()}, "maps": maps.grad,
        }

    def test_nonfinite_camera_and_missing_point_preserve_valid_gradients(self):
        expected, support, grad = self.gradients(self.model, self.maps)
        self.assertEqual(support.tolist(), [True, False])
        self.assertTrue(grad["offset.weight"].ne(0).any())
        self.assertTrue(grad["offset.bias"].ne(0).any())
        for invalid in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(invalid=invalid):
                maps = self.maps.clone()
                maps[:, 1] = invalid
                actual, mask, gradients = self.gradients(self.model, maps)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
                torch.testing.assert_close(mask, support)
                for name in grad:
                    torch.testing.assert_close(gradients[name], grad[name], rtol=1e-5, atol=1e-7)

    def test_all_candidates_rejected_when_visible_images_are_nonfinite(self):
        for invalid in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(invalid=invalid):
                maps = torch.full_like(self.maps, invalid)
                result, mask, gradients = self.gradients(self.model, maps, torch.ones_like(self.batch["image_mask"]))
                self.assertFalse(mask.any())
                torch.testing.assert_close(result, maps.new_tensor([[.1, .2, .3]]).expand_as(result))
                for gradient in gradients.values():
                    torch.testing.assert_close(gradient, torch.zeros_like(gradient))

    def test_partial_stencil_rejection_and_zero_weight_neighbour(self):
        assignment, _ = assignment_for_audit()
        model = assignment("b12_dynamic", 3, 4, 3)
        model.load_state_dict(self.model.state_dict())
        observed = {}

        def capture(name, *values):
            if name == "final_valid":
                observed[name] = values[0]

        model._lab_trace_candidates = capture
        # At this exact pixel (3, 3) the neighbour at (4, 4) has interpolation mass zero.
        self.batch["image_coord"][0, 0] = torch.tensor([3., 3.])
        maps = self.maps.clone()
        maps[0, 0, 0, 4, 4] = float("nan")
        result, mask, gradients = self.gradients(model, maps)
        stencil = observed["final_valid"][0, 0]
        self.assertFalse(stencil[0])
        self.assertGreater(int(stencil.sum()), 0)
        self.assertLess(int(stencil.sum()), len(stencil))
        self.assertTrue(result.isfinite().all() and mask[0])
        self.assertTrue(all(gradient.isfinite().all() for gradient in gradients.values()))
        self.assertTrue(gradients["offset.bias"].ne(0).any())

    def test_frozen_reproduces_bad_grid_gradient_clean_path_matches(self):
        with TemporaryDirectory() as directory:
            frozen_path = Path(directory) / "frozen"
            archive_frozen_sources(ROOT, frozen_path)
            frozen, metadata = assignment_for_audit(frozen_path)
            self.assertEqual(metadata["variant"], "frozen")
            old = frozen("b12_dynamic", 3, 4, 3, chunk_size=1)
            old.load_state_dict(self.model.state_dict())
            expected, expected_valid, expected_gradients = self.gradients(old, self.maps)
            actual, valid, gradients = self.gradients(self.model, self.maps)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(valid, expected_valid)
            for name, grad in gradients.items():
                torch.testing.assert_close(grad, expected_gradients[name], rtol=1e-5, atol=1e-7)

            self.maps[:, 1] = float("nan")
            holder = torch.nn.Module()
            holder.lab_phase4 = old
            api = SimpleNamespace(SerializedPooling=(), SerializedUnpooling=())
            with trace_first_forward(holder, api, self.batch, Path(directory), audit_assignment=True) as report:
                result = old(dict(self.batch), self.maps, 1)
            result.square().sum().backward()
            self.assertTrue(result.isfinite().all())
            self.assertFalse(old.offset.bias.grad.isfinite().all())
            self.assertIsNotNone(grid_gradient_audit(report)["first_nonfinite_hook"])
            self.assertEqual(report["first_nonfinite_boundary"], "assignment.raw_visual_features.cam1")
            self.assertEqual(report["first_uncontained_boundary"], "assignment.values_for_scoring")
            self.assertGreater(report["candidate_boundaries"]["sampled"]["invalid_nonfinite"], 0)
            self.assertFalse("_lab_trace_candidates" in old.__dict__)

            current, _ = assignment_for_audit()
            holder.lab_phase4 = current("b12_dynamic", 3, 4, 3, chunk_size=1)
            holder.lab_phase4.load_state_dict(self.model.state_dict())
            with trace_first_forward(holder, api, self.batch, Path(directory), audit_assignment=True) as report:
                result = holder.lab_phase4(dict(self.batch), self.maps, 1)
            result.square().sum().backward()
            self.assertEqual(report["first_nonfinite_boundary"], "assignment.raw_visual_features.cam1")
            self.assertIsNone(report["first_uncontained_boundary"])
            self.assertIsNone(grid_gradient_audit(report)["first_nonfinite_hook"])
            self.assertEqual(report["candidate_boundaries"]["sampled"]["invalid_nonfinite"], 0)


class VisualNumericPreparationTest(unittest.TestCase):
    def test_stage_is_opt_in_with_one_control_and_paired_commands(self):
        plan = read_json(ROOT / "configs/training/phase5_heterogeneous_suite.json")
        groups = ["STAGE1-DIAG-05", STAGE]
        with TemporaryDirectory() as directory:
            output = Path(directory)
            protocols, jobs, blocked = expand(plan, ROOT, output, groups)
            self.assertFalse(blocked)
            self.assertEqual(len(jobs), 15)
            self.assertTrue(all(job["kind"] == "gpu_diag" for job in jobs))
            self.assertNotIn(STAGE, expand(plan, ROOT, output)[0])
            self.assertEqual(validate_protocol(protocols[STAGE])["methods"], ["control", *METHODS])
            for method in METHODS:
                pair = [job for job in jobs if job["method"] == method]
                old, new = [command(dict(job, gpu="0"), output, {}, 6019) for job in pair]
                self.assertEqual(old.pop(), "--frozen-visual-source")
                old[old.index("--out") + 1] = new[new.index("--out") + 1]
                self.assertEqual(old, new)
            self.assertEqual(len(expand(plan, ROOT, output, [STAGE], method="b12_dynamic")[1]), 2)
        batch = {"image_mask": torch.ones(5, 6, dtype=torch.bool), "image": object()}
        original = batch.copy()
        mask_diagnostic_camera(batch)
        self.assertEqual(batch["image_mask"].sum().item(), 25)
        self.assertEqual(original["image_mask"].sum().item(), 30)
        self.assertIs(batch["image"], original["image"])

    def test_queue_inspection_reports_a_snapshot_without_writes(self):
        receipt = (ROOT / "records/server_uploads/phase4_full_20261130_r01"
                   / "20261202_130054_162070_UTC/progress.json")
        report = inspect(receipt)
        self.assertEqual(report["status_counts"]["pending"], 74)
        self.assertEqual(len(report["running_jobs"]), 2)
        self.assertTrue(all(not row["visual_risk"] for row in report["running_jobs"]))
        self.assertTrue(report["queue_unchanged_during_inspection"])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = root / "phase4_full_20261130_r01/queue.json"
            queue.parent.mkdir()
            jobs = read_json(receipt)["jobs"]
            train = next(job for job in jobs if job["id"] == "EXP-B-POINT__screen_b12_dynamic_train")
            train["status"] = "completed"
            job_output = queue.parent / "jobs" / train["id"]
            (job_output / "model").mkdir(parents=True)
            (job_output / "model/model_last.pth").touch()
            (job_output / "train.log").touch()
            write_json(queue, {"jobs": jobs})
            before = queue.read_bytes()
            result = inspect(queue, receipt=receipt)
            self.assertEqual(queue.read_bytes(), before)
            self.assertEqual(result["status_counts"]["completed"], 1)
            self.assertEqual(result["status_counts"]["pending"], 73)
            assets = result["completed_artifacts"][train["id"]]
            self.assertTrue(assets["evaluation_weights"]["present"] and assets["job_log"]["present"])
            self.assertFalse(assets["resume_weights"]["present"] or assets["terminal_receipt"]["present"])
            clean = next(row for row in result["pending_risk_tasks"] if row["id"].endswith("b12_dynamic_clean"))
            self.assertEqual(clean["dependency_state"], "ready")

    def test_pair_comparison_preserves_observed_failure_and_rejects_mismatched_pixels(self):
        fields = dict(method="b12_dynamic", attempt=1, amp=True, initial_seed=20261101,
                      input_fingerprint={"image_mask": "same"}, camera_mask_disabled_indices=[5],
                      checkpoint_identity={}, upstream_commit="pinned", upstream_config={},
                      initial_head={}, initial_assignment={}, torch_version="test", training_protocol={},
                      torch_cuda_version="test", cuda_device="test")
        frozen = dict(fields, visual_source={"variant": "frozen", "frozen_revision": FROZEN_REVISION},
                      amp_skipped=True)
        current = dict(fields, visual_source={"variant": "current"}, amp_skipped=False)
        result = compare_audits(frozen, current)
        self.assertTrue(result["matched"])
        self.assertTrue(result["frozen"]["amp_skipped"])
        self.assertFalse(result["current"]["amp_skipped"])
        current["input_fingerprint"] = {"image_mask": "changed"}
        self.assertEqual(compare_audits(frozen, current)["mismatches"], ["input_fingerprint"])


if __name__ == "__main__":
    unittest.main()
