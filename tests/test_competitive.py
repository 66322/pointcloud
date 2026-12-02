from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from pointcloud_lab.autonomous import missing_point_ce, query_footprint, query_tokens
from pointcloud_lab.common import read_json
from pointcloud_lab.het_coverage import condition_description, selected_views
from pointcloud_lab.phase4_campaign import command, expand
from pointcloud_lab.phase4_data import surface_incidence_cosine
from pointcloud_lab.phase4_sampling import CorrespondenceAssignment, adaptive_depth_surface, view_consensus
from pointcloud_lab.receipt_index import comparison_pairs, job_context, plan_index
from pointcloud_lab.unified_runner import mock_ditr, verify_mock_ditr_method
from pointcloud_lab.validity import geometry_weighted_mean

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'configs/training/phase5_heterogeneous_suite.json'


class CompetitiveTest(unittest.TestCase):
    def test_first_update_queue_pairs_only_backend_and_uses_original_screen_budget(self):
        plan = read_json(PLAN)
        group = "STAGE1-DIAG-05"
        protocols, jobs, pending = expand(plan, ROOT, ROOT / "unused", [group], method="valid_both")
        self.assertEqual(pending, {})
        self.assertEqual([job["kind"] for job in jobs], ["gpu_diag"] * 3)
        self.assertEqual([job["method"] for job in jobs], ["control", "valid_both", "valid_both"])
        self.assertTrue(all(not job["dependencies"] for job in jobs))
        expected = read_json(ROOT / "configs/training/phase4_history_recovery.json")["screen_protocol"]
        self.assertEqual(protocols[group], dict(expected, workers=16, prefetch_factor=2))
        commands = [command(dict(job, gpu="0"), ROOT, {}, 6019) for job in jobs]
        self.assertTrue(all("--audit-first-update" in cmd for cmd in commands))
        self.assertEqual(commands[2][-1], "--legacy-visual-csr")
        self.assertNotIn("--legacy-visual-csr", commands[1])
        self.assertFalse(any(j["id"].startswith(group) for j in expand(plan, ROOT, ROOT / "unused")[1]))

    def test_first_update_trace_identifies_loss_and_releases_hooks(self):
        from pointcloud_lab.first_update import trace_first_forward

        class Loss(torch.nn.Module):
            def forward(self, logits):
                return logits.new_tensor(float("nan"))

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.seg_head = torch.nn.Identity()
                self.criteria = SimpleNamespace(criteria=[Loss()])

            def forward(self, batch):
                return {"loss": self.criteria.criteria[0](self.seg_head(batch["feat"]))}

        model = Model()
        api = SimpleNamespace(SerializedPooling=(), SerializedUnpooling=type("Unused", (), {}))
        batch = {"feat": torch.ones(2, 3), "image_coord": torch.tensor([[[float("inf"), 0.]]]),
                 "image_mask": torch.tensor([[False]])}
        with TemporaryDirectory() as directory:
            with trace_first_forward(model, api, batch, Path(directory)):
                self.assertTrue(torch.isnan(model(batch)["loss"]))
            receipt = read_json(Path(directory) / "first_step_trace.json")
        self.assertEqual(receipt["first_nonfinite_boundary"], "criteria.0.Loss")
        self.assertEqual(model.seg_head._forward_hooks, {})
        self.assertEqual(model.criteria.criteria[0]._forward_hooks, {})

    def test_first_batch_requires_actual_amp_update_and_nonvacuous_visual_isolation(self):
        from pointcloud_lab.first_update import first_batch_fingerprint, first_update_failure

        observed = {"observed_rows": 2, "unobserved_rows": 1, "unexpected_nonzero_rows": 0}
        audit = {"method": "valid_both", "finite_loss": True, "first_forward_finite": True,
                 "finite_unscaled_gradients": True, "point_backbone_gradient": True, "head_gradient_nonzero": True,
                 "first_attempt_updated": True, "segmentation_head_changed": True,
                 "visual_boundaries": {"masked_pool": [observed] * 4, "post_projection_mask": [observed] * 4}}
        self.assertIsNone(first_update_failure(audit))
        self.assertIn("AMP skipped", first_update_failure(dict(audit, first_attempt_updated=False)))
        audit["visual_boundaries"]["post_projection_mask"] = [dict(observed, unobserved_rows=0)] * 4
        self.assertIn("mixed observation support", first_update_failure(audit))
        audit["visual_boundaries"]["post_projection_mask"] = [dict(observed, unexpected_nonzero_rows=1)] * 4
        self.assertIn("Visual mask failed", first_update_failure(audit))
        a = torch.arange(6).reshape(2, 3)
        self.assertEqual(first_batch_fingerprint({"coord": a}), first_batch_fingerprint({"coord": a.clone()}))
        self.assertNotEqual(first_batch_fingerprint({"coord": a}), first_batch_fingerprint({"coord": a + 1}))

    def test_local_pca_incidence_is_neutral_on_unsupported_geometry(self):
        points = np.array([[.15, .15, .4], [.85, .15, .4], [.15, .85, .4], [.85, .85, .4],
                           [3.7, 2., .2]], dtype=np.float32)
        cameras = np.array([[.15, .15, 0], [-1., .15, .4]], dtype=np.float32)
        cosine = surface_incidence_cosine(points, cameras)
        np.testing.assert_allclose(cosine[0], [1., 0.], atol=1e-6)
        np.testing.assert_array_equal(cosine[-1], [1., 1.])
        self.assertEqual(surface_incidence_cosine(points, cameras[:0]).shape, (5, 0))

    def test_view_weights_ignore_invalid_and_share_isolated_mean_control(self):
        values = torch.tensor([[[1., 0.], [1., 0.], [-1., 0.], [float('nan'), float('nan')]],
                               [[3., 0.], [9., 0.], [2., 0.], [0., 0.]]])
        keep = torch.tensor([[True, True, True, False], [True, False, False, False]])
        weights = view_consensus(values, keep)
        self.assertGreater(float(weights[0, 0]), float(weights[0, 2]))
        torch.testing.assert_close(weights[1], torch.tensor([1., 0., 0., 0.]))
        maps = torch.tensor([[[[[1., 2.], [1., 2.]]], [[[4., 6.], [4., 6.]]]]])
        inputs = {'coord': torch.ones(2, 3), 'feat': torch.ones(2, 4), 'offset': torch.tensor([2]),
                  'image_mask': torch.tensor([[True, True], [True, False]]),
                  'image_coord': torch.tensor([[[2., 1.], [7., 0.]], [[0., 0.], [0., 0.]]]),
                  'lab_incidence': torch.tensor([[1., 0.], [1., 1.]])}
        results = {}
        for method in ('b23_valid_mean', 'b23_center_weighted', 'b23_incidence', 'b23_consensus'):
            results[method] = CorrespondenceAssignment(method, 1, 4, 16)(dict(inputs), maps, 4)
        self.assertTrue(all(float(values[1]) == 1. for values in results.values()))
        self.assertLess(float(results['b23_incidence'][0]), float(results['b23_valid_mean'][0]))
        self.assertLess(float(results['b23_center_weighted'][0]), float(results['b23_valid_mean'][0]))

    def test_optical_depth_adaptive_radius_changes_only_nearby_queries(self):
        raster = torch.full((1, 7, 7), float('inf'))
        raster[0, 3, 1] = 4
        raster[0, 3, 3] = 8
        view = torch.zeros(1, 1, 1, dtype=torch.long)
        grid = torch.full((2, 1, 1), 3, dtype=torch.long)
        optical_depth = torch.tensor([[8.], [60.]])
        out = adaptive_depth_surface(raster, view, grid, grid, optical_depth)
        torch.testing.assert_close(out.flatten(), torch.tensor([4., 8.]))
        self.assertEqual(selected_views(('a', 'b'), 'clean_shift_m4', 't'), ('a', 'b'))
        self.assertEqual(condition_description('clean_shift_m4')['post_transform_pixel_shift_x'], -4)

    def test_geometry_pool_keeps_invalid_mass_out_and_learns_finite_scale(self):
        values = torch.tensor([[-10., 2.], [3., 5.], [999., 999.]], requires_grad=True)
        mapping = torch.tensor([0, 0, 1])
        centers = torch.tensor([[.5, 0, 0], [4., 0, 0]])
        xyz = torch.tensor([[.5, 0, 0], [2.5, 0, 0], [4., 0, 0]])
        before = torch.tensor([1., 1., 0.])
        scale = torch.tensor(1., requires_grad=True)
        pooled, support = geometry_weighted_mean(values, mapping, centers, xyz, before, scale)
        self.assertLess(float(pooled[0, 0]), -3.5)
        torch.testing.assert_close(pooled[1], torch.zeros(2))
        self.assertEqual(float(support[1]), 0.)
        pooled.sum().backward()
        self.assertTrue(torch.isfinite(scale.grad) and scale.grad.abs() > 0)
        torch.testing.assert_close(values.grad[2], torch.zeros(2))

    def test_class_balancing_keeps_sample_set_and_handles_empty(self):
        scores = torch.tensor([[3., -1.], [3., -1.], [3., -1.], [3., -1.], [10., -1.]], requires_grad=True)
        labels = torch.tensor([0, 0, 0, 1, -1])
        mask = torch.ones(5, dtype=torch.bool)
        losses = F.cross_entropy(scores[:4], labels[:4], reduction='none')
        ordinary = missing_point_ce(scores, labels, mask, balanced=False)
        balanced = missing_point_ce(scores, labels, mask, balanced=True)
        torch.testing.assert_close(ordinary, losses.mean())
        torch.testing.assert_close(balanced, .5 * (losses[:3].mean() + losses[3]))
        balanced.backward()
        torch.testing.assert_close(scores.grad[-1], torch.zeros(2))
        empty = missing_point_ce(scores, labels, ~mask, balanced=True)
        self.assertEqual(float(empty), 0.)

    def test_query_footprints_respect_frame_and_empty_projections(self):
        xyz = torch.tensor([[.1, 0, 0], [.2, 0, 0], [.1, 0, 0], [15., 0, 0]])
        inputs = {'coord': xyz, 'offset': torch.tensor([4]), 'unmix3d_offset': torch.tensor([2, 4]),
                  'image_coord': torch.tensor([[[3., 1.]], [[3., 1.]], [[3., 1.]], [[3., 1.]]]),
                  'image_mask': torch.tensor([[True], [False], [True], [True]])}
        density = query_footprint(inputs, 8, 'autonomy_density_query')
        self.assertLess(float(density[0]), float(density[2]))
        ranges = query_footprint(inputs, 8, 'autonomy_range_query')
        self.assertLess(float(ranges[-1]), float(ranges[0]))
        _, api = mock_ditr()
        maps = torch.arange(12.).reshape(2, 1, 1, 2, 3)
        base, _, _ = query_tokens(inputs, maps, 8, api, 'autonomy_sparse_query')
        adjusted, valid, allocated = query_tokens(inputs, maps, 8, api, 'autonomy_density_query')
        torch.testing.assert_close(adjusted[1], torch.zeros(1))
        self.assertFalse(valid[1].any())
        self.assertTrue((base - adjusted).abs().max() > 0)
        self.assertEqual(allocated, 0)

    def test_feature_distillation_updates_student_without_deployment_images(self):
        for method in ('b19_lidar_linear', 'b19_lidar_mlp'):
            with self.subTest(method=method):
                result = verify_mock_ditr_method(method)
                self.assertTrue(result['strict_reload'] and result['student_head_updated'])
                self.assertGreater(result['distillation_points'], 0)
                self.assertFalse(result['visual_effect'])

    def test_queue_reuses_coverage_and_propagation_and_keeps_named_shifts(self):
        plan = read_json(PLAN)
        groups = ['STAGE2-PROP-01', 'EXP-P2-BoundaryK', 'STAGE2-CORR-01', 'STAGE5-COV-CURVE', 'EXP-HET-P1-C',
                  'STAGE2-DIST-01', 'STAGE5-COV-C1']
        protocols, jobs, pending = expand(plan, ROOT, ROOT / 'unused', groups)
        self.assertEqual(pending, {})
        self.assertEqual(len({j['id'] for j in jobs}), len(jobs))
        by_id = {row['id']: dict(row, gpu='0') for row in jobs}
        self.assertTrue(all('EXP-HET-P1-C' in j['groups'] for j in jobs if 'STAGE5-COV-CURVE' in j['groups']))
        shifts = [j for j in by_id.values() if j.get('het_model') == 'local_attention']
        self.assertEqual(Counter(j['condition'] for j in shifts), {'clean': 1, 'clean_shift_m4': 1, 'clean_shift_p4': 1})
        for row in shifts:
            self.assertIn(row['condition'], command(row, ROOT, by_id, 6019))
            self.assertEqual(protocols[by_id[row['train_job']]['phase']]['epochs'], 10)
        stages, planned, _ = plan_index(ROOT)
        contexts = {key: job_context(row, row, {}, stages) for key, row in planned[5].items()}
        gaps = [row for row in comparison_pairs(planned[5], planned[5], contexts)
                if row[1].startswith('STAGE') and len(row[3]) != 1]
        self.assertEqual(gaps, [])


if __name__ == '__main__':
    unittest.main()
