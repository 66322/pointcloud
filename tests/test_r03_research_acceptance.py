from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pointcloud_lab import campaign, phase4_campaign
from pointcloud_lab.common import read_json, write_json
from pointcloud_lab.het_coverage import PropagationEvaluation
from pointcloud_lab.neighbors import neighbor_backend, pointops_neighbors, research_neighbors
from pointcloud_lab.point_branch import exact_neighbors
from pointcloud_lab.phase4_hooks import record_recovery
from pointcloud_lab.phase4_methods import SLOT_METHODS
from pointcloud_lab.unified_runner import FRESH_SMOKE_METHODS, read_smoke_protocol, smoke_resources, verify_update
from test_r02_points import batch, model
from test_r02_pmm import build_method, hide_second, multimodal


PLAN = campaign.ROOT / "configs/training/research_model_r02.json"


class ResearchAcceptanceTests(unittest.TestCase):
    def test_all_registered_smoke_protocols_use_effective_group_lr(self):
        suite = read_json(PLAN)
        for stage in suite["stages"]:
            methods = set(stage["pairs"]) | set(stage["pairs"].values())
            for method in methods:
                with self.subTest(stage=stage["id"], method=method):
                    protocol = read_smoke_protocol(PLAN, method)
                    self.assertEqual((protocol["batch_size"], protocol["seed"], protocol["epochs"]), (6, 20261101, 2))
                    self.assertEqual(protocol["max_lr"], .0002 if stage["id"] in {
                        "EXP-R02-C33-ANCHORUP", "EXP-R02-B3-PROJECTION"} else .002)
        self.assertIn("anchorup_weight", smoke_resources("b1_anchorup_l14_official")["paths_keys"])
        self.assertIn("autonomy_c0_pt_run", smoke_resources("autonomy_c_pmm")["paths_keys"])
        self.assertNotIn("weight", smoke_resources("ptv3_b34_boundary")["paths_keys"])

    def test_stage2_shares_one_ptv3_baseline_in_same_execution(self):
        older = read_json(campaign.ROOT / "configs/training/phase5_heterogeneous_suite.json")
        r02 = read_json(PLAN)
        groups = ("STAGE2-PT-01", "EXP-R02-B33-PTV3", "EXP-R02-B34-PTV3")
        suite = dict(r02, stages=[*older["stages"], *r02["stages"]])
        _, jobs, _ = phase4_campaign.expand(suite, campaign.ROOT, Path("preview"), groups)
        baseline = [job for job in jobs if job["method"] == "b9_fresh_lidar"]
        self.assertEqual(len(baseline), 2)
        for job in baseline:
            self.assertEqual(set(job["groups"]), set(groups))

    def test_reuse_completed_stage2_weight_even_when_new_validation_tokens_differ(self):
        with TemporaryDirectory() as tmp:
            prior, new = (Path(tmp) / key for key in ("stage2", "r03"))
            source = prior / "jobs" / "ptv3"
            (source / "model").mkdir(parents=True)
            (source / "model/model_last.pth").touch()
            for run in (prior, new):
                (run / "code").mkdir(parents=True)
                write_json(run / "code/snapshot.json", {"source_git": {"sha": "same", "dirty": ""}})
            protocol = read_smoke_protocol(PLAN, "b9_fresh_lidar")
            write_json(prior / "tokens.json", ["old-token"])
            write_json(prior / "paths.json", {"data_root": "same"})
            write_json(prior / "queue.json", {"jobs": [dict(id="ptv3", kind="train", method="b9_fresh_lidar",
                                                           output=str(source), status="completed")]})
            write_json(source / "experiment.json", {"method": "b9_fresh_lidar", "protocol": protocol})
            write_json(source / "status.json", {"status": "completed"})
            write_json(source / "provenance.json", {"steps_per_epoch": 2})
            write_json(new / "new_protocol.json", protocol)
            train = dict(id="train", kind="train", method="b9_fresh_lidar", status="pending",
                         proposal=False, phase="new", groups=["EXP-R02-B33-PTV3"])
            evaluate = dict(id="eval", kind="eval", train_job="train", status="pending")
            paths = {"data_root": "same"}
            write_json(source / "summary.json", {"epochs": 2, "attempts": 1, "optimizer_updates": 1, "amp_skipped_steps": 0})
            self.assertEqual(phase4_campaign.reuse_prior(new, prior, [train, evaluate], paths, ["new-token"]), [])
            write_json(source / "summary.json", {"epochs": 2, "attempts": 4, "optimizer_updates": 4, "amp_skipped_steps": 0})
            self.assertEqual(phase4_campaign.reuse_prior(new, prior, [train, evaluate], paths, ["new-token"]), ["train"])
            self.assertEqual((train["output"], evaluate["status"]), (str(source), "pending"))

    def test_maintenance_only_patch_keeps_matching_training_snapshots_reusable(self):
        with TemporaryDirectory() as tmp:
            prior, new = (Path(tmp) / label for label in ("prior", "new"))
            assignment = Path("configs/experiments/default_assignment.json")
            trainer = Path("pointcloud_lab/train.py")
            for run in (prior, new):
                for resource in (trainer, assignment):
                    dest = run / "code" / resource
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes((campaign.ROOT / resource).read_bytes())
                (run / "code/pointcloud_lab/research_window.py").write_text(run.name, encoding="utf-8")
            self.assertTrue(phase4_campaign.same_runtime_snapshot(new, prior))
            (new / "code" / trainer).write_text("# Different trainer", encoding="utf-8")
            self.assertFalse(phase4_campaign.same_runtime_snapshot(new, prior))

    def test_real_smoke_verifier_observes_zero_initialized_detail_and_boundary_gradients(self):
        for method in sorted(FRESH_SMOKE_METHODS - {"b9_fresh_lidar", "autonomy_lite_only"}):
            with self.subTest(method=method):
                network, _ = model(method)
                optimizer = torch.optim.AdamW(network.parameters(), lr=.01, weight_decay=0.)
                inputs = batch()
                if method in SLOT_METHODS:
                    # The first frame occupies one ancestor window; the
                    # second has too few points for grouped semantic slots.
                    inputs["grid_coord"] = inputs["grid_coord"] // 8
                result = verify_update(network, inputs, optimizer, require_point_update=True, mechanism=method)
                self.assertTrue(result["point_head_updated"])
                self.assertTrue(result["point_backbone_parameter_updated"])
                if method.startswith("ptv3_b33"):
                    self.assertTrue(result["mechanism"]["mechanism_head_updated"])
                    self.assertFalse(network.lab_phase4["point_detail"].mlp[0].weight.grad.any())
                elif method == "ptv3_b34_boundary":
                    self.assertGreater(result["mechanism"]["boundary_feature_gradient_delta_l2"], 0.)
                    self.assertEqual(result["mechanism"]["boundary_points"], 3.)
                    with patch("pointcloud_lab.unimodal.research_neighbors", side_effect=AssertionError("inference search")):
                        self.assertNotIn("lab_boundary_loss", network.eval()(batch()))
                elif method in SLOT_METHODS:
                    self.assertTrue(result["mechanism"]["mechanism_head_updated"])
                else:
                    self.assertTrue(result["mechanism"]["mechanism_head_updated"])
                    self.assertFalse(network.lab_phase4["local_structure"].net[0].weight.grad.any())

    def test_pmm_probes_report_real_targets_and_no_update_in_zero_control(self):
        for method in ("autonomy_c_pmm", "autonomy_c_pmm_zero"):
            with self.subTest(method=method):
                network, _ = build_method(method)
                with patch("pointcloud_lab.autonomous.partial_camera_data", side_effect=hide_second):
                    result = verify_update(network, multimodal(), torch.optim.AdamW(network.parameters(), lr=.01),
                                           require_point_update=True, mechanism=method)["mechanism"]
                self.assertEqual(result["pmm_teacher_calls"], 1.)
                self.assertEqual(result["pmm_target_points"], 3.)
                self.assertEqual(result["mechanism_head_updated"], method == "autonomy_c_pmm")

    def test_visual_recovery_telemetry_is_bounded_and_preserves_gradient(self):
        encoder = torch.nn.Identity().eval()
        encoder.lab_recovery_audit = []
        maps = torch.rand(1, 1, 1, 2, 3, requires_grad=True)
        with torch.no_grad():
            for _ in range(7):
                record_recovery(encoder, maps, lambda: maps.repeat_interleave(2, -1))
        output = record_recovery(encoder, maps, lambda: maps.repeat_interleave(2, -1))
        output.sum().backward()
        self.assertEqual(len(encoder.lab_recovery_audit), 5)
        self.assertEqual(encoder.lab_recovery_audit[0]["output_hw"], [2, 6])
        torch.testing.assert_close(maps.grad, torch.full_like(maps, 2.))

    def test_same_weight_propagation_reference_keeps_direct_predictions_and_uses_native_labels(self):
        data = multimodal()
        data["image_mask"][1] = False
        with patch("pointcloud_lab.autonomous.load_c0"):
            network, _ = build_method("autonomy_c_prop_fixed")
        network.lab_phase4[-1].weight.data.normal_()
        network.eval()
        out = network(dict(data, lab_capture_pre_propagation=True, lab_capture_propagation_support=True))
        direct, received = out["lab_direct_support"], out["lab_propagated_support"]
        self.assertTrue(direct[0] and received[1])
        self.assertTrue(torch.equal(out["seg_logits"][direct], out["pre_propagation_logits"][direct]))
        self.assertFalse(torch.equal(out["seg_logits"][received], out["pre_propagation_logits"][received]))
        no_image = network(dict(data, image_mask=torch.zeros_like(data["image_mask"]),
                                lab_capture_pre_propagation=True, lab_capture_propagation_support=True))
        torch.testing.assert_close(no_image["seg_logits"], no_image["pre_propagation_logits"])
        self.assertFalse(no_image["lab_propagated_support"].any())

        accumulator = PropagationEvaluation([str(k) for k in range(19)])
        eye = np.eye(19)
        accumulator.add(eye[[18, 5, 7]], eye[[18, 17, 4]], np.array([18, 17, 7]),
                        np.array([[True, False], [False, True], [False, True]]), {"all": np.ones(3, dtype=bool)})
        summary = accumulator.result()["groups"]["all"]
        self.assertEqual(summary["point_counts"]["blind_points_receiving_propagation"], 2)
        self.assertEqual((summary["recovered"][17], summary["degraded"][7]), (1., 1.))


def stand_in_pointops(k, source, src_end, query, query_end):
    assert src_end.tolist() == [len(source)] and query_end.tolist() == [len(query)]
    d2 = (source[None] - query[:, None]).square().sum(-1)
    distances, indices = d2.topk(k, largest=False)
    return indices.int(), distances.sqrt()


class NeighborCandidateTests(unittest.TestCase):
    def test_reference_distances_indices_self_ties_empty_short_and_radius(self):
        keys = torch.tensor([[0., 0, 0], [-2., 0, 0], [2., 0, 0], [2.00001, 0, 0], [0., 0, 0]])
        query = keys[[0, 2, 3]]
        for q, src, k in ((query, keys, 3), (query, keys, 12), (query[:0], keys, 4), (query, keys[:0], 4)):
            with self.subTest(keys=len(src), query=len(q), k=k):
                candidate, indices = pointops_neighbors(q, src, k, operation=stand_in_pointops)
                reference, expected = exact_neighbors(q, src, k)
                torch.testing.assert_close(candidate, reference, rtol=0, atol=0)
                torch.testing.assert_close(indices, expected, rtol=0, atol=0)
                self.assertTrue(torch.equal(candidate <= 2., reference <= 2.))

    def test_backend_only_switches_with_explicit_context(self):
        xyz = batch()["coord"]
        with patch("pointcloud_lab.neighbors.pointops_neighbors", side_effect=AssertionError("candidate selected")):
            research_neighbors(xyz, xyz, 2)
            with self.assertRaisesRegex(AssertionError, "candidate selected"), neighbor_backend("compare"):
                research_neighbors(xyz, xyz, 2)
            research_neighbors(xyz, xyz, 2)
        with self.assertRaisesRegex(RuntimeError, "indices"):
            pointops_neighbors(xyz, xyz, 2, operation=lambda *_: (torch.full((len(xyz), 3), -1), None))
