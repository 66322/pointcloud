from collections import Counter
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from pointcloud_lab import campaign, core_pool, phase4_campaign, review_handoff
from pointcloud_lab.common import write_json
from pointcloud_lab.metrics import CLASS_NAMES, LABEL_MAPPING_VERSION
from pointcloud_lab.redesign import LocalStructureResidual, appearance_consistency, residual_logits, visual_placebo
from pointcloud_lab.training_checkpoint import restore_training_checkpoint, save_training_checkpoint
from pointcloud_lab.training_models import install_treatment
from pointcloud_lab.unified_runner import mock_ditr, verify_update
from pointcloud_lab.validity import assign_patch_votes, unique_patch_mean, visual_mean


PROTOCOL = {"seed": 20261101, "camera_dropout": .2}


def network(method):
    build, api = mock_ditr()
    torch.manual_seed(44)
    model = build()
    return model, install_treatment(model, api, method, PROTOCOL, reloading=True)


def batch():
    generator = torch.Generator().manual_seed(4)
    coords = torch.tensor([[.1, .1, 0.], [.2, .1, 0.], [.9, .7, 0.], [.1, .1, 0.], [.2, .1, 0.]])
    return {"coord": coords, "grid_coord": (coords * 10).int(), "offset": torch.tensor([3, 5]),
            "feat": torch.rand(5, 4, generator=generator), "segment": torch.tensor([0, 1, 0, 2, 1]),
            "image": torch.rand(2, 2, 3, 64, 64, generator=generator),
            "image_coord": torch.tensor([[[30., 30.], [31., 31.]]] * len(coords)),
            "image_mask": torch.tensor([[True, True], [True, False], [True, False],
                                        [True, False], [False, False]])}


class RedesignMechanisms(unittest.TestCase):
    def test_autonomous_residual_updates_and_keeps_exact_blind_point_path(self):
        method = "autonomy_redesign_residual_isolated"
        model, _ = network(method)
        sample = batch()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        verify_update(model, sample, optimizer, require_point_update=True, parameter_target="lab_phase4.2.")
        restored, _ = network(method)
        restored.load_state_dict(model.state_dict(), strict=True)
        restored.eval()
        missing = dict(sample, image_mask=torch.zeros_like(sample["image_mask"]), lab_capture_point_reference=True)
        blinded = restored(missing)
        torch.testing.assert_close(blinded["seg_logits"], blinded["point_reference_logits"], rtol=0, atol=0)
        torch.testing.assert_close(blinded["seg_logits"],
                                   restored(dict(missing, image=torch.full_like(sample["image"], torch.nan)))["seg_logits"],
                                   rtol=0, atol=0)

    def test_isolated_residual_has_no_visual_loss_path_to_geometry(self):
        head = torch.nn.Linear(4, 2, bias=False)
        with torch.no_grad():
            head.weight.fill_(1.)
        visible = torch.tensor([True, False])
        visual = torch.tensor([[1., 2.], [torch.nan, torch.nan]])
        base = torch.ones(2, 2, requires_grad=True)
        geometry = torch.arange(4., requires_grad=True).reshape(2, 2)
        joint = residual_logits(head, geometry, visual, base, visible, isolated=False)
        protected = residual_logits(head, geometry, visual, base, visible, isolated=True)
        torch.testing.assert_close(joint, protected)
        torch.testing.assert_close(protected[~visible], base[~visible])
        grad, = torch.autograd.grad(joint[visible].sum(), geometry, retain_graph=True)
        self.assertGreater(float(grad.norm()), 0)
        geom_grad, base_grad, visual_grad = torch.autograd.grad(
            protected[visible].sum(), (geometry, base, head.weight), allow_unused=True)
        self.assertIsNone(geom_grad)
        torch.testing.assert_close(base_grad, torch.zeros_like(base))
        self.assertGreater(float(visual_grad.norm()), 0)

    def test_placebos_preserve_each_camera_feature_marginal_or_mean(self):
        maps = torch.arange(60.).reshape(2, 2, 3, 1, 5)
        extract = lambda _, _data: (maps, None, 14)
        permutation, _, patch = visual_placebo(extract, "within_camera", 20261101)(None, {})
        mean, _, _ = visual_placebo(extract, "camera_mean", 20261101)(None, {})
        self.assertEqual(patch, 14)
        self.assertFalse(torch.equal(permutation, maps))
        torch.testing.assert_close(permutation.sort(-1).values, maps)
        torch.testing.assert_close(mean, maps.mean(-1, keepdim=True).expand_as(maps))

    def test_blur_extra_loss_updates_the_shared_adapter_and_resumes(self):
        data = batch()
        model, policy = network("redesign_blur_consistency")
        exposed, _ = network("redesign_blur_exposed")
        pair = dict(data, lab_validate_appearance=True, lab_mechanism_stats=True)
        control = exposed(pair)
        result = model(pair)
        self.assertGreater(float(result["lab_appearance_loss"]), 0.)
        torch.testing.assert_close(result["loss"] - result["lab_appearance_loss"], control["loss"])
        torch.testing.assert_close(result["seg_logits"], control["seg_logits"])
        model.eval()
        self.assertNotIn("lab_appearance_loss", model(data))
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, .01, total_steps=10)
        method = "redesign_blur_consistency"
        verify_update(model, data, optimizer, require_point_update=True, mechanism=method)
        scheduler.step()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pth"
            save_training_checkpoint(path, model, optimizer, scheduler, None, policy,
                                     method=method, protocol=PROTOCOL, epoch=0, next_batch=1, attempts=1, updates=1)
            restored, restored_policy = network(method)
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=.01)
            restored_scheduler = torch.optim.lr_scheduler.OneCycleLR(restored_optimizer, .01, total_steps=10)
            cursor = restore_training_checkpoint(path, restored, restored_optimizer, restored_scheduler, None,
                                                 restored_policy, method=method, protocol=PROTOCOL)
            self.assertEqual(cursor, (0, 1, 1, 1))
            self.assertEqual(restored_scheduler.get_last_lr(), scheduler.get_last_lr())
            for candidate, state in ((model, optimizer), (restored, restored_optimizer)):
                verify_update(candidate, data, state, require_point_update=True, mechanism=method)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, restored.state_dict()[key])
        student = torch.ones((1, 1, 2, 2, 2), requires_grad=True)
        target = torch.zeros_like(student, requires_grad=True)
        empty = torch.zeros((1, 1, 2, 2), dtype=torch.bool)
        appearance_consistency(student, target, empty).backward()
        self.assertIsNone(target.grad)
        self.assertEqual(torch.count_nonzero(student.grad), 0)

    def test_valid_only_projection_isolates_batchnorm_and_accepts_single_row(self):
        data = batch()
        model, _ = network("valid_isolated")
        initial = model.backbone.dec[0].proj_image_feat[1].running_mean.clone()
        model(data)["loss"].backward()
        with_vision = model.backbone.dec[0].proj_image_feat[1].running_mean.clone()
        self.assertFalse(torch.equal(with_vision, initial))
        masks = torch.zeros_like(data["image_mask"])
        masks[0, 0] = True
        sample = dict(data, image_mask=masks)
        self.assertTrue(model(sample)["loss"].isfinite())
        torch.testing.assert_close(model.backbone.dec[0].proj_image_feat[1].running_mean, with_vision)
        missing = dict(data, image_mask=torch.zeros_like(masks))
        torch.testing.assert_close(model.eval()(missing)["seg_logits"],
                                   model(dict(missing, image=-missing["image"]))["seg_logits"])

    def test_patch_votes_do_not_count_repeated_points_or_merge_frames(self):
        maps = torch.tensor([0., 6., 4., 10.]).reshape(2, 1, 1, 1, 2).requires_grad_()
        coordinates = torch.tensor([0, 0, 1, 0, 1, 1.])
        data = {"offset": torch.tensor([3, 6]),
                "image_coord": torch.stack((coordinates, torch.zeros_like(coordinates)), dim=-1)[:, None]}
        valid = torch.ones(6, 1, dtype=torch.bool)
        assigned = assign_patch_votes(data, maps, 1, valid)
        inverse = torch.tensor([0, 0, 1, 2, 2, 2])
        _, _, lineage = unique_patch_mean(data["lab_patch_lineage"], inverse, 3)
        pooled, count, _ = unique_patch_mean(lineage, torch.tensor([0, 0, 1]), 3)
        torch.testing.assert_close(count, torch.tensor([2, 2, 0]))
        torch.testing.assert_close(pooled.flatten(), torch.tensor([3., 7., 0.]))
        repeated = visual_mean(assigned, torch.tensor([0, 0, 0, 1, 1, 1]), 3, valid[:, 0].long(), "support_mean")
        torch.testing.assert_close(repeated.flatten(), torch.tensor([2., 8., 0.]))
        pooled.sum().backward()
        torch.testing.assert_close(maps.grad.flatten(), torch.full((4,), .5))

    def test_lss_starts_at_base_and_reads_only_local_frame_geometry(self):
        base, _ = network("b9_fresh_lidar")
        model, _ = network("ptv3_redesign_lss")
        data = batch()
        before = model.eval()(data)["seg_logits"]
        torch.testing.assert_close(before, base.eval()(data)["seg_logits"])
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        verify_update(model, data, optimizer, require_point_update=True, mechanism="ptv3_redesign_lss")
        uv = model.lab_phase4["local_structure"]
        self.assertIsInstance(uv, LocalStructureResidual)
        embeddings = torch.ones(5, 16)
        coords = data["coord"].clone()
        output = uv(embeddings, coords, data["offset"])
        coords[4, 0] += .6
        other_frame = uv(embeddings, coords, data["offset"])
        torch.testing.assert_close(output[:3], other_frame[:3])
        self.assertFalse(torch.equal(output[3:], other_frame[3:]))
        self.assertFalse(torch.equal(before, model.eval()(data)["seg_logits"]))


class DecemberQueueTests(unittest.TestCase):
    def test_optional_candidate_dependency_failure_leaves_other_jobs_eligible(self):
        self.assertTrue(campaign.shared_runtime_failure("ModuleNotFoundError: No module named 'spconv'"))
        self.assertTrue(campaign.shared_runtime_failure("CUDA error: uncorrectable ECC error encountered"))
        self.assertFalse(campaign.shared_runtime_failure("ModuleNotFoundError: No module named 'natten'"))
        self.assertFalse(campaign.shared_runtime_failure("CUDA out of memory while querying a candidate"))

    def test_actual_configs_bind_controls_probes_and_placebo_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory).resolve()
            plan, selection, selected = core_pool.build("december", output)
            groups = selection["groups"]
            protocols, jobs, _ = phase4_campaign.expand(plan, campaign.ROOT, output, groups)
            jobs = review_handoff.select_jobs(jobs, selection["job_ids"])
            self.assertEqual(Counter(j["kind"] for j in jobs), Counter(selection["counts"]))
            whitelist = review_handoff.report_rows(selected)
            grant = {"whitelist": whitelist, "out": str(output)}
            approved, missing = review_handoff.restrict(grant, jobs)
            self.assertEqual(len(approved), len(selected))
            self.assertFalse(missing)
            placebo = next(dict(job, gpu="1") for job in approved if job.get("visual_placebo") == "camera_mean")
            cmd = phase4_campaign.command(placebo, output, {}, 6019)
            self.assertIn("--scene-confusions", cmd)
            self.assertEqual(cmd[cmd.index("--visual-placebo") + 1], placebo["visual_placebo"])
            self.assertEqual(cmd[cmd.index("--gpu") + 1], "1")
            with self.assertRaises(ValueError):
                review_handoff.restrict(grant, [dict(placebo, visual_placebo="real")])
            names = {job["id"]: job for job in approved}
            gate = names["REDESIGN-M1-APPEARANCE__redesign_blur_exposed_clean_shift_p4"]
            self.assertEqual(len(gate["scene_gate"]), 2)
            self.assertTrue({rule["reference"] for rule in gate["scene_gate"]} <= set(gate["dependencies"]))
            self.assertIn("no valid paired evidence", review_handoff.check_scene_gate(gate, names)[1])
            good = np.eye(16, dtype=int) * 100
            degraded = good.copy()
            degraded[0, 0], degraded[0, 1] = 55, 45
            for rule, condition in zip(gate["scene_gate"], ("clean", "redesign_blur")):
                for side in ("reference", "candidate"):
                    path = Path(names[rule[side]]["output"])
                    path.mkdir(parents=True)
                    matrix = degraded if condition == "redesign_blur" and side == "reference" else good
                    points = {"scene0": 1600, "scene1": 1600}
                    write_json(path / "scene_confusions.json", {
                        "schema": "nuscenes_scene_confusion_v1", "scope": "full_registered_val",
                        "frames": 6019, "ordered_frame_sha256": "fixture-frames", "original_points_sha256": "fixture-points",
                        "label_mapping_version": LABEL_MAPPING_VERSION, "class_names": list(CLASS_NAMES),
                        "evaluation": {"condition": condition}, "scene_frames": {"scene0": 3009, "scene1": 3010},
                        "scene_points": points, "scene_confusions": {scene: matrix.ravel().tolist() for scene in points},
                    })
            evidence, failure = review_handoff.check_scene_gate(gate, names)
            self.assertIsNone(failure)
            self.assertGreater(evidence[1]["delta_miou_pp"], .3)
            train = names["REDESIGN-D1-VOTES__redesign_patch_votes_train"]
            self.assertIn("REDESIGN-D1-VOTES__redesign_point_votes_train", plan["review_controls"][train["id"]])
            protocol = protocols[train["phase"]]
            self.assertEqual((protocol["batch_size"], protocol["seed"], protocol["epochs"]), (6, 20261101, 10))
            grant.update(first_updates={train["id"]: 0}, source="pinned", paths_sha256="registered")
            staged = review_handoff.hold_unqualified([train], {}, grant, qualify_at_dispatch=True)
            self.assertEqual(staged, {train["id"]: 0})
            train_cmd = phase4_campaign.command(dict(train, gpu="1"), output, names, 6019)
            wrapped = review_handoff.qualification_command(train_cmd, output, train, 0, grant)
            self.assertEqual(wrapped[-len(train_cmd):], train_cmd)
            with self.assertRaises(ValueError):
                review_handoff.qualification_command(train_cmd, output, train, 1, grant)


class NewBranchMechanismTests(unittest.TestCase):
    def test_slot_windows_never_mix_physical_frames_and_skip_undersupported_windows(self):
        import torch
        from types import SimpleNamespace
        from pointcloud_lab.local_slots import LocalSlotHead

        torch.manual_seed(11)
        head = LocalSlotHead(8, 3, "ancestor", width=8)
        features = torch.rand(9, 8, requires_grad=True)
        point = SimpleNamespace(feat=features, serialized_depth=2,
                                serialized_code=torch.tensor([[0] * 8 + [64]]))
        offsets = torch.tensor([4, 9])
        logits, penalty = head(point, offsets)
        perturbed = SimpleNamespace(**vars(point))
        perturbed.feat = torch.cat((features[:4], features[4:] + 8))
        new_logits, _ = head(perturbed, offsets)
        torch.testing.assert_close(logits[:4], new_logits[:4])
        torch.testing.assert_close(logits[-1], torch.zeros(3))
        before = head.queries.detach().clone()
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3)
        (logits.square().mean() + penalty).backward()
        self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in head.parameters()))
        optimizer.step()
        self.assertFalse(torch.equal(before, head.queries))

    def test_spcd_initializes_to_zero_and_learns_only_on_valid_projections(self):
        import torch
        from pointcloud_lab.subpatch import SubpatchResidual, patch_geometry

        torch.manual_seed(12)
        geometry = patch_geometry(torch.tensor([[-.25, -.25], [.25, -.25], [0., 0.]]),
                                  torch.tensor([5., 20., 8.]), torch.tensor([1, 1, 2]), 14)
        self.assertGreater(geometry[0, 4].item(), 0)
        torch.testing.assert_close(geometry[0], geometry[1])
        torch.testing.assert_close(geometry[2, 4:], torch.zeros(2))
        adapter = SubpatchResidual(4, 6, subpatch=True, use_geometry=True, rank=8)
        maps = torch.randn(1, 1, 4, 2, 2)
        sample = {"offset": torch.tensor([3]), "lab_depth": torch.tensor([[5.], [20.], [8.]]),
                  "image_coord": torch.tensor([[[2., 2.]], [[11., 2.]], [[100., 100.]]]),
                  "image_mask": torch.ones(3, 1, dtype=torch.bool)}
        rows, coeff = adapter.encode(sample, maps, 14)
        self.assertEqual(rows.tolist(), [0, 1])
        residual = adapter.basis(coeff)
        torch.testing.assert_close(residual, torch.zeros_like(residual))
        residual.sum().backward()
        self.assertGreater(adapter.coefficients[-1].weight.grad.abs().sum().item(), 0)
        rows, coeff = adapter.encode(dict(sample, image_mask=sample["image_mask"] & False), maps, 14)
        self.assertEqual((len(rows), len(coeff)), (0, 0))


if __name__ == "__main__":
    unittest.main()
