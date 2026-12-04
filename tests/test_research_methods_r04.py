"""CPU checks for individual r04 mechanisms and their registered controls."""
import unittest
from pathlib import Path

import torch

from pointcloud_lab.common import read_json
from pointcloud_lab.phase4_campaign import evaluation_contrast, expand
from pointcloud_lab.proposal_model import ProposalFusion, projection_std_tokens


ROOT = Path(__file__).resolve().parents[1]


class ScaleTests(unittest.TestCase):
    def test_token_control_matches_the_metric_template_at_equal_scale(self):
        template = ProposalFusion("p_offset_token_template", 2, 2, 4)
        metric = ProposalFusion("p_offset_metric", 2, 2, 4)
        original = ProposalFusion("p_offset", 2, 2, 4)
        with torch.no_grad():
            template.offset.bias.fill_(10)
        metric.load_state_dict(template.state_dict(), strict=True)
        original.load_state_dict(template.state_dict(), strict=True)
        args = (torch.ones(2, 2), torch.arange(128.).reshape(2, 8, 8),
                torch.full((2, 2), 4.), torch.full((2,), 10.), None,
                torch.zeros(2, dtype=torch.bool), None)
        normalized, weights, features = template.candidates(*args)
        metric_result = metric.candidates(*args, meters_per_token=torch.full((2, 2), .5))
        for a, b in zip((normalized, weights, features), metric_result):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        raw = original.candidates(*args)[0]
        self.assertGreater((raw - normalized).abs().max().item(), 1.)
        self.assertTrue(((normalized - 4.).abs() <= 1.).all())

    def test_covariance_matches_finite_differences_and_respects_flip(self):
        k = torch.tensor([[800., 0., 200.], [0., 720., 120.], [0., 0., 1.]], dtype=torch.float64)
        q = torch.tensor([2., 1., 10.], dtype=torch.float64)

        def project(p):
            xy = (k @ p)[:2] / p[2]
            return xy / 14

        pixel = project(q).unsqueeze(0) * 14
        distance = q[2:3]
        estimated = projection_std_tokens(pixel, distance, k, 14, point_dependent=True)[0]
        axes = torch.eye(3, dtype=torch.float64)
        translation = axes * .08
        rotation = torch.cross(axes, q.expand_as(axes), dim=-1) * torch.deg2rad(torch.tensor(.5))
        eps = 1e-4
        jac = torch.stack([(project(q + eps * change) - project(q - eps * change)) / (2 * eps)
                           for change in torch.cat((translation, rotation))])
        torch.testing.assert_close(estimated, jac.norm(dim=0).float(), rtol=2e-5, atol=2e-5)
        mirror = k.clone()
        mirror[0, :2].neg_()
        mirror[0, 2] = 511 - mirror[0, 2]
        pixel[:, 0] = 511 - pixel[:, 0]
        torch.testing.assert_close(estimated, projection_std_tokens(pixel, distance, mirror, 14, point_dependent=True)[0])

    def test_group_reports_the_scale_and_covariance_controls_and_deduplicates(self):
        spec = read_json(ROOT / "configs/training/research_methods_r04.json")
        _, jobs, pending = expand(spec, ROOT, ROOT / "r04-preview",
                                  ("EXP-R04-TOKEN-TEMPLATE", "EXP-R04-CALIBRATION-COVARIANCE"))
        self.assertFalse(pending)
        self.assertEqual(sum(j["kind"] == "train" for j in jobs), 5)
        self.assertEqual(sum(j["kind"] == "eval" for j in jobs), 30)
        for candidate, reference in (("p_offset_metric", "p_offset_token_template"),
                                     ("p_offset_cov_geometry", "p_offset_cov_constant")):
            eval_job = next(j for j in jobs if j["method"] == candidate and j.get("condition") == "clean")
            self.assertIn(reference, [evaluation_contrast(eval_job, g).get("control") for g in eval_job["groups"]])
