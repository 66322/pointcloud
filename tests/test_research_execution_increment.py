import json
from collections import Counter
from pathlib import Path
import tempfile
import unittest

import torch

from pointcloud_lab import campaign, continuous_campaign, phase4_campaign, research_window
from pointcloud_lab.eval_conditions import RING
from pointcloud_lab.unified_runner import paired_view_batches, read_smoke_protocol
from scripts.prepare_research_increment import build_plan
from scripts.vino_first_update import view_batches


class ResearchExecutionIncrementTest(unittest.TestCase):
    def test_combined_real_nodes_and_maintenance_guard(self):
        suite = build_plan()
        groups = [stage["id"] for stage in suite["stages"]]
        protocols, jobs, _ = phase4_campaign.expand(suite, campaign.ROOT, Path("preview"), groups)
        self.assertEqual(Counter(j["kind"] for j in jobs), {"train": 21, "eval": 98})
        for method in ("p_asym_independent", "p_offset_metric", "p_offset"):
            self.assertEqual(sum(j["kind"] == "train" and j["method"] == method for j in jobs), 1)
        research_window.validate_selection(suite, groups, jobs, protocols)
        self.assertEqual(len(phase4_campaign.missing_required_reuse(suite, jobs)), 3)
        for job in jobs:
            if job["kind"] == "train" and job["method"] in {"p_center", "p_asym", "p_offset"}:
                job["status"] = "reused"
        self.assertFalse(phase4_campaign.missing_required_reuse(suite, jobs))
        changed = dict(protocols)
        phase = next(j["phase"] for j in jobs if j["kind"] == "train")
        changed[phase] = dict(protocols[phase], seed=19)
        with self.assertRaises(ValueError):
            research_window.validate_selection(suite, groups, jobs, changed)
        protocol = read_smoke_protocol(campaign.ROOT / "configs/training/research_methods_r04.json",
                                       "b25_route_support")
        self.assertEqual(protocol["het_training"], "random_one")

    def test_masks_preserve_proposal_geometry_and_actual_front_index(self):
        names = (*RING[1:], RING[0])
        optical = torch.eye(6, dtype=torch.bool)
        proposal = {"image_mask": optical, "lab_keep": torch.ones((1, 6), dtype=torch.bool)}
        cases = paired_view_batches(proposal, names, proposal=True)
        self.assertIs(cases["none"]["image_mask"], optical)
        self.assertEqual(cases["only_front"]["lab_keep"].nonzero().tolist(), [[0, 5]])
        native = paired_view_batches(proposal, names, proposal=False)
        self.assertEqual(native["only_front"]["image_mask"].nonzero().tolist(), [[5, 5]])
        self.assertFalse(native["none"]["image_mask"].any())

    def test_vino_view_pairs_keep_native_point_tensors(self):
        points = torch.rand(6, 7)
        visible = torch.eye(6, dtype=torch.bool)
        batch = {"feat": points, "lab_visible": visible}
        cases = view_batches(batch, True)
        self.assertIs(cases["none"]["feat"], points)
        self.assertEqual(cases["only_front"]["lab_visible"].nonzero().tolist(), [[0, 0]])
        self.assertFalse(cases["none"]["lab_visible"].any())
        self.assertEqual(view_batches(batch, False), {"point": batch})

    def test_increment_requires_original_stage_and_exact_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, frozen = Path(tmp) / "seq", Path(tmp) / "phase4"
            out.mkdir()
            records = frozen / "resources/maintenance"
            records.mkdir(parents=True)
            (out / "sequence.json").write_text(json.dumps({"stage": "frozen_phase4", "run": str(frozen)}))
            (records / "original.json").write_text(json.dumps({"status": "released", "id": "original"}))
            marker = {"status": "released", "id": "increment"}
            (records / "increment.json").write_text(json.dumps(marker))
            continuous_campaign.verify_released_increment(frozen, out, "original", "increment", marker)
            for change in ({"status": "paused"}, {"queue_sha256": "changed"}, {"abandoned": True}):
                with self.assertRaises(RuntimeError):
                    continuous_campaign.verify_released_increment(frozen, out, "original", "increment",
                                                                  dict(marker, **change))
