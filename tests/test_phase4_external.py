import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pointcloud_lab import campaign
from pointcloud_lab.common import read_json
from pointcloud_lab.phase4_campaign import command, expand
from pointcloud_lab.phase4_methods import POINT_PROBE_METHODS, SMALL_UPSAMPLER_CONTROL, SMALL_UPSAMPLER_SOURCES
from pointcloud_lab.proposal_metrics import evaluate_predictions, stream_semanticstf
from pointcloud_lab.semanticstf import WEATHER


SUITE = read_json(campaign.ROOT / "configs/training/phase4_b1_b25_suite.json")


class ExternalArmsTest(unittest.TestCase):
    def test_s14_matched_pair_and_missing_other_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            method = "b1_jafar_s14_official"
            resources = {"dinov2_s14_weight": str(root / "backbone"), "jafar_repo": str(root),
                         "jafar_commit": "pin", "jafar_s14_weight": str(root / "jafar")}
            (root / "backbone").touch()
            (root / "jafar").touch()
            protocols, jobs, pending = expand(SUITE, campaign.ROOT, root, ("EXP-B-UP-S14",), resources, method)
            self.assertEqual([job["method"] for job in jobs if job["kind"] == "train"],
                             [SMALL_UPSAMPLER_CONTROL, method])
            self.assertEqual(set(next(iter(protocols.values()))["methods"]),
                             {SMALL_UPSAMPLER_CONTROL, *SMALL_UPSAMPLER_SOURCES})
            self.assertFalse(pending)
            _, all_jobs, pending = expand(SUITE, campaign.ROOT, root, ("EXP-B-UP-S14",), resources)
            self.assertEqual({job["method"] for job in all_jobs}, {SMALL_UPSAMPLER_CONTROL, method})
            self.assertEqual(set(pending["EXP-B-UP-S14"]), set(SMALL_UPSAMPLER_SOURCES) - {method})

    def test_weather_deduplicates_training_and_uses_the_frozen_independent_token_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            groups = ("EXP-L2", "EXP-B-WEATHER", "EXP-D4")
            _, base, pending = expand(SUITE, campaign.ROOT, root, groups, {})
            self.assertIn("EXP-B-WEATHER", pending)
            self.assertTrue(any(job["kind"] == "cpu_diag" for job in base))
            (root / "val").mkdir()
            (root / "val/val.txt").write_text("".join(f"frame_{i},{WEATHER[i % len(WEATHER)]}\n"
                                                    for i in range(250)), encoding="utf-8")
            _, jobs, pending = expand(SUITE, campaign.ROOT, root, groups, {"semanticstf_root": str(root)})
            stf = [job for job in jobs if job.get("condition") == "stf_val"]
            self.assertNotIn("EXP-B-WEATHER", pending)
            self.assertEqual(len(stf), 5)
            self.assertEqual(sum(j["kind"] == "train" for j in jobs), sum(j["kind"] == "train" for j in base))
            by_id = {job["id"]: job for job in jobs}
            for job in stf:
                args = command(dict(job, gpu="0"), root, by_id, 6019)
                self.assertIn(str(root / "stf_tokens.json"), args)
                self.assertIn("250", args)
                self.assertIn("--metrics-only", args)

    def test_point_probe_runtime_and_checkpoint_block_only_affected_methods(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "utonia_tiny.pth"
            path.touch()
            resources = {"pointcept_ptv3_repo": str(root), "pointcept_ptv3_commit": "pin",
                         "utonia_tiny_weight": str(path)}
            with patch("pointcloud_lab.phase4_campaign.point_probe_runtime_error", return_value="incompatible Torch"):
                _, jobs, pending = expand(SUITE, campaign.ROOT, root, ("EXP-B-POINT-FM", "EXP-D4"), resources)
            self.assertIn("incompatible Torch", pending["EXP-B-POINT-FM"]["b8_utonia_tiny_pretrained"])
            self.assertFalse(any(job["kind"] == "train" for job in jobs))
            self.assertTrue(any(job["kind"] == "cpu_diag" for job in jobs))
            with patch("pointcloud_lab.phase4_campaign.point_probe_runtime_error", return_value=None):
                _, jobs, pending = expand(SUITE, campaign.ROOT, root, ("EXP-B-POINT-FM",), resources)
            trained = {job["method"] for job in jobs if job["kind"] == "train"}
            self.assertTrue({"b8_utonia_tiny_random", "b8_utonia_tiny_pretrained"} <= trained)
            self.assertNotIn("b8_concerto_pretrained", trained)
            self.assertIn("concerto_origin_weight", pending["EXP-B-POINT-FM"]["b8_concerto_pretrained"])

    def test_streamed_weather_scores_match_original_point_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = root / "val/labels"
            labels.mkdir(parents=True)
            names = [f"scene_{kind}" for kind in WEATHER]
            (root / "val/val.txt").write_text("".join(f"{name},{kind}\n" for name, kind in zip(names, WEATHER)),
                                              encoding="utf-8")
            rows = []
            for i, name in enumerate(names):
                np.asarray([1, 2, 0], dtype="<u4").tofile(labels / (name + ".label"))
                pred = torch.tensor([3, 1 if i < 2 else 9, 1])
                np.save(root / (name + "_pred.npy"), pred.numpy())
                rows.append((i, name, torch.nn.functional.one_hot(pred, 16), np.asarray([3, 1, -1])))
            cam = {"sensor2lidar_rotation": np.eye(3)}
            geometry = lambda _, name, *_unused: (np.ones((3, 3)), np.array([1, 2, 0]), np.array([1, 0, 0], bool))
            with (patch("pointcloud_lab.semanticstf.calibration", return_value=({"CAM_FRONT": cam}, (8, 8))),
                  patch("pointcloud_lab.semanticstf.frame_geometry", side_effect=geometry),
                  patch("pointcloud_lab.calibration.original_point_scores", return_value=iter(rows))):
                cached = evaluate_predictions({"semanticstf_root": str(root)}, names, root, "stf_val")
                streamed = stream_semanticstf(None, root, names)
            for metric in ("miou_pct", "macc_pct", "oa_pct", "per_class"):
                self.assertEqual(streamed[metric], cached[metric])
            for kind in WEATHER:
                self.assertEqual(streamed["groups"][kind]["miou_pct"], cached["groups"][kind]["miou_pct"])
                self.assertEqual(streamed["groups"][f"{kind}/visible"], cached["groups"][f"{kind}/visible"])
            self.assertEqual(streamed["frames"], len(WEATHER))

    @unittest.skipUnless(os.environ.get("POINTCLOUD_S14_TEST_PATHS"), "Official S/14 resources are optional")
    def test_published_s14_weights_update_ditr_projection_and_reload(self):
        from pointcloud_lab.unified_runner import verify_mock_ditr_method

        resources = read_json(os.environ["POINTCLOUD_S14_TEST_PATHS"])
        for method in (SMALL_UPSAMPLER_CONTROL, *SMALL_UPSAMPLER_SOURCES):
            with self.subTest(method=method):
                result = verify_mock_ditr_method(method, resources=resources)
                self.assertTrue(result["strict_reload"])
                self.assertGreater(result["updated_tensors"], 0)

    @unittest.skipUnless(os.environ.get("POINTCLOUD_POINT_PROBE_TEST_PATHS"), "Official point resources are optional")
    def test_official_point_probes_update_heads_and_reload(self):
        from pointcloud_lab.unified_runner import verify_mock_ditr_method

        resources = read_json(os.environ["POINTCLOUD_POINT_PROBE_TEST_PATHS"])
        for method, (preset, pretrained) in POINT_PROBE_METHODS.items():
            if pretrained and f"{preset}_weight" not in resources:
                continue
            with self.subTest(method=method):
                result = verify_mock_ditr_method(method, resources=resources)
                self.assertTrue(result["strict_reload"])
                self.assertGreater(result["updated_tensors"], 0)
