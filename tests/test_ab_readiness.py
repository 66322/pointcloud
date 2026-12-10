from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pointcloud_lab import campaign, official_ptv3, official_ptv3_identity
from pointcloud_lab.common import sha256, write_json
from pointcloud_lab.core_pool import build
from pointcloud_lab.phase4_campaign import expand, reuse_registered
from pointcloud_lab.review_handoff import report_rows, restrict


class ABReadinessTest(unittest.TestCase):
    def test_blocked_comparison_control_leaves_independent_training_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "candidate"
            assets = {}
            for key in ("data_root", "ditr_root", "hf_cache", "info", "config", "weight"):
                path = root / key
                (path.mkdir if key.endswith(("root", "cache")) else path.touch)()
                assets[key] = str(path)
            plan, selection, nominal = build("ab", out)
            _, actual, pending = expand(plan, campaign.ROOT, out, selection["groups"], assets)
            usable, unavailable = restrict({"whitelist": report_rows(nominal), "out": str(out)}, actual)
            self.assertEqual((len(usable), len(unavailable)), (54, 34))
            self.assertIn("EXP-B-POINT-FM", pending)
            by_id = {j["id"]: j for j in usable}
            by_id["EXP-R02-C33-ANCHORUP__control_train"]["status"] = "blocked"
            candidate = by_id["EXP-R02-C33-ANCHORUP__b1_grid_2x_linear_train"]
            self.assertEqual(campaign.dependency_state(candidate, by_id), "ready")
            self.assertEqual(by_id["STAGE2-IMG-02__autonomy_dense_query_train"]["status"], "pending")

    def test_only_verified_natural_stop_can_supply_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)
            old = runs / "frozen"
            old.mkdir()
            queue = old / "queue.json"
            write_json(queue, {"jobs": [{"status": "completed"}, {"status": "pending"}]})
            write_json(old / "status.json", {"status": "paused_for_review"})
            args = (runs / "new", str(old), [], {}, [], runs)
            with patch("pointcloud_lab.phase4_campaign.reuse_prior", return_value=["reused"]) as reuse:
                self.assertEqual(reuse_registered(*args)["jobs"], [])
                reuse.assert_not_called()
                self.assertEqual(reuse_registered(*args, stopped_queue_sha256=sha256(queue))["jobs"], ["reused"])
                with self.assertRaisesRegex(ValueError, "stopped queue changed"):
                    reuse_registered(*args, stopped_queue_sha256="wrong")

    def test_identity_uses_the_recorded_complete_native_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            train, scratch = root / "train", root / "scratch"
            train.mkdir()
            scratch.mkdir()
            inputs = {"data": str(root / "nuscenes"), "commit": official_ptv3.BASE}
            write_json(root / "official_ptv3.json", inputs)
            write_json(root / "queue.json", {"jobs": [
                {"official_ptv3": key, "status": "completed", "output": str(root / key)}
                for key in ("train", "scratch")
            ]})
            receipt = {**inputs, "tta": 10, "frames": 6019, "config_sha256": official_ptv3.CONFIG,
                       "weight_sha256": official_ptv3.SCRATCH_WEIGHT}
            write_json(scratch / "evaluation.json", receipt)
            self.assertEqual(official_ptv3_identity.sources(root), (inputs, train / "model/model_best.pth"))
            write_json(scratch / "evaluation.json", dict(receipt, tta=1))
            with self.assertRaisesRegex(ValueError, "ten-TTA"):
                official_ptv3_identity.sources(root)
