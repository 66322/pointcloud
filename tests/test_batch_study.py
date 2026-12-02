import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pointcloud_lab import batch_study, campaign
from pointcloud_lab.common import read_json
from pointcloud_lab.phase4_campaign import expand
from pointcloud_lab.throughput import batch_window, diagnostic_locks


class BatchStudyTests(unittest.TestCase):
    def test_accuracy_previews_matched_controls_and_independent_budgets(self):
        study = batch_study.read_study(batch_study.DEFAULT)
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            suite = read_json(batch_study.prepare_accuracy(study, [12, 8], work / "configs", 1.25))
            protocols, jobs, pending = expand(suite, campaign.ROOT, work / "runs")
        self.assertEqual(pending, {})
        self.assertFalse(suite["reuse_prior_runs"])
        self.assertTrue(suite["requires_prior_run"])
        self.assertEqual(suite["validation_frames"], 6019)
        self.assertEqual(len([j for j in jobs if j["kind"] == "train"]), 5)
        self.assertEqual(len([j for j in jobs if j["kind"] == "eval"]), 20)
        self.assertEqual({p["epochs"] for p in protocols.values()}, {10})
        self.assertEqual({p["seed"] for p in protocols.values()}, {20261101})
        self.assertEqual(protocols["batch_6_screen"]["max_lr"], protocols["batch_8_screen"]["max_lr"])
        self.assertEqual(protocols["batch_8_adjusted_lr_screen"]["max_lr"], .00025)
        for job in (job for job in jobs if job["kind"] == "eval"):
            self.assertEqual(job["dependencies"], [job["train_job"]])
            self.assertTrue(job["metrics_only"])
            self.assertTrue(job["train_job"].startswith(job["id"].split("__")[0] + "__"))

    def test_effective_loader_and_frame_rate_budget(self):
        receipt = {"loader": {"batch_size": 12, "num_workers": 8, "prefetch_factor": 2},
                   "counts": {"frames": 24}, "units": 2, "seconds_per_unit": .5,
                   "rows": [{"model_points": 100}, {"model_points": 300}]}
        context = {"steps_per_epoch": 100, "amp": True,
                   "train_frames_per_epoch": 1206, "samples_used_per_epoch": 1200}
        result = batch_window(receipt, context, 12, 8, 2)
        self.assertEqual(result["estimated_epoch_seconds"], 50.)
        self.assertEqual(result["model_points_per_batch"]["max"], 300)
        with self.assertRaisesRegex(RuntimeError, "DataLoader"):
            batch_window(receipt, context, 8, 8, 2)
        receipt["counts"]["frames"] = 23
        with self.assertRaisesRegex(RuntimeError, "frame count"):
            batch_window(receipt, context, 12, 8, 2)

    def test_preview_emits_only_the_registered_physical_device(self):
        study = batch_study.read_study(batch_study.DEFAULT)
        args = batch_study.screening_command(study, 18, "1", "prior", "new", paired=True)
        options = dict(zip(args[3:-1:2], args[4:-1:2]))
        self.assertEqual(options["--gpu"], "1")
        self.assertEqual(options["--batch-size"], "18")
        self.assertEqual(options["--batch-capacity"], "24")
        self.assertEqual(args[-1], "--paired-batch-trial")

    @unittest.skipUnless(os.name == "posix", "Requires POSIX flock file descriptors")
    def test_device_lock_compatible_with_legacy_global_exclusive_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "prior"
            run.mkdir()

            def project(_output, *, shared=False, diagnostic_gpu=None):
                name = f".gpu{diagnostic_gpu}.diagnostic.lock" if diagnostic_gpu else ".gpu01.controller.lock"
                return campaign.controller_lock(root, name, shared=shared)

            with patch.object(campaign, "project_gpu_lock", side_effect=project):
                with diagnostic_locks(run, root / "d0", "0", True):
                    with diagnostic_locks(run, root / "d1", "1", True):
                        with self.assertRaises(RuntimeError):
                            project(root)  # legacy formal controller
                    with self.assertRaises(RuntimeError):
                        with diagnostic_locks(run, root / "second0", "0", True):
                            self.fail("The same GPU must stay exclusive")
                    with self.assertRaises(RuntimeError):
                        campaign.controller_lock(run)
                with project(root):
                    with self.assertRaises(RuntimeError):
                        with diagnostic_locks(run, root / "late1", "1", True):
                            self.fail("The formal controller blocks both diagnostics")


if __name__ == "__main__":
    unittest.main()
