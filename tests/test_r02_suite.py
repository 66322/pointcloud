from collections import Counter
from pathlib import Path
import unittest

from pointcloud_lab.common import read_json
from pointcloud_lab.phase4_campaign import command, expand
from pointcloud_lab.phase4_methods import AUTONOMOUS_PMM
from pointcloud_lab.point_lineage import C0_METHODS
from pointcloud_lab.semantic_kitti_benchmark import AUTONOMOUS_TREATMENTS


ROOT = Path(__file__).resolve().parents[1]
PLAN = read_json(ROOT / "configs/training/research_model_r02.json")


class ResearchSuiteTests(unittest.TestCase):
    def test_r02_expansion_pairs_shared_control_and_strict_resume_jobs(self):
        output = ROOT / "runs/preview_only"
        protocols, jobs, pending = expand(PLAN, ROOT, output)
        self.assertEqual(pending, {})
        self.assertEqual(Counter(job["kind"] for job in jobs), {"train": 15, "eval": 36})
        ids = {job["id"]: job for job in jobs}
        self.assertEqual(len(ids), len(jobs))
        self.assertEqual(set(C0_METHODS) & set(AUTONOMOUS_PMM), set(AUTONOMOUS_PMM))
        self.assertIn("autonomy_c_prop_reliable", AUTONOMOUS_TREATMENTS)
        for job in jobs:
            args = command(dict(job, gpu="0"), output, ids, 6019)
            if job["kind"] == "train":
                self.assertIn("pointcloud_lab.train", args)
                self.assertIn("--split-checkpoint", args)
                protocol = protocols[job["phase"]]
                self.assertEqual((protocol["batch_size"], protocol["epochs"], protocol["seed"]), (6, 2, 20261101))
            else:
                self.assertIn("pointcloud_lab.evaluate", args)
                self.assertIn("--trained-run", args)
                self.assertEqual(job["dependencies"], [job["train_job"]])
                self.assertIn(job["train_job"], ids)
                if job["condition"] == "stf_val":
                    self.assertIn("--proposal-condition", args)
        parents = [job for job in jobs if job["kind"] == "train" and job["method"] == "b9_fresh_lidar"]
        self.assertEqual(len(parents), 1)
        self.assertEqual(set(parents[0]["groups"]), {"EXP-R02-B33-PTV3", "EXP-R02-B34-PTV3"})
