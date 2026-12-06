import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from pointcloud_lab.opr_diagnostic import analyze
from pointcloud_lab.workspace_audit import inspect, referenced_paths


ROOT = Path(__file__).resolve().parents[1]
RECEIPT = next((ROOT / "records/server_uploads/phase4_full_20261130_r01").glob("20261206_*/progress.json"))


class ResourceAuditTest(unittest.TestCase):
    def test_canonical_and_legacy_entries_ignore_later_scripts_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            outside = Path(tmp)
            (outside / "scripts").mkdir()
            (outside / "scripts/__init__.py").write_text("raise RuntimeError('unrelated scripts package')")
            paths = outside / "paths.json"
            config = b'{"semantickitti_root": null}'
            paths.write_bytes(config)
            args = ["--progress", str(RECEIPT), "--paths", str(paths),
                    "--candidate", f"semantickitti_root={outside / 'absent'}"]
            for entry, cwd in (
                (["-m", "pointcloud_lab.resource_audit"], ROOT),
                (["-m", "scripts.audit_frozen_resources"], ROOT),
                ([str(ROOT / "scripts/audit_frozen_resources.py")], outside),
            ):
                env = {**os.environ, "PYTHONPATH": str(outside)}
                result = subprocess.run([sys.executable, "-B", *entry, *args], env=env, cwd=cwd,
                                        text=True, capture_output=True, check=True)
                report = json.loads(result.stdout)
                self.assertEqual(report["run_id"], "phase4_full_20261130_r01")
                self.assertEqual(report["dataset_and_runtime"]["semantickitti_root"]["status"], "missing_directory")
                self.assertEqual(paths.read_bytes(), config)


class WorkspaceAuditTest(unittest.TestCase):
    def test_bounded_metadata_and_reference_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            data = root / "pointcloud_data"
            data.mkdir()
            weight = data / "model.safetensors"
            weight.write_bytes(b"abc")
            config = root / "paths.json"
            config.write_text(json.dumps({"weight": weight.as_posix()}))
            references = set()
            report = inspect(root, 25, 2, references)
            self.assertEqual(report["visible_logical_bytes"], len(config.read_bytes()) + 3)
            self.assertEqual(report["artifact_sample"][0]["bytes"], 3)
            self.assertIn(config, references)
            self.assertEqual(referenced_paths(config, root), [weight.as_posix()])
            self.assertFalse(inspect(root, 1, 2, set())["sample_complete"])


class OriginalPointDiagnosticTest(unittest.TestCase):
    def test_mixed_groups_ties_and_original_point_strata(self):
        inverse = np.array([5, 5, 5, 9, 9, 12])
        labels = np.array([0, 1, 1, 0, 1, -1])
        edge = np.array([True, False, False, False, True, False])
        report = analyze(inverse, labels, 2, {"edge": edge})
        self.assertEqual((report["groups"], report["labelled_groups"], report["mixed_groups"]), (3, 2, 2))
        self.assertAlmostEqual(report["strata"]["all"]["majority_oa"], 3 / 5)
        self.assertEqual(report["strata"]["all"]["confusion"], [[1, 1], [1, 2]])
        self.assertEqual(report["strata"]["edge"]["majority_correct"], 0)

    def test_rejects_wrong_point_counts_and_unmapped_labels(self):
        with self.assertRaisesRegex(ValueError, "one entry per original point"):
            analyze(np.array([0]), np.array([0, 1]), 2)
        with self.assertRaisesRegex(ValueError, "mapped to training IDs"):
            analyze(np.array([0]), np.array([4]), 2)


if __name__ == "__main__":
    unittest.main()
