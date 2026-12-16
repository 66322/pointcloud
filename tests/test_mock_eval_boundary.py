"""The prototype evaluators must never present synthetic data as upstream evaluation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class MockEvaluationBoundaryTest(unittest.TestCase):
    def run_entry(self, script, *arguments):
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        return subprocess.run([sys.executable, str(ROOT / script), *map(str, arguments)],
                              cwd=ROOT, env=env, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")

    def test_upstream_is_rejected_before_loading_checkpoint(self):
        entries = (
            "experiments/fusion/regional_visual_fusion/evaluate.py",
            "experiments/visual_vote_aggregation/evaluate.py",
            "experiments/invalid_visual_feature_isolation/smoke_evaluate.py",
        )
        for entry in entries:
            with self.subTest(entry=entry):
                result = self.run_entry(entry, "--backend", "upstream", "--checkpoint",
                                        "not-a-checkpoint.pth", "--out", "unused")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("upstream evaluation is not implemented", result.stderr)
                self.assertNotIn("FileNotFoundError", result.stderr)

    def test_mock_result_has_explicit_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            train = self.run_entry("experiments/fusion/regional_visual_fusion/train.py",
                                   "--config", "experiments/fusion/regional_visual_fusion/configs/regional_fusion_2ep.json",
                                   "--backend", "mock", "--steps", "1", "--arm", "semantic", "--out", tmp)
            self.assertEqual(train.returncode, 0, train.stderr)
            evaluate = self.run_entry("experiments/fusion/regional_visual_fusion/evaluate.py",
                                      "--backend", "mock", "--checkpoint", Path(tmp) / "checkpoint.pth",
                                      "--batches", "1", "--out", Path(tmp) / "eval")
            self.assertEqual(evaluate.returncode, 0, evaluate.stderr)
            result = json.loads((Path(tmp) / "eval" / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(result["backend"], "mock")
            self.assertEqual(result["data_source"], "synthetic")
            self.assertIs(result["synthetic_data"], True)
            self.assertIs(result["valid_scientific_result"], False)


if __name__ == "__main__":
    unittest.main()
