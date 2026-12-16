"""Unified unittest guard for the 2026-12-17 redesigned research suite (gemini branch).

Explicitly tests LOCAL SYNTHETIC / CONTRACT verification only (never substitutes for
server 50-epoch nuScenes GPU training). Verifies:
1. All new Python source files parse cleanly via AST.
2. All 5 new experiment JSON configs parse cleanly and contain mandatory metadata fields.
3. All 4 direction smoke suites pass end-to-end (CPU + CUDA when available).
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

NEW_PACKAGE_DIRS = (
    REPO_ROOT / "full_training/experiments/image/frequency_guidance_positions",
    REPO_ROOT / "full_training/experiments/point/geom_modulated_backbone",
    REPO_ROOT / "full_training/experiments/alignment/ditr_prefusion_correspondence",
    REPO_ROOT / "full_training/experiments/fusion/protected_spatial_fusion",
)

NEW_CONFIGS = (
    REPO_ROOT / "full_training/experiments/image/frequency_guidance_positions/configs/frequency_positions_50ep.json",
    REPO_ROOT / "full_training/experiments/image/frequency_guidance_positions/configs/ditr_depth_barrier_freq_50ep.json",
    REPO_ROOT / "full_training/experiments/point/geom_modulated_backbone/configs/pt_geom_50ep.json",
    REPO_ROOT / "full_training/experiments/alignment/ditr_prefusion_correspondence/configs/prefusion_correspondence_50ep.json",
    REPO_ROOT / "full_training/experiments/fusion/protected_spatial_fusion/configs/protected_spatial_fusion_50ep.json",
)


class TestRedesignV2Suite(unittest.TestCase):
    def test_ast_syntax_all_new_python_files(self):
        py_files = []
        for pkg in NEW_PACKAGE_DIRS:
            self.assertTrue(pkg.is_dir(), f"Missing package dir: {pkg}")
            py_files.extend(sorted(pkg.glob("*.py")))
        self.assertGreaterEqual(len(py_files), 18)
        for path in py_files:
            src = path.read_text(encoding="utf-8")
            ast.parse(src, filename=str(path))

    def test_configs_valid_and_linked_to_design_docs(self):
        for cfg_path in NEW_CONFIGS:
            self.assertTrue(cfg_path.is_file(), f"Missing config: {cfg_path}")
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            for key in ("experiment_id", "title", "design_doc", "status", "protocol"):
                self.assertIn(key, data, f"{cfg_path.name} missing required key {key}")
            design_path = REPO_ROOT / data["design_doc"]
            self.assertTrue(design_path.is_file(), f"{cfg_path.name} points to missing design_doc {design_path}")

    def test_all_four_smoke_scripts_pass(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("PyTorch not installed in this Python interpreter")
        for pkg in NEW_PACKAGE_DIRS:
            smoke = pkg / "smoke.py"
            self.assertTrue(smoke.is_file(), f"Missing smoke script: {smoke}")
            proc = subprocess.run(
                [sys.executable, str(smoke)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"{smoke} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )


if __name__ == "__main__":
    unittest.main()
