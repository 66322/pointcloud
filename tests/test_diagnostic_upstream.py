import importlib.util
from importlib.machinery import PathFinder
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from pointcloud_lab.diagnostic_upstream import audit_upstream, runtime_audit, verify_imports


class UpstreamAuditTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name).resolve()
        self.root = self.directory / "DITR"
        self.root.mkdir()
        self.git("init", "-q")
        self.package = self.root / "pointcept"
        self.package.mkdir()
        (self.package / "__init__.py").write_text("version = 'registered'\n", encoding="utf-8")
        (self.root / ".gitignore").write_text("__pycache__/\nignored_shadow.py\n", encoding="utf-8")
        self.git("add", ".")
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-qm", "pin")
        self.commit = self.git("rev-parse", "HEAD")
        for name in ("_weights", "_logs", "_eval"):
            directory = self.root / name
            directory.mkdir()
            (directory / "record.bin").write_bytes(b"retain")
        self.weight = self.root / "_weights" / "model_best_compat.pth"
        self.weight.write_bytes(b"frozen checkpoint identity")
        self.config = self.root / "_weights" / "config.py"
        self.config.write_text("model = {}\n", encoding="utf-8")
        self.cache = self.root / "hub"
        self.cache.mkdir()
        (self.cache / "version.txt").write_text("1\n", encoding="utf-8")
        (self.root / "core").write_bytes(b"retain")
        pycache = self.package / "__pycache__"
        pycache.mkdir()
        (pycache / "ignored.pyc").write_bytes(b"unused")
        self.paths = {"expected_upstream_commit": self.commit, "ditr_root": str(self.root),
                      "weight": str(self.weight), "config": str(self.config), "hf_cache": str(self.cache)}

    def git(self, *args):
        env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
        result = subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.strip()

    def test_accepts_known_outputs_and_verifies_loaded_package(self):
        before = self.git("status", "--porcelain")
        receipt, tracked = audit_upstream(self.paths, hash_weight=True)
        self.assertEqual(receipt["sha"], self.commit)
        self.assertTrue(receipt["tracked_clean"])
        self.assertIn("_weights/", receipt["known_artifact_paths"])
        self.assertIn("core", receipt["known_artifact_paths"])
        self.assertIn("hub/version.txt", receipt["known_artifact_paths"])
        self.assertIn("pointcept/__pycache__/", receipt["known_artifact_paths"])
        self.assertEqual(receipt["inputs"]["weight"]["path"], str(self.weight))
        self.assertEqual(len(receipt["weight_sha256"]), 64)
        spec = importlib.util.spec_from_file_location("pointcept", self.package / "__init__.py")
        loaded = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded)
        verified = verify_imports((receipt, tracked), {"pointcept": loaded})
        self.assertEqual(verified["loaded_pointcept_files"], {"pointcept": "pointcept/__init__.py"})
        self.assertEqual(self.git("status", "--porcelain"), before)
        self.assertTrue(self.weight.is_file())

    def test_declines_tracked_changes_and_hidden_index_flags(self):
        package_entry = self.package / "__init__.py"
        package_entry.write_text("modified = True\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "tracked changes"):
            audit_upstream(self.paths)
        self.git("update-index", "--assume-unchanged", "pointcept/__init__.py")
        with self.assertRaisesRegex(ValueError, "index hides"):
            audit_upstream(self.paths, hash_weight=False)

    def test_declines_untracked_import_and_ignored_shadow_file(self):
        shadow = self.package / "shadow.py"
        shadow.touch()
        with self.assertRaisesRegex(ValueError, "pointcept/shadow.py"):
            audit_upstream(self.paths)
        shadow.unlink()
        (self.root / "ignored_shadow.py").touch()
        with self.assertRaisesRegex(ValueError, "ignored_shadow.py"):
            audit_upstream(self.paths)

    def test_cache_marker_does_not_authorize_other_cache_directory_files(self):
        (self.cache / "other.py").touch()
        with self.assertRaisesRegex(ValueError, "hub/other.py"):
            audit_upstream(self.paths)
        (self.cache / "other.py").unlink()
        (self.cache / "version.txt").write_text("import something\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hub/version.txt"):
            audit_upstream(self.paths)

    def test_runtime_refuses_imports_from_other_checkouts_or_artifacts(self):
        receipt, tracked = audit_upstream(self.paths)
        external = self.directory / "sideload.py"
        external.touch()
        with self.assertRaisesRegex(ValueError, "external import origin"):
            verify_imports((receipt, tracked), {"pointcept": SimpleNamespace(__file__=external)})
        expected = SimpleNamespace(__file__=self.package / "__init__.py")
        with self.assertRaisesRegex(ValueError, "external import origin for hub"):
            verify_imports((receipt, tracked), {"pointcept": expected,
                                                "hub": SimpleNamespace(__file__=self.cache / "other.py")})

    def test_separate_checkout_must_match_pin_and_reuses_original_input_files(self):
        clean = self.directory / "clean"
        self.git("clone", "-q", str(self.root), str(clean))
        receipt, _ = audit_upstream(self.paths, root_override=clean)
        self.assertEqual(receipt["root"], str(clean))
        self.assertEqual(receipt["inputs"]["config"]["path"], str(self.config))
        self.assertEqual(receipt["inputs"]["weight"]["path"], str(self.weight))
        receipt["frozen_root"] = str(self.root)
        with self.assertRaisesRegex(ValueError, "fell back to the original"):
            verify_imports((receipt, set()), {"unexpected": SimpleNamespace(__file__=self.root / "helper.py")})
        with self.assertRaisesRegex(ValueError, "full registered commit"):
            audit_upstream({**self.paths, "expected_upstream_commit": "0" * 40}, root_override=clean)

    def test_runtime_detects_frozen_checkpoint_replacement_after_launch(self):
        receipt, _ = audit_upstream(self.paths)
        self.weight.write_bytes(b"replacement checkpoint with a different size")
        with patch("pointcloud_lab.diagnostic_upstream.sys") as fake_sys, patch.object(os, "environ", dict(os.environ)):
            with self.assertRaisesRegex(ValueError, "changed since launch"):
                runtime_audit({**self.paths, "diagnostic_input_identity": receipt["inputs"]}, self.directory)
            self.assertTrue(fake_sys.dont_write_bytecode)

    def test_dynamic_module_attributes_are_not_file_origins(self):
        class DynamicModule(ModuleType):
            def __getattr__(self, name):
                return "_ops.py"

        receipt, tracked = audit_upstream(self.paths)
        expected = SimpleNamespace(__file__=self.package / "__init__.py")
        dynamic = DynamicModule("torch.ops")
        self.assertEqual(dynamic.__file__, "_ops.py")
        self.assertNotIn("__file__", vars(dynamic))
        verified = verify_imports((receipt, tracked), {"pointcept": expected, "torch.ops": dynamic})
        self.assertEqual(verified["loaded_pointcept_files"], {"pointcept": "pointcept/__init__.py"})
        with self.assertRaisesRegex(ValueError, "no tracked file origin"):
            verify_imports((receipt, tracked), {"pointcept": dynamic})
        # A real stored origin on a dynamic module must still be checked.
        dynamic.__file__ = self.cache / "untracked.py"
        with self.assertRaisesRegex(ValueError, "external import origin for torch.ops"):
            verify_imports((receipt, tracked), {"pointcept": expected, "torch.ops": dynamic})

    def test_actual_pytorch_dynamic_module_proxies(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        receipt, tracked = audit_upstream(self.paths)
        expected = SimpleNamespace(__file__=self.package / "__init__.py")
        with patch("os.getcwd", return_value=str(self.root)):
            verified = verify_imports((receipt, tracked), {
                "pointcept": expected, "torch": torch,
                "torch.ops": torch.ops, "torch.classes": torch.classes,
            })
        self.assertEqual(verified["loaded_pointcept_files"], {"pointcept": "pointcept/__init__.py"})

    def test_real_namespace_package_under_pinned_source(self):
        directory = self.package / "preprocessing"
        directory.mkdir()
        (directory / "prepare.py").write_text("ready = True\n", encoding="utf-8")
        self.git("add", "pointcept/preprocessing/prepare.py")
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.test", "commit", "-qm", "namespace")
        self.paths["expected_upstream_commit"] = self.git("rev-parse", "HEAD")
        receipt, tracked = audit_upstream(self.paths)
        name = "pointcept.preprocessing"
        parent_spec = importlib.util.spec_from_file_location("pointcept", self.package / "__init__.py")
        expected = importlib.util.module_from_spec(parent_spec)
        parent_spec.loader.exec_module(expected)
        # NamespacePath consults the imported parent in sys.modules.
        parent_patch = patch.dict(sys.modules, {"pointcept": expected})
        parent_patch.start()
        self.addCleanup(parent_patch.stop)
        spec = PathFinder.find_spec(name, [str(self.package)])
        self.assertIsNone(spec.origin)
        loaded = importlib.util.module_from_spec(spec)
        modules = {"pointcept": expected, name: loaded}
        result = verify_imports((receipt, tracked), modules)
        self.assertEqual(result["loaded_pointcept_namespaces"], {name: "pointcept/preprocessing"})
        self.assertEqual(result["loaded_pointcept_files"], {"pointcept": "pointcept/__init__.py"})
        # Reject a merged namespace, an external path, a missing tracked
        # descendant, and a missing normal package entry.
        external = self.directory / "external"
        external.mkdir()
        original_path = loaded.__path__
        for paths in ([str(directory), str(external)], [str(external)]):
            loaded.__path__ = paths
            with self.assertRaisesRegex(ValueError, "valid tracked namespace"):
                verify_imports((receipt, tracked), modules)
        loaded.__path__ = original_path
        with self.assertRaisesRegex(ValueError, "valid tracked namespace"):
            verify_imports((receipt, {"pointcept/__init__.py"}), modules)
        with self.assertRaisesRegex(ValueError, "no tracked file origin"):
            verify_imports((receipt, tracked), {"pointcept": loaded})
