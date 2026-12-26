import json
import subprocess
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.v3.next_stage_queue import NextStageQueue


class NextStageQueueTests(unittest.TestCase):
    def write_queue(self, root, tasks):
        path = Path(root) / "queue.json"
        path.write_text(json.dumps({
            "schema": "next_stage_experiment_queue_v2",
            "queue_id": "test_queue",
            "tasks": tasks,
        }), encoding="utf-8")
        return path

    def test_failed_task_releases_next_independent_task(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            queue_path = self.write_queue(root, [
                {"order": 1, "id": "A", "status": "ready", "depends_on": [],
                 "command_template": "false"},
                {"order": 2, "id": "B", "status": "ready", "depends_on": [],
                 "command_template": "true"},
                {"order": 3, "id": "C", "status": "ready", "depends_on": ["A"],
                 "command_template": "true"},
            ])
            runner = NextStageQueue(queue_path, run_root=root / "runs")
            with patch.object(runner, "run_command", side_effect=[1, 0]):
                runner.step()
            self.assertEqual(runner.state["tasks"]["A"]["status"], "failed")
            self.assertEqual(runner.state["tasks"]["B"]["status"], "completed")
            self.assertEqual(runner.state["tasks"]["C"]["status"], "blocked_dependency")

    def test_preflight_runs_before_formal_command(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            queue_path = self.write_queue(root, [{
                "order": 1, "id": "P", "status": "blocked_preflight", "depends_on": [],
                "preflight_can_run_early": True,
                "preflight_command": "true",
                "command_template": "true",
            }])
            runner = NextStageQueue(queue_path, run_root=root / "runs")
            with patch.object(runner, "run_command", side_effect=[0, 0]) as command:
                runner.step()
            self.assertEqual(runner.state["tasks"]["P"]["status"], "completed")
            self.assertEqual(command.call_count, 2)

    def test_waiting_dependency_is_promoted_to_runnable_state(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            queue_path = self.write_queue(root, [
                {"order": 1, "id": "train", "status": "ready", "depends_on": [],
                 "command_template": "true"},
                {"order": 2, "id": "eval", "status": "waiting", "depends_on": ["train"],
                 "command_template": "true"},
            ])
            runner = NextStageQueue(queue_path, run_root=root / "runs",
                                    python=Path(sys.executable))
            self.assertEqual(runner.status(runner.queue["tasks"][1]), "pending")
            self.assertEqual(runner.run(), 0)
            self.assertEqual(runner.state["tasks"]["train"]["status"], "completed")
            self.assertEqual(runner.state["tasks"]["eval"]["status"], "completed")

    def test_missing_dino_cache_blocks_before_subprocess(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = root / "paths.json"
            paths.write_text(json.dumps({"hf_cache": str(root / "hf_cache")}), encoding="utf-8")
            queue_path = self.write_queue(root, [{
                "order": 1, "id": "e02", "status": "ready", "depends_on": [],
                "preflight_can_run_early": True, "preflight_checks": ["dino_cache"],
                "command_template": "false",
            }])
            runner = NextStageQueue(queue_path, run_root=root / "runs", paths=paths,
                                    python=Path(sys.executable))
            with patch.dict("sys.modules", {
                "huggingface_hub": SimpleNamespace(
                    try_to_load_from_cache=lambda *args, **kwargs: None)
            }), patch.object(runner, "run_command") as launch:
                self.assertEqual(runner.run(), 1)
                launch.assert_not_called()
            self.assertEqual(runner.state["tasks"]["e02"]["status"], "blocked_preflight")
            self.assertIn("缺少 DINOv2", runner.state["tasks"]["e02"]["reason"])

    def test_dino_cache_passes_before_formal_command(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "hf_cache"
            weight = cache / "hub" / "model.safetensors"
            weight.parent.mkdir(parents=True)
            weight.touch()
            paths = root / "paths.json"
            paths.write_text(json.dumps({"hf_cache": str(cache)}), encoding="utf-8")
            queue_path = self.write_queue(root, [{
                "order": 1, "id": "e02", "status": "ready", "depends_on": [],
                "preflight_can_run_early": True, "preflight_checks": ["dino_cache"],
                "command_template": "true",
            }])
            runner = NextStageQueue(queue_path, run_root=root / "runs", paths=paths,
                                    python=Path(sys.executable))
            lookup = lambda repo, filename, cache_dir: (
                str(weight) if filename == "model.safetensors" else None)
            with patch.dict("sys.modules", {
                "huggingface_hub": SimpleNamespace(try_to_load_from_cache=lookup)
            }):
                self.assertEqual(runner.run(), 0)
            self.assertEqual(runner.state["tasks"]["e02"]["status"], "completed")
            self.assertEqual(runner.state["tasks"]["e02"]["preflight_exit_code"], 0)

    def test_dino_snapshot_entry_is_followed_when_hub_ref_lookup_misses(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "hf_cache"
            snapshot = (cache / "hub" /
                        "models--timm--vit_large_patch14_reg4_dinov2.lvd142m" /
                        "snapshots" / "f3c408e77602bb412aa65fb03dfa0d5f95cb3832")
            snapshot.mkdir(parents=True)
            weight = snapshot / "model.safetensors"
            weight.write_bytes(b"cached")
            from experiments.v3 import next_stage_queue as queue
            with patch.dict("sys.modules", {
                "huggingface_hub": SimpleNamespace(
                    try_to_load_from_cache=lambda *args, **kwargs: None)
            }):
                self.assertEqual(queue.prepare_dino_cache(cache), weight)

    def test_code_commit_uses_reusable_archived_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            queue_path = self.write_queue(root, [])
            from experiments.v3 import next_stage_queue as queue

            commit = subprocess.check_output(
                ["git", "-C", str(queue.REPO_ROOT), "rev-parse", "HEAD"],
                text=True,
            ).strip()
            runner = NextStageQueue(queue_path, run_root=root / "runs",
                                    python=Path(sys.executable))
            task = {"id": "archive-test", "code_commit": commit}
            source = runner.task_source_root(task)
            self.assertTrue((source / "experiments/v3/next_stage_queue.py").is_file())
            self.assertEqual(runner.task_source_root(task), source)


if __name__ == "__main__":
    unittest.main()
