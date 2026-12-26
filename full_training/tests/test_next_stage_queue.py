import json
from pathlib import Path
import tempfile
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


if __name__ == "__main__":
    unittest.main()
