"""Narrow deferral boundary tests; no real project processes or GPUs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pointcloud_lab import maintenance_defer as d


class DeferTests(unittest.TestCase):
    def test_untouched_eval_only(self):
        with TemporaryDirectory() as temp:
            run = Path(temp)
            record = {"status": "draining", "drain_started_at": "now",
                      "original_controller": {"registration": {}},
                      "allowed_evals": ["clean"], "tracked_processes": {}}
            job = {"id": "clean", "kind": "eval", "status": "pending",
                   "output": str(run / "clean")}
            with patch.object(d, "read_json", side_effect=lambda p: {} if p.name == "controller.json" else {"jobs": [job]}), patch.object(
                    d.maintenance, "same_process", return_value=False), patch.object(
                    d.maintenance, "track_jobs") as track:
                self.assertEqual(d.verify_boundary(run, record), [job])
                track.assert_called_once()
                job["status"] = "running"
                with self.assertRaisesRegex(RuntimeError, "no longer untouched"):
                    d.verify_boundary(run, record)
                job["status"] = "pending"
                job["pid"] = 100
                with self.assertRaisesRegex(RuntimeError, "no longer untouched"):
                    d.verify_boundary(run, record)

    def test_refuses_live_helper(self):
        with TemporaryDirectory() as temp:
            run = Path(temp)
            record = {"status": "draining", "drain_started_at": "now",
                      "original_controller": {"registration": {}},
                      "allowed_evals": [], "tracked_processes": {}}
            with patch.object(d, "read_json", side_effect=lambda p: {} if p.name == "controller.json" else {"jobs": []}), patch.object(
                    d.maintenance, "same_process", return_value=False), patch.object(
                    d.resources, "child_pids", return_value={42}), patch.object(
                    d.resources, "proc_identity", return_value=["boot", "start"]):
                with self.assertRaisesRegex(RuntimeError, "live helper"):
                    d.verify_boundary(run, record, 12)

    def test_rejects_wrong_pid_before_any_signal(self):
        with patch.object(d.resources, "proc_identity", return_value=["other", "start"]), patch.object(
                d.resources, "send") as send:
            with self.assertRaisesRegex(RuntimeError, "identity"):
                d.verify_target(Path("/run"), {}, 12, ["boot", "start"], Path("/old"))
            send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
