from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pointcloud_lab.campaign import controller_lock, execute_queue, same_budget
from pointcloud_lab.common import read_json, write_json
from pointcloud_lab.queue_resources import effective_command, pause, prepare_resume, stage
from pointcloud_lab.throughput import measured_window


PROTOCOL = Path(__file__).resolve().parents[1] / "configs/training/stage1.json"


class QueueThroughputTests(unittest.TestCase):
    def test_pending_uses_overlay_and_resume_keeps_applied_protocol(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = read_json(PROTOCOL)
            protocol = root / "screen_protocol.json"
            paths = root / "paths.json"
            write_json(protocol, original)
            write_json(paths, {"data_root": "unchanged"})
            cmd = ["pointcloud_lab.train", "--protocol", str(protocol), "--paths", str(paths)]
            job = {"id": "future_train", "kind": "train", "method": "control", "status": "pending"}
            active = {**job, "id": "active_train", "started_at": "old", "status": "running"}
            done = {**job, "id": "done_train", "status": "completed"}
            write_json(root / "queue.json", {"jobs": [job, active, done]})
            change = stage(root, {"workers": 16, "prefetch_factor": 2})
            self.assertEqual(change["eligible_jobs"], 1)
            policy = read_json(root / "resources/current.json")
            updated = effective_command(job, root, cmd.copy(), policy)
            actual = read_json(updated[2])
            self.assertEqual((actual["workers"], actual["prefetch_factor"]), (16, 2))
            self.assertTrue(same_budget(actual, original))
            self.assertEqual(read_json(protocol), original)
            self.assertEqual(effective_command(active, root, cmd.copy(), policy), cmd)
            policy["settings"]["workers"] = 24
            self.assertEqual(effective_command(job, root, cmd.copy(), policy), updated)

    def test_already_stopped_marks_pause_and_archives_only_explicit_restarts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job_out = root / "jobs" / "control"
            (job_out / "model").mkdir(parents=True)
            checkpoint = job_out / "model/model_resume.pth"
            checkpoint.write_bytes(b"saved checkpoint")
            write_json(job_out / "status.json", {"status": "running"})
            job = {"id": "control", "kind": "train", "method": "control",
                   "status": "running", "pid": 123, "checkpoint_layout": "split", "output": str(job_out)}
            done = {**job, "id": "previous", "status": "completed"}
            write_json(root / "queue.json", {"jobs": [job, done]})
            write_json(root / "status.json", {"status": "running"})
            write_json(root / "controller.json", {"pid": 124})
            with patch("pointcloud_lab.queue_resources.proc_args", return_value=[]), patch(
                    "pointcloud_lab.campaign.project_gpu_lock", side_effect=lambda run: controller_lock(run, "gpu.lock")
            ), patch("pointcloud_lab.campaign.gpu_idle", return_value=True), patch(
                    "pointcloud_lab.queue_resources.send") as send:
                receipt = pause(root, already_stopped=True)
                send.assert_not_called()
            self.assertEqual(receipt["jobs_paused"], 1)
            self.assertEqual(read_json(root / "status.json")["status"], "paused_for_performance")
            jobs = read_json(root / "queue.json")["jobs"]
            self.assertEqual([job["status"] for job in jobs], ["paused", "completed"])
            prepare_resume(root, jobs, False)
            self.assertTrue(jobs[0]["resume_checkpoint"])
            self.assertTrue(checkpoint.is_file())
            jobs = read_json(root / "queue.json")["jobs"]
            prepare_resume(root, jobs, True)
            archive = Path(jobs[0]["performance_pauses"][0]["archived_output"])
            self.assertEqual((archive / "model/model_resume.pth").read_bytes(), b"saved checkpoint")
            self.assertFalse(job_out.exists())
            self.assertEqual(jobs[1], done)

    def test_stable_window_uses_deltas_and_does_not_cross_invocations(self):
        rows = [dict(step=40, wall_seconds=100.0, data_wait_seconds=12.0, updates=40),
                dict(step=160, wall_seconds=155.0, data_wait_seconds=15.0, updates=159)]
        result = measured_window(rows, 40, 160, 6)
        self.assertAlmostEqual(result["seconds_per_step"], 55.0 / 120)
        self.assertAlmostEqual(result["data_wait_seconds_per_step"], .025)
        self.assertEqual(result["optimizer_updates"], 119)
        resumed = dict(rows[1], step=180, wall_seconds=4.0, data_wait_seconds=.8)
        self.assertIsNone(measured_window([*rows, resumed], 40, 180, 6))

    def test_managed_dispatch_saves_pid_and_resources_before_allowing_child_to_start(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "logs").mkdir()
            protocol, paths = root / "protocol.json", root / "paths.json"
            write_json(protocol, read_json(PROTOCOL))
            write_json(paths, {})
            output = root / "control"
            job = {"id": "control", "kind": "train", "method": "control",
                   "status": "pending", "dependencies": [], "output": str(output)}
            write_json(root / "queue.json", {"jobs": [job]})
            stage(root, {"workers": 16, "prefetch_factor": 2})

            @contextmanager
            def gate(command, enabled, options):
                self.assertTrue(enabled)
                def release():
                    entry = read_json(root / "queue.json")["jobs"][0]
                    self.assertEqual((entry["status"], entry["pid"]), ("running", 123))
                    self.assertEqual(entry["resources"]["settings"]["workers"], 16)
                    output.mkdir()
                    write_json(output / "status.json", {"status": "completed"})
                    write_json(output / "summary.json", {"optimizer_updates": 10})
                yield SimpleNamespace(pid=123, poll=lambda: 0), release

            with patch("pointcloud_lab.campaign.launch_gate", gate), patch(
                    "pointcloud_lab.campaign.gpu_idle", return_value=True):
                state = execute_queue(root, [job], 1, poll_seconds=0, managed_resources=True,
                                      reporter=lambda *_: None, command_builder=lambda *_: [
                                          "pointcloud_lab.train", "--protocol", str(protocol), "--paths", str(paths)])
            self.assertEqual(state, "completed")


if __name__ == "__main__":
    unittest.main()
