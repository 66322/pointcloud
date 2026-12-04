"""CPU contracts for the native jobs and the maintenance handoff."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pointcloud_lab import campaign, continuous_campaign as sequence, official_ptv3
from pointcloud_lab.common import read_json, write_json
from pointcloud_lab.phase4_campaign import continuous_diagnostics, continuation_priority, expand
from pointcloud_lab.research_window import validate_selection


class ContinuousCampaignTests(unittest.TestCase):
    def test_real_plan_skips_two_cuda_passes_and_is_admissible(self):
        window, groups, later, later_groups = sequence.plans()
        protocols, jobs, pending = expand(window, campaign.ROOT, Path("/tmp/window"), groups)
        jobs, skips = continuous_diagnostics(jobs)
        validate_selection(window, groups, jobs, protocols)
        self.assertEqual(set(skips), {"STAGE1-DIAG-05__valid_pool", "STAGE1-DIAG-05__valid_both"})
        visual = next(job for job in jobs if job["id"].endswith("b12_dynamic_frozen"))
        self.assertIn("STAGE1-DIAG-05-VISUAL__b12_dynamic_current", visual["dependencies"])
        later_jobs = expand(later, campaign.ROOT, Path("/tmp/later"), later_groups)[1]
        self.assertFalse(set(skips) & {job["id"] for job in later_jobs})
        self.assertFalse(pending)

    def test_native_training_waits_for_probe_and_peer_continues(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name in ("jobs", "logs", "code"):
                (out / name).mkdir()
            jobs = official_ptv3.jobs(out)
            jobs.append({"id": "independent", "kind": "gpu_diag", "status": "pending",
                         "dependencies": [], "output": str(out / "jobs/independent"), "method": "independent"})
            started, completed = [], []

            @contextmanager
            def launch(command, enabled, options):
                job = next(job for job in jobs if job["id"] == command[0])
                started.append((job["id"], job["gpu"], tuple(completed)))
                wait = 3 if job.get("official_ptv3") == "train" else 0

                def poll():
                    nonlocal wait
                    if wait:
                        wait -= 1
                        return None
                    here = Path(job["output"])
                    here.mkdir()
                    write_json(here / "status.json", {"status": "completed"})
                    write_json(here / "summary.json", {"counts": {}, "optimizer_updates": 1,
                                                      "miou_pct": 80.0, "macc_pct": 85.0, "oa_pct": 94.0})
                    completed.append(job["id"])
                    return 0

                yield SimpleNamespace(pid=123 + len(started), poll=poll), lambda: None

            with patch.object(campaign, "launch_gate", launch), patch.object(campaign, "gpu_idle", return_value=True):
                state = campaign.execute_queue(out, jobs, 6019, poll_seconds=0,
                                               command_builder=lambda job, *_: [job["id"]],
                                               reporter=lambda *_: None, priority=continuation_priority)
            self.assertEqual(state, "completed")
            prefix = "PTV3-OFFICIAL-NUSCENES__"
            self.assertEqual([item[:2] for item in started[:4]],
                             [(prefix + "probe", "0"), (prefix + "author", "1"),
                              (prefix + "train", "0"), ("independent", "1")])
            self.assertNotIn(prefix + "train", started[3][2])
            self.assertIn(prefix + "train", started[4][2])

    def test_automatic_release_only_after_window_terminal(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            frozen, out = root / sequence.FROZEN_RUN, root / "run"
            frozen.mkdir()
            out.mkdir()
            window, later = sequence.stage_runs(out)
            args = SimpleNamespace(maintenance_id="test-window", paths=root / "paths.json",
                                   official_ptv3=root / "official.json")
            write_json(args.paths, {})
            order = []
            blocked = True

            def child(command, **options):
                run = Path(command[command.index("--out") + 1])
                order.append(run)
                run.mkdir(exist_ok=True)
                write_json(run / "queue.json", {"jobs": []})
                state = "paused_shared_error" if run == window and blocked else "completed"
                write_json(run / "status.json", {"status": state})

            def release(run, key):
                self.assertEqual((run, key), (frozen, "test-window"))
                order.append("release")

            with (patch.object(sequence.subprocess, "run", child),
                  patch.object(sequence.research_window, "admit", return_value=nullcontext()),
                  patch.object(sequence.maintenance, "read_marker", return_value={"id": "test-window", "status": "paused"}),
                  patch.object(sequence.maintenance, "release_dispatch", release)):
                with self.assertRaisesRegex(RuntimeError, "paused_shared_error"):
                    sequence.drive(args, frozen, out)
                self.assertEqual(order, [window])
                blocked = False
                sequence.drive(args, frozen, out)
            self.assertEqual(order, [window, window, "release", frozen, later])
            self.assertEqual(read_json(out / "sequence.json")["stage"], "complete")


if __name__ == "__main__":
    unittest.main()
