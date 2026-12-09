"""Exercise frozen recovery against the published queue and package-only snapshot."""
from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pointcloud_lab import campaign, continuous_campaign, dispatch_priority, maintenance
from pointcloud_lab.common import read_json, write_json
from pointcloud_lab.visual_risk_registry import RISK_TASKS


ROOT = campaign.ROOT
RECEIPT = ROOT / ("records/server_uploads/phase4_full_20261130_r01/"
                  "20261206_073551_472107_UTC/progress.json")
POLICY = ROOT / "configs/training/phase4_research_priority_20261206.json"


class DispatchPriorityTest(unittest.TestCase):
    def test_package_only_snapshot_keeps_registry_and_task_definitions(self):
        evidence = ROOT / "records/analyses/phase4_invalid_visual_risk_20261203.md"
        rows = re.findall(r"^\| `([A-Za-z0-9_-]+)` \| (train|eval) \|", evidence.read_text(encoding="utf-8"), re.M)
        self.assertEqual(len(rows), 74)
        self.assertEqual(dict(rows), RISK_TASKS)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / dispatch_priority.RUN_ID
            code = out / "code"
            shutil.copytree(ROOT / "pointcloud_lab", code / "pointcloud_lab",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            script = """
import importlib.util
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd()))
assert importlib.util.find_spec("scripts") is None
assert not Path("records").exists()
from pointcloud_lab.common import read_json
from pointcloud_lab.dispatch_priority import catalog_digest
from pointcloud_lab.phase4_campaign import hold_frozen_visual_risks
jobs = read_json(sys.argv[1])["jobs"]
digest = catalog_digest(jobs)
hold_frozen_visual_risks(Path.cwd().parent, jobs)
assert digest == catalog_digest(jobs)
assert sum(j.get("error", "").startswith("Unqualified frozen visual path") for j in jobs) == 74
"""
            env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
            subprocess.run([sys.executable, "-I", "-B", "-c", script, str(RECEIPT)], cwd=code, env=env, check=True)

    def test_catalog_counts_and_closure(self):
        jobs = read_json(RECEIPT)["jobs"]
        policy = read_json(POLICY)
        first = dispatch_priority.inspect(policy, jobs, "first_review")
        self.assertEqual(first["counts"], {"train": 6, "eval": 12})
        self.assertEqual(first["held_risk_pending"], 74)
        self.assertEqual(first["additional_dependencies"], ["EXP-L2__seed_20261101_p_imgdepth_train"])
        self.assertEqual(first["ready_in_order"][:2], ["EXP-L2__seed_20261101_control_train",
                                                      "EXP-B-IMG__screen_b1_input_518_train"])
        total = dispatch_priority.inspect(policy, jobs, "priority_pool")
        self.assertEqual(total["counts"], {"train": 29, "eval": 76})
        jobs[0]["dependencies"].append("tampered")
        with self.assertRaisesRegex(ValueError, "catalog"):
            dispatch_priority.build_scope(policy, jobs, "first_review")

    def test_review_finishes_dependencies_with_one_gpu_and_preserves_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name in ("jobs", "logs", "code"):
                (out / name).mkdir()
            def make(key, *deps):
                return {"id": key, "kind": "gpu_diag", "method": key, "status": "pending",
                        "output": str(out / "jobs" / key), "dependencies": list(deps)}

            jobs = [make("outside"), make("dependent", "failed"), make("failed"), make("independent")]
            starts = []

            @contextmanager
            def launch(command, enabled, options):
                job_id = command[0]
                starts.append(job_id)

                def poll():
                    if job_id == "failed":
                        return 1
                    target = out / "jobs" / job_id
                    target.mkdir()
                    write_json(target / "status.json", {"status": "completed"})
                    write_json(target / "summary.json", {"counts": {}})
                    return 0

                yield SimpleNamespace(pid=123, poll=poll), lambda: None

            with patch.object(campaign, "launch_gate", launch), patch.object(campaign, "gpu_idle") as idle:
                idle.return_value = True
                state = campaign.execute_queue(out, jobs, 1, selected_ids={"failed", "dependent", "independent"},
                                               gpus=("1",), command_builder=lambda job, *_: [job["id"]],
                                               reporter=lambda *_: None, poll_seconds=0)
            self.assertEqual(starts, ["failed", "independent"])
            self.assertTrue(all(call.args == ("1",) for call in idle.call_args_list))
            self.assertEqual(state, "paused_for_review")
            self.assertEqual([job["status"] for job in jobs], ["pending", "blocked", "failed", "completed"])

    def test_released_terminal_window_is_never_replayed(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp).resolve()
            out = project / "continuous_r01"
            frozen = project / dispatch_priority.RUN_ID
            out.mkdir()
            frozen.mkdir()
            window, _ = continuous_campaign.stage_runs(out)
            window.mkdir()
            write_json(window / "queue.json", {"jobs": read_json(RECEIPT)["jobs"][:1]})
            write_json(window / "status.json", {"status": "completed_with_failures"})
            write_json(frozen / "queue.json", {"jobs": read_json(RECEIPT)["jobs"]})
            write_json(frozen / "status.json", {"status": "failed", "error": "ModuleNotFoundError"})
            paths, native = out / "paths.json", out / "official.json"
            identity = {"frozen": str(frozen), "maintenance_id": "window-01",
                        "paths": str(paths), "official_ptv3": str(native)}
            write_json(out / "experiment.json", identity)
            write_json(out / "stage_groups.json", {"window": [], "phase5": []})
            args = SimpleNamespace(maintenance_id="window-01", official_ptv3=native, paths=paths,
                                   priority_file=POLICY, review_stage="first_review", gpus="0,1")
            calls = []

            def run(command, **_):
                calls.append(command)
                write_json(frozen / "status.json", {"status": "paused_for_review"})

            with (patch.object(continuous_campaign.subprocess, "run", run),
                  patch.object(maintenance, "read_marker", return_value={"id": "window-01", "status": "released"}),
                  patch.object(maintenance, "release_dispatch") as release):
                continuous_campaign.drive(args, frozen, out)
            release.assert_not_called()
            self.assertEqual(len(calls), 1)
            self.assertIn(str(frozen), calls[0])
            self.assertIn("--hold-unqualified-visual", calls[0])
            self.assertEqual(read_json(out / "sequence.json")["status"], "paused_for_review")
