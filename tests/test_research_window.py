from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pointcloud_lab import campaign, maintenance, research_window
from pointcloud_lab.common import read_json, sha256, write_json
from pointcloud_lab.phase4_campaign import expand


class AuthorizationTests(unittest.TestCase):
    def test_partial_or_mixed_authorization_is_rejected(self):
        with TemporaryDirectory() as tmp:
            request = dict(maintenance_run=Path(tmp), maintenance_id="r03-test", authorize_maintenance=True,
                           after=None, preview=False)
            self.assertEqual(research_window.request(SimpleNamespace(**request))["id"], "r03-test")
            for changes in (dict(authorize_maintenance=False), dict(after="old"), dict(preview=True),
                            dict(maintenance_id="../escape")):
                with self.assertRaises(ValueError):
                    research_window.request(SimpleNamespace(**(request | changes)))

    def test_maintenance_scope_rejects_unregistered_and_long_training(self):
        group = "EXP-R02-B34-PTV3"
        suite = {"shared_cpu_budget": True, "stages": [{"id": group, "deps": []}]}
        jobs = [{"id": "short_train", "kind": "train", "phase": "short", "groups": [group], "dependencies": []}]
        protocols = {"short": {"epochs": 2, "seed": 20261101, "batch_size": 6}}
        research_window.validate_selection(suite, [group], jobs, protocols)
        for key, value in (("epochs", 50), ("batch_size", 12), ("seed", 20261102)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "two-epoch"):
                research_window.validate_selection(suite, [group], jobs, {"short": protocols["short"] | {key: value}})
        with self.assertRaisesRegex(ValueError, "approved"):
            research_window.validate_selection(suite, [], jobs, protocols)

    def test_receipt_records_error_attempts_and_rejects_duplicate_terminal_start(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            proof = {"id": "r03-test", "queue_sha256": "pinned"}
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                with research_window.record_execution(run, proof):
                    raise RuntimeError("test failure")
            self.assertEqual(read_json(run / "maintenance_execution.json")["status"], "failed")
            with self.assertRaisesRegex(RuntimeError, "changed"):
                with research_window.record_execution(run, dict(proof, queue_sha256="different")):
                    self.fail("admitted changed queue")
            with research_window.record_execution(run, proof) as state:
                self.assertEqual(state["attempt"], 2)
                state["status"] = "completed"
            with self.assertRaisesRegex(RuntimeError, "terminal"):
                with research_window.record_execution(run, proof):
                    self.fail("duplicated completed execution")


class ExpandedSelectionTests(unittest.TestCase):
    def setUp(self):
        self.diagnostics = read_json(campaign.ROOT / "configs/training/phase5_heterogeneous_suite.json")
        self.research = read_json(campaign.ROOT / "configs/training/research_model_r02.json")
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / "preview"

    def test_real_diagnostics_and_research_groups_admit_individually_and_together(self):
        numeric = ("STAGE1-DIAG-05", "STAGE1-DIAG-05-VISUAL")
        point = ("EXP-R02-B33-PTV3", "EXP-R02-B34-PTV3")
        combined = dict(self.research, stages=[*self.diagnostics["stages"], *self.research["stages"]])
        for suite, groups, counts in (
            (self.diagnostics, numeric[:1], {"gpu_diag": 5}),
            (self.diagnostics, numeric[1:], {"gpu_diag": 10}),
            (self.research, point, {"train": 4, "eval": 4}),
            (combined, numeric + point, {"gpu_diag": 15, "train": 4, "eval": 4}),
        ):
            with self.subTest(groups=groups):
                protocols, jobs, pending = expand(suite, campaign.ROOT, self.output, groups)
                self.assertEqual(pending, {})
                self.assertEqual(Counter(job["kind"] for job in jobs), counts)
                research_window.validate_selection(suite, groups, jobs, protocols)

    def test_forged_subgroups_and_wrong_diagnostic_metadata_stay_rejected(self):
        group, sibling = "STAGE1-DIAG-05", "STAGE1-DIAG-05-VISUAL"
        groups = (group, sibling)
        protocols, jobs, _ = expand(self.diagnostics, campaign.ROOT, self.output, groups)
        for changes in (
            {"groups": [f"{group}/gpu_diag/extra"]},
            {"groups": [f"{group}/cpu_diag"], "kind": "cpu_diag"},
            {"groups": [f"{group}-forged/gpu_diag"]},
            {"groups": [f"{sibling}/gpu_diag"]},
            {"kind": "train"},
            {"diagnostic": "ordered_memory"},
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "explicitly selected groups"):
                research_window.validate_selection(self.diagnostics, groups, [jobs[0] | changes, *jobs[1:]], protocols)

    def test_unapproved_diagnostic_group_stays_rejected(self):
        groups = ("STAGE1-DIAG-04",)
        protocols, jobs, _ = expand(self.diagnostics, campaign.ROOT, self.output, groups)
        self.assertTrue(jobs)
        with self.assertRaisesRegex(ValueError, "approved research"):
            research_window.validate_selection(self.diagnostics, groups, jobs, protocols)

    def test_external_stage_and_job_dependencies_stay_rejected(self):
        group = "STAGE1-DIAG-05"
        groups = (group,)
        suite = dict(self.diagnostics, stages=[
            dict(stage, deps=["STAGE1-DIAG-04"]) if stage["id"] == group else stage
            for stage in self.diagnostics["stages"]
        ])
        protocols, jobs, _ = expand(suite, campaign.ROOT, self.output, groups)
        self.assertTrue(any(job["phase"] == "STAGE1-DIAG-04" for job in jobs))
        with self.assertRaisesRegex(ValueError, "external stage dependencies"):
            research_window.validate_selection(suite, groups, jobs, protocols)

        protocols, jobs, _ = expand(self.diagnostics, campaign.ROOT, self.output, groups)
        jobs[0]["dependencies"] = ["unselected_job"]
        with self.assertRaisesRegex(ValueError, "external job dependencies"):
            research_window.validate_selection(self.diagnostics, groups, jobs, protocols)


@unittest.skipUnless(sys.platform == "linux", "Requires true Linux flock and child process semantics")
class LinuxMaintenanceTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory())).resolve()
        self.old = self.root / "phase4"
        self.old.mkdir()
        self.project = self.root / "project"
        self.project.mkdir()
        self.window = {"run": str(self.old), "id": "r03-test"}
        (self.old / "resources").mkdir()
        write_json(self.old / "plan.json", {"schema": "phase4_suite_v1"})
        write_json(self.old / "queue.json", {"jobs": [{"id": "old_train", "status": "pending"}]})
        write_json(self.old / "controller.json", {"pid": 9876543})
        write_json(self.old / "status.json", {"status": maintenance.PAUSED, "maintenance_id": self.window["id"]})
        self.record = {"id": self.window["id"], "status": "paused", "queue_sha256": sha256(self.old / "queue.json"),
                       "tracked_processes": {}, "original_controller": {
                           "pid": 9876543, "identity": "old-dead", "registration": {"pid": 9876543}}}
        maintenance.publish(self.old, self.record)
        self.stack.enter_context(patch.object(campaign, "validate_server_output"))
        self.stack.enter_context(patch.object(campaign, "project_gpu_lock", side_effect=self.project_lock))
        self.idle = self.stack.enter_context(patch.object(campaign, "gpu_idle", return_value=True))

    def project_lock(self, output, *, shared=False, diagnostic_gpu=None):
        name = ".gpu01.controller.lock" if diagnostic_gpu is None else f".gpu{diagnostic_gpu}.diagnostic.lock"
        return campaign.controller_lock(self.project, name, shared=shared)

    def test_two_device_smokes_can_overlap_and_block_old_dispatch_and_duplicate_gpu(self):
        with research_window.admit(self.window, self.root / "smoke0", gpu="0") as (_, fds):
            self.assertEqual(len(fds), 3)
            self.idle.side_effect = lambda gpu: gpu == "1"
            with research_window.admit(self.window, self.root / "smoke1", gpu="1"):
                with self.assertRaisesRegex(RuntimeError, "already owns"):
                    with research_window.admit(self.window, self.root / "duplicate", gpu="1"):
                        self.fail("admitted duplicate GPU")
                with self.assertRaisesRegex(RuntimeError, "already owns"):
                    maintenance.release_dispatch(self.old, self.window["id"])
        self.assertEqual(maintenance.read_marker(self.old)["status"], "paused")

    def test_modified_queue_or_controller_cannot_be_admitted(self):
        write_json(self.old / "controller.json", {"pid": 41})
        with self.assertRaisesRegex(RuntimeError, "controller"):
            with research_window.admit(self.window, self.root / "smoke0", gpu="0"):
                self.fail("admitted stale identity")
        write_json(self.old / "controller.json", self.record["original_controller"]["registration"])
        write_json(self.old / "queue.json", {"jobs": []})
        with self.assertRaisesRegex(RuntimeError, "stale"):
            with research_window.admit(self.window, self.root / "smoke0", gpu="0"):
                self.fail("admitted stale SHA")

    def test_orphan_keeps_phase4_mutex_after_independent_controller_is_killed(self):
        ready = self.root / "worker-ready"
        finish = self.root / "worker-finish"
        worker = ("import os,pathlib,sys,time\n"
                  "print('worker started', flush=True)\n"
                  "if os.fork() != 0: os._exit(0)\n"
                  "for fd in os.environ['POINTCLOUD_EVAL_LOCK_FDS'].split(','): os.close(int(fd))\n"
                  "pathlib.Path(sys.argv[1]).touch()\n"
                  "for _ in range(4500):\n"
                  "    if pathlib.Path(sys.argv[2]).exists(): break\n"
                  "    time.sleep(.01)\n"
                  "os._exit(0)\n")
        log = self.root / "lock-owner.log"
        pid = os.fork()
        if pid == 0:
            try:
                with campaign.controller_lock(self.old) as dispatch, log.open("wb") as stream:
                    fds = (dispatch.fileno(),)
                    command = [sys.executable, "-c", worker, str(ready), str(finish)]
                    command, env = research_window.supervised_command(command, fds, os.environ)
                    with campaign.launch_gate(command, True, dict(env=env, stdout=stream, stderr=subprocess.STDOUT),
                                              lock_fds=fds) as (proc, release):
                        release()
                    status = proc.wait()
            except BaseException:
                import traceback

                log.write_text(traceback.format_exc())
                status = 1
            os._exit(status)
        reaped = False
        try:
            deadline = time.monotonic() + 30
            while not ready.exists() and time.monotonic() < deadline:
                reaped = os.waitpid(pid, os.WNOHANG)[0] == pid
                if reaped:
                    break
                time.sleep(.02)
            self.assertTrue(ready.exists(), f"controller exited={reaped}, log={log.read_text() if log.exists() else ''}")
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            reaped = True
            with self.assertRaisesRegex(RuntimeError, "already owns"):
                maintenance.release_dispatch(self.old, self.window["id"])
            finish.touch()
            deadline = time.monotonic() + 5
            while True:
                try:
                    released = maintenance.release_dispatch(self.old, self.window["id"])
                    break
                except RuntimeError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(.02)
            self.assertEqual(released["status"], "released")
        finally:
            finish.touch()
            if not reaped:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)

    def test_independent_queue_adopts_a_checkpoint_after_interruption(self):
        run = self.root / "independent"
        output = run / "jobs" / "ptv3"
        for directory in (output / "model", run / "code", run / "logs"):
            directory.mkdir(parents=True)
        (output / "model" / "model_resume.pth").touch()
        write_json(output / "status.json", {"status": "running"})
        jobs = [{"id": "ptv3", "status": "running", "kind": "train", "pid": 9876543, "gpu": "0",
                 "output": str(output), "dependencies": [], "checkpoint_layout": "split"}]

        def command(job, *_):
            self.assertTrue(job["resume_checkpoint"])
            receipt = json.dumps({"status": "completed"})
            result = json.dumps({"optimizer_updates": 2})
            return [sys.executable, "-c", "import pathlib,sys; p=pathlib.Path(sys.argv[1]); "
                    "(p/'status.json').write_text(sys.argv[2]); (p/'summary.json').write_text(sys.argv[3])",
                    str(output), receipt, result]

        with research_window.admit(self.window, run) as (proof, fds):
            with research_window.record_execution(run, proof) as state:
                status = campaign.execute_queue(run, jobs, 0, poll_seconds=.02, command_builder=command,
                                                reporter=lambda *_: None, lock_fds=fds)
                state.update(status=status, job_status_counts=dict(Counter(j["status"] for j in jobs)))
        self.assertEqual(status, "completed")
        self.assertEqual(jobs[0]["summary"]["optimizer_updates"], 2)
        self.assertEqual(maintenance.read_marker(self.old)["status"], "paused")
