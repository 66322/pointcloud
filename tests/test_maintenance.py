from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pointcloud_lab import campaign, maintenance
from pointcloud_lab.common import read_json, sha256, write_json
from pointcloud_lab.throughput import collect_trial, diagnostic_inputs, diagnostic_protocol, run_diagnostic


class MaintenanceTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name).resolve()
        self.run = self.home / "frozen"
        self.run.mkdir()
        (self.run / "logs").mkdir()
        (self.run / "resources").mkdir()
        self.registration = {"pid": 12345, "started_at": "2026-12-02T00:00:00+00:00"}
        self.controller = {"pid": 12345, "identity": ["boot", "100"],
                           "argv": ["python", "-u", "-m", "pointcloud_lab.campaign", "--out", str(self.run)],
                           "registration": self.registration}
        write_json(self.run / "controller.json", self.registration)
        write_json(self.run / "status.json", {"status": "running"})
        write_json(self.run / "plan.json", {"schema": "phase4_suite_v1"})
        write_json(self.run / "tokens.json", ["frame"])

    def job(self, name, kind, state, dependencies=(), **fields):
        return dict(id=name, output=str(self.run / "jobs" / name), kind=kind, status=state,
                    dependencies=list(dependencies), **fields)

    def queue(self, *jobs):
        write_json(self.run / "queue.json", {"jobs": jobs})

    def receipt(self, job, status="completed"):
        out = Path(job["output"])
        out.mkdir(parents=True)
        write_json(out / "status.json", {"status": status, "ended_at": "from-child"})
        if status == "completed":
            fields = {"optimizer_updates": 2} if job["kind"] == "train" else {
                "miou_pct": 80., "macc_pct": 81., "oa_pct": 90.}
            write_json(out / "summary.json", fields)

    def paused(self, *jobs):
        self.queue(*jobs)
        record = {"id": "approved", "status": "paused", "queue_sha256": sha256(self.run / "queue.json"),
                  "original_controller": self.controller, "tracked_processes": {}}
        maintenance.publish(self.run, record)
        write_json(self.run / "status.json", {"status": maintenance.PAUSED, "maintenance_id": "approved"})
        return record

    def lock_patches(self, stack):
        stack.enter_context(patch.object(campaign, "validate_server_output"))
        stack.enter_context(patch.object(campaign, "project_gpu_lock",
                                        side_effect=lambda _: campaign.controller_lock(self.home, "gpu.lock")))
        stack.enter_context(patch.object(maintenance.resources, "proc_identity", return_value=None))
        return stack.enter_context(patch.object(campaign, "gpu_idle", return_value=True))

    def test_only_requested_evaluations_and_evaluation_ancestors_can_be_dispatched(self):
        gate = self.job("gate", "train", "running")
        scored = self.job("gate_clean", "eval", "pending", ["gate"])
        paired = self.job("compare", "diag_eval", "pending", ["gate_clean"])
        later = self.job("later", "train", "pending")
        jobs = [gate, scored, paired, later, self.job("extra", "eval", "pending", ["later"])]
        self.assertEqual(maintenance.selected_evals(jobs, ["compare"]), ["compare", "gate_clean"])
        self.assertEqual(maintenance.selected_evals(jobs, []), [])
        with self.assertRaisesRegex(ValueError, "prerequisite later"):
            maintenance.selected_evals(jobs, ["extra"])

    def test_scheduler_drains_naturally_checks_dependencies_and_preserves_unselected_jobs(self):
        gate = self.job("gate", "train", "running", gpu="0", pid=13123)
        later = self.job("later", "train", "pending", ["gate"])
        clean = self.job("gate_clean", "eval", "pending", ["gate"])
        untouched = self.job("untouched", "eval", "pending", ["gate"])
        self.receipt(gate)
        launched = []

        @contextmanager
        def launch(command, gated, _options):
            self.assertTrue(gated)
            self.assertEqual(command, ["gate_clean"])
            self.assertEqual(gate["status"], "completed")
            launched.append(clean["id"])

            def release():
                self.receipt(clean)

            yield SimpleNamespace(pid=13124, poll=lambda: 0), release

        with patch.object(maintenance.resources, "job_process_matches", return_value=False), patch.object(
                maintenance.resources, "proc_identity", return_value=["boot", "200"]), patch.object(
                campaign, "gpu_idle", return_value=True), patch.object(campaign, "launch_gate", launch):
            outcome = campaign.execute_queue(
                self.run, [gate, later, clean, untouched], 1, poll_seconds=0,
                command_builder=lambda job, *_args: [job["id"]], reporter=lambda *_args: None,
                drain_evals={"gate_clean"})
        self.assertEqual(outcome, maintenance.PAUSED)
        self.assertEqual(launched, ["gate_clean"])
        self.assertIsNone(gate["exit_code"])
        self.assertEqual(gate["ended_at"], "from-child")
        self.assertEqual(clean["status"], "completed")
        self.assertEqual(later["status"], "pending")
        self.assertEqual(untouched["status"], "pending")

    def test_missing_terminal_receipt_keeps_original_running_state(self):
        running = self.job("gate", "train", "running", gpu="1", pid=13123)
        with patch.object(maintenance.resources, "job_process_matches", return_value=False), patch.object(
                campaign, "gpu_idle") as gpu:
            with self.assertRaisesRegex(RuntimeError, "No terminal task receipt"):
                campaign.execute_queue(self.run, [running], 1, reporter=lambda *_: None, drain_evals=set())
        self.assertEqual(read_json(self.run / "queue.json")["jobs"][0]["status"], "running")
        gpu.assert_not_called()

    def test_blocked_pidfd_preflight_never_creates_maintenance_or_signals_controller(self):
        with patch.object(campaign, "validate_server_output"), patch.object(
                maintenance.pidfd_compat, "require_pidfd", side_effect=RuntimeError("pidfd blocked")), patch.object(
                maintenance, "handoff") as handoff:
            with self.assertRaisesRegex(RuntimeError, "pidfd blocked"):
                maintenance.pause_dispatch(self.run, "check", [])
        handoff.assert_not_called()
        self.assertEqual(maintenance.read_marker(self.run), {})
        self.assertEqual(read_json(self.run / "status.json")["status"], "running")

    def test_explicit_handoff_only_signals_verified_controller(self):
        running = self.job("gate", "train", "running", gpu="0", pid=13123)
        self.queue(running, self.job("next", "train", "pending"))
        event = []
        record = {"id": "case", "status": "requested", "original_controller": self.controller,
                  "requested_evals": [], "tracked_processes": {}}
        with patch.multiple(signal, SIGCONT=18, SIGKILL=9, create=True), patch.object(
                maintenance, "same_process", return_value=True), patch.object(
                maintenance.resources, "open_pid", return_value=8), patch.object(
                maintenance.resources, "stopped", side_effect=lambda pid, fd: event.append(("stop", pid, fd))), patch.object(
                maintenance.resources, "send", side_effect=lambda fd, sig: event.append(("send", fd, sig))), patch.object(
                maintenance.resources, "wait_exit"), patch.object(
                maintenance.resources, "alive_fd", return_value=True), patch.object(
                maintenance.resources, "proc_args", return_value=self.controller["argv"]), patch.object(
                maintenance.resources, "job_process_matches", return_value=True), patch.object(
                maintenance.resources, "proc_identity", return_value=["boot", "200"]), patch.object(
                maintenance.resources, "child_pids", side_effect=lambda pid: {13123} if pid == 12345 else set()):
            maintenance.handoff(self.run, record)
        self.assertEqual(event, [("stop", 12345, 8), ("send", 8, 9), ("send", 8, 18)])
        self.assertEqual(read_json(self.run / "queue.json")["jobs"][0]["status"], "running")
        self.assertEqual(maintenance.read_marker(self.run)["tracked_processes"], {"13123": ["boot", "200"]})

    def test_handoff_rejects_dispatch_race_and_continues_original_controller(self):
        self.queue(self.job("next", "train", "pending"))
        record = {"id": "case", "status": "requested", "original_controller": self.controller,
                  "requested_evals": [], "tracked_processes": {}}
        with patch.multiple(signal, SIGCONT=18, SIGKILL=9, create=True), patch.object(
                maintenance, "same_process", return_value=True), patch.object(
                maintenance.resources, "open_pid", return_value=8), patch.object(
                maintenance.resources, "stopped"), patch.object(
                maintenance.resources, "send") as send, patch.object(
                maintenance.resources, "alive_fd", return_value=True), patch.object(
                maintenance.resources, "proc_args", return_value=self.controller["argv"]), patch.object(
                maintenance.resources, "child_pids", return_value={61999}), patch.object(
                maintenance.resources, "proc_identity", return_value=["boot", "200"]):
            with self.assertRaisesRegex(RuntimeError, "between dispatch and registration"):
                maintenance.handoff(self.run, record)
        send.assert_called_once_with(8, 18)
        self.assertEqual(maintenance.read_marker(self.run), {})

    def test_acknowledgement_requires_exact_id_fresh_queue_and_both_gpus_idle(self):
        job = self.job("gate", "train", "pending")
        record = self.paused(job)
        with ExitStack() as stack:
            gpu = self.lock_patches(stack)
            with self.assertRaisesRegex(RuntimeError, "different ID"):
                maintenance.check_pause_receipt(self.run, "unapproved", record)
            gpu.assert_not_called()
            gpu.side_effect = lambda device: device == "0"
            with self.assertRaisesRegex(RuntimeError, "must both be idle"):
                maintenance.check_pause_receipt(self.run, "approved", record)
            self.assertEqual([call.args[0] for call in gpu.call_args_list], ["0", "1"])
            self.queue(job, self.job("other", "train", "pending"))
            gpu.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "stale"):
                maintenance.check_pause_receipt(self.run, "approved", record)
            gpu.assert_not_called()

    def test_interrupted_drain_retries_and_publishes_pause_only_after_confirming(self):
        waiting = self.job("gate", "train", "pending")
        self.queue(waiting)
        record = {"id": "prepared", "status": "draining", "requested_evals": [], "allowed_evals": [],
                  "original_controller": self.controller, "tracked_processes": {}}
        maintenance.publish(self.run, record)
        with ExitStack() as stack:
            self.lock_patches(stack)
            stack.enter_context(patch.object(maintenance.pidfd_compat, "require_pidfd", return_value={"status": "ok"}))
            stack.enter_context(patch.object(maintenance, "frozen_controller_call"))
            mock = stack.enter_context(patch.object(campaign, "execute_queue",
                                                   side_effect=[KeyboardInterrupt(), maintenance.PAUSED]))
            with self.assertRaises(KeyboardInterrupt):
                maintenance.pause_dispatch(self.run, "prepared", [])
            self.assertEqual(maintenance.read_marker(self.run)["status"], "draining")
            self.assertEqual(read_json(self.run / "status.json")["status"], "running")
            paused = maintenance.pause_dispatch(self.run, "prepared", [])
            self.assertEqual(paused["status"], "paused")
            self.assertNotIn("last_error", paused)
            self.assertEqual(mock.call_count, 2)
            maintenance.check_pause_receipt(self.run, "prepared", paused)
        self.assertEqual(read_json(self.run / "queue.json")["jobs"][0]["status"], "pending")

    def test_failed_diagnostic_releases_process_locks_and_original_queue_can_be_released(self):
        gate = self.job("gate", "train", "completed", method="gate", phase="medium")
        self.paused(gate, self.job("later", "train", "pending"))
        before = (self.run / "queue.json").read_bytes()
        protocol = {"workers": 4, "prefetch_factor": 1, "profile_steps": 20, "batch_size": 6, "seed": 20261101}
        write_json(self.run / "medium_protocol.json", protocol)
        weight = self.home / "weight"
        weight.touch()
        write_json(self.run / "paths.json", {"weight": str(weight), "hf_cache": str(self.home),
                                             "ditr_root": str(self.home), "expected_upstream_commit": "upstream"})
        output = self.home / "diagnostic"
        args = SimpleNamespace(gpu="0", job="gate", eval_tokens=None, mode="throughput", maintenance_id="approved",
                               warmup_steps=40, steps=120, workers=None, prefetch_factor=None,
                               checkpoint_probe=False, record_shapes=False)
        with ExitStack() as stack:
            self.lock_patches(stack)
            stack.enter_context(patch("pointcloud_lab.throughput.source_audit",
                                      return_value={"checkout_git": {"sha": "new", "dirty": ""}}))
            inputs = {"weight": {"path": str(weight), "bytes": 0}, "config": {"path": str(self.home / "config.py")},
                      "hf_cache": str(self.home)}
            stack.enter_context(patch("pointcloud_lab.throughput.audit_upstream",
                                      return_value=({"root": str(self.home), "sha": "upstream",
                                                     "tracked_clean": True, "inputs": inputs}, set())))
            stack.enter_context(patch("pointcloud_lab.throughput.subprocess.run",
                                      return_value=SimpleNamespace(stdout="GPU-aaaa-bbbb\n")))

            def child_failure(_command, *_args, lock_fds, **_kwargs):
                self.assertEqual(len(lock_fds), 2)
                for fd in lock_fds:
                    os.fstat(fd)
                with self.assertRaisesRegex(RuntimeError, "already owns"):
                    maintenance.release_dispatch(self.run, "approved")
                return 1, []

            stack.enter_context(patch("pointcloud_lab.throughput.collect_trial", side_effect=child_failure))
            with self.assertRaisesRegex(RuntimeError, "Diagnostic child failed"):
                run_diagnostic(args, self.run, output)
            self.assertEqual(read_json(output / "status.json")["status"], "failed")
            self.assertEqual(maintenance.read_marker(self.run)["status"], "paused")
            self.assertEqual(maintenance.release_dispatch(self.run, "approved")["status"], "released")
        self.assertEqual((self.run / "queue.json").read_bytes(), before)
        comparison = read_json(output / "protocol_comparison.json")
        self.assertEqual(comparison["protocol_changes"], {"profile_steps": [20, 0]})
        self.assertEqual(comparison["checkout_protocol"]["workers"], 4)

        jobs = read_json(self.run / "queue.json")["jobs"]

        @contextmanager
        def resume_launch(command, _gated, _options):
            self.assertEqual(command, ["later"])
            self.receipt(jobs[1])
            yield SimpleNamespace(pid=33124, poll=lambda: 0), lambda: None

        with patch.object(campaign, "gpu_idle", return_value=True), patch.object(
                campaign, "launch_gate", resume_launch):
            state = campaign.execute_queue(self.run, jobs, 1, poll_seconds=0, reporter=lambda *_: None,
                                           command_builder=lambda job, *_args: [job["id"]])
        self.assertEqual(state, "completed")
        self.assertEqual([job["status"] for job in jobs], ["completed", "completed"])

    def test_reported_loader_wins_and_explicit_differences_are_visible(self):
        gate = self.job("gate", "train", "completed", method="gate", phase="medium",
                        resources={"protocol_file": str(self.home / "effective.json"),
                                   "paths_file": str(self.home / "effective_paths.json")})
        original = {"workers": 4, "prefetch_factor": 1, "profile_steps": 20}
        write_json(self.home / "effective.json", original)
        out = Path(gate["output"])
        out.mkdir(parents=True)
        write_json(out / "loader.json", {"num_workers": 16, "prefetch_factor": 2})
        protocol, paths, evidence = diagnostic_inputs(self.run, gate)
        self.assertEqual(protocol, original)
        self.assertEqual(paths.name, "effective_paths.json")
        args = SimpleNamespace(workers=None, prefetch_factor=None)
        self.assertEqual(diagnostic_protocol(protocol, evidence, args),
                         {"workers": 16, "prefetch_factor": 2, "profile_steps": 0})
        args.workers, args.prefetch_factor = 8, 3
        self.assertEqual(diagnostic_protocol(protocol, evidence, args),
                         {"workers": 8, "prefetch_factor": 3, "profile_steps": 0})

    def test_supervisor_cleans_up_its_process_group_on_interrupt(self):
        proc = Mock(pid=22577)
        proc.poll.return_value = None
        with patch("pointcloud_lab.throughput.subprocess.Popen", return_value=proc) as popen, patch(
                "pointcloud_lab.throughput.inventory", side_effect=KeyboardInterrupt()), patch(
                "pointcloud_lab.throughput.os.killpg", create=True) as terminate:
            with self.assertRaises(KeyboardInterrupt):
                collect_trial(["diagnostic"], self.run, self.home, {}, lock_fds=(19, 20))
        self.assertEqual(popen.call_args.kwargs["pass_fds"], (19, 20))
        terminate.assert_called_once_with(22577, signal.SIGTERM)
