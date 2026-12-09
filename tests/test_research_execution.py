"""Exercise registered r03 queues locally up to the actual workers' upstream boundary."""
from collections import Counter
from contextlib import ExitStack, contextmanager, redirect_stdout
import io
import os
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pointcloud_lab import artifact_cleanup, campaign, evaluate, maintenance, phase4_campaign, research_window, train
from pointcloud_lab.common import read_json, sha256, write_json
from pointcloud_lab.queue_resources import option


POINT = ("EXP-R02-B33-PTV3", "EXP-R02-B34-PTV3")
DIAGNOSTICS = ("STAGE1-DIAG-05", "STAGE1-DIAG-05-VISUAL")


class UpstreamBoundary(Exception):
    pass


class ResearchExecutionTests(unittest.TestCase):
    def setUp(self):
        fixtures = ExitStack()
        self.addCleanup(fixtures.close)
        self.root = Path(fixtures.enter_context(TemporaryDirectory())).resolve()
        runs = self.root / "runs"
        self.frozen = runs / "phase4"
        (self.frozen / "resources").mkdir(parents=True)
        self.output = runs / "research"
        self.maintenance_id = "r03-offline-integration"
        write_json(self.frozen / "plan.json", {"schema": "phase4_suite_v1"})
        write_json(self.frozen / "queue.json", {"jobs": [{"id": "old", "status": "pending",
                                                          "output": str(self.frozen / "jobs/old")}]})
        self.frozen_queue = (self.frozen / "queue.json").read_bytes()
        controller = {"pid": 987654321}
        write_json(self.frozen / "controller.json", controller)
        write_json(self.frozen / "status.json", {"status": maintenance.PAUSED, "maintenance_id": self.maintenance_id})
        maintenance.publish(self.frozen, {"id": self.maintenance_id, "status": "paused", "tracked_processes": {},
                            "queue_sha256": sha256(self.frozen / "queue.json"), "original_controller": {
                                "pid": controller["pid"], "identity": ["offline", "0"], "registration": controller}})

        self.plan = campaign.ROOT / "configs/training/research_model_r02.json"
        self.diagnostic_plan = campaign.ROOT / "configs/training/phase5_heterogeneous_suite.json"
        ditr = self.root / "upstream"
        ditr.mkdir()
        self.paths = {"ditr_root": str(ditr)}
        for key in ("data_root", "hf_cache"):
            (self.root / key).mkdir()
            self.paths[key] = str(self.root / key)
        for key in ("config", "weight", "info"):
            self.paths[key] = str(self.root / key)
            Path(self.paths[key]).touch()
        self.write_tokens(phase4_campaign.NUSCENES_VALIDATION_FRAMES)
        self.paths_file = self.root / "paths.json"
        write_json(self.paths_file, self.paths)

        self.dispatched = []
        self.interruptions = 0
        self.fail_first_train = False
        fixtures.enter_context(redirect_stdout(io.StringIO()))
        fixtures.enter_context(patch.object(artifact_cleanup, "SERVER_RUNS", runs))
        fixtures.enter_context(patch.object(phase4_campaign.campaign, "validate_server_output"))
        fixtures.enter_context(patch.object(research_window, "sys", SimpleNamespace(platform="linux", executable=sys.executable)))
        fixtures.enter_context(patch.object(campaign, "project_gpu_lock", side_effect=self.project_lock))
        self.gpu_idle = fixtures.enter_context(patch.object(campaign, "gpu_idle", return_value=True))
        fixtures.enter_context(patch.object(campaign, "launch_gate", self.launch))
        fixtures.enter_context(patch.object(campaign.time, "sleep"))
        fixtures.enter_context(patch("pointcloud_lab.resource_monitor.inventory", return_value={"cpu_budget": 8}))

    def prepare_upstream(self):
        ditr = Path(self.paths["ditr_root"])
        (ditr / "pointcept").mkdir()
        (ditr / "pointcept/__init__.py").touch()
        git = ["git", "-C", str(ditr), "-c", "user.name=Offline", "-c", "user.email=offline@example.invalid",
               "-c", "commit.gpgsign=false", "-c", "gc.auto=0", "-c", "maintenance.auto=false"]
        git_env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        git_env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
        for args in (["init", "-q"], ["add", "pointcept"], ["commit", "-qm", "CPU entrypoint fixture"]):
            subprocess.run([*git, *args], env=git_env, check=True, capture_output=True)
        self.paths["expected_upstream_commit"] = subprocess.check_output(
            [*git, "rev-parse", "HEAD"], env=git_env, text=True).strip()
        write_json(self.paths_file, self.paths)

    def project_lock(self, output, *, shared=False, diagnostic_gpu=None):
        name = "project.lock" if diagnostic_gpu is None else f"device-{diagnostic_gpu}.lock"
        return campaign.controller_lock(self.root, name, shared=shared)

    def write_tokens(self, count, *, duplicate=False):
        with Path(self.paths["info"]).open("wb") as stream:
            pickle.dump([{"lidar_token": str(0 if duplicate else index)} for index in range(count)], stream)

    def cli(self, groups=POINT, *, plan=None, resume=False, authorize=True, diagnostic_jobs=()):
        argv = ["campaign", "--out", str(self.output), "--maintenance-run", str(self.frozen),
                "--maintenance-id", self.maintenance_id]
        if authorize:
            argv.append("--authorize-maintenance")
        if resume:
            argv.append("--resume")
        else:
            argv.extend(("--paths", str(self.paths_file), "--plan", str(plan or self.plan)))
            for group in groups:
                argv.extend(("--group", group))
        for identifier in diagnostic_jobs:
            argv.extend(("--diagnostic-job", identifier))
        with patch.object(sys, "argv", argv):
            campaign.main()

    def worker_preflight(self, command):
        entrypoint = train.main if command[3] == "pointcloud_lab.train" else evaluate.main
        self.assertIn(command[3], {"pointcloud_lab.train", "pointcloud_lab.evaluate"})
        with (patch.object(sys, "argv", command[3:]), patch.object(sys, "path", sys.path[:]),
              patch.object(sys, "pycache_prefix", sys.pycache_prefix),
              patch.object(sys, "dont_write_bytecode", sys.dont_write_bytecode),
              patch.object(os, "environ", dict(os.environ)),
              patch.object(train, "set_visible_gpu") as train_device,
              patch("pointcloud_lab.performance.set_visible_gpu") as eval_device,
              patch.object(os, "chdir", side_effect=UpstreamBoundary) as boundary):
            with self.assertRaises(UpstreamBoundary):
                entrypoint()
        boundary.assert_called_once_with(self.paths["ditr_root"])
        (train_device if entrypoint is train.main else eval_device).assert_called_once_with(option(command, "--gpu"), None)

    @contextmanager
    def launch(self, wrapped, managed, options, *, lock_fds):
        self.assertTrue(managed)
        self.assertEqual(len(lock_fds), 4)
        self.assertEqual(options["cwd"], self.output / "code")
        self.assertEqual(options["env"]["POINTCLOUD_EVAL_LOCK_FDS"], ",".join(map(str, lock_fds)))
        command = wrapped[3:]
        here = Path(option(command, "--out"))
        pid = 987650000 + len(self.dispatched)
        exit_code = 0

        def release():
            nonlocal exit_code
            jobs = {job["id"]: job for job in read_json(self.output / "queue.json")["jobs"]}
            job = jobs[here.name]
            self.assertEqual((job["status"], job["pid"], job["command"]), ("running", pid, command))
            self.assertTrue(all(jobs[key]["status"] == "completed" for key in job["dependencies"]))
            if job["kind"] == "eval":
                parent = Path(option(command, "--trained-run"))
                self.assertEqual(parent, Path(jobs[job["train_job"]]["output"]))
                self.assertTrue((parent / "model/model_last.pth").is_file())
                self.assertEqual(option(command, "--het-condition"), "point_only")
                self.assertIn("--single-augmentation", command)
            else:
                protocol = read_json(option(command, "--protocol"))
                self.assertEqual((protocol["epochs"], protocol["batch_size"], protocol["seed"]), (2, 6, 20261101))
                self.assertEqual(protocol["workers"], 2)
            if job.get("visual_variant") == "frozen":
                self.assertIn("--frozen-visual-source", command)
                self.assertTrue((self.output / "code/pointcloud_lab/_frozen_visual/phase4_sampling.py").is_file())
            if job.get("legacy_visual_csr"):
                self.assertIn("--legacy-visual-csr", command)
            self.dispatched.append((job, command))
            self.worker_preflight(command)
            # Synthetic backend only, after real CLI parsing, file checks, and job dispatch.
            if self.fail_first_train and job["kind"] == "train":
                self.fail_first_train = False
                exit_code = 1
                write_json(here / "status.json", {"status": "failed", "error": "offline worker fixture"})
                return
            if job["kind"] == "train":
                model = here / "model"
                model.mkdir(exist_ok=True)
                (model / "model_resume.pth").touch()
                if self.interruptions:
                    self.interruptions -= 1
                    write_json(here / "provenance.json", {"point_inputs": {"offline_fixture": True}})
                    write_json(here / "status.json", {"status": "running"})
                    raise InterruptedError("offline controller interruption after checkpoint")
                self.assertIn("--split-checkpoint", command)
                (model / "model_last.pth").touch()
                summary = {"optimizer_updates": 2}
            elif job["kind"] == "gpu_diag":
                self.assertIn("--audit-first-update", command)
                summary = {"counts": {"attempts": 1, "optimizer_updates": 1}}
            else:
                summary = {"miou_pct": 0., "macc_pct": 0., "oa_pct": 0.}
            write_json(here / "summary.json", summary)
            write_json(here / "status.json", {"status": "completed"})

        yield SimpleNamespace(pid=pid, poll=lambda: exit_code), release

    def test_registered_queue_dispatches_valid_worker_commands_and_archives_terminal_receipt(self):
        self.prepare_upstream()
        plan = read_json(self.plan)
        plan["stages"] += [stage for stage in read_json(self.diagnostic_plan)["stages"] if stage["id"] in DIAGNOSTICS]
        combined = self.root / "combined.json"
        write_json(combined, plan)
        self.cli((*DIAGNOSTICS, *POINT), plan=combined)
        self.assertEqual(Counter(job["kind"] for job, _ in self.dispatched), {"gpu_diag": 15, "train": 4, "eval": 4})
        report = read_json(self.output / "summary.json")
        self.assertEqual(report["status_counts"], {"completed": 23})
        self.assertEqual(len(report["diagnostics"]), 15)
        self.assertTrue((self.output / "comparison.csv").is_file())
        receipt = read_json(self.output / "maintenance_execution.json")
        self.assertEqual(receipt["status"], "completed")
        self.assertEqual(receipt, read_json(self.output / "evidence/maintenance_execution.json"))
        self.assertEqual(read_json(self.output / "artifact_finalize.json")["removed"], 0)
        self.assertEqual((self.frozen / "queue.json").read_bytes(), self.frozen_queue)
        before = (self.output / "status.json").read_bytes()
        for idle, error in ((False, "must both be idle"), (True, "terminal")):
            self.gpu_idle.return_value = idle
            with self.assertRaisesRegex(RuntimeError, error):
                self.cli(resume=True)
            self.assertEqual((self.output / "status.json").read_bytes(), before)
        self.assertEqual(len(self.dispatched), 23)

    def test_registered_train_can_resume_twice_with_same_frozen_protocol(self):
        self.prepare_upstream()
        self.interruptions = 2
        for resume in (False, True):
            with self.assertRaisesRegex(InterruptedError, "offline controller interruption"):
                self.cli(resume=resume)
        self.cli(resume=True)
        identifier = self.dispatched[0][0]["id"]
        attempts = [cmd for job, cmd in self.dispatched if job["id"] == identifier]
        self.assertEqual(["--resume" in cmd for cmd in attempts], [False, True, True])
        self.assertEqual(len({option(cmd, "--protocol") for cmd in attempts}), 1)
        receipt = read_json(self.output / "maintenance_execution.json")
        self.assertEqual((receipt["status"], receipt["attempt"], receipt["job_status_counts"]),
                         ("completed", 3, {"completed": 8}))

    def test_exact_representative_diagnostics_use_registered_worker_commands(self):
        self.prepare_upstream()
        identifiers = ("STAGE1-DIAG-05__control", "STAGE1-DIAG-05-VISUAL__b12_dynamic_current")
        self.cli(DIAGNOSTICS, plan=self.diagnostic_plan, diagnostic_jobs=identifiers)
        commands = {job["id"]: cmd for job, cmd in self.dispatched}
        self.assertEqual(set(commands), set(identifiers))
        self.assertNotIn("--visual-candidate-audit", commands[identifiers[0]])
        self.assertIn("--visual-candidate-audit", commands[identifiers[1]])
        self.assertNotIn("--frozen-visual-source", commands[identifiers[1]])
        self.assertEqual(read_json(self.output / "selection.json")["diagnostic_jobs"], list(identifiers))
        self.assertEqual((self.frozen / "queue.json").read_bytes(), self.frozen_queue)

    def test_exact_diagnostic_selection_rejects_unregistered_or_unselected_ids(self):
        control = "STAGE1-DIAG-05__control"
        for identifiers in ((control, control), (control + "_fake",),
                            ("STAGE1-DIAG-05-VISUAL__b12_dynamic_current",)):
            with self.assertRaisesRegex(ValueError, "distinct registered first-update IDs"):
                self.cli(DIAGNOSTICS[:1], plan=self.diagnostic_plan, diagnostic_jobs=identifiers)
        self.assertFalse(self.output.exists())
        self.gpu_idle.assert_not_called()

    def test_failed_train_blocks_its_evaluation_and_archives_evidence(self):
        self.prepare_upstream()
        self.fail_first_train = True
        self.cli()
        jobs = read_json(self.output / "queue.json")["jobs"]
        failed = next(job for job in jobs if job["status"] == "failed")
        self.assertEqual(failed["kind"], "train")
        blocked, = [job for job in jobs if job["status"] == "blocked"]
        self.assertEqual(blocked["train_job"], failed["id"])
        self.assertEqual(Counter(job["status"] for job in jobs), {"completed": 6, "failed": 1, "blocked": 1})
        receipt = read_json(self.output / "evidence/maintenance_execution.json")
        self.assertEqual(receipt["status"], "completed_with_failures")
        self.assertEqual(read_json(self.output / "evidence/jobs" / failed["id"] / "status.json")["status"], "failed")

    def test_invalid_resources_and_unauthorized_requests_stop_before_dispatch(self):
        with self.assertRaisesRegex(ValueError, "all maintenance authorization arguments"):
            self.cli(authorize=False)
        write_json(self.paths_file, dict(self.paths, weight=str(self.root / "absent.pth")))
        with self.assertRaisesRegex(ValueError, "no runnable jobs.*missing_inputs.*weight"):
            self.cli()
        write_json(self.paths_file, self.paths)
        for count, duplicate, error in ((1, False, "requires 6019 distinct validation frames"),
                                        (phase4_campaign.NUSCENES_VALIDATION_FRAMES, True, "Duplicate lidar tokens")):
            self.write_tokens(count, duplicate=duplicate)
            with self.assertRaisesRegex(ValueError, error):
                self.cli()
        self.assertFalse(self.output.exists())
        self.gpu_idle.assert_not_called()

    def test_r02_optional_resources_and_existing_static_job_count(self):
        suite = read_json(self.plan)
        protocols, jobs, pending = phase4_campaign.expand(suite, campaign.ROOT, self.output)
        self.assertEqual((Counter(job["kind"] for job in jobs), pending), ({"train": 15, "eval": 36}, {}))
        by_id = {job["id"]: job for job in jobs}
        for job in jobs:
            with self.subTest(job=job["id"]):
                command = phase4_campaign.command(dict(job, gpu="0"), self.output, by_id,
                                                  phase4_campaign.NUSCENES_VALIDATION_FRAMES)
                self.assertEqual(option(command, "--out"), job["output"])
                if job["kind"] == "train":
                    self.assertIn(option(command, "--method"), protocols[job["phase"]]["methods"])
                    self.assertIn("--split-checkpoint", command)
                else:
                    self.assertEqual(option(command, "--trained-run"), by_id[job["train_job"]]["output"])
                    stf = job["condition"] == "stf_val"
                    self.assertEqual(option(command, "--proposal-condition" if stf else "--het-condition"),
                                     job["condition"])
                    self.assertEqual(Path(option(command, "--tokens")).name, "stf_tokens.json" if stf else "tokens.json")
                    self.assertEqual(int(option(command, "--expected-frames")), 250 if stf else phase4_campaign.NUSCENES_VALIDATION_FRAMES)
        _, available, blocked = phase4_campaign.expand(suite, campaign.ROOT, self.output, resources=self.paths)
        for group, evidence in (
            ("EXP-R02-C33-ANCHORUP", "b1_anchorup_l14_official"),
            ("EXP-R02-B3-PROJECTION", "b3_official_freqfusion"),
            ("EXP-R02-C36-PMM", "autonomy_c_pmm"),
            ("EXP-R02-HET-VISPROP", "stf_val"),
        ):
            self.assertIn(evidence, blocked[group])
        self.assertTrue({job["method"] for job in available}.isdisjoint(
            {"b1_anchorup_l14_official", "b3_official_freqfusion", "b3_freqfusion_projection_guard", "autonomy_c_pmm"}))
