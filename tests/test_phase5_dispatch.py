"""Phase 5 controller and safety checks using local receipts, without CUDA."""
from contextlib import contextmanager, nullcontext
import multiprocessing as mp
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from pointcloud_lab import campaign
from pointcloud_lab.common import read_json, write_json
from pointcloud_lab.export_record import export_job
from pointcloud_lab.queue_resources import loader_budget
from pointcloud_lab.train import build_train_loader, loader_receipt
from pointcloud_lab.training_data import initialize_worker

ROOT = Path(__file__).resolve().parents[1]


class DispatchTests(unittest.TestCase):
    def run_dispatch(self, cores, *, overrides=None, mixed=False, memory=None, shm=None, io=None, resume=False):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("code", "logs", "resources"):
                (root / name).mkdir()
            spec = read_json(ROOT / "configs/training/phase5_view_training.json")
            write_json(root / "train_protocol.json", spec)
            write_json(root / "paths.json", {})
            kinds = ["cpu_diag", "train", "eval" if mixed else "train"]
            jobs = [dict(id=f"job{i}", kind=kind, method="control", status="pending",
                         dependencies=[], output=str(root / "jobs" / f"job{i}"))
                    for i, kind in enumerate(kinds)]
            if resume:
                jobs[1]["resume_checkpoint"] = True
                frozen = root / "frozen.json"
                write_json(frozen, dict(spec, workers=3, prefetch_factor=4))
                jobs[1]["resources"] = {"protocol_file": str(frozen), "settings": {"workers": 3},
                                       "dispatches": [{"source": "first_dispatch"}]}
            if overrides:
                write_json(root / "resources/current.json", {
                    "id": "launch", "settings": overrides, "eligible_job_ids": [j["id"] for j in jobs]})
            live = {}
            peaks = []
            actual = {}

            def command(job, *_):
                argv = [job["id"], "-m", "pointcloud_lab." + {"train": "train", "eval": "evaluate",
                                                            "cpu_diag": "het_coverage"}[job["kind"]],
                        "--paths", str(root / "paths.json")]
                if job["kind"] == "train":
                    argv.extend(("--protocol", str(root / "train_protocol.json")))
                return argv

            @contextmanager
            def launch(argv, managed, options):
                job = next(j for j in jobs if j["id"] == argv[0])
                output = Path(job["output"])

                def poll():
                    live.pop(job["id"])
                    return 0

                def release():
                    if job["kind"] == "cpu_diag":
                        self.assertEqual(options["env"]["CUDA_VISIBLE_DEVICES"], "")
                        summary, cost = {"counts": {}}, 1
                    elif job["kind"] == "eval":
                        io_workers = int(argv[argv.index("--io-workers") + 1])
                        prefetch = int(argv[argv.index("--prefetch-frames") + 1])
                        summary, cost = dict(miou_pct=0, macc_pct=0, oa_pct=0), 1 + io_workers + bool(prefetch)
                    else:
                        effective = read_json(argv[argv.index("--protocol") + 1])
                        loader = build_train_loader(torch, effective, dataset=list(range(12)), sampler=None,
                                                    context=mp.get_context("spawn"), collate_fn=None,
                                                    worker_init_fn=initialize_worker)
                        actual[job["id"]] = loader_receipt(loader, resumed=bool(job.get("resume_checkpoint")))
                        self.assertEqual(effective["seed"], spec["seed"])
                        self.assertEqual(effective["batch_size"], 6)
                        self.assertEqual(effective["epochs"], 2)
                        cost, summary = 1 + loader.num_workers, {"optimizer_updates": 1}
                    live[job["id"]] = cost
                    peaks.append((len(live), sum(live.values()) + 1))
                    output.mkdir(parents=True)
                    write_json(output / "status.json", {"status": "completed"})
                    write_json(output / "summary.json", summary)
                yield SimpleNamespace(pid=12345, poll=poll), release

            observed = {"cpu_budget": cores, "memory": {"conservative_available_bytes": memory},
                        "shm": {"free": shm} if shm is not None else None, "io_pressure": io}
            with patch.object(campaign, "launch_gate", launch), patch.object(campaign, "gpu_idle", return_value=True), \
                    patch("pointcloud_lab.queue_resources.proc_identity", return_value=None):
                state = campaign.execute_queue(root, jobs, 1, poll_seconds=0, command_builder=command,
                                               reporter=lambda *_: None, managed_resources=True,
                                               shared_cpu=loader_budget(observed))
            return state, read_json(root / "queue.json")["jobs"], actual, peaks

    def test_dispatch_16_2_on_two_gpus_with_cpu_diagnostic(self):
        state, jobs, actual, peaks = self.run_dispatch(36, memory=64 * 1024**3, shm=128 * 1024**2)
        self.assertEqual(state, "completed")
        self.assertIn((3, 36), peaks)
        for job in jobs[1:]:
            settings = actual[job["id"]]
            self.assertEqual((settings["num_workers"], settings["prefetch_factor"]), (16, 2))
            self.assertTrue(settings["persistent_workers"] and settings["pin_memory"] and settings["non_blocking"])
            self.assertEqual(job["resources"]["requested"]["workers"], {"value": 16, "source": "protocol_default"})
            self.assertEqual(job["resources"]["reduction_reasons"], [])

    def test_dispatch_override_caps_and_eval_threads_and_zero_worker(self):
        _, jobs, actual, peaks = self.run_dispatch(12, overrides={"workers": 24, "prefetch_factor": 3}, mixed=True)
        train, evaluation = (job["resources"] for job in jobs[1:])
        self.assertEqual(train["requested"]["workers"], {"value": 24, "source": "launch_override"})
        self.assertEqual((actual["job1"]["num_workers"], actual["job1"]["prefetch_factor"]), (4, 3))
        self.assertEqual(train["reduction_reasons"], ["shared_cpu"])
        self.assertEqual(evaluation["settings"]["io_workers"], 2)
        self.assertTrue(all(cost <= 12 for _, cost in peaks))
        _, jobs, actual, peaks = self.run_dispatch(3, mixed=True)
        self.assertEqual((actual["job1"]["num_workers"], actual["job1"]["prefetch_factor"]), (0, None))
        self.assertFalse(actual["job1"]["persistent_workers"])
        self.assertIn("prefetch_inapplicable_without_workers", jobs[1]["resources"]["reduction_reasons"])
        self.assertTrue(all(cost <= 3 for _, cost in peaks))

    def test_dispatch_memory_shm_and_io_pressure_and_frozen_resume(self):
        gib, mib = 1024**3, 1024**2
        cases = [
            ({"memory": 2 * gib}, "host_memory", 1),
            ({"shm": 6 * mib}, "shared_memory_ipc", 3),
            ({"io": "some avg10=22.53 avg60=0.0 avg300=0.0 total=8"}, "io_pressure", 4),
        ]
        for options, reason, count in cases:
            with self.subTest(reason=reason):
                _, jobs, actual, _ = self.run_dispatch(40, **options)
                self.assertEqual(actual["job1"]["num_workers"], count)
                self.assertIn(reason, jobs[1]["resources"]["reduction_reasons"])
        _, jobs, actual, _ = self.run_dispatch(40, overrides={"workers": 8}, resume=True)
        self.assertEqual((actual["job1"]["num_workers"], actual["job1"]["prefetch_factor"]), (3, 4))
        self.assertTrue(actual["job1"]["resumed"])
        self.assertEqual(jobs[1]["resources"]["dispatches"][-1]["source"], "frozen_effective_settings")
        self.assertEqual(actual["job2"]["num_workers"], 8)

    def test_queue_cli_saves_overrides_before_dispatch_and_requires_prior(self):
        from pointcloud_lab import phase4_campaign

        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            paths = {}
            for key in ("data_root", "ditr_root", "hf_cache"):
                directory = root / key
                directory.mkdir()
                paths[key] = str(directory)
            for key in ("info", "config", "weight"):
                file = root / key
                file.touch()
                paths[key] = str(file)
            args_path, output = root / "paths.json", root / "new_run"
            write_json(args_path, paths)
            prior = root / "prior"
            prior.mkdir()
            argv = ["campaign", "--plan", str(ROOT / "configs/training/phase5_heterogeneous_suite.json"),
                    "--paths", str(args_path), "--out", str(output), "--group", "EXP-HET-P1-A",
                    "--workers", "7", "--prefetch-factor", "3"]
            with patch.object(campaign, "validate_server_output"):
                with patch.object(sys, "argv", argv), self.assertRaisesRegex(ValueError, "requires --after"):
                    campaign.main()
                self.assertFalse(output.exists())
                with patch.object(sys, "argv", [*argv, "--after", str(prior)]), \
                        patch.object(phase4_campaign, "load_infos", return_value=[
                            {"lidar_token": str(i)} for i in range(phase4_campaign.NUSCENES_VALIDATION_FRAMES)]), \
                        patch.object(campaign, "controller_lock", return_value=nullcontext()), \
                        patch.object(campaign, "project_gpu_lock", return_value=nullcontext()) as lock, \
                        patch.object(campaign, "wait_for_prior") as wait, \
                        patch.object(campaign, "execute_queue", side_effect=RuntimeError("stop before launch")):
                    with self.assertRaisesRegex(RuntimeError, "stop before launch"):
                        campaign.main()
                queued = read_json(output / "queue.json")["jobs"]
                launch = read_json(output / "resources/current.json")
                self.assertEqual(launch["settings"], {"workers": 7, "prefetch_factor": 3})
                self.assertEqual(launch["eligible_job_ids"], [j["id"] for j in queued if j["kind"] == "train"])
                wait.assert_called_once_with(prior, output)
                lock.assert_called_once_with(output)

    def test_independent_gpu_outputs_share_existing_project_lock(self):
        with patch.object(campaign.sys, "platform", "linux"), \
                patch.object(campaign, "validate_server_output"), patch.object(campaign, "controller_lock") as lock:
            for output in ("/home/jovyan/zzx/pointcloud/runs/old", "/home/jovyan/zzx/pointcloud_phase5/runs/new"):
                campaign.project_gpu_lock(output)
        root = Path("/home/jovyan/zzx/pointcloud").resolve()
        self.assertEqual([call.args for call in lock.call_args_list], [(root, ".gpu01.controller.lock")] * 2)

    def test_prior_controller_failure_with_pending_jobs_cannot_release_successor(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            prior, successor = root / "prior", root / "new"
            prior.mkdir()
            successor.mkdir()
            write_json(prior / "status.json", {"status": "failed"})
            write_json(prior / "queue.json", {"jobs": [{"status": "running"}]})

            def finish(_):
                self.assertEqual(read_json(successor / "status.json")["status"], "waiting_for_prior")
                write_json(prior / "queue.json", {"jobs": [{"status": "failed"}]})

            with patch.object(campaign.time, "sleep", side_effect=finish) as waited:
                campaign.wait_for_prior(prior, successor, poll_seconds=0)
            waited.assert_called_once()

    def test_job_archive_rejects_symlink_and_shares_only_finished_evidence(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "phase4"
            job = run / "jobs" / "done"
            job.mkdir(parents=True)
            write_json(job / "status.json", {"status": "completed"})
            write_json(job / "summary.json", {"counts": {"points": 8}})
            write_json(run / "queue.json", {"jobs": [{"id": "done", "status": "completed",
                                                      "dependencies": [], "output": str(job)}]})
            write_json(run / "status.json", {"status": "running"})
            before = {p.relative_to(run): p.read_bytes() for p in run.rglob("*") if p.is_file()}
            archive = root / "phase5"
            link = root / "alias"
            try:
                link.symlink_to(run, target_is_directory=True)
            except OSError as error:
                self.skipTest(f"Symlinks unavailable: {error}")
            for dest in (run / "new", link / "new"):
                with self.assertRaises(ValueError):
                    export_job(run, "done", dest)
            export_job(run, "done", archive)
            self.assertTrue((archive / "job_receipt.json").is_file())
            with self.assertRaises(ValueError):
                export_job(run, "done", archive)
            after = {p.relative_to(run): p.read_bytes() for p in run.rglob("*") if p.is_file()}
            self.assertEqual(before, after)
