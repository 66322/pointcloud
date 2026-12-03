import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pointcloud_lab import campaign, eval_study as study, eval_study_worker as worker, maintenance
from pointcloud_lab.common import read_json, sha256, write_json
from pointcloud_lab.eval_study_worker import (HostVerifiedCache, IncompatibleEvaluation, compare_rows, digest,
                                             verify_batch_contract, visible_camera_extractor)


class EvaluationStudyTests(unittest.TestCase):
    def setUp(self):
        self.plan = study.validate_plan(read_json(study.DEFAULT))

    def test_binds_physical_devices_by_distinct_uuids(self):
        gpu0 = "GPU-00000000-0000-0000-0000-000000000000"
        gpu1 = "GPU-11111111-1111-1111-1111-111111111111"
        self.assertEqual(study.physical_devices({"rows": [f"1,{gpu1},H800", f"0,{gpu0},H800"]}),
                         {"0": gpu0, "1": gpu1})
        with self.assertRaisesRegex(ValueError, "distinct UUIDs"):
            study.physical_devices({"rows": [f"0,{gpu0},H800", f"2,{gpu1},H800"]})

    def test_native_cases_and_registered_single_factors(self):
        cases = {key: {"blocked": None} for key in self.plan["cases"]}
        queue = study.initial_jobs(self.plan, cases)
        self.assertEqual(len(queue), 60)
        self.assertEqual(self.plan["screen_frames"], 200)
        self.assertEqual({row["case"] for row in queue if row["options"]["native"]}, set(cases))
        self.assertEqual({case["condition"] for case in self.plan["cases"].values()
                          if case["method"] == "p_asym"}, {"clean", "only_front", "none"})
        for row in queue:
            self.assertLessEqual(sum(row["options"][k] != v for k, v in study.BASE_OPTIONS.items()), 1)

    def test_only_current_pause_under_all_locks_even_with_pending_frozen_jobs(self):
        locks = []
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory).resolve()
            write_json(run / "plan.json", {"schema": "phase4_suite_v1"})
            write_json(run / "queue.json", {"jobs": [{"status": "pending"}]})
            record = {"id": "maint", "status": "paused", "queue_sha256": sha256(run / "queue.json")}
            write_json(run / "status.json", {"status": "maintenance_paused", "maintenance_id": "maint"})
            (run / "resources").mkdir()
            maintenance.publish(run, record)

            @contextmanager
            def lock(*_args, diagnostic_gpu=None):
                role = "dispatch+legacy" if diagnostic_gpu is None else diagnostic_gpu
                locks.append(role)
                try:
                    with tempfile.TemporaryFile() as stream:
                        yield (stream, stream) if diagnostic_gpu is None else stream
                finally:
                    locks.remove(role)

            with (patch.object(maintenance, "run_locks", side_effect=lock),
                  patch.object(maintenance, "check_quiescent") as quiescent,
                  patch.object(campaign, "project_gpu_lock", side_effect=lock),
                  patch.object(campaign, "validate_server_output")):
                with study.admitted(run, run / "study", "maint") as (fds, snapshot):
                    self.assertEqual(len(fds), 4)
                    self.assertEqual(snapshot, record)
                    self.assertEqual(locks, ["dispatch+legacy", "0", "1"])
                quiescent.assert_called_once_with(run, record)
                self.assertEqual(locks, [])
                with self.assertRaisesRegex(RuntimeError, "acknowledgement"):
                    with study.admitted(run, run / "study", "stale"):
                        self.fail("Stale maintenance ID was accepted")
                write_json(run / "queue.json", {"jobs": [{"status": "running"}]})
                with self.assertRaisesRegex(RuntimeError, "acknowledgement"):
                    with study.admitted(run, run / "study", "maint"):
                        self.fail("Changed frozen queue was accepted")
                self.assertEqual(locks, [])

    def test_dynamic_dispatch_refills_first_free_card(self):
        rows = [study.job("control", name, {}) for name in ("long", "short", "next")]
        scheduled = []
        state = {"jobs": rows, "solo": False, "history": {}}

        class Process:
            def __init__(self, polls):
                self.polls = polls

            def poll(self):
                self.polls -= 1
                return 0 if self.polls == 0 else None

        def start(row, gpu, *_):
            scheduled.append((row["label"], gpu))
            row.update(state="running", gpu=gpu)
            return Process(3 if row["label"] == "long" else 1)

        def finish(row, *args):
            row["state"] = "completed"

        with (tempfile.TemporaryDirectory() as folder, patch.object(study, "start_job", side_effect=start),
              patch.object(study, "finish_job", side_effect=finish), patch.object(study, "advance"),
              patch.object(study, "inventory", return_value={})):
            out = Path(folder)
            study.drive(out, state, self.plan, (), out, poll=0)
            samples = [json.loads(s) for s in (out / "resources.jsonl").read_text().splitlines() if s.strip()]
        self.assertEqual(scheduled, [("long", "0"), ("short", "1"), ("next", "1")])
        self.assertIn({"0": "control__long", "1": "control__next"}, [row["active"] for row in samples])

    def test_recover_preserves_attempt_and_blocks_bad_dependencies(self):
        running = study.job("control", "native", {"native": True})
        done = study.job("gate", "native", {"native": True})
        done["state"] = "completed"
        with tempfile.TemporaryDirectory() as folder:
            running["attempts"] = [{"output": folder}]
            running["state"] = "running"
            write_json(Path(folder) / "status.json", {"status": "completed"})
            study.recover({"jobs": [running, done]})
            self.assertEqual(running["state"], "pending")
            self.assertEqual(running["attempts"][0]["observed"], "completed")
            self.assertEqual(done["state"], "completed")
        running.update(state="incompatible", reason="native serialization")
        candidate = study.job("control", "fragments_4", {}, deps=[running["id"]])
        self.assertEqual(study.ready_jobs([running, candidate], {}), [])
        self.assertIn("native serialization", candidate["reason"])

    def test_combination_and_full_require_independent_checks_and_swapped_card(self):
        rows = study.initial_jobs(self.plan, {"control": {"blocked": None}})
        data = {"counts": {"frames": 200}, "metrics": {"confusion": [[10]]},
                "agreement": {"same_original_points_and_tta": True, "different_points": 0,
                              "point_agreement_pct": 100.}}
        def close(row, seconds, gpu):
            row.update(state="completed", gpu=gpu, result=dict(data, timing={"seconds": seconds}))
        for row in rows:
            row["state"] = "incompatible"
        by_name = {row["label"]: row for row in rows}
        for label, seconds in (("native", 100), ("stream", 90), ("host_cache", 75), ("image_transfer", 70)):
            close(by_name[label], seconds, "0")
        study.advance(self.plan, rows, False, {})
        self.assertEqual(rows[-1]["label"], "combined")
        close(rows[-1], 60, "0")
        study.advance(self.plan, rows, False, {})
        native, winner = rows[-2:]
        self.assertEqual((native["required_gpu"], winner["required_gpu"]), ("1", "1"))
        close(native, 101, "1")
        close(winner, 62, "1")
        study.advance(self.plan, rows, False, {})
        self.assertEqual([row["label"] for row in rows[-2:]], ["full_native", "full_winner"])

    def test_absolute_prediction_count_and_confusion_gate(self):
        row = dict(token="x", points=4, raw_sha256="raw", tta_sha256="tta", fragments=2,
                   model_points=8, different_points=1)
        other = dict(row)
        report = compare_rows([row], {"frames": [other]})
        self.assertEqual(report["point_agreement_pct"], 75.)
        other["tta_sha256"] = "changed"
        self.assertIsNone(compare_rows([row], {"frames": [other]})["point_agreement_pct"])
        common = {"counts": {"frames": 1}, "timing": {"seconds": 2}, "metrics": {"confusion": [[1]]}}
        result = dict(common, agreement=dict(report, different_points=0), timing={"seconds": 1},
                      metrics={"confusion": [[0]]})
        self.assertFalse(study.comparison({"result": common}, {"result": result}, 0.03)["pass"])
        self.assertNotEqual(digest((np.array([1, 2]),)), digest((np.array([2, 1]),)))

    def test_native_and_stream_evidence_uses_fresh_predictions_and_same_original_points(self):
        frame = {"name": "token", "fragment_list": [{"index": np.array([0, 1]),
                  "grid_coord": np.zeros((2, 3)), "coord": np.ones((2, 3))}]}
        predicted = np.array([0, 1])

        class Loader(list):
            def stats(self):
                return {"completed_frames": 1}

        class Native:
            def __init__(self, out):
                self.test_loader = Loader([[frame]])
                self.out = out

            def test(self):
                result = self.out / "result"
                result.mkdir()
                for (row,) in self.test_loader:
                    np.save(result / (row["name"] + "_pred.npy"), predicted)

        class Metric:
            def __init__(self, *args):
                pass

            def add(self, token, labels):
                if token != "token":
                    raise ValueError("unexpected frame")
                return np.ones((2, 3)), predicted

            def result(self, **kwargs):
                return {"miou_pct": 100., "confusion": [[1, 0], [0, 1]]}

        with (tempfile.TemporaryDirectory() as folder, patch.object(worker, "NuScenesPredictionMetrics", Metric),
              patch("pointcloud_lab.results.read_test_metrics", return_value={"miou_pct": 100.}),
              patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "max_memory_allocated", return_value=1),
              patch.object(torch.cuda, "max_memory_reserved", return_value=2)):
            work = Path(folder)
            origin, candidate = work / "dense", work / "stream"
            origin.mkdir()
            candidate.mkdir()
            native = worker.evaluate_trial(Native(origin), {}, ["token"], "clean", None,
                                           {"options": dict(study.BASE_OPTIONS, native=True), "identity": {}}, origin)
            reference = {"frames": str(origin / "frames.json"), "predictions": str(origin / "result")}
            with patch.object(worker, "fresh_predictions", return_value=iter([(frame, predicted.copy())])):
                alternative = worker.evaluate_trial(Native(candidate), {}, ["token"], "clean", None,
                                                    {"options": study.BASE_OPTIONS, "identity": {},
                                                     "reference": reference}, candidate)
            self.assertEqual(native["counts"], alternative["counts"])
            self.assertEqual(alternative["agreement"]["point_agreement_pct"], 100.)
            self.assertFalse((candidate / "result").exists())
            self.assertEqual(np.load(origin / "result/token_pred.npy").dtype, np.uint8)

    def test_batch_rejects_randomized_orders_without_changing_batch_one(self):
        model = torch.nn.Sequential(torch.nn.Identity())
        model[0].shuffle_orders = True
        verify_batch_contract(model, 1)
        with self.assertRaisesRegex(IncompatibleEvaluation, "per forward"):
            verify_batch_contract(model, 2)
        model[0].shuffle_orders = False
        verify_batch_contract(model, 16)

    def test_masked_camera_compaction_and_cpu_verified_cache(self):
        encoder = torch.nn.Identity().eval()
        encoder.patch_size = 1
        def features(_encoder, data):
            image = data["image"]
            return image, image.mean((-2, -1)), 1
        image = torch.arange(18.).view(1, 3, 1, 2, 3)
        cache = HostVerifiedCache(features)
        cache.begin_frame("a")
        with torch.inference_mode():
            expected = cache(encoder, {"image": image})
            cache._host_match = True
            self.assertIs(cache(encoder, {"image": image.clone()}), expected)
            self.assertEqual(cache.stats(), {"calls": 2, "hits": 1, "computations": 1})
            counts = {"encoded": 0, "skipped": 0}
            compact = visible_camera_extractor(features, counts)
            valid = torch.tensor([[False, True, False]])
            maps, cls, _ = compact(encoder, {"image": image, "image_mask": valid})
            torch.testing.assert_close(maps[:, 1], image[:, 1])
            self.assertEqual(float(maps[:, (0, 2)].sum() + cls[:, (0, 2)].sum()), 0.)
            self.assertEqual(counts, {"encoded": 1, "skipped": 2})

    @unittest.skipUnless(sys.platform == "linux", "Linux flock and subreaper required")
    def test_detached_child_inherits_gate_until_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            with campaign.controller_lock(out) as gate:
                env = dict(os.environ, POINTCLOUD_EVAL_LOCK_FDS=str(gate.fileno()))
                command = [sys.executable, "-c", study.LOCKED_TRIAL, sys.executable, "-c",
                           "import sys, time; from pathlib import Path; "
                           "Path(sys.argv[1]).touch(); time.sleep(.6)", str(out / "started")]
                proc = subprocess.Popen(command, env=env, pass_fds=(gate.fileno(),), start_new_session=True)
                until = time.monotonic() + 5
                while not (out / "started").exists() and time.monotonic() < until:
                    time.sleep(.01)
                self.assertTrue((out / "started").exists())
            with self.assertRaises(RuntimeError):
                campaign.controller_lock(out)
            self.assertEqual(proc.wait(timeout=5), 0)
            with campaign.controller_lock(out):
                pass


if __name__ == "__main__":
    unittest.main()
