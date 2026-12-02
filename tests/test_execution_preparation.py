import csv
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from pointcloud_lab import semantic_kitti as sk, semanticstf
from pointcloud_lab.common import read_json, write_json
from pointcloud_lab.proposal_metrics import semanticstf_metrics
from pointcloud_lab.receipt_index import ROOT, build_index, formal_context, load_terminal, recent_training_window, write_result_table
from pointcloud_lab.semantic_kitti_benchmark import native_worker_budget
from scripts.collect_server_receipts import collect, device_observation


class ExecutionPreparationTests(unittest.TestCase):
    def test_current_receipt_table_includes_working_context_and_diagnostic_detail(self):
        index = build_index(ROOT, ROOT / "records/server_uploads", "phase4_full_20261130_r01", 4,
                            "20261202_130054_162070_UTC")
        self.assertEqual(len(index["matched_deltas"]), 31)
        self.assertIn("reported_rows", index["historical_evidence"]["finetune_stage1_20261101_r02"])
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "results.csv"
            write_result_table(index, output)
            with output.open(encoding="utf-8-sig", newline="") as stream:
                rows = {row["job_id"]: row for row in csv.DictReader(stream)}
            self.assertEqual(len(rows), 110)
            with self.assertRaises(FileExistsError):
                write_result_table(index, output)
        self.assertNotIn("EXP-L-RECOVERY__medium_gate_clean", rows)
        mean = rows["EXP-L1__screen_mean_clean"]
        self.assertEqual(mean["evidence_scope"], "formal_full_validation")
        self.assertEqual(json.loads(mean["budget"])["epochs"], 10)
        self.assertEqual(json.loads(mean["comparisons"])[0]["control"], "EXP-L1__screen_control_clean")
        self.assertIn("metrics_by_camera_count", json.loads(rows["EXP-D3__calibration"]["metrics"]))

    def test_actual_uploaded_ids_and_equal_budget_deltas(self):
        result = build_index(ROOT, ROOT / "records/server_uploads", "phase4_full_20261130_r01", 4,
                             "20261201_081813_942693_UTC")
        self.assertEqual(len(result["research_candidates"]), 37)
        self.assertIn("B25", result["unimodal_reuse"]["B33"]["masked_max"])
        self.assertEqual(result["unique_jobs"], 695)
        current_only = result["plan_difference"]["current_only"]
        self.assertTrue(all(key not in result["jobs"] for key in current_only))
        self.assertEqual(result["plan_difference"]["missing_dependencies"], {})
        self.assertEqual(len(result["diagnostic_receipts"]), 49)
        self.assertEqual([row["miou_pp"] for row in result["matched_deltas"]], [0.12, -0.32, -0.31])
        self.assertEqual(len({row["job"] for row in result["matched_deltas"]}), 3)
        self.assertEqual(result["planned_checks"][5]["unresolved_direct_controls"], [])
        receipt_path = ROOT / "records/server_uploads" / result["selected_snapshot"]
        receipt = read_json(receipt_path)
        jobs = {job["id"]: job for job in receipt["jobs"]}
        rows = load_terminal(ROOT / "records/server_uploads", receipt, jobs)
        job = jobs["EXP-L1__screen_mean_clean"]
        rows[job["id"]]["artifacts"]["provenance.json"]["paths"]["weight"] = "different/model_last.pth"
        self.assertIn("checkpoint", formal_context(job, rows, receipt["run_id"])[1])
        receipt["terminal_evidence"][job["id"]] = f"other_run/history/jobs/{job['id']}.json"
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            load_terminal(ROOT / "records/server_uploads", receipt, jobs)

    def test_incremental_receipts_omit_logs_and_keep_bounded_training_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run, inbox = root / "run", root / "inbox"
            train = run / "jobs/train"
            train.mkdir(parents=True)
            inbox.mkdir()
            trajectory = train / "trajectory.jsonl"
            with trajectory.open("w", encoding="utf-8") as stream:
                for step in range(40):
                    stream.write(json.dumps({"step": step, "samples_per_second": 8.6, "raw": "secret content"}) + "\n")
                stream.write('{"step": 40')
            write_json(train / "summary.json", {"attempts": 40, "error": "traceback line", "tokens": ["frame-id"]})
            write_json(run / "queue.json", {"jobs": [
                {"id": "train", "kind": "train", "output": str(train), "status": "completed", "dependencies": []},
                {"id": "failure", "kind": "eval", "status": "failed", "dependencies": [],
                 "error": "CUDA out of memory: internal traceback text"},
            ]})
            source_bytes = (run / "queue.json").read_bytes()
            with patch("scripts.collect_server_receipts.device_observation", return_value={"devices": {0: {}, 1: {}}}):
                first = collect(run, inbox, datetime(2026, 1, 1, tzinfo=timezone.utc), gpu=True)
            second = collect(run, inbox, datetime(2026, 1, 2, tzinfo=timezone.utc))
            progress = read_json(second / "progress.json")
            self.assertEqual(progress["new_or_changed_terminal_receipts"], 0)
            self.assertEqual(list((second / "jobs").iterdir()), [])
            terminal = load_terminal(inbox, progress, {job["id"]: job for job in progress["jobs"]})
            self.assertEqual(terminal["failure"]["failure_category"], "gpu_out_of_memory")
            self.assertEqual(terminal["train"]["training_tail_windows"][-1]["step"], 39)
            self.assertEqual(len(terminal["train"]["training_tail_windows"]), 12)
            self.assertEqual(terminal["train"]["artifacts"]["summary.json"]["ordered_frame_count"], 1)
            self.assertEqual((run / "queue.json").read_bytes(), source_bytes)
            self.assertNotIn("secret content", (first / "jobs/train.json").read_text(encoding="utf-8"))
            self.assertNotIn("internal traceback", (first / "jobs/failure.json").read_text(encoding="utf-8"))
            self.assertNotIn("frame-id", (first / "jobs/train.json").read_text(encoding="utf-8"))
        windows = [{"step": step, "wall_seconds": wall, "data_wait_seconds": wait}
                   for step, wall, wait in ((10, 5, 2), (20, 10, 3), (30, 6, 1), (40, 8, 2), (50, 10, 3))]
        self.assertIsNone(recent_training_window(windows[:-1], 6))
        recent = recent_training_window(windows, 6)
        self.assertEqual((recent["start_step"], recent["end_step"], recent["frames_per_second"]), (30, 50, 30.))

    def test_resource_query_scopes_only_two_devices(self):
        with patch("scripts.collect_server_receipts.subprocess.run") as command:
            command.return_value.stdout = "0, 10, 20, 80\n1, 0, 0, 80\n"
            self.assertEqual(set(device_observation()["devices"]), {0, 1})
            arguments = command.call_args.args[0]
            self.assertIn("--id=0,1", arguments)
            self.assertFalse(any("--query-compute-apps" in arg for arg in arguments))

    def test_semantickitti_inventory_rejects_truncated_time_and_incorrect_label_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seq = root / "08"
            for child in ("velodyne", "labels", "image_2"):
                (seq / child).mkdir(parents=True, exist_ok=True)
            (seq / "times.txt").write_text("0\n", encoding="ascii")
            (seq / "velodyne/000000.bin").write_bytes(bytes(32))
            (seq / "labels/000000.label").write_bytes(bytes(4))
            (seq / "image_2/000000.png").write_bytes(b"fixture")
            result = sk.layout_inventory(root, splits=("val",))
            self.assertFalse(result["ready"])
            issues = result["splits"]["val"]["sequences"]["08"]["issues"]
            self.assertEqual(issues["missing_scan"], 4070)
            self.assertEqual(issues["label_point_count_mismatch"], 1)
            self.assertEqual(issues["timestamp_count_mismatch"], 1)
        applied, policy = native_worker_budget(16, 6, {"cpu_budget": 40, "shm": {"free": 64 * 1024**2}})
        self.assertEqual(applied, 0)
        self.assertEqual(policy["reasons"], ["upstream_tensor_shm_estimate"])

    def test_semanticstf_labels_weather_visibility_and_out_of_common_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for child in ("velodyne", "labels", "images"):
                (root / "val" / child).mkdir(parents=True, exist_ok=True)
            (root / "val/val.txt").write_text("frame,snow\n", encoding="ascii")
            np.asarray([[1, 1, 4, 10, 0], [20, 1, 4, 10, 0], [2, 2, 4, 10, 0], [3, 2, 4, 10, 0]],
                       dtype="<f4").tofile(root / "val/velodyne/frame.bin")
            np.array([1, 11, 5, 20], dtype="<u4").tofile(root / "val/labels/frame.label")
            Image.new("RGB", (4, 4)).save(root / "val/images/frame.png")
            cam = {"camera_intrinsics": np.eye(3), "sensor2lidar_rotation": np.eye(3),
                   "sensor2lidar_translation": np.zeros(3)}
            with patch("pointcloud_lab.semanticstf.calibration", return_value=({"CAM_FRONT": cam}, (4, 4))):
                common = semanticstf_metrics(root, ["frame"], [("frame", np.array([3, 0, 3, 3]), None)],
                                            "common9", source="fixture")
                native = semanticstf_metrics(root, ["frame"], [("frame", np.array([0, 10, 4, 0]), None)],
                                            "native19", source="fixture")
            self.assertEqual(common["labelled_points"], 2)
            self.assertEqual(common["oa_pct"], 50.0)
            self.assertEqual(common["groups"]["snow/invisible"]["labelled_points"], 1)
            self.assertEqual(common["groups"]["snow/visible"]["labelled_points"], 1)
            self.assertEqual(native["labelled_points"], 3)
            self.assertEqual(native["oa_pct"], 100.0)
            self.assertFalse(native["history_used"])
            data = semanticstf.read_frame(root, "frame", {}, (4, 4), label_space="native19", with_images=False)
            self.assertEqual(set(data), {"name", "coord", "strength", "segment"})
            np.testing.assert_array_equal(data["segment"], [0, 10, 4, -1])


if __name__ == "__main__":
    unittest.main()
