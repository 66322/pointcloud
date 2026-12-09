"""Exercise independent admission using the real archived 695-node catalog."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pointcloud_lab import campaign, continuous_campaign, review_handoff as handoff
from pointcloud_lab.common import read_json, sha256, write_json
from pointcloud_lab.dispatch_priority import catalog_digest


class ReviewHandoffTest(unittest.TestCase):
    def test_production_receipt_requires_two_real_updates(self):
        root = self.output / "qualification"
        key = {"paths_sha256": "paths", "source": "revision", "qualification": "production_v1"}
        row = {"status": "production_qualification_ok", "lab_git": {"sha": "revision", "dirty": ""},
               "strict_reload": True, "method": "control"}
        common = {"status": "passed", "method": "control", "cuda_device": "NVIDIA H800", "physical_gpu": "1",
                  "batch_size": 6, "amp": True, "peak_allocated_bytes": 100}
        step = {"batch_frames": 6, "finite_gradients": True, "gradient_norm": 0.5, "loss": 1.0,
                "amp_skipped": False, "parameter_updates": ["seg_head.weight"]}
        row["initial"] = dict(common, attempts=[dict(step, optimizer_updates=1)], checkpoint_cursor=[0, 2, 2, 1])
        row["resumed"] = dict(common, attempts=[dict(step, optimizer_updates=2)], resume_cursor=[0, 2, 2, 1],
                              views={"none": {"finite_logits": True}})
        self.save(root / "status.json", {"status": "completed"})

        def accepted():
            self.save(root / "summary.json", row)
            record = dict(key, summary=str(root / "summary.json"), summary_sha256=sha256(root / "summary.json"))
            return handoff.qualified({"control": record}, "control", key)

        self.assertTrue(accepted())
        row["resumed"]["attempts"][-1]["amp_skipped"] = True
        self.assertFalse(accepted())

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        project = Path(tmp.name).resolve()
        picker = patch.object(handoff, "PROJECT", project)
        picker.start()
        self.addCleanup(picker.stop)
        self.frozen, self.sequence = handoff.locations()
        self.output = project / "runs/increment"
        self.output.mkdir(parents=True)
        window, _ = continuous_campaign.stage_runs(self.sequence)
        self.jobs = deepcopy(read_json(handoff.BASELINE)["jobs"])
        self.policy = read_json(handoff.POLICY)
        selected, cohort = handoff.registered_scope(self.policy, self.jobs)
        for job in self.jobs:
            if job["id"] in selected:
                job["status"] = "completed"
        self.queue = self.frozen / "queue.json"
        self.save(self.queue, {"jobs": self.jobs})
        self.save(self.sequence / "experiment.json", {"frozen": str(self.frozen), "maintenance_id": "window0"})
        self.stage = {"stage": "frozen_phase4", "run": str(self.frozen),
                      "review_stage": "priority_pool", "status": "paused_for_review"}
        self.save(self.sequence / "sequence.json", self.stage)
        self.save(self.frozen / "status.json", {"status": "paused_for_review"})
        self.save(self.frozen / "controller.json", {"pid": 99})
        self.save(self.frozen / "resources/dispatch_priority.json", {"stage": "priority_pool", "policy": self.policy,
                  "dispatch_source": {"sha": handoff.ORIGINAL_DISPATCH}})
        marker = {"id": "window0", "status": "released"}
        self.save(self.frozen / "resources/maintenance/window0.json", marker)
        self.save(window / "queue.json", {"jobs": [self.jobs[0]]})
        self.save(window / "status.json", {"status": "completed"})
        for name in handoff.FROZEN_INPUTS:
            self.save(self.frozen / name, {})
        self.grant = {"frozen_selected": selected, "frozen_cohort": cohort,
                      "frozen_catalog_sha256": catalog_digest(self.jobs),
                      "sequence_identity_sha256": sha256(self.sequence / "experiment.json"),
                      "frozen_inputs": {name: sha256(self.frozen / name) for name in handoff.FROZEN_INPUTS}}
        self.start_mock("maintenance.read_marker", return_value=marker)
        self.start_mock("campaign.process_alive", return_value=False)
        self.start_mock("campaign.gpu_idle", return_value=True)
        self.start_mock("campaign.project_gpu_lock", side_effect=lambda *args, **kw:
                        campaign.controller_lock(project, "." + kw.get("diagnostic_gpu", "global")))

    def start_mock(self, name, **kwargs):
        target = patch("pointcloud_lab." + name, **kwargs)
        mock = target.start()
        self.addCleanup(target.stop)
        return mock

    def test_december_real_layout_isolates_legacy_budget_and_unavailable_control(self):
        from pointcloud_lab import core_pool
        from pointcloud_lab.phase4_campaign import expand

        plan, selection, rows = core_pool.build("december", self.output)
        self.assertEqual(len(rows), 221)
        paths = self.output / "asset_fixture"
        paths.mkdir()
        resources = {key: str(paths) for key in ("ditr_root", "data_root", "hf_cache", "anchorup_repo")}
        for key in ("config", "info", "weight", "nuscenes_samples", "anchorup_weight"):
            path = paths / key
            path.touch()
            resources[key] = str(path)
        resources["anchorup_commit"] = "fixture"
        plan_file, config_file = paths / "plan.json", paths / "resources.json"
        self.save(plan_file, plan)
        self.save(config_file, resources)
        with patch.object(handoff, "git_state", return_value={"sha": "fixture", "dirty": ""}):
            grant = handoff.prepare(plan_file, config_file, self.output, selection["groups"], selection["job_ids"],
                                    {job_id: 0 for job_id in selection["first_update_train_job_ids"]})
        rejected = {key for key, row in grant["excluded"].items() if row.get("batch_size") == 2}
        self.assertTrue(rejected)
        self.assertTrue(all(key.startswith("EXP-B-POINT-FM") for key in rejected))
        self.assertFalse(rejected & grant["first_updates"].keys())
        self.assertFalse(rejected & grant["whitelist"].keys())
        self.assertTrue(any(key.startswith("REDESIGN-M1") for key in grant["whitelist"]))
        self.assertTrue(any(key.startswith("EXP-R02-C33-ANCHORUP") and "official_train" in key
                            for key in grant["whitelist"]))
        prior = {"whitelist": {key: row for key, row in grant["whitelist"].items()
                               if "anchorup_l14_official" not in key}}
        _, ready, _ = expand(plan, campaign.ROOT, self.output, selection["groups"], resources)
        ready, _ = handoff.restrict(grant, ready, prune_unavailable=True, controls=plan["review_controls"])
        successor_plan = dict(plan)
        successor = dict(selection)
        core_pool.followup_selection(successor_plan, successor, ready, prior)
        self.assertTrue(any("anchorup_l14_official" in key for key in successor["first_update_train_job_ids"]))
        self.assertTrue(any("b1_grid_2x_linear" in key for key in successor["historical_required"]))
        del resources["anchorup_weight"]
        protocols, expanded, _ = expand(plan, campaign.ROOT, self.output, selection["groups"], resources)
        surviving, removed = handoff.restrict(grant, expanded, prune_unavailable=True, controls=plan["review_controls"])
        handoff.check_training_protocols(grant, protocols, surviving)
        self.assertTrue(any("anchorup_l14_official" in key for key in removed))
        self.assertTrue(any(job["id"].startswith("REDESIGN-M0") for job in surviving))
        one = next(job for job in surviving if job["kind"] == "train")
        protocols[one["phase"]] = dict(protocols[one["phase"]], batch_size=2)
        with self.assertRaisesRegex(ValueError, "effective training protocol changed"):
            handoff.check_training_protocols(grant, protocols, surviving)

    @staticmethod
    def save(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, data)

    def test_registered_natural_stop_terminal_receipt_and_release(self):
        before = self.queue.read_bytes()
        self.assertEqual(len(handoff.verify_stop(self.grant)["selected_status"]), 105)
        with handoff.admit(self.grant, "approval", self.output) as (receipt, fds):
            self.assertEqual(len(fds), 5)
            with self.assertRaisesRegex(RuntimeError, "already owns"):
                with campaign.controller_lock(self.sequence):
                    pass
            receipt["status"] = "completed_with_failures"
        job = {"id": "independent", "kind": "train", "method": "control", "status": "failed", "dependencies": [],
               "output": str(self.output / "jobs/independent")}
        self.grant.update(whitelist=handoff.report_rows([job]), out=str(self.output))
        self.save(self.output / "queue.json", {"jobs": [job]})
        for name in ("paths.json", "plan.json", "selection.json", "tokens.json", "code/snapshot.json"):
            self.save(self.output / name, {})
        self.save(self.output / "review_inputs.json", handoff.seal_inputs(self.output))
        self.save(self.output / "status.json", {"status": "completed_with_failures"})
        result = handoff.release(self.grant, "approval", self.output)
        self.assertEqual(result, handoff.release(self.grant, "approval", self.output))
        with self.assertRaisesRegex(ValueError, "already handed back"):
            with handoff.admit(self.grant, "approval", self.output):
                pass
        self.assertEqual(before, self.queue.read_bytes())

    def test_running_old_controller_and_gpu_lock(self):
        with patch.object(campaign, "process_alive", return_value=True):
            with self.assertRaises(handoff.Waiting):
                handoff.verify_stop(self.grant)
        with patch.object(campaign, "project_gpu_lock", side_effect=RuntimeError("GPU lock occupied")):
            with self.assertRaisesRegex(RuntimeError, "GPU lock occupied"):
                with handoff.admit(self.grant, "approval", self.output):
                    pass
        self.assertFalse((self.output / "review_execution.json").exists())

    def test_queue_change_and_selected_nonterminal(self):
        key = self.grant["frozen_cohort"][0]
        node = next(j for j in self.jobs if j["id"] == key)
        node["status"] = "pending"
        self.save(self.queue, {"jobs": self.jobs})
        with self.assertRaisesRegex(ValueError, "nonterminal"):
            handoff.verify_stop(self.grant)
        node["dependencies"].append("wrong")
        self.save(self.queue, {"jobs": self.jobs})
        with self.assertRaisesRegex(ValueError, "catalog changed"):
            handoff.verify_stop(self.grant)

    def test_interruption_retry_then_changed_stopped_queue_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "test crash"):
            with handoff.admit(self.grant, "approval", self.output):
                raise RuntimeError("test crash")
        receipt = read_json(self.output / "review_execution.json")
        self.assertEqual(receipt["status"], "interrupted")
        with handoff.admit(self.grant, "approval", self.output) as (state, _):
            self.assertEqual(state["attempt"], 2)
            state.update(status="paused_shared_error")
        self.save(self.queue, {"jobs": self.jobs, "updated_at": "unexpected change"})
        with self.assertRaisesRegex(ValueError, "stopped queue bytes changed"):
            with handoff.admit(self.grant, "approval", self.output):
                pass

    def test_wait_while_continuous_controller_writes_stop(self):
        self.stage.pop("status")
        self.save(self.sequence / "sequence.json", self.stage)
        with self.assertRaises(handoff.Waiting):
            handoff.verify_stop(self.grant)
        self.save(self.frozen / "status.json", {"status": "paused_shared_error"})
        with self.assertRaisesRegex(ValueError, "unexpectedly"):
            handoff.verify_stop(self.grant)

    def test_prepare_real_expansion_and_seal_plan_on_resume(self):
        from pointcloud_lab.core_pool import build

        plan, selection, _ = build("a", self.output)
        plan_file = self.output / "draft_plan.json"
        paths_file = self.output / "draft_paths.json"
        self.save(plan_file, plan)
        self.save(paths_file, {})
        job = "STAGE2-IMG-02__autonomy_geometric_query_train"
        with patch.object(handoff, "git_state", return_value={"sha": "next-source", "dirty": ""}):
            grant = handoff.prepare(plan_file, paths_file, self.output, selection["groups"],
                                    selection["job_ids"], {job: 0})
            grant_file = self.output / "draft_grant.json"
            self.save(grant_file, grant)
            digest = sha256(grant_file)
            self.assertEqual(handoff.verify_grant(grant_file, digest, self.output)["first_updates"], {job: 0})
            self.save(paths_file, {"weight": "changed"})
            with self.assertRaisesRegex(ValueError, "Approved paths bytes changed"):
                handoff.verify_grant(grant_file, digest, self.output)
        for name in ("paths.json", "plan.json", "selection.json", "tokens.json", "code/snapshot.json"):
            self.save(self.output / name, {})
        seal = handoff.seal_inputs(self.output)
        self.save(self.output / "tokens.json", ["different token"])
        self.assertNotEqual(seal, handoff.seal_inputs(self.output))

    def test_unqualified_failure_does_not_quit_independent_task_and_blocks_dependents(self):
        jobs = [
            {"id": "method", "kind": "train", "method": "p_offset_metric", "status": "pending",
             "dependencies": []},
            {"id": "control", "kind": "train", "method": "control", "status": "pending",
             "dependencies": []},
            {"id": "eval", "kind": "eval", "method": "p_offset_metric", "status": "pending",
             "dependencies": ["method"]},
            {"id": "prior", "kind": "train", "method": "p_offset", "status": "completed",
             "dependencies": []},
        ]
        with patch.object(handoff, "run_probe", return_value=False) as probe:
            handoff.hold_unqualified(jobs, {}, {"paths_sha256": "old", "first_updates": {"method": 3}},
                                     self.output, (1, 2, 3))
            self.assertEqual(probe.call_count, 1)
        by_id = {j["id"]: j for j in jobs}
        self.assertEqual(jobs[0]["status"], "blocked")
        self.assertEqual(campaign.dependency_state(jobs[2], by_id), "blocked")
        self.assertEqual(campaign.dependency_state(jobs[1], by_id), "ready")
        self.assertEqual(jobs[3]["status"], "completed")
        jobs[0]["status"] = "pending"
        with patch.object(handoff, "run_probe", side_effect=RuntimeError("shared CUDA or disk failure")):
            with self.assertRaisesRegex(RuntimeError, "shared CUDA"):
                handoff.hold_unqualified(jobs, {}, {"paths_sha256": "old", "first_updates": {"method": 3}},
                                         self.output, (1, 2, 3))

    def test_authorization_whitelist_and_resource_filter(self):
        grant = self.output / "grant.json"
        self.save(grant, {"schema": handoff.SCHEMA})
        with self.assertRaisesRegex(ValueError, "Explicit authorization"):
            handoff.verify_grant(grant, None, self.output)
        rows = [{"id": "p", "kind": "train", "method": "control", "dependencies": []},
                {"id": "e", "kind": "eval", "method": "control", "dependencies": ["p"]}]
        manifest = {"whitelist": handoff.report_rows(rows)}
        with self.assertRaisesRegex(ValueError, "include the registered dependencies"):
            handoff.select_jobs(rows, ["e"])
        with self.assertRaisesRegex(ValueError, "made an approved dependency unavailable"):
            handoff.restrict(manifest, rows[1:])
        self.assertEqual(handoff.restrict(manifest, rows[:1]), (rows[:1], ["e"]))
        self.assertFalse(handoff.qualified({}, "control", {"paths_sha256": "not-present"}))
        rows[0]["kind"] = "gpu_diag"
        with self.assertRaisesRegex(ValueError, "task/dependencies changed"):
            handoff.restrict(manifest, rows)


if __name__ == "__main__":
    unittest.main()
