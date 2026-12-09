from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pointcloud_lab import core_pool, phase4_campaign, review_handoff
from pointcloud_lab.common import write_json


class DecemberRecoveryTests(unittest.TestCase):
    def test_relocated_upstream_requires_recorded_cleanliness_at_the_same_pin(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            old, new = root / "old", root / "new"
            for run in (old, new):
                (run / "code").mkdir(parents=True)
                write_json(run / "code/snapshot.json", {"source_git": {"sha": "same-runtime", "dirty": ""}})
            source = old / "trained"
            (source / "model").mkdir(parents=True)
            (source / "model/model_last.pth").touch()
            pin = "f" * 40
            paths = {key: str(root / key) for key in ("info", "data_root", "config", "weight")}
            paths.update(expected_upstream_commit=pin, ditr_root=str(root / "new-ditr"))
            write_json(old / "paths.json", dict(paths, ditr_root=str(root / "old-ditr")))
            write_json(old / "tokens.json", ["val"])
            write_json(old / "queue.json", {"jobs": [{"id": "past", "kind": "train", "method": "control",
                                                       "status": "completed", "output": str(source)}]})
            protocol = {"id": "screen", "epochs": 2, "batch_size": 6, "seed": 20261101, "methods": ["control"]}
            write_json(new / "screen_protocol.json", protocol)
            write_json(source / "experiment.json", {"method": "control", "protocol": protocol})
            write_json(source / "summary.json", {"optimizer_updates": 4})
            write_json(source / "status.json", {"status": "completed"})
            train = {"id": "next", "kind": "train", "method": "control", "status": "pending",
                     "phase": "screen", "proposal": False}
            write_json(source / "provenance.json", {"upstream_git": {"sha": pin, "dirty": True}})
            self.assertEqual(phase4_campaign.reuse_prior(new, old, [train], paths, ["val"]), [])
            write_json(source / "provenance.json", {"upstream_git": {"sha": pin, "dirty": ""}})
            self.assertEqual(phase4_campaign.reuse_prior(new, old, [train], paths, ["val"]), ["next"])

    def test_selects_terminal_failures_and_controls_from_the_previous_whitelist(self):
        output = core_pool.ROOT / "runs/static-preview"
        plan, selection, rows = core_pool.build("december", output)
        old = deepcopy(rows)
        states = {job["id"]: "completed" for job in old}
        candidate = "REDESIGN-F0-ISOLATED__valid_isolated_train"
        control = "REDESIGN-F0-ISOLATED__valid_both_train"
        historical = "STAGE2-PT-01__b9_fresh_lidar_train"
        states.update({candidate: "blocked", historical: "blocked"})
        before = {}
        for job in old:
            job["status"] = states[job["id"]]
            before[job["id"]] = job["status"]
        previous = {"whitelist": review_handoff.report_rows(old)}
        core_pool.recovery_selection(plan, selection, rows, previous, old, [historical])
        self.assertEqual(selection["previously_failed_or_blocked"], 2)
        self.assertEqual(set(selection["job_ids"]), {candidate, control, historical})
        self.assertEqual(selection["completed_dependencies_reuse_only"], [control])
        self.assertEqual(set(selection["first_update_train_job_ids"]), {candidate, historical})
        self.assertIn(control, plan["require_reused_job_ids"])
        self.assertNotIn(historical, plan["require_reused_job_ids"])
        self.assertEqual(before, {job["id"]: job["status"] for job in old})

    def test_t1_keeps_actual_onecycle_budget_and_matching_milestones(self):
        output = core_pool.ROOT / "runs/static-preview"
        plan, selection, rows = core_pool.build("adaptation", output)
        protocols, _, _ = phase4_campaign.expand(plan, core_pool.ROOT, output, selection["groups"], allow_blocked=True)
        self.assertEqual(selection["counts"], {"train": 3, "eval": 36})
        for job in rows:
            if job["kind"] == "train":
                protocol = protocols[job["phase"]]
                self.assertEqual((protocol["epochs"], protocol["batch_size"], protocol["seed"]), (20, 6, 20261101))
                stages = [row.get("checkpoint_epoch") or 20 for row in rows if row.get("train_job") == job["id"]]
                self.assertCountEqual(stages, [2, 5, 10, 20] * 3)
