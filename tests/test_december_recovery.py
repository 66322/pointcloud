from copy import deepcopy
import unittest

from pointcloud_lab import core_pool, phase4_campaign, review_handoff


class DecemberRecoveryTests(unittest.TestCase):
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
