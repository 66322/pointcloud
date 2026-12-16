"""Old plan files must not be dispatched through the current campaign entry."""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from pointcloud_lab import campaign


class HistoricalPlanGuardTest(unittest.TestCase):
    def test_all_documented_historical_definitions_rejected_before_read(self):
        names = (
            "research_model_r02", "research_continuation_r03", "research_methods_r04",
            "research_region_fusion", "r03_independent_gate", "r03_metric_local",
            "r03_metric_offset", "r04_calibration_covariance", "r04_factored_gate",
            "r04_observation_state", "r04_pixel_detail", "r04_range_context",
            "r04_token_template", "research_redesign_202612", "research_adaptation_202612",
            "research_adaptation_proposal_202612", "phase4_research_priority_20261206",
        )
        for name in names:
            with self.subTest(plan=name), patch.object(sys, "argv", [
                "campaign", "--plan", str(Path("configs/training") / (name + ".json")),
                "--out", "unused-output",
            ]), patch.object(campaign, "read_json") as read, contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as exit_status:
                    campaign.main()
                self.assertNotEqual(exit_status.exception.code, 0)
                self.assertIn("historical plan is not compatible", err.getvalue())
                read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
