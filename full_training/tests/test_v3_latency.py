"""V3 latency pairing and active-parameter accounting CPU tests."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v3.latency import interleaved_order, paired_indices, parameter_counts


class LatencyPlanTests(unittest.TestCase):
    def test_fixed_unique_frame_pairs(self):
        indices = paired_indices(6019, 50, 500)
        self.assertEqual(len(indices), 550)
        self.assertEqual(len(set(indices)), 550)
        self.assertEqual((indices[0], indices[-1]), (0, 6018))
        self.assertEqual(indices, paired_indices(6019, 50, 500))
        self.assertFalse(set(indices[:50]) & set(indices[50:]))
        with self.assertRaises(ValueError):
            paired_indices(549, 50, 500)

    def test_models_reverse_order_on_next_frame(self):
        slots = ["E01", "E02", "E04"]
        self.assertEqual(interleaved_order(slots, 0), slots)
        self.assertEqual(interleaved_order(slots, 1), slots[::-1])
        self.assertEqual(interleaved_order(slots, 2), slots)

    def test_count_includes_frozen_visual_and_excludes_training_only_parameters(self):
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = torch.nn.Module()
                # Mirror upstream's non-nn.Module FrozenDINOv2 wrapper.
                self.backbone.img_enc = SimpleNamespace(vit=torch.nn.Linear(4, 2, bias=False))
                self.backbone.missing_feature_embedding = torch.nn.Parameter(torch.zeros(4))
                self.head = torch.nn.Linear(2, 1, bias=False)
                self.v3_conditions = torch.nn.Module()
                self.v3_conditions.b3 = torch.nn.Linear(2, 3, bias=False)

        model = Toy()
        self.assertEqual(parameter_counts(model, "point_independent_correction"), (20, 10))

    def test_registered_visual_deduplicated_and_inactive_scale_projection_excluded(self):
        model = torch.nn.Module()
        model.backbone = torch.nn.Module()
        model.backbone.img_enc = torch.nn.Linear(4, 2, bias=False)
        model.proj = torch.nn.Linear(4, 3, bias=False)
        model.lab_scale_division = {"projection_parameters_total": 12, "projection_parameters_active": 4}
        self.assertEqual(parameter_counts(model, "scale_division"), (20, 12))


if __name__ == "__main__":
    unittest.main()
