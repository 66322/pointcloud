"""V3 stress evaluator geometry and frame-local input perturbation tests."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v3.conditions import stress
from experiments.v3.stress_evaluate import (
    FrontStressTransform, StressRawReader, lidar_to_ego, perturb_cameras,
)


class StressGeometryTests(unittest.TestCase):
    def test_yaw_about_calibrated_ego_vertical_not_raw_lidar_axis(self):
        angle = np.pi / 3
        transform = np.eye(4)
        transform[:3, :3] = [[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]]
        transform[:3, 3] = [2, 3, 4]
        camera = {"sensor2lidar_rotation": np.eye(3), "sensor2lidar_translation": np.array([1.5, 0.3, 0.9])}
        meta = {"ref_from_car": np.linalg.inv(transform), "cams": {"CAM_FRONT": camera}}
        recovered = lidar_to_ego(meta)
        np.testing.assert_allclose(recovered, transform)
        updated = perturb_cameras(meta, 1.0)["CAM_FRONT"]
        rot = transform[:3, :3]
        expected = rot.T @ stress.ego_vertical_yaw_matrix(1.0) @ rot
        np.testing.assert_allclose(updated["sensor2lidar_rotation"], expected, atol=1e-12)
        self.assertFalse(np.allclose(expected, stress.ego_vertical_yaw_matrix(1.0)))
        np.testing.assert_array_equal(updated["sensor2lidar_translation"], camera["sensor2lidar_translation"])
        zero = perturb_cameras(meta, 0)["CAM_FRONT"]
        np.testing.assert_array_equal(zero["sensor2lidar_rotation"], camera["sensor2lidar_rotation"])
        np.testing.assert_array_equal(zero["sensor2lidar_translation"], camera["sensor2lidar_translation"])

    def test_missing_calibration_cannot_fallback_to_raw_lidar(self):
        with self.assertRaisesRegex(RuntimeError, "LiDAR"):
            lidar_to_ego({})


class StressInputTests(unittest.TestCase):
    def test_camera_outage_tracks_clean_masks_and_named_columns(self):
        names = tuple(reversed(stress.RING))
        mask = np.ones((2, 6), dtype=bool)
        mask[1, 0] = False
        image = np.arange(6 * 2 * 2 * 3, dtype=np.uint8).reshape(6, 2, 2, 3)
        raw = {"image_mask": mask, "image": image}
        dataset = SimpleNamespace(data_list=[{"cams": {name: {} for name in names}}], get_data=lambda _: raw)
        condition = next(item for item in stress.stress_conditions() if item.name == "outage_CAM_FRONT")
        reader = StressRawReader(dataset, condition, ["scene"])
        altered = reader(0)
        self.assertFalse(altered["image_mask"][:, names.index("CAM_FRONT")].any())
        np.testing.assert_array_equal(altered["image_mask"][:, :-1], mask[:, :-1])
        np.testing.assert_array_equal(reader.clean_mask, mask[:, ::-1])
        np.testing.assert_array_equal(altered["image"], image)

    def test_front_exposure_preserves_nonfront_and_outside_region(self):
        names = tuple(reversed(stress.RING))
        condition = next(item for item in stress.stress_conditions() if item.family == "front_exposure")
        reader = SimpleNamespace(camera_names=names, condition=condition)
        image = np.full((6, 378, 672, 3), 64, dtype=np.uint8)
        updated = FrontStressTransform(reader)({"image": image})["image"]
        h0, h1, w0, w1 = stress.front_region_bounds(378, 672)
        np.testing.assert_array_equal(updated[:-1], image[:-1])
        mask = np.ones((378, 672), dtype=bool)
        mask[h0:h1, w0:w1] = False
        np.testing.assert_array_equal(updated[-1][mask], image[-1][mask])
        np.testing.assert_allclose(updated[-1, h0:h1, w0:w1], 1.8 * 64 + .1 * 255, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
