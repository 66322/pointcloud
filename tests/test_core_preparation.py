from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from pointcloud_lab.core_catalog import ALIGN, FUSION, IMAGE, OTHER, classify
from pointcloud_lab.core_pool import build
from pointcloud_lab.opr_diagnostic import analyze
from pointcloud_lab.opr_nuscenes import combine, mappings, selection
from pointcloud_lab.resource_discovery import scan


class GridSample:
    def __init__(self, grid_size, mode, return_inverse):
        self.grid_size = grid_size
        self.mode = mode
        self.return_inverse = return_inverse

    def __call__(self, frame):
        _, inverse = np.unique(np.floor(frame["coord"] / self.grid_size), axis=0, return_inverse=True)
        frame["inverse"] = inverse
        groups = [np.flatnonzero(inverse == i) for i in np.unique(inverse)]
        if self.mode == "test":
            return [{"index": np.array([rows[i % len(rows)] for rows in groups])}
                    for i in range(max(map(len, groups)))]
        frame["origin_segment"] = frame["segment"].copy()
        frame["coord"] = np.array([frame["coord"][rows[0]] for rows in groups])
        return frame


class CorePreparationTest(unittest.TestCase):
    def test_plan_whitelists_preserve_dependencies_and_dedup_ab(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            plans = {key: build(key, out) for key in ("a", "b", "c", "ab")}
        for _, selection_data, jobs in plans.values():
            self.assertTrue(selection_data["historical_required"])
            allowed = set(selection_data["job_ids"])
            self.assertEqual(allowed, {j["id"] for j in jobs})
            self.assertTrue(all(set(j["dependencies"]) <= allowed for j in jobs))
        self.assertLess(plans["ab"][1]["counts"]["train"],
                        plans["a"][1]["counts"]["train"] + plans["b"][1]["counts"]["train"])
        self.assertEqual(classify("p_offset", "EXP-L2")[0], ALIGN)
        self.assertEqual(classify("p_asym", "EXP-L2")[0], FUSION)
        self.assertEqual(classify("p_distill", "EXP-L2")[0], OTHER)
        self.assertEqual(classify("b1_input_518", "EXP-B-IMG")[0], IMAGE)

    def test_opr_composition_differs_from_full_fragments(self):
        first = GridSample(.025, "train", True)
        class Compose:
            transforms = [first]

            def __call__(self, raw):
                return first(raw)

        transform = Compose()
        dataset = SimpleNamespace(transform=transform, test_crop=None, aug_transform=[lambda x: x],
                                  test_voxelize=GridSample(.05, "test", False))
        raw = {"coord": np.array([[.001, 0, 0], [.012, 0, 0], [.035, 0, 0], [.051, 0, 0]]),
               "segment": np.array([0, 1, 1, 0]), "name": "frame"}
        labels, routes, count = mappings(dataset, raw)
        self.assertEqual(count, 2)
        np.testing.assert_array_equal(routes["ditr_2p5_inverse"], [0, 0, 1, 2])
        np.testing.assert_array_equal(routes["single_5cm_composed"], [0, 0, 0, 1])
        reports = [analyze(route, labels, 16) for route in routes.values()]
        matrix = combine(reports)["strata"]["all"]["confusion"]
        self.assertEqual(sum(map(sum, matrix)), 8)
        self.assertEqual(len(matrix), 16)

    def test_scene_selection_is_deterministic_and_bounds_raw_samples(self):
        infos = [{"token": str(i), "lidar_token": str(i)} for i in range(10)]
        scenes = {str(i): str(i // 2) for i in range(10)}
        a = selection(infos, scenes, None, 3, 20261101)
        self.assertEqual(a, selection(infos, scenes, None, 3, 20261101))
        self.assertEqual(len({scenes[str(i)] for i in a}), 3)
        with self.assertRaises(ValueError):
            selection(infos, scenes, ["outside"], 3, 20261101)

    def test_model_data_discovery_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            asset = root / "pointcloud_data/SemanticSTF/dataset"
            (asset / "val").mkdir(parents=True)
            (asset / "calib").mkdir()
            (asset / "val/val.txt").write_text("0800,rain\n")
            weights = root / "litept_repro"
            weights.mkdir()
            (weights / "litept_best.pth").write_bytes(b"123")
            hits, scope = scan(root, [root / "pointcloud_data", weights], 16, 3)
            self.assertIn(str(asset), hits["SemanticSTF"])
            self.assertEqual(hits["LitePT"][str(weights / "litept_best.pth")]["bytes"], 3)
            self.assertTrue(all(row["entries_examined"] <= 16 for row in scope))


if __name__ == "__main__":
    unittest.main()
