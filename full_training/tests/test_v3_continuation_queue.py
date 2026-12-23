"""CPU routing, host recipe, and restart regressions for the V3 continuation queue."""
from fractions import Fraction
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.v3 import configgen, continuation_queue as queue, protocol


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def routing(*positive_slices, unknown=(), ratio=0.5):
    matrix = np.eye(16, dtype=np.int64) * 2000
    matrix[0, 1] = 1000
    error = np.zeros((16, 16), dtype=np.int64)
    slices = {}
    for name in ("A", "B", "C", "D", "C0", "Z", "visible_fragmentation"):
        positive = name in positive_slices
        counts = {str(i): 100 for i in range(10)} if positive else {}
        error[0, 1] = 1000 if positive else 0
        slices[name] = {"error_matrix": error.tolist(), "scene_counts": counts,
                        "unknown_errors": 1000 if name in unknown else 0}
    return {"matrix": matrix.tolist(), "slices": slices, "readouts": {"block_vector_identical_ratio": ratio},
            "f04b": slices["A"], "isolation": {"scenes": 10, "affected_visible_points": 1000}}


class RoutingTests(unittest.TestCase):
    def test_e03_and_e04_priority_and_boundaries(self):
        payload = routing("A", "D", "Z")
        self.assertEqual(queue.choose_e03(payload), "F01a")
        self.assertIsNone(queue.choose_e04(Fraction("-.31"), payload, payload))
        self.assertEqual(queue.choose_e04(Fraction("-.30"), payload, payload), "F05a-Z")
        no_z = routing("A", "D")
        self.assertEqual(queue.choose_e04(Fraction("-.30"), payload, no_z, True), "F05a-G")
        self.assertIsNone(queue.choose_e04(Fraction("-.30"), payload, no_z, False))
        self.assertEqual(queue.choose_e04(Fraction("-.29"), payload, no_z, False), "F04b")
        with self.assertRaises(queue.EvidencePending):
            queue.choose_e04(Fraction("-.29"), payload, no_z, None)

    def test_two_observed_negative_gradient_cosines_trigger(self):
        self.assertTrue(queue.gradient_conflict({"gradient_observations": {"5": -.1, "15": -.2}}, 2))
        self.assertFalse(queue.gradient_conflict({"gradient_observations": {"5": .1, "15": -.2, "30": .2, "50": 0.0}}, 2))
        self.assertIsNone(queue.gradient_conflict({"gradient_observations": {"5": -.1, "15": .2}}, 2))

    def test_geometry_tie_and_image_routing(self):
        payload = routing("A", "C", "C0", ratio=0.5)
        self.assertEqual(queue.choose_point(payload), "P10c")
        self.assertEqual(queue.choose_image(payload), "I-continuous")
        self.assertEqual(queue.choose_image(routing("A", ratio=0.499)), "I08a")
        self.assertEqual(queue.choose_image(routing("A", "visible_fragmentation", ratio=0.499)), "I-layer")
        self.assertEqual(queue.choose_image(routing("visible_fragmentation")), "I-layer")
        with self.assertRaises(queue.EvidencePending):
            queue.choose_image(routing(unknown=("A",)))

    def test_overlap_is_measured_integer_intersection(self):
        payload = routing("A", "C", "C0", "D")
        payload["overlap"] = {"A:C": 500, "A:C0": 499, "A:D": 1001}
        self.assertTrue(queue.overlap_passes(payload, "I-continuous", "P10c"))
        self.assertFalse(queue.overlap_passes(payload, "I-continuous", "C0"))
        with self.assertRaises(queue.EvidencePending):
            queue.overlap_passes(payload, "I-continuous", "D2")

    def test_e08_prioritizes_dropout_then_teacher_then_late_gate(self):
        run = {"model": "F05a-V3"}
        bundle = {(role, condition): SimpleNamespace(miou_exact=Fraction(80))
                  for role in ("last", "best") for condition in ("clean", "only_front", "none")}
        bundle["last", "none"].miou_exact = Fraction("79.5")
        bundle["best", "none"].miou_exact = Fraction("79.99")
        self.assertEqual(queue.choose_e08(run, routing("B", "D"), bundle), "F07a")
        bundle["last", "none"].miou_exact = Fraction("79.51")
        with self.assertRaises(queue.EvidencePending):
            queue.choose_e08(run, routing("B", "D"), bundle)
        teacher = {"available": True, "train_anchor_scenes": 10, "anchor_pairs_with_ge2_candidates": 1000}
        self.assertEqual(queue.choose_e08(run, routing("B", "D"), bundle, teacher), "B3")
        teacher["anchor_pairs_with_ge2_candidates"] = 999
        self.assertEqual(queue.choose_e08(run, routing("B", "D"), bundle, teacher), "D2")
        self.assertIsNone(queue.choose_e08({"model": "D0-V3"}, routing("B", "D"), bundle, teacher))


class RecipeTests(unittest.TestCase):
    def test_condition_and_confirmation_follow_every_locked_host(self):
        registered = protocol.load_slots()["models"]
        for host in queue.BASES:
            with self.subTest(host=host):
                recipe = queue.base_recipe({"model": host}, ("P10c", "I08a"))
                evidence = {"condition_recipe": recipe, "triggers": {"E06": {"triggered": True, "model": "PI"}}}
                config = configgen.build_effective_config("E06", "E06_s1_pi_r01", model="PI", evidence=evidence)
                v3 = config["v3"]
                self.assertEqual(v3["family"], registered[host]["family"])
                self.assertEqual(set(v3["conditions"]), set(registered[host]["conditions"]) | {"PI", "P10c", "I08a"})
                self.assertEqual(config["condition_recipe"], recipe)
                confirmation = {"condition_recipe": recipe, "locks": {"candidate": {"model": "PI", "confirmed": True}}}
                for slot in ("C02", "V02"):
                    next_config = configgen.build_effective_config(slot, f"{slot}_locked_pi_r01", model="PI", evidence=confirmation)
                    self.assertEqual(next_config["v3"]["family"], v3["family"])
                    self.assertEqual(next_config["v3"]["conditions"], v3["conditions"])
                    self.assertEqual(next_config["condition_recipe"], recipe)
                    protocol.verify_config_protocol_hash(next_config)
                inherited = queue.base_recipe({"model": "PI", "recipe": recipe})
                self.assertIn("PI", inherited["components"])
                self.assertEqual(inherited["host"], host)


def old_runs():
    return {slot: {"slot": slot, "run_id": f"{slot}_old", "model": model,
                   "protocol_hash": f"{slot}-hash", "completion": {"roles": {"last": {"weight_hash": "last"}}}}
            for slot, model in (("E01", "D0-V3"), ("E02", "F05a-V3"))}


class RestartTests(unittest.TestCase):
    def test_old_stage1_and_closed_selected_slots_survive_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = (root / "old", root / "new", root / "paths.json", "new-sha", lambda gpu: True, write_json)
            with patch.object(queue, "read_stage1", return_value=old_runs()):
                ctrl = queue.Continuation(*args)
                ctrl.ready()
                self.assertTrue(ctrl.dispatch("E03", lambda: None))
                ctrl.state["locks"]["candidate"] = {"model": "F05a-G", "confirmed": True, "s1_slot": "E04"}
                with patch.object(ctrl, "preflight"), patch.object(queue.stage1_queue, "run_plan", side_effect=RuntimeError("interrupted")) as launch:
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        ctrl.dispatch("E04", lambda: "F05a-G", "E02")
                    self.assertEqual({item["tta"] for item in launch.call_args.args[0]["eval_plans"]}, {1})
                selected = dict(ctrl.state["slots"]["E04"])
                self.assertEqual(selected["status"], "selected")
                resumed = queue.Continuation(*args)
                resumed.ready()
                self.assertEqual(resumed.state["slots"]["E02"]["reference"], "E01")
                self.assertEqual(resumed.state["slots"]["E04"], selected)
                with patch.object(resumed, "run") as run:
                    self.assertTrue(resumed.dispatch("E03", lambda: self.fail("closed slot retested")))
                    run.assert_not_called()
                    self.assertTrue(resumed.dispatch("E04", lambda: self.fail("selected slot retested")))
                    run.assert_called_once_with("E04", "F05a-G", "E02", None, [])
                with self.assertRaises(RuntimeError):
                    queue.Continuation(*args, gradient_conflict_checks=3)

    def test_probe_uses_separate_output_and_reuses_only_successful_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ctrl = queue.Continuation(root / "old", root / "new", root / "paths", "sha", lambda gpu: True, write_json)
            plan = configgen.dry_run("E04", "E04_s1_f05ag_r01", model="F05a-G",
                                     evidence={"triggers": {"E04": {"triggered": True, "model": "F05a-G"}}},
                                     run_root=ctrl.root, config_out_dir=ctrl.root / "configs", gpu="0", eval_gpu="0")

            def simulate_probe(command, env, cwd, gpu, gpu_idle):
                output = Path(command[command.index("--out") + 1])
                self.assertTrue(output.is_relative_to(ctrl.root / "preflight"))
                self.assertEqual(command[-2:], ["--probe-batch", "12"])
                self.assertEqual(gpu, "0")
                write_json(output / "probe.json", {"mode": "probe_only", "batch_size": 12, "updates": 3,
                                                    "dino": {"source": "timm_pretrained"}})

            with patch.object(queue.stage1_queue, "run_command", side_effect=simulate_probe) as launch:
                ctrl.preflight(plan)
                ctrl.preflight(plan)
                launch.assert_called_once()
            self.assertFalse(Path(plan["run_dir"]).exists())

    def test_replay_requires_matching_frozen_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            ctrl = queue.Continuation(root / "old", root / "new", root / "paths", "sha", lambda gpu: True, write_json)
            ctrl.runs = old_runs()
            run = ctrl.runs["E01"]
            directory = ctrl.root / "evidence" / run["run_id"]
            identity = {"run_id": run["run_id"], "protocol_hash": run["protocol_hash"], "weight_hash": "last"}
            payload = {"identity": identity, "n_frames": 6019, "matrix": np.eye(16, dtype=int).tolist()}
            write_json(directory / "routing.json", payload)
            with patch.object(queue, "receipt_bundle", return_value={("last", "clean"): SimpleNamespace(frames=6019, matrix=np.eye(16, dtype=int))}):
                self.assertEqual(ctrl.replay("E01"), payload)
                payload["matrix"][0][1] = 1
                write_json(directory / "routing.json", payload)
                with self.assertRaisesRegex(RuntimeError, "clean"):
                    ctrl.replay("E01")
            write_json(directory / "teacher.json", {"identity": {**identity, "weight_hash": "other"}})
            with self.assertRaisesRegex(RuntimeError, "权重"):
                ctrl.replay("E01", teacher=True)


if __name__ == "__main__":
    unittest.main()
