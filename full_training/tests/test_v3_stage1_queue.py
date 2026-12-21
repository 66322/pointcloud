import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.v3 import stage1_queue as queue


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content), encoding="utf-8")


class Stage1QueueTests(unittest.TestCase):
    def test_dino_cache_binding_and_missing_weight_preflight(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            weight = home / "hub" / "pytorch_model.bin"
            weight.parent.mkdir()
            weight.touch()
            lookup = lambda repo, filename, cache_dir: str(weight) if filename == weight.name else None
            hf = SimpleNamespace(try_to_load_from_cache=lookup)
            with patch.dict(sys.modules, {"huggingface_hub": hf}), patch.dict(os.environ, {"HF_HOME": "old"}):
                queue.prepare_dino_cache({"hf_cache": str(home)})
                self.assertEqual(os.environ["HF_HOME"], str(home))
                self.assertEqual(os.environ["HF_HUB_CACHE"], str(home / "hub"))
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                weight.unlink()
                with self.assertRaisesRegex(RuntimeError, "Missing DINOv2"):
                    queue.prepare_dino_cache({"hf_cache": str(home)})

    def test_only_stage1_and_all_commands_use_gpu_zero(self):
        with tempfile.TemporaryDirectory() as temp:
            plans = list(queue.plans(Path(temp), Path("paths.json"), "0", "test-commit"))
            self.assertEqual([plan["slot"] for plan in plans], ["E01", "E02"])
            self.assertEqual([len(plan["eval_plans"]) for plan in plans], [9, 6])
            for plan in plans:
                self.assertEqual(plan["physical_gpus"], ["0"])
                self.assertEqual(plan["layout"]["global_batch"], 12)
                self.assertEqual(plan["effective_config"]["v3"]["code_commit"], "test-commit")
                for evaluation in plan["eval_plans"]:
                    self.assertEqual(evaluation["env"]["CUDA_VISIBLE_DEVICES"], "0")
                    self.assertEqual(evaluation["command"][-2:], ["--gpu", "0"])

    def test_gpu_busy_or_mismatched_never_launches(self):
        with patch.object(queue.subprocess, "run") as launch:
            with self.assertRaisesRegex(RuntimeError, "occupied"):
                queue.run_command(["train"], {"CUDA_VISIBLE_DEVICES": "0"}, ".", "0", lambda _: False)
            with self.assertRaisesRegex(RuntimeError, "outside"):
                queue.run_command(["train"], {"CUDA_VISIBLE_DEVICES": "1"}, ".", "0", lambda _: True)
            launch.assert_not_called()
            queue.run_command(["train"], {"CUDA_VISIBLE_DEVICES": "0"}, ".", "0", lambda _: True)
            self.assertEqual(launch.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "0")
            self.assertEqual(launch.call_args.kwargs["env"]["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")

    def test_resume_and_skip_only_complete_receipts(self):
        with tempfile.TemporaryDirectory() as temp:
            plan = list(queue.plans(Path(temp), Path("paths.json"), "0"))[1]
            directory = Path(plan["run_dir"])
            resume = Path(plan["output_dirs"]["weights"]["resume"])
            resume.parent.mkdir(parents=True)
            resume.touch()
            completion = {"status": "completed", "run_id": plan["run_id"],
                          "protocol_hash": plan["protocol_hash"], "full_protocol": True,
                          "completed_epochs": 50, "roles": {role: {"weight_hash": role}
                                                             for role in ("best", "last")}}
            evaluations = {tuple(item["command"]): item for item in plan["eval_plans"]}

            def fake_run(command, env, cwd, gpu, gpu_idle):
                if command[-1] == "--resume":
                    for role in ("best", "last"):
                        Path(plan["output_dirs"]["weights"][role]).touch()
                    write_json(directory / "completion.json", completion)
                    write_json(directory / "summary.json", {"eval_status": "pending"})
                    return
                item = evaluations[tuple(command)]
                for head in ("fused", "point_head", "closed_vision"):
                    output = Path(item["output_dir"]).parent / head
                    write_json(output / "status.json", {"status": "completed", "head": head,
                               "role": item["role"], "condition": item["condition"], "tta": item["tta"]})
                    write_json(output / "summary.json", {"v3_weight": {
                        "run_id": plan["run_id"], "role": item["role"], "tta": item["tta"],
                        "protocol_hash": plan["protocol_hash"], "weight_hash": item["role"]}})

            with patch.object(queue, "run_command", side_effect=fake_run) as launch:
                queue.run_plan(plan, "0", lambda _: True, write_json)
                self.assertEqual(launch.call_count, 7)
                self.assertEqual(launch.call_args_list[0].args[0][-1], "--resume")
                self.assertEqual(queue.read_json(directory / "summary.json")["eval_status"], "completed")
                launch.reset_mock()
                queue.run_plan(plan, "0", lambda _: True, write_json)
                launch.assert_not_called()
                # One missing auxiliary head requires that evaluation (not training) again.
                (Path(plan["eval_plans"][0]["output_dir"]).parent / "closed_vision" / "status.json").unlink()
                queue.run_plan(plan, "0", lambda _: True, write_json)
                launch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
