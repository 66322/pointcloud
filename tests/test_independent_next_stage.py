from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from pointcloud_lab.image_segmentation import CLASS_NAMES, PixelDataset, RGBSegmentor, evaluate_pixels, execute, manifest_rows
from pointcloud_lab.spatial_feature_eval import FeatureComparison, identity_augmentation
from pointcloud_lab.phase4_campaign import expand
from pointcloud_lab.common import read_json, write_json
from pointcloud_lab.point_backbones import LITEPT_COMMIT, litept_source
from scripts.check_litept_resources import resources


ROOT = Path(__file__).resolve().parents[1]


class NativeFeatureReplayTest(unittest.TestCase):
    def test_head_replay_is_causal_uses_all_fragments_and_resets_at_scene_boundary(self):
        head = nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[1.], [-1.]]))
        comparison = FeatureComparison(head, {"confidence": .65}, ())
        frame = {
            "fragment_list": [{"coord": torch.tensor([[1., 0., 0.]]), "index": torch.tensor([0])},
                              {"coord": torch.tensor([[2., 0., 0.]]), "index": torch.tensor([1])}],
            "segment": [0, 1], "origin_segment": [1, 0, 1], "inverse": torch.tensor([1, 0, 1]),
        }
        with torch.inference_mode(), head.register_forward_hook(comparison.observe):
            for scene, timestamp, fresh, expected in (("s", 0., 2., 0), ("s", .5, -2., 0), ("t", 0., -2., 1)):
                comparison.begin(frame, torch.eye(4), scene=scene, timestamp=timestamp)
                values = [head(torch.tensor([[value]])) for value in (fresh, -fresh)]
                self.assertEqual(int(values[0].argmax()), int(fresh < 0))
                pred = comparison.finish().argmax(1).tolist()
                self.assertEqual(pred, [1 - expected, expected, 1 - expected])
        self.assertEqual(comparison.cache_hits, 2)
        self.assertEqual(comparison.head_calls, 6)

    def test_real_queue_registers_order_and_two_camera_protocols(self):
        suite = read_json(ROOT / "configs/training/phase5_b28_suite.json")
        _, jobs, missing = expand(suite, ROOT, ROOT / "_preview")
        self.assertFalse(missing)
        self.assertEqual([job["kind"] for job in jobs], ["cpu_diag", "gpu_diag", "gpu_diag"])
        self.assertEqual({job["camera_count"] for job in jobs[1:]}, {0, 6})
        self.assertTrue(all(job["dependencies"] == [jobs[0]["id"]] for job in jobs[1:]))
        cfg = read_json(ROOT / "configs/training/phase5_b28_features.json")
        self.assertEqual(jobs[0]["diagnostic_config"], cfg)
        self.assertTrue(identity_augmentation([[{"type": "RandomRotateTargetAngle", "angle": [0], "p": 1}]]))
        self.assertFalse(identity_augmentation([[], []]))


class IndependentRGBTest(unittest.TestCase):
    def test_image_only_supervision_gradient_eval_and_strict_reload(self):
        class Encoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.rgb = nn.Conv2d(3, 4, 1)

            def forward(self, image):
                return self.rgb(image[..., ::14, ::14]), None

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            manifest = {"annotation": "native_dense", "classes": list(CLASS_NAMES)}
            for split in ("train", "val"):
                Image.new("RGB", (25, 17), (12, 34, 56)).save(root / f"{split}.jpg")
                target = np.zeros((17, 25), dtype=np.uint8)
                target[:, 7:] = 2
                target[0] = 255
                Image.fromarray(target).save(root / f"{split}.png")
                manifest[split] = [dict(id=split, scene=split, image=f"{split}.jpg", mask=f"{split}.png")]
            rows = manifest_rows(manifest, root)
            image, target = PixelDataset(rows["train"], training=True)[0]
            models = {
                "pixel_prior": RGBSegmentor(None, 4, "pixel_prior"),
                "dino_linear": RGBSegmentor(Encoder(), 4, "dino_linear"),
            }
            for method, model in models.items():
                baseline = {key: value.clone() for key, value in model.head.state_dict().items()}
                loss = nn.functional.cross_entropy(model(image[None], (224, 224)), target[None], ignore_index=255)
                self.assertTrue(loss.isfinite())
                loss.backward()
                torch.optim.SGD(model.head.parameters(), lr=.1).step()
                self.assertTrue(any(not torch.equal(baseline[key], value) for key, value in model.head.state_dict().items()))
                if model.encoder is not None:
                    self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))
                reloaded = RGBSegmentor(Encoder() if model.encoder is not None else None, 4, method)
                reloaded.load_state_dict(model.state_dict(), strict=True)
                loader = DataLoader(PixelDataset(rows["val"], training=False), batch_size=1)
                result = evaluate_pixels(reloaded, loader, "cpu")
                self.assertEqual(result["valid_pixels"], 16 * 25)
                self.assertEqual(result["images"], 1)
            manifest["val"][0]["scene"] = "train"
            with self.assertRaisesRegex(ValueError, "disjoint"):
                manifest_rows(manifest, root)


    def test_image_epoch_resume_repeats_original_schedule_and_strict_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for name, label in (("a", 0), ("b", 1), ("c", 2)):
                Image.new("RGB", (18, 21)).save(root / f"{name}.jpg")
                Image.new("L", (18, 21), label).save(root / f"{name}.png")
            rows = {key: [(root / f"{n}.jpg", root / f"{n}.png") for n in names]
                    for key, names in (("train", ("a", "b")), ("val", ("c",)))}
            manifest, paths = root / "manifest.json", root / "paths.json"
            write_json(manifest, {"fixture": True})
            write_json(paths, {})
            args = SimpleNamespace(mode="train", method="pixel_prior", paths=paths, manifest=manifest,
                                   batch=1, epochs=2, workers=0, resume=False, gpu=None)
            normal, interrupted = root / "normal", root / "interrupted"
            normal.mkdir()
            interrupted.mkdir()
            summary = execute(args, rows, normal, device="cpu")
            save_step = torch.optim.AdamW.step
            steps = 0

            def interrupt_first_step_of_second_epoch(optimizer, *a, **kw):
                nonlocal steps
                steps += 1
                if steps == 3:
                    raise RuntimeError("test interruption")
                return save_step(optimizer, *a, **kw)

            with patch.object(torch.optim.AdamW, "step", interrupt_first_step_of_second_epoch):
                with self.assertRaisesRegex(RuntimeError, "test interruption"):
                    execute(args, rows, interrupted, device="cpu")
            args.resume = True
            recovered = execute(args, rows, interrupted, device="cpu")
            self.assertEqual(recovered, summary)
            expected = torch.load(normal / "head_last.pth", weights_only=True)["head"]
            actual = torch.load(interrupted / "head_last.pth", weights_only=True)["head"]
            torch.testing.assert_close(actual["bias"], expected["bias"], rtol=0, atol=0)
            args.mode, args.checkpoint = "evaluate", interrupted / "head_last.pth"
            self.assertEqual(execute(args, rows, interrupted, device="cpu"), summary)


class LitePTResourceTest(unittest.TestCase):
    def test_source_pin_and_optional_weight_are_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for relative in ("LICENSE", "litept/model.py", "libs/pointrope/__init__.py"):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            with patch("pointcloud_lab.point_backbones.git_state", return_value={"sha": LITEPT_COMMIT, "dirty": ""}):
                self.assertEqual(litept_source({"litept_repo": root, "litept_commit": LITEPT_COMMIT}), root)
                with self.assertRaises(ValueError):
                    litept_source({"litept_repo": root, "litept_commit": "a" * 40})
            cfg = root / "configs/nuscenes/semseg-litept-small-v1m1.py"
            cfg.parent.mkdir(parents=True)
            cfg.write_bytes(b"source\r\n")
            with patch("scripts.check_litept_resources.litept_source", return_value=root), patch(
                    "scripts.check_litept_resources.CONFIG_SHA256",
                    sha256(b"source\n").hexdigest()):
                self.assertFalse(resources(root)["author_weight_required_for_training"])
                weight = root / "weight.pth"
                weight.write_bytes(b"incorrect checkpoint")
                with self.assertRaisesRegex(ValueError, "LFS identity"):
                    resources(root, weight)
