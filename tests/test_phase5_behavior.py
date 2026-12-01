"""Behavior checks through the Phase 5 data/model adapters with a small CPU DITR."""
import copy
import inspect
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from pointcloud_lab.common import read_json, write_json
from pointcloud_lab.eval_conditions import RING
from pointcloud_lab.evaluate import build_nuscenes_validation_dataset
from pointcloud_lab.het_coverage import NamedCameraReader, selected_views
from pointcloud_lab.phase4_data import PastFrameReader, configure_phase4_data
from pointcloud_lab.semantic_kitti_benchmark import native_training_loader
from pointcloud_lab.train import build_train_loader
from pointcloud_lab.training_data import initialize_worker
from pointcloud_lab.training_models import install_treatment
from pointcloud_lab.unified_runner import mock_ditr, verify_mock_ditr_method

ROOT = Path(__file__).resolve().parents[1]


class RGBDataset:
    def __init__(self, root, with_images=True):
        self.data_root, self.with_images, self.reads = root, with_images, []
        self.data_list = [{"lidar_token": token, "cams": dict.fromkeys(RING)}
                          for token in ("scan", "other")]

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        return self.get_data(index)["image_mask"]

    def get_data(self, index):
        token = self.data_list[index]["lidar_token"]
        raw = {"name": token, "coord": np.array([[2, 2, 1.]] * 3, dtype=np.float32)}
        if self.with_images:
            images = []
            for name in self.data_list[index]["cams"]:
                self.reads.append(name)
                with Image.open(self.data_root / "raw" / f"{name}.png") as image:
                    images.append(np.array(image))
            raw.update(image=np.stack(images), image_mask=np.ones((3, 6), dtype=bool),
                       image_coord=np.broadcast_to(np.array([[[1, 2]], [[7, 2]], [[13, 2]]], dtype=np.float32),
                                                   (3, 6, 2)).copy())
        return raw


def write_images(root):
    (root / "raw").mkdir()
    for i, name in enumerate(RING):
        Image.new("RGB", (16, 16), (5 + i, 10, 20)).save(root / "raw" / f"{name}.png")


def protocol(method):
    registered = read_json(ROOT / "configs/training/phase5_view_training.json")
    return dict(registered, methods=["control", method] if method != "control" else ["control"],
                het_training="only_front")


def make_batch(n=12):
    rng = torch.Generator().manual_seed(73)
    optical = torch.zeros(n, 6, dtype=torch.bool)
    optical[::2, 0] = True
    return {
        "coord": torch.randn(n, 3, generator=rng), "feat": torch.randn(n, 4, generator=rng),
        "grid_coord": torch.arange(n)[:, None].expand(-1, 3).int(), "offset": torch.tensor([n]),
        "image": torch.rand(1, 6, 3, 16, 16, generator=rng),
        "image_mask": optical, "image_coord": torch.full((n, 6, 2), 6.),
        "segment": torch.randint(0, 16, (n,), generator=rng),
    }


class BehaviorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_named_camera_reader_in_real_spawned_dataloader(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_images(root)
            context = mp.get_context("spawn")
            epoch = context.Value("q", 2)
            dataset = RGBDataset(root)
            dataset.get_data = NamedCameraReader(dataset, dataset.get_data, "random_one", epoch)
            spec = dict(protocol("control"), batch_size=1, workers=1, prefetch_factor=2)
            loader = build_train_loader(torch, spec, dataset=dataset, sampler=None, context=context,
                                        collate_fn=None, worker_init_fn=initialize_worker)
            try:
                for round_index in (2, 3):
                    epoch.value = round_index
                    for token, sample in zip(("scan", "other"), loader, strict=True):
                        active, = selected_views(RING, "random_one", token, round_index)
                        expected = [name == active for name in RING]
                        self.assertEqual(sample[0, 0].tolist(), expected)
            finally:
                if loader._iterator is not None:
                    loader._iterator._shutdown_workers()

    def test_camera_reads_encoding_and_projected_fusion_across_named_conditions(self):
        build, api = mock_ditr()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_images(root)
            for condition in ("only_front", "only_back", "random_one", "front_center_50", "front_three",
                              "triple_a", "clean", "none"):
                with self.subTest(condition=condition):
                    dataset = RGBDataset(root)
                    reader = NamedCameraReader(dataset, dataset.get_data, condition, route_cameras=True)
                    raw = reader(0)
                    self.assertEqual(dataset.reads, list(RING))
                    chosen = selected_views(RING, condition, raw["name"])
                    np.testing.assert_array_equal(raw["lab_camera_keep"][0],
                                                  [name in chosen for name in RING])
                    row_counts = [0, 1, 0] if condition == "front_center_50" else [len(chosen)] * 3
                    np.testing.assert_array_equal(raw["image_mask"].sum(1), row_counts)
                    for _ in range(2):
                        other = NamedCameraReader(dataset, dataset.get_data, condition)(0)
                        np.testing.assert_array_equal(other["image_mask"], raw["image_mask"])
                    batch = make_batch(3)
                    batch.update(image=torch.from_numpy(raw["image"]).permute(0, 3, 1, 2)[None].float() / 255,
                                 image_mask=torch.from_numpy(raw["image_mask"]),
                                 image_coord=torch.from_numpy(raw["image_coord"]))
                    trace, seen = [], []

                    def assign(data, maps, patch, missing=None):
                        seen.append(data["image_mask"].clone())
                        return api.assign_image_feat(data, maps, patch, missing)

                    model = build().eval()
                    install_treatment(model, api, "control", protocol("control"), assign=assign)
                    model.backbone.img_enc.register_forward_pre_hook(
                        lambda mod, args: trace.append(args[0][:, 0, 0, 0].tolist()))
                    with torch.inference_mode():
                        original = model(batch)["seg_logits"]
                        excluded = ~torch.tensor([name in chosen for name in RING])
                        changed = batch["image"].clone()
                        changed[:, excluded] = 1 - changed[:, excluded]
                        new = model(dict(batch, image=changed))["seg_logits"]
                    self.assertEqual(len(trace), 2)
                    self.assertEqual(len(trace[0]), 6)
                    encoded_rgb = torch.arange(5, 11)
                    if condition == "front_center_50":
                        encoded_rgb[RING.index("CAM_FRONT")] = 124
                    torch.testing.assert_close(torch.tensor(trace[0]), encoded_rgb / 255)
                    torch.testing.assert_close(seen[0], batch["image_mask"])
                    # With a scientific mask, discarded views can be decoded but cannot affect logits.
                    torch.testing.assert_close(original, new, rtol=0, atol=0)

    def test_b6_changes_blind_decoder_features_and_logits_after_update(self):
        build, api = mock_ditr()
        torch.manual_seed(19)
        initial = build()
        batch = make_batch()
        blind = ~batch["image_mask"].any(1)
        for method in ("b6_knn_prop", "b6_lact_fast_weight"):
            with self.subTest(method=method):
                model = copy.deepcopy(initial).train()
                install_treatment(model, api, method, protocol(method))
                propagation = model.lab_phase4
                learned = [param.detach().clone() for param in propagation.parameters()]
                optimizer = torch.optim.SGD(propagation.parameters(), lr=1.)
                for _ in range(2):
                    optimizer.zero_grad()
                    model(batch)["loss"].backward()
                    self.assertTrue(any(p.grad is not None and p.grad.count_nonzero() for p in propagation.parameters()))
                    optimizer.step()
                self.assertTrue(any(not torch.equal(a, b) for a, b in zip(learned, propagation.parameters())))
                model.eval()
                features, geometry = [], []
                model.backbone.dec.register_forward_hook(lambda m, args, out: features.append(out.feat.clone()))
                propagation.register_forward_pre_hook(lambda m, args: geometry.append(args[2].clone()))
                with torch.inference_mode():
                    result = model(batch)["seg_logits"]
                    propagation.mode, saved = "none", propagation.mode
                    control = model(batch)["seg_logits"]
                    self.assertFalse(torch.equal(features[0][blind], features[1][blind]))
                    self.assertFalse(torch.equal(result[blind], control[blind]))
                    torch.testing.assert_close(geometry[0], ~blind)
                    no_source = dict(batch, image_mask=torch.zeros_like(batch["image_mask"]))
                    control = model(no_source)["seg_logits"]
                    propagation.mode = saved
                    torch.testing.assert_close(model(no_source)["seg_logits"], control, rtol=0, atol=0)

    def test_fixed_teacher_freezes_and_point_deployment_reads_no_rgb(self):
        build, api = mock_ditr()
        model = build()
        distill = "het_lidar_distill"
        train_trace = []

        def extract(encoder, batch):
            train_trace.append((encoder.training, torch.is_grad_enabled(), batch["image"].shape[1]))
            return api.get_image_feat(encoder, batch)

        install_treatment(model, api, distill, protocol(distill), teacher_training=True, extract=extract)
        closure = inspect.getclosurevars(model.forward.__func__).nonlocals
        teacher, head = closure["teacher"], closure["teacher_head"]
        params = list(teacher.parameters()) + list(head.parameters())
        state = [p.detach().clone() for p in params]
        opt = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=.01)
        self.assertFalse({id(p) for p in params} & {id(p) for g in opt.param_groups for p in g["params"]})
        data = make_batch()
        model.train()
        output = model(data)
        self.assertGreater(int(output["lab_distillation_points"]), 0)
        output["loss"].backward()
        opt.step()
        self.assertEqual(train_trace, [(False, False, 6)])
        self.assertFalse(teacher.training or head.training)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in params))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(state, params)))

        with TemporaryDirectory() as temp:
            root = Path(temp)  # Deliberately no RGB directory.
            for method in (distill, "b9_lidar_only"):
                with self.subTest(method=method):
                    config = {"with_images": True, "transform": [{"type": "ImageResize"},
                              {"type": "Collect", "keys": ("coord", "image", "image_mask")}]}
                    configure_phase4_data(config, {method})
                    dataset, _, cached = build_nuscenes_validation_dataset(
                        lambda cfg: RGBDataset(root, with_images=cfg["with_images"]), config, ["other", "scan"],
                        point_only=True, cache=root / "unavailable_cache")
                    self.assertIsNone(cached)
                    deploy = build().eval()
                    with patch.object(api, "get_image_feat", side_effect=AssertionError("Unexpected DINO forward")):
                        install_treatment(deploy, api, method, protocol(method), reloading=True)
                        if method == distill:
                            deploy.load_state_dict(model.state_dict(), strict=True)
                        for index in range(2):
                            raw = dataset.get_data(index)
                            self.assertNotIn("image", raw)
                            payload = {key: value[:3] for key, value in data.items() if key in {"feat", "grid_coord"}}
                            payload.update(coord=torch.from_numpy(raw["coord"]), offset=torch.tensor([3]))
                            with torch.inference_mode():
                                self.assertEqual(deploy(payload)["seg_logits"].shape, (3, 16))
                        api.get_image_feat.assert_not_called()
                    self.assertEqual(dataset.reads, [])

    def test_b19_independent_decoder_only_routes_missing_observations(self):
        build, api = mock_ditr()
        data = make_batch()
        initial = build()
        unshared, shared = copy.deepcopy(initial), copy.deepcopy(initial)
        for name, model in (("b19_unshared", unshared), ("het_b19_shared_decoder", shared)):
            install_treatment(model, api, name, protocol(name))
            model.eval()
        alternate = unshared.lab_phase4["missing_decoder"]
        calls = []
        alternate.register_forward_hook(lambda *args: calls.append("independent"))
        with torch.inference_mode():
            clean = dict(data, lab_camera_keep=torch.ones_like(data["image_mask"]))
            torch.testing.assert_close(unshared(clean)["seg_logits"], shared(clean)["seg_logits"])
            self.assertEqual(calls, [])
            keep = torch.zeros_like(data["image_mask"])
            keep[:, 0] = True
            partial = dict(data, lab_camera_keep=keep)
            torch.testing.assert_close(unshared(partial)["seg_logits"], shared(partial)["seg_logits"])
            self.assertEqual(calls, ["independent"])
            alternate[-1].proj_skip[0].bias.add_(1.)
            self.assertFalse(torch.equal(unshared(partial)["seg_logits"], shared(partial)["seg_logits"]))
            torch.testing.assert_close(unshared(clean)["seg_logits"], shared(clean)["seg_logits"])

    def test_b21_reader_opens_only_permitted_earlier_camera(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            write_images(root)
            dataset = RGBDataset(root)
            info = dataset.data_list[0]
            eye = np.eye(4)
            info.update(token="cur", timestamp=2., ref_from_car=eye, car_from_global=eye)
            prev_cams = {name: {"timestamp": 1_500_000, "data_path": f"{name}.png",
                                "cam_intrinsic": np.eye(3), "sensor2lidar_rotation": np.eye(3),
                                "camera_intrinsics": np.eye(3),
                                "sensor2lidar_translation": np.zeros(3)} for name in RING}
            previous = dict(info, token="past", timestamp=1.5, cams=prev_cams)
            meta = root / "samples.json"
            write_json(meta, [{"token": "cur", "prev": "past", "scene_token": "scene"},
                              {"token": "past", "prev": "", "scene_token": "scene"}])
            named = NamedCameraReader(dataset, dataset.get_data, "only_front", route_cameras=True)
            history = PastFrameReader(dataset, meta, named, [previous, info], read_images=True, point_history=False)
            with patch("PIL.Image.open", wraps=Image.open) as opens:
                frame = history(0)
            self.assertEqual([call.args[0].name for call in opens.call_args_list], [*(f"{c}.png" for c in RING),
                                                                                 "CAM_FRONT.png"])
            self.assertEqual(frame["lab_past_mask"].any(0).tolist(), [name == "CAM_FRONT" for name in RING])
            self.assertAlmostEqual(float(frame["lab_past_age"].max()), .5)
            prev_cams["CAM_FRONT"]["timestamp"] = 2_100_000
            with patch("PIL.Image.open", wraps=Image.open) as opens:
                self.assertFalse(history(0)["lab_past_mask"].any())
            self.assertEqual(opens.call_count, 6)
            previous["timestamp"] = 2.1
            with self.assertRaisesRegex(ValueError, "earlier keyframe"):
                history(0)

    def test_native_semantic_kitti_keeps_the_upstream_loader_and_supports_zero_workers(self):
        cfg = SimpleNamespace(num_worker_per_gpu=0, data=SimpleNamespace(train={}), batch_size_per_gpu=2, mix_prob=.25)
        upstream = Mock(return_value=object())
        loader = native_training_loader(upstream, cfg, torch, lambda _: list(range(4)),
                                        lambda batch, mix_prob: (batch, mix_prob))
        self.assertEqual(loader.num_workers, 0)
        self.assertIsNone(loader.prefetch_factor)
        self.assertFalse(loader.persistent_workers)
        self.assertTrue(loader.pin_memory)
        self.assertEqual(sorted(value for batch, p in loader for value in batch if p == .25), list(range(4)))
        upstream.assert_not_called()
        cfg.num_worker_per_gpu = 4
        self.assertIs(native_training_loader(upstream, cfg, torch, None, None), upstream.return_value)
        upstream.assert_called_once()

    def test_existing_distillation_kl_student_update_and_strict_reload(self):
        receipt = verify_mock_ditr_method("het_lidar_distill")
        self.assertTrue(receipt["student_head_updated"] and receipt["strict_reload"])
        self.assertGreater(receipt["distillation_points"], 0)
