"""六路 FSC 包链 CPU 单测：T1–T16 + 多层 DINO 特征、PCA/质量绑定、checkpoint 三份留存。

运行（仓库根或 full_training 目录均可）::

    python -B full_training/tests/test_fsc_sixview.py
    python -m unittest discover -s full_training/tests -p "test_fsc_sixview.py" -v

只用标准库 unittest + numpy/torch/scipy；不依赖 pointcept、DINO 权重、nuScenes 或 GPU。
pointcept 的 collate_fn 在集成测试里用最小桩替代，所有模型/图像/PCA 均为合成输入。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "full_training/experiments/fusion/frozen_student_correction"
sys.path[:0] = [str(EXP), str(ROOT)]

import checkpoint
import evaluate                                     # noqa: E402
import frozen                                       # noqa: E402
import heads                                        # noqa: E402
import paths as paths_module                        # noqa: E402
import pca                                          # noqa: E402
import pipeline                                     # noqa: E402
import quality                                      # noqa: E402
import train                                        # noqa: E402

CAMERAS = list(pipeline.CAMERA_ORDER)


def load_config(name="correction_50ep.json"):
    return json.loads((EXP / "configs" / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 合成 reader/model/api 桩
class FakeDataset:
    """最小 nuScenes reader 桩：图像分支一旦被调用即报错（验证物理 0-Cam）。"""

    with_images = True

    def __init__(self, reverse=False):
        cams = {}
        names = list(reversed(CAMERAS)) if reverse else list(CAMERAS)
        for index, name in enumerate(names):
            cams[name] = {"data_path": name + ".png",
                          "sensor2lidar_rotation": np.eye(3),
                          "sensor2lidar_translation": np.array([0.0, 0.0, float(index)]),
                          "camera_intrinsics": np.array([[50., 0., 50.], [0., 50., 50.], [0., 0., 1.]])}
        self.data_list = [{"lidar_token": "tok0", "token": "samp0", "cams": cams}]

    def get_data(self, index):
        if self.with_images:
            raise AssertionError("reader 不应调用上游读图路径（with_images 必须被临时关闭）")
        points = np.array([[0., 0., 20.], [1., 0., 20.], [0., 1., 10.], [0.5, 0., 10.]], np.float32)
        return {"coord": points, "strength": np.ones((4, 1), np.float32),
                "segment": np.array([1, 2, 15, -1], np.int64), "name": "tok0"}

    def __len__(self):
        return 1


def fake_loader(path):
    return np.full((100, 100, 3), 120, np.uint8)


class FakeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = types.SimpleNamespace(num_prefix_tokens=1, blocks=[], norm=None)


class FakeApi:
    """get_image_feat 桩：按视角常数输出 [B,V,C,h,w]，并计数调用次数。"""

    def __init__(self, token_dims=64, token_hw=(2, 3), patch=14, values=None):
        self.token_dims, self.token_hw, self.patch = int(token_dims), tuple(token_hw), int(patch)
        self.values = values
        self.calls = 0

    def get_image_feat(self, encoder, data):
        self.calls += 1
        image = data["image"]
        batch, views = int(image.shape[0]), int(image.shape[1])
        maps = torch.empty((batch, views, self.token_dims, *self.token_hw), dtype=torch.float32)
        for view in range(views):
            value = float(view + 1) if self.values is None else float(self.values[view])
            maps[:, view] = value
        return maps, None, self.patch


class FakeModel:
    def __init__(self, z_table, h_table):
        self.z_table, self.h_table = z_table, h_table
        self.seg_head = types.SimpleNamespace(in_features=int(h_table.shape[1]))
        self.backbone = types.SimpleNamespace(img_enc=FakeEncoder())

    def __call__(self, data):
        index = data["index"].long()
        return {"z": self.z_table[index], "h": self.h_table[index]}


def nonzero_head(seed, scale=0.3):
    torch.manual_seed(seed)
    head = heads.build_head()
    with torch.no_grad():
        head.last.weight.normal_(0.0, scale)
        head.last.bias.normal_(0.0, scale * 0.5)
    return head


def make_protocol(*, quality_enabled=False, norm=None):
    return {
        "neighbor_radius_m": 1.0, "max_neighbors": 8,
        "image": {"token_hw": [2, 3], "token_dims": 64, "layers": [24], "sampling": "floor",
                  "patch": 14, "input_hw": [28, 42]},
        "pca": {"dims": 64},
        "quality": {"enabled": quality_enabled, "mode": "local_image_zscore" if quality_enabled else "g1",
                    "stats": list(quality.STATS), "tail": 1.0, "lambda": 1.0, "eps": 1e-6},
        "evaluation": {"seed": 28024989},
        "condition_parameters": {"block_permute": {"depth_bin_m": 5.0}},
        "_condition": "clean", "_frame_name": "frame0", "_quality_norm": norm,
    }


def small_pca(token_dims=8, dims=4):
    return {"mean": np.zeros(token_dims, np.float32),
            "components": np.eye(dims, token_dims, dtype=np.float32),
            "dims": dims, "whiten": False}


def make_frame(template, image=None):
    sampled, _, _, _ = template
    index = torch.arange(int(sampled))
    fragment = {"index": index, "coord": torch.zeros(int(sampled), 3),
                "offset": torch.tensor([int(sampled)])}
    if image is not None:
        fragment["image"] = image
    return fragment


def build_template(*, sampled, inverse, labels, mask, raw6, visible=None, uv=None, depth=None,
                   quality_stats=None, coord=None, image=True):
    origin = len(labels)
    inverse = np.asarray(inverse, dtype=np.int64)
    assert len(inverse) == origin
    labels = np.asarray(labels, dtype=np.int64)
    views = 6
    mask = np.asarray(mask, dtype=bool).reshape(origin, views)
    raw6 = np.asarray(raw6, dtype=bool).reshape(origin, views)
    visible = raw6.copy() if visible is None else np.asarray(visible, dtype=bool).reshape(origin, views)
    if uv is None:
        uv = np.zeros((origin, views, 2), np.float32)
        for i in range(origin):
            for v in range(views):
                # token grid (h=2,w=3) 内、目标分辨率 28x42 的合法像素
                uv[i, v] = [6.5 + 14.0 * ((i + v) % 3), 6.5 + 14.0 * ((i + 2 * v) % 2)]
    depth = np.full((origin, views), 10.0, np.float32) if depth is None else np.asarray(depth, np.float32).reshape(origin, views)
    quality_stats = (np.zeros((origin, views, 3), np.float32) + 0.5) if quality_stats is None else np.asarray(quality_stats, np.float32).reshape(origin, views, 3)
    coord = (np.arange(origin * 3, dtype=np.float32).reshape(origin, 3) * 0.1) if coord is None else np.asarray(coord, np.float32).reshape(origin, 3)
    meta = {"name": "frame0", "origin_coord": coord, "lab_uv": uv, "lab_project_mask": mask,
            "lab_depth": depth, "lab_quality": quality_stats, "raw6_mask": raw6,
            "geometry_visible": visible, "active_cameras": np.arange(views),
            "origin_segment": labels}
    origin_labels = labels
    frame = {"segment": np.zeros(int(sampled), np.int64), "origin_segment": origin_labels,
             "inverse": inverse, "fragment_list": [make_frame((sampled, inverse, labels, meta), _image(image, views))],
             "name": "frame0"}
    snapshot = {key: meta[key] for key in ("lab_uv", "lab_project_mask", "lab_depth", "lab_quality",
                                           "active_cameras")}
    snapshot["name"] = "frame0"
    return frame, meta, snapshot


def _image(enabled, views=6, height=4, width=4):
    if not enabled:
        return None
    return torch.arange(views * 3 * height * width, dtype=torch.float32).reshape(1, views, 3, height, width) / 100.0


class FakeReader:
    def __init__(self):
        self.last_meta = None
        self.image_reads = 0


class FakeEvalDataset:
    def __init__(self, templates, reader):
        self.templates, self.reader = templates, reader

    def __len__(self):
        return len(self.templates)

    def __getitem__(self, index):
        frame, meta, snapshot = self.templates[index]
        self.reader.last_meta = meta
        pipeline._LAST_ORIGIN = snapshot
        return frame


# ---------------------------------------------------------------- 测试基类：pointcept collate 桩
class _StubPointcept:
    def __enter__(self):
        self.saved = {name: sys.modules.get(name) for name in
                      ("pointcept", "pointcept.datasets", "pointcept.datasets.utils")}
        pkg = types.ModuleType("pointcept")
        datasets = types.ModuleType("pointcept.datasets")
        utils = types.ModuleType("pointcept.datasets.utils")
        utils.collate_fn = lambda batch: dict(batch[0])
        datasets.utils = utils
        pkg.datasets = datasets
        sys.modules.update({"pointcept": pkg, "pointcept.datasets": datasets,
                            "pointcept.datasets.utils": utils})
        return self

    def __exit__(self, *exc):
        for name, module in self.saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


# ================================================================ T1–T16
class ZeroInitMaskTests(unittest.TestCase):
    def test_T1_zero_initialization_identity(self):
        torch.manual_seed(train.PROTOCOL["seed"])
        head = heads.build_head()
        z = torch.randn(23, 16)
        h = torch.randn(23, 64)
        ctx = torch.randn(23, 64)
        mask = torch.rand(23) < 0.5
        scores, delta, index = heads.corrected_scores(z, head, h, ctx, mask)
        self.assertTrue(torch.equal(scores, z), "零初始化时分数必须逐位等于 z")
        self.assertIsNotNone(delta)
        self.assertEqual(int(torch.count_nonzero(delta)), 0)
        self.assertTrue(torch.equal(scores.argmax(-1), z.argmax(-1)))
        # 组合 O+P+V 在零头下都等于 O
        opv = heads.apply_delta(heads.apply_delta(z, delta, index), delta, index)
        self.assertTrue(torch.equal(opv, z))
        # 与模块文档一致：参数量/零初始化保持
        self.assertEqual(heads.head_parameters(head), 9296)
        self.assertEqual(int(torch.count_nonzero(head.last.weight)), 0)

    def test_T2_outside_mask_unchanged(self):
        torch.manual_seed(1)
        head = nonzero_head(1)
        z = torch.randn(41, 16)
        h = torch.randn(41, 64)
        ctx = torch.randn(41, 64)
        mask = torch.rand(41) < 0.35
        scores, delta, index = heads.corrected_scores(z, head, h, ctx, mask)
        changed = (scores != z).any(-1)
        self.assertFalse(bool(changed[~mask].any()), "掩码外点不得被修改")
        self.assertTrue(bool(changed[mask].any()), "掩码内点应被修改")
        self.assertTrue(torch.equal(index, mask.nonzero(as_tuple=True)[0]))
        self.assertTrue(torch.equal(scores[~mask], z[~mask]))
        # 多视角 2D 掩码：只按 any 视角的硬掩码修正
        mask2 = torch.zeros(41, 6, dtype=torch.bool)
        mask2[::3, 3] = True
        scores2, _, index2 = heads.corrected_scores(z, head, h, ctx, mask2)
        self.assertTrue(torch.equal(index2, mask2.any(-1).nonzero(as_tuple=True)[0]))
        self.assertTrue(torch.equal(scores2[~mask2.any(-1)], z[~mask2.any(-1)]))

    def test_T3_empty_mask_returns_z_itself(self):
        head = heads.build_head()
        z = torch.randn(17, 16)
        h = torch.randn(17, 64)
        ctx = torch.randn(17, 64)
        empty, delta, index = heads.corrected_scores(z, head, h, ctx, torch.zeros(17, dtype=torch.bool))
        self.assertIs(empty, z, "空掩码必须直接返回 z 本身")
        self.assertIsNone(delta)
        self.assertEqual(index.numel(), 0)
        empty2, delta2, index2 = heads.corrected_scores(z, head, h, ctx, torch.zeros(17, 6, dtype=torch.bool))
        self.assertIs(empty2, z)
        self.assertIsNone(delta2)
        self.assertEqual(index2.numel(), 0)


class MultiViewTokenTests(unittest.TestCase):
    def test_T4_view_folding_equals_single_view(self):
        torch.manual_seed(4)
        views, dims, token_dims = 6, 4, 8
        front = torch.arange(views, dtype=torch.float32).reshape(1, views, 1, 1, 1).expand(
            1, views, token_dims, 2, 3).clone()
        state = small_pca(token_dims, dims)
        uv = torch.zeros(7, views, 2)
        mask = torch.zeros(7, views, dtype=torch.bool)
        mask[2:5, 3] = True
        offsets = torch.tensor([7])
        context = heads.aux_v(state, front, uv, mask, offsets, patch=14, token_hw=(2, 3),
                              dims=dims, sampling="floor")
        only3 = heads.aux_v(state, front[:, 3:4], uv[:, 3:4], mask[:, 3:4], offsets, patch=14,
                            token_hw=(2, 3), dims=dims, sampling="floor")
        self.assertTrue(torch.allclose(context, only3, atol=1e-6), "多视角折叠应等价于单视角路径")
        self.assertTrue(torch.allclose(context[2:5], torch.full((3, dims), 3.0)))
        self.assertTrue(torch.equal(context[[0, 1, 5, 6]], torch.zeros(4, dims)))

    def test_T5_no_view_cross_talk(self):
        views, token_dims = 6, 5
        front = torch.arange(views, dtype=torch.float32).reshape(1, views, 1, 1, 1).expand(
            1, views, token_dims, 2, 3).clone()
        uv = torch.tensor([[[6.5, 6.5]] * views, [[20.5, 6.5]] * views])
        offsets = torch.tensor([2])
        for view in range(views):
            sampled = frozen.token_at(front, uv, offsets, patch=14, token_hw=(2, 3),
                                      sampling="bilinear", view=view)
            self.assertTrue(torch.equal(sampled, torch.full((2, token_dims), float(view))),
                            f"点只在 view {view} 采样时 token 必须来自该视角")
        # 多视角输出按列独立；非法视角的 uv 即使越界也不能污染合法视角
        bad_uv = torch.zeros(2, views, 2)
        for view in range(views):
            bad_uv[:, view] = torch.tensor([6.5, 6.5]) if view == 4 else torch.tensor([-999.0, -999.0])
        all_rows = frozen.token_at(front, bad_uv, offsets, patch=14, token_hw=(2, 3), sampling="floor")
        self.assertTrue(torch.equal(all_rows[:, 4], torch.full((2, token_dims), 4.0)))
        # 多视角均值只在合法视角上：view1 与 view5 同时合法 => 均值 3
        state = small_pca(token_dims, 2)
        mask = torch.zeros(2, views, dtype=torch.bool)
        mask[0, 1] = True
        mask[0, 5] = True
        ctx = heads.aux_v(state, front, torch.zeros(2, views, 2), mask, offsets, patch=14,
                          token_hw=(2, 3), dims=2, sampling="floor")
        self.assertTrue(torch.allclose(ctx[0], torch.full((2,), 3.0)))
        # token_at 双线性中点与 floor 在 token 中心一致
        center = torch.tensor([[[20.5, 6.5]]])
        floor = frozen.token_at(front[:, :1], center, torch.tensor([1]), patch=14, token_hw=(2, 3), sampling="floor")
        bil = frozen.token_at(front[:, :1], center, torch.tensor([1]), patch=14, token_hw=(2, 3), sampling="bilinear")
        self.assertTrue(torch.allclose(floor, bil, atol=1e-6))


class OriginalPointBackfillTests(unittest.TestCase):
    def test_T6_merge_origin_only_probability_and_h_origin_own_attributes(self):
        sampled, origin = 4, 6
        inverse = np.array([2, 0, 2, 1, 0, 3])
        torch.manual_seed(6)
        z_table = torch.randn(sampled, 16)
        h_table = torch.randn(sampled, 64)
        model = FakeModel(z_table, h_table)
        # 全 False 掩码：先只验证回填与原始点自身属性
        mask = np.zeros((origin, 6), bool)
        frame, meta, _ = build_template(sampled=sampled, inverse=inverse,
                                        labels=[1, 2, 3, 4, 5, 6], mask=mask,
                                        raw6=np.zeros((origin, 6), bool), image=False)
        with _StubPointcept():
            output = evaluate.frame_outputs(model, FakeApi(), frame, torch.device("cpu"),
                                            heads_map={"p": heads.build_head()}, pca_state=None,
                                            protocol=make_protocol(), origin_meta=meta)
        prob = z_table.softmax(-1)
        expected = torch.log(prob[torch.as_tensor(inverse)].clamp_min(1e-12)).numpy()
        self.assertTrue(np.allclose(output["scores"]["o"], expected, atol=1e-6))
        # 原始点自己的 mask/uv/depth/coord 单独保存且直接输出（不是代表点[inverse]）
        self.assertTrue(np.array_equal(output["uv"], meta["lab_uv"]))
        self.assertTrue(np.array_equal(output["mask"], meta["lab_project_mask"]))
        self.assertTrue(np.array_equal(output["depth"], meta["lab_depth"]))
        self.assertTrue(np.array_equal(output["coord"], meta["origin_coord"]))
        # merge_origin 只逆映射 probability 与 h
        merged = heads.merge_origin(prob, h_table, torch.as_tensor(inverse))
        self.assertEqual(set(merged), {"probability", "feature"})
        self.assertTrue(torch.equal(merged["probability"], prob[torch.as_tensor(inverse)]))
        self.assertTrue(torch.equal(merged["feature"], h_table[torch.as_tensor(inverse)]))
        # 原函数不再接收/回填 mask/uv/depth
        with self.assertRaises(TypeError):
            heads.merge_origin(prob, h_table, torch.ones(sampled), torch.ones(sampled), torch.ones(sampled))


class EndToEndSixViewTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        self.z_table = torch.randn(8, 16)
        self.h_table = torch.randn(8, 64)
        self.model = FakeModel(self.z_table, self.h_table)
        self.api = FakeApi()
        self.pca_state = small_pca(64, 64)
        self.head_p = nonzero_head(21)
        self.head_v = nonzero_head(22)

    def test_T7_zero_cam_physical_skip(self):
        # frame_outputs：V 头存在、掩码全空、无 image、无 pca、无质量归一化 → 不调用图像编码器
        mask = np.zeros((4, 6), bool)
        frame, meta, _ = build_template(sampled=4, inverse=np.arange(4), labels=[1, 2, 3, 4],
                                        mask=mask, raw6=np.zeros((4, 6), bool), image=False)
        api = FakeApi()
        protocol = make_protocol(quality_enabled=True, norm=None)
        with _StubPointcept():
            output = evaluate.frame_outputs(self.model, api, frame, torch.device("cpu"),
                                            heads_map={"p": self.head_p, "v": self.head_v},
                                            pca_state=None, protocol=protocol, origin_meta=meta)
        self.assertEqual(api.calls, 0, "0-Cam 不得调用图像编码器")
        self.assertEqual(set(output["scores"]), {"o", "op", "ov", "opv"})
        for variant in ("op", "ov", "opv"):
            self.assertTrue(np.array_equal(output["scores"][variant], output["scores"]["o"]),
                            f"0-Cam 下 {variant} 必须与 O 逐位相同")
            self.assertTrue(np.array_equal(output["prediction"][variant], output["prediction"]["o"]))
        # condition_report io：image_reads=0、image_encoder_calls=0
        frame, meta, snapshot = build_template(sampled=4, inverse=np.arange(4), labels=[1, 2, 3, 4],
                                               mask=mask, raw6=np.zeros((4, 6), bool), image=False)
        reader = FakeReader()
        dataset = FakeEvalDataset([(frame, meta, snapshot)], reader)
        with _StubPointcept():
            report = evaluate.condition_report(self.model, FakeApi(), {"p": self.head_p, "v": self.head_v},
                                               dataset, None, make_protocol(quality_enabled=True),
                                               "zero_cam", torch.device("cpu"), reader=reader,
                                               scene_tokens=["scene"], scene_rows=np.array([0]))
        self.assertEqual(report["io"]["image_reads"], 0)
        self.assertEqual(report["io"]["image_encoder_calls"], 0)
        self.assertEqual(report["io"]["encoded_images"], 0)
        for variant in ("op", "ov", "opv"):
            for group in ("all", "inside", "outside", "raw6_front", "raw6_other", "raw6_outside"):
                self.assertEqual(report["variants"][variant][group]["miou_pct"],
                                 report["variants"]["o"][group]["miou_pct"])
        # 真实 reader 的 0-Cam 不读图
        reader6 = pipeline.FrontFrameReader(FakeDataset(), "root", cameras=CAMERAS, condition="zero_cam",
                                            target_hw=(100, 100), native_hw=(100, 100),
                                            image_loader=fake_loader)
        zero = reader6(0)
        self.assertEqual(reader6.image_reads, 0)
        self.assertNotIn("image", zero)
        self.assertFalse(bool(zero["image_mask"].any()))
        # 0-Cam 不依赖 hf_cache 目录
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name in ("ditr", "data", "weights"):
                (tmp / name).mkdir()
            (tmp / "config.py").write_text("x", encoding="utf-8")
            (tmp / "weight.pth").write_text("x", encoding="utf-8")
            payload = {"ditr_root": str(tmp / "ditr"), "data_root": str(tmp / "data"),
                       "config": str(tmp / "config.py"), "hf_cache": str(tmp / "missing_hf"),
                       "t0_weight": str(tmp / "weight.pth")}
            path = tmp / "paths.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            loaded = paths_module.load(path, require_hf_cache=False)
            self.assertTrue(loaded["hf_cache"].endswith("missing_hf"))
            with self.assertRaises(SystemExit):
                paths_module.load(path, require_hf_cache=True)

    def _mixed_templates(self):
        sampled, origin = 4, 4
        inverse = np.arange(origin)
        labels = [1, 2, 3, -1]             # 最后一个点是忽略标签 -1
        mask = np.array([
            [True, False, False, False, False, False],
            [True, False, False, False, False, False],
            [False, False, False, False, False, False],
            [False, False, False, False, False, False],
        ])
        raw6 = np.array([
            [True, False, False, False, False, False],       # front
            [True, False, True, True, False, False],         # front (also other)
            [False, True, False, False, True, False],        # other
            [False, False, False, False, False, False],      # outside
        ])
        visible = raw6.copy()
        templates = []
        for frame_index in range(3):
            frame, meta, snap = build_template(sampled=sampled, inverse=inverse, labels=labels,
                                               mask=mask, raw6=raw6, visible=visible, image=True)
            frame["name"] = meta["name"] = snap["name"] = f"frame{frame_index}"
            templates.append((frame, meta, snap))
        return templates

    def test_T8_outside_cone_cell_by_cell_equality(self):
        frame, meta, _ = build_template(
            sampled=4, inverse=np.arange(4), labels=[1, 2, 3, 4],
            mask=[[True, False, False, False, False, False], [True, False, False, False, False, False],
                  [False, False, False, False, False, False], [False, False, False, False, False, False]],
            raw6=[[True, False, False, False, False, False], [True, False, True, False, False, False],
                  [False, True, False, False, True, False], [False, False, False, False, False, False]],
            image=True)
        with _StubPointcept():
            output = evaluate.frame_outputs(self.model, self.api, frame, torch.device("cpu"),
                                            heads_map={"p": self.head_p, "v": self.head_v},
                                            pca_state=self.pca_state, protocol=make_protocol(),
                                            origin_meta=meta)
        baseline = output["scores"]["o"]
        outside_points = ~output["mask_any"]
        self.assertTrue(bool(outside_points.any()))
        for variant in ("op", "ov", "opv"):
            self.assertTrue(np.array_equal(output["scores"][variant][outside_points],
                                           baseline[outside_points]), f"{variant} 改了锥外点")
            self.assertTrue(np.array_equal(output["prediction"][variant][outside_points],
                                           output["prediction"]["o"][outside_points]))
        # 至少一个锥内点确实被修正（否则测试无意义）
        inside = output["mask_any"]
        self.assertTrue(bool((output["scores"]["ov"][inside] != baseline[inside]).any()))
        self.assertTrue(bool((output["scores"]["op"][inside] != baseline[inside]).any()))
        # condition_report：每个 variant 的锥外/raw6_outside 16x16 混淆矩阵与 O 逐格相等
        templates = self._mixed_templates()
        reader = FakeReader()
        dataset = FakeEvalDataset(templates, reader)
        with _StubPointcept():
            report = evaluate.condition_report(self.model, self.api, {"p": self.head_p, "v": self.head_v},
                                               dataset, self.pca_state, make_protocol(), "clean",
                                               torch.device("cpu"), reader=reader,
                                               scene_tokens=["scene_a", "scene_b"],
                                               scene_rows=np.array([0, 0, 1]))
        self.assertEqual(report["io"]["image_encoder_calls"], 3, "三个有图帧各调用一次图像编码器")
        self.assertEqual(report["io"]["image_reads"], 0, "合成 dataset 未走 reader 读图，计数保持 0")
        for variant in ("op", "ov", "opv"):
            for group in ("outside", "raw6_outside"):
                self.assertEqual(report["variants"][variant][group], report["variants"]["o"][group],
                                 f"{variant} 的 {group} 混淆矩阵未逐格等于 O")
            # 聚合的改变点数必须等于逐帧 correction_counts 之和（只统计 0<=label<16 的点）
            expected_changed = 0
            for frame_i, meta_i, _snap in templates:
                with _StubPointcept():
                    single = evaluate.frame_outputs(self.model, FakeApi(), frame_i, torch.device("cpu"),
                                                    heads_map={"p": self.head_p, "v": self.head_v},
                                                    pca_state=self.pca_state, protocol=make_protocol(),
                                                    origin_meta=meta_i)
                expected_changed += heads.correction_counts(
                    single["prediction"]["o"], single["prediction"][variant],
                    single["label"])["changed_points"]
            self.assertEqual(report["changes"][f"o_to_{variant}"]["changed_points"], expected_changed)

    def test_T10_coverage_reconciliation_and_T11_blind_zone_counts(self):
        templates = self._mixed_templates()
        reader = FakeReader()
        dataset = FakeEvalDataset(templates, reader)
        with _StubPointcept():
            report = evaluate.condition_report(self.model, self.api, {"p": self.head_p, "v": self.head_v},
                                               dataset, self.pca_state, make_protocol(), "clean",
                                               torch.device("cpu"), reader=reader,
                                               scene_tokens=["scene_a", "scene_b"],
                                               scene_rows=np.array([0, 0, 1]))
        projection = report["projection"]
        # 3 帧 × 4 点：有效标签每帧 3 个（-1 不计），共 9
        self.assertEqual(projection["labelled_points"], 9)
        self.assertEqual(projection["correctable_points"], 6)          # 每帧点0、点1 mask True 且有效
        self.assertEqual(projection["outside_points"], 3)              # 每帧点2 mask False 且有效
        self.assertEqual(projection["raw6_any_labelled_points"], 9)    # 每帧 raw6 any 于 0,1,2（均有效标签）
        self.assertEqual(projection["condition_visible_labelled_points"], 9)
        self.assertEqual(projection["depth_filtered_points"], 3)       # 每帧点2：几何可见但深度掩码剔除
        self.assertEqual(projection["raw6_to_condition_holds"], True)
        self.assertEqual(projection["reconciliation_holds"], True)
        self.assertAlmostEqual(projection["raw6_coverage_pct"], 100.0)
        self.assertAlmostEqual(projection["projection_coverage_pct"], 100.0 * 6 / 9)
        # raw6 三区互斥且与手动计数一致；front/other/outside 点数
        counts = report["raw6"]["counts"]
        self.assertEqual(counts["front"]["points"], 6)                 # 每帧点0、点1
        self.assertEqual(counts["front"]["labelled_points"], 6)
        self.assertEqual(counts["other"]["points"], 3)                 # 每帧点2（点1 因 front 可见归 front）
        self.assertEqual(counts["other"]["labelled_points"], 3)
        self.assertEqual(counts["outside"]["points"], 3)               # 每帧点3
        self.assertEqual(counts["outside"]["labelled_points"], 0)      # 点3 标签 -1，不计入标注盲区
        self.assertEqual(counts["overlap"]["points"], 6)               # 每帧点1（3 路）与点2（2 路）>=2 路
        # 每个 variant 三区支持数之和 = 全场标注点
        for variant in ("o", "op", "ov", "opv"):
            total = sum(report["variants"][variant][g]["labelled_points"]
                        for g in ("raw6_front", "raw6_other", "raw6_outside"))
            self.assertEqual(total, report["variants"][variant]["all"]["labelled_points"])

    def test_T13_determinism_bitwise(self):
        frame, meta, _ = build_template(
            sampled=4, inverse=np.arange(4), labels=[1, 2, 3, 4],
            mask=[[True, True, False, False, False, False], [True, False, False, False, False, False],
                  [False, False, False, False, False, False], [False, False, False, False, False, False]],
            raw6=[[True, True, False, False, False, False], [True, False, True, False, False, False],
                  [False, True, False, False, True, False], [False, False, False, False, False, False]],
            image=True)
        protocol = make_protocol(quality_enabled=True)
        norm = {"mean": [0.5, 0.5, 0.5], "std": [0.1, 0.1, 0.1]}
        protocol["_quality_norm"] = norm
        outputs = []
        for _ in range(2):
            api = FakeApi()
            with _StubPointcept():
                outputs.append(evaluate.frame_outputs(self.model, api, frame, torch.device("cpu"),
                                                      heads_map={"p": self.head_p, "v": self.head_v},
                                                      pca_state=self.pca_state, protocol=protocol,
                                                      origin_meta=meta))
        for key in outputs[0]["scores"]:
            self.assertTrue(np.array_equal(outputs[0]["scores"][key], outputs[1]["scores"][key]),
                            f"{key} 同输入两次前向不逐位相同")
            self.assertTrue(np.array_equal(outputs[0]["prediction"][key], outputs[1]["prediction"][key]))
        # token_at 与相机子集抽样确定
        torch.manual_seed(0)
        front = torch.randn(1, 6, 8, 2, 3)
        uv = torch.rand(5, 6, 2) * 30
        a = frozen.token_at(front, uv, torch.tensor([5]), patch=14, token_hw=(2, 3), sampling="bilinear")
        b = frozen.token_at(front, uv, torch.tensor([5]), patch=14, token_hw=(2, 3), sampling="bilinear")
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(pipeline.sample_camera_subset(7, 2, 99), pipeline.sample_camera_subset(7, 2, 99))

    def test_T16_scene_confusion_per_scene_accumulation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            samples = [{"token": "samp0", "scene_token": "scene_b"},
                       {"token": "samp1", "scene_token": "scene_a"},
                       {"token": "samp2", "scene_token": "scene_b"}]
            sample_path = tmp / "sample.json"
            sample_path.write_text(json.dumps(samples), encoding="utf-8")
            rows = [{"lidar_token": "tok0", "token": "samp0"},
                    {"lidar_token": "tok1", "token": "samp1"},
                    {"lidar_token": "tok2", "token": "samp2"}]
            mapping = evaluate.scene_mapping(rows, ["tok0", "tok1", "tok2"],
                                             evaluate.load_sample_to_scene(
                                                 {"nuscenes_samples": str(sample_path), "data_root": str(tmp)}))
            tokens, scene_rows = evaluate.scene_layout(mapping, ["tok0", "tok1", "tok2"])
            self.assertEqual(tokens, ["scene_a", "scene_b"])          # 排序稳定
            self.assertEqual(scene_rows.tolist(), [1, 0, 1])
        scene = evaluate.SceneConfusion(["scene_a", "scene_b"], ("o", "ov"))
        scene.update("o", "scene_a", np.array([0, 1, 15]), np.array([0, -1, 15]))
        scene.update("o", "scene_b", np.array([2, 2, 3, 7]), np.array([2, 3, 3, 255]))
        scene.update("ov", "scene_a", np.array([0, 1, 15]), np.array([0, -1, 15]))
        scene.update("ov", "scene_b", np.array([2, 3, 3, 7]), np.array([2, 3, 3, 255]))
        payload = scene.as_dict()
        self.assertEqual(set(payload["o"]), {"scene_a", "scene_b"})
        matrix_a = np.asarray(payload["o"]["scene_a"])
        matrix_b = np.asarray(payload["o"]["scene_b"])
        self.assertEqual(matrix_a.shape, (16, 16))
        self.assertEqual(int(matrix_a.sum()), 2, "scene_a 只有两个有效标签（-1 忽略）")
        self.assertEqual(int(matrix_b.sum()), 3, "scene_b 只有三个有效标签（255 忽略）")
        self.assertEqual(matrix_a[15, 15], 1)
        self.assertEqual(matrix_b[2, 2], 1)
        self.assertTrue(np.array_equal(matrix_a, np.asarray(payload["ov"]["scene_a"])))
        self.assertFalse(np.array_equal(matrix_b, np.asarray(payload["ov"]["scene_b"])))
        # condition_report 输出按场景矩阵，且每个 variant 各场景矩阵之和 = 全场标注点
        templates = self._mixed_templates()
        reader = FakeReader()
        dataset = FakeEvalDataset(templates, reader)
        with _StubPointcept():
            report = evaluate.condition_report(self.model, self.api, {"p": self.head_p, "v": self.head_v},
                                               dataset, self.pca_state, make_protocol(), "clean",
                                               torch.device("cpu"), reader=reader,
                                               scene_tokens=["scene_a", "scene_b"],
                                               scene_rows=np.array([0, 0, 1]))
        self.assertEqual(report["scenes"], 2)
        for variant in ("o", "op", "ov", "opv"):
            matrices = report["scene_confusion"][variant]
            self.assertEqual(set(matrices), {"scene_a", "scene_b"})
            self.assertEqual(len(matrices["scene_a"]), 16)
            self.assertEqual(len(matrices["scene_a"][0]), 16)
            total = sum(int(np.asarray(matrix).sum()) for matrix in matrices.values())
            self.assertEqual(total, report["variants"][variant]["all"]["labelled_points"])
            # 两帧在 scene_a、一帧在 scene_b
            self.assertEqual(int(np.asarray(matrices["scene_a"]).sum()), 6)
            self.assertEqual(int(np.asarray(matrices["scene_b"]).sum()), 3)

    def test_quality_g_lowers_only_v_delta_in_frame_outputs(self):
        """frame_outputs 集成：g<1 只缩放 V 的 delta，O 与 O+P 不受质量影响；g=1 与不调制相同。"""
        frame, meta, _ = build_template(
            sampled=4, inverse=np.arange(4), labels=[1, 2, 3, 4],
            mask=[[True, True, False, False, False, False], [True, False, False, False, False, False],
                  [False, False, False, False, False, False], [False, False, False, False, False, False]],
            raw6=[[True, True, False, False, False, False], [True, False, True, False, False, False],
                  [False, True, False, False, True, False], [False, False, False, False, False, False]],
            quality_stats=np.full((4, 6, 3), 0.5, np.float32), image=True)
        norm = {"mean": [0.0, 0.0, 0.0], "std": [0.1, 0.1, 0.1]}      # z=5 → q=25 → g 很小
        with _StubPointcept():
            plain = evaluate.frame_outputs(self.model, self.api, frame, torch.device("cpu"),
                                           heads_map={"p": self.head_p, "v": self.head_v},
                                           pca_state=self.pca_state,
                                           protocol=make_protocol(quality_enabled=False),
                                           origin_meta=meta)
            weighted = evaluate.frame_outputs(self.model, self.api, frame, torch.device("cpu"),
                                              heads_map={"p": self.head_p, "v": self.head_v},
                                              pca_state=self.pca_state,
                                              protocol=make_protocol(quality_enabled=True, norm=norm),
                                              origin_meta=meta)
            ones_norm = {"mean": [0.5, 0.5, 0.5], "std": [0.1, 0.1, 0.1]}   # z=0 → g=1
            g1 = evaluate.frame_outputs(self.model, self.api, frame, torch.device("cpu"),
                                        heads_map={"p": self.head_p, "v": self.head_v},
                                        pca_state=self.pca_state,
                                        protocol=make_protocol(quality_enabled=True, norm=ones_norm),
                                        origin_meta=meta)
        g = weighted["quality"]
        self.assertIsNotNone(g)
        self.assertTrue(bool((g > 0).all()), g)
        self.assertTrue(bool((g[:2] < 0.01).all()), g)
        self.assertTrue(np.allclose(g[2:], 1.0), "无合法视角的点 g 取 1")
        self.assertIsNone(plain["quality"])
        # O 与 O+P 不被图像质量影响
        self.assertTrue(np.array_equal(weighted["scores"]["o"], plain["scores"]["o"]))
        self.assertTrue(np.array_equal(weighted["scores"]["op"], plain["scores"]["op"]))
        # V 的修正量被 g 缩小：weighted ov 更接近 O
        baseline = plain["scores"]["o"]
        inside = np.asarray([True, True, False, False])
        delta_plain = np.abs(plain["scores"]["ov"] - baseline)[inside]
        delta_weighted = np.abs(weighted["scores"]["ov"] - baseline)[inside]
        self.assertTrue(bool((delta_plain > 0).any()))
        self.assertTrue(bool((delta_weighted <= delta_plain + 1e-6).all()))
        self.assertTrue(bool((delta_weighted < delta_plain).any()))
        # g=1：与关闭质量调制逐位相同
        self.assertTrue(np.allclose(g1["quality"], np.ones(4), atol=1e-6))
        for key in ("o", "op", "ov", "opv"):
            self.assertTrue(np.allclose(g1["scores"][key], plain["scores"][key], atol=1e-6),
                            f"g=1 消融的 {key} 应与不调制一致")


class QualityAndLabelsTests(unittest.TestCase):
    def test_T9_camera_subset_monotonic(self):
        reader = pipeline.FrontFrameReader(FakeDataset(), "root", cameras=CAMERAS, condition="clean",
                                           target_hw=(100, 100), native_hw=(100, 100),
                                           image_loader=fake_loader)
        transform = pipeline.LabFrontMask(views=None, target_hw=(100, 100))
        previous = None
        for drop in range(6):
            keep = CAMERAS[:6 - drop]
            reader.set_condition("clean", keep_names=keep)
            frame = reader(0)
            # 合成 target=native，image_coord 已是目标分辨率；直接跑逐视角深度掩码
            frame["image"] = np.zeros((6, 100, 100, 3), np.uint8)
            result = transform(frame)
            mask_any = result["lab_project_mask"].any(-1)
            if previous is not None:
                self.assertFalse(bool((mask_any & ~previous).any()),
                                 "关掉相机后任一点的 mask_any 不得从 False 变 True")
            previous = mask_any
            # raw6 与条件无关
            self.assertTrue(np.array_equal(frame["raw6_mask"], reader(0)["raw6_mask"]))

    def test_T12_paired_initialization_and_paired_camera_subsets(self):
        seed = train.PROTOCOL["seed"]
        cfg = load_config()
        g1 = load_config("correction_50ep_g1.json")
        self.assertEqual(cfg["seed"], g1["seed"])
        self.assertEqual(cfg["head_architecture"], g1["head_architecture"])
        p_head = nonzero_head(seed, scale=0.0)
        v_head = nonzero_head(seed, scale=0.0)
        with torch.no_grad():
            p_head.first.weight.zero_(); p_head.first.bias.zero_()
            v_head.first.weight.zero_(); v_head.first.bias.zero_()
        token_state = torch.get_rng_state()
        torch.manual_seed(seed)
        head_one = heads.build_head()
        torch.set_rng_state(token_state)
        token_state = torch.get_rng_state()
        torch.manual_seed(seed)
        head_two = heads.build_head()
        torch.set_rng_state(token_state)
        self.assertEqual(heads.state_fingerprint(head_one), heads.state_fingerprint(head_two))
        token_state = torch.get_rng_state()
        torch.manual_seed(seed + 1)
        head_other = heads.build_head()
        torch.set_rng_state(token_state)
        self.assertNotEqual(heads.state_fingerprint(head_one), heads.state_fingerprint(head_other))
        # P/V 相机子集同源确定性：同 seed/epoch/index 一致，且 1..6 路都能抽到
        p_sets = [pipeline.sample_camera_subset(seed, 5, i, CAMERAS) for i in range(128)]
        v_sets = [pipeline.sample_camera_subset(seed, 5, i, CAMERAS) for i in range(128)]
        self.assertEqual(p_sets, v_sets)
        self.assertEqual({len(item) for item in p_sets}, set(range(1, 7)))
        self.assertTrue(all(set(item) <= set(CAMERAS) for item in p_sets))
        # P/V 头输入维度 128，无 valid_count
        self.assertEqual(heads.CorrectionHead().first.in_features, 128)
        self.assertEqual(heads.head_parameters(head_one), 9296)

    def test_T14_label_filtering_and_empty_valid_batch(self):
        labels = np.asarray([0, 15, 16, 255, -1, 7, 16])
        mask = np.ones((7, 6), bool)
        selected = train.select_training_points(torch.from_numpy(mask), torch.from_numpy(labels))
        self.assertEqual(selected.tolist(), [True, True, False, False, False, True, False],
                         "训练只使用 0<=label<16")
        empty_labels = np.asarray([-1, -1, 16, 255])
        empty_mask = np.ones((4, 6), bool)
        self.assertFalse(bool(train.select_training_points(torch.from_numpy(empty_mask),
                                                           torch.from_numpy(empty_labels)).any()),
                         "全为忽略标签的批次必须判为空有效点批次")
        empty_mask2 = np.zeros((4, 6), bool)
        self.assertFalse(bool(train.select_training_points(torch.from_numpy(empty_mask2),
                                                           torch.from_numpy(np.asarray([1, 2, 3, 4]))).any()),
                         "全空掩码的批次必须判为空")
        stats = heads.mask_statistics(mask, labels)
        self.assertEqual(stats["correctable_points"], 3)               # 0,15,7
        self.assertEqual(stats["outside_points"], 0)
        counts = heads.correction_counts(np.asarray([0, 15, 16, 255, -1, 7, 16]),
                                         np.asarray([1, 15, 16, 255, -1, 7, 16]), labels)
        self.assertEqual(counts["changed_points"], 1, "忽略标签不得计入改对/改错")
        self.assertEqual(counts["baseline_wrong_points"], 0)
        # 空批跳过：train_batch 在 select 为空时提前 return，早于 optimizer/backward/scheduler 调用。
        source = (EXP / "train.py").read_text(encoding="utf-8")
        body = source[source.index("def train_batch"):source.index("def save_checkpoint")]
        early = body.index("if not bool(select.any())")
        self.assertLess(early, body.index("optimizer.zero_grad"))
        self.assertLess(early, body.index("apply_optimizer_step"))
        self.assertLess(early, body.index("scheduler.step") if "scheduler.step" in body
                        else body.index("apply_optimizer_step"))

    def test_T15_quality_g1_ablation_and_after_delta(self):
        main = load_config()
        g1 = load_config("correction_50ep_g1.json")
        self.assertTrue(main["quality"]["enabled"])
        self.assertEqual(g1["quality"]["mode"], "g1")
        self.assertFalse(g1["quality"]["enabled"])
        self.assertIsNone(g1["quality"]["norm_file"])
        self.assertEqual(g1["quality"]["stats"], list(quality.STATS))
        self.assertEqual(train.check_protocol(main)["epochs"], 50)
        self.assertEqual(train.check_protocol(g1)["epochs"], 50)
        # 局部统计只取该点自己的窗口
        image = np.zeros((32, 32, 3), np.uint8)
        image[:] = 90
        image[8:18, 8:18] = 250
        uv = np.array([[12.0, 12.0], [28.0, 28.0]], np.float32)
        stats = quality.local_stats(image, uv, window=5)
        self.assertGreater(stats[0, 1], stats[1, 1])
        self.assertGreater(stats[0, 0], stats[1, 0])
        # 改动其它点（即使在同一局部窗/同体素）不影响本点质量统计
        changed_other = np.array([[12.0, 12.0], [12.0, 13.0]], np.float32)
        self.assertTrue(np.allclose(stats[0], quality.local_stats(image, changed_other, window=5)[0]))
        # 归一化参数只从训练集拟合；load 拒绝非 train 文件
        rng = np.random.default_rng(0)
        sample = rng.normal(size=(128, 3)).astype(np.float32)
        fitted = quality.fit(sample)
        stream = quality.fit_moments(sample.astype(np.float64).sum(0),
                                     (sample.astype(np.float64) ** 2).sum(0), len(sample))
        self.assertTrue(np.allclose(fitted["mean"], stream["mean"]))
        self.assertTrue(np.allclose(fitted["std"], stream["std"]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "quality_norm.json"
            quality.save(path, fitted, provenance={"split": "train"})
            loaded = quality.load(path)
            self.assertEqual(loaded["fit_split"], "train")
            self.assertEqual(len(loaded["mean"]), 3)
            bad = json.loads(path.read_text(encoding="utf-8"))
            bad["fit_split"] = "val"
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(SystemExit):
                quality.load(path)
        # g=1：关闭质量时系数恒为 1，V 与不调制逐位相同
        mask = np.array([[True, True, False], [True, False, False]], bool)
        stats3 = np.ones((2, 3, 3), np.float32)
        ones = quality.coefficients(stats3, mask, norm=None, enabled=False)
        self.assertTrue(torch.equal(ones, torch.ones(2)))
        self.assertTrue(torch.equal(ones, torch.ones(2, dtype=torch.float32)))
        norm = {"mean": [0.5, 0.5, 0.5], "std": [0.1, 0.1, 0.1]}
        g = quality.coefficients(stats3, mask, norm, enabled=True)
        self.assertTrue(bool(((g > 0) & (g <= 1)).all()))
        with self.assertRaises(ValueError):
            quality.coefficients(stats3, mask, None, enabled=True)
        # head 输出 delta 之后调制：scores == z + g*delta；delta 本身不受 g 影响
        torch.manual_seed(15)
        head = nonzero_head(15)
        z = torch.randn(13, 16)
        h = torch.randn(13, 64)
        ctx = torch.randn(13, 64)
        repair = torch.zeros(13, dtype=torch.bool)
        repair[2:9] = True
        raw = head(h[repair], ctx[repair])
        expected = z.clone()
        g_point = torch.linspace(0.2, 0.9, 13)
        expected.index_add_(0, repair.nonzero(as_tuple=True)[0],
                            (raw * g_point[repair].unsqueeze(-1)).to(z.dtype))
        weighted, delta, _ = heads.corrected_scores(z, head, h, ctx, repair, quality=g_point)
        self.assertTrue(torch.equal(weighted, expected))
        self.assertTrue(torch.equal(delta, raw), "质量系数只能乘在 head 输出的 delta 之后")
        plain, _, _ = heads.corrected_scores(z, head, h, ctx, repair, quality=None)
        g1_scores, _, _ = heads.corrected_scores(z, head, h, ctx, repair, quality=torch.ones(13))
        self.assertTrue(torch.equal(g1_scores, plain), "g=1 消融必须与不调制逐位相同")


class FrozenAndCheckpointTests(unittest.TestCase):
    def test_raw6_canonical_order_keep_names_and_zero_cam_reads(self):
        """raw6 列序固定为 CAMERA_ORDER（与 info 插入顺序无关）；keep_names 只改有效掩码与读图数。"""
        from pointcloud_lab.proposal_data import camera_geometry

        dataset = FakeDataset(reverse=True)                 # info cams 故意逆序插入
        reader = pipeline.FrontFrameReader(dataset, "root", cameras=CAMERAS, condition="clean",
                                           target_hw=(100, 100), native_hw=(100, 100),
                                           image_loader=fake_loader)
        frame = reader(0)
        dataset.with_images = False
        raw = dataset.get_data(0)
        dataset.with_images = True
        cams = dataset.data_list[0]["cams"]
        expected = camera_geometry(raw["coord"].astype(np.float64),
                                   {name: cams[name] for name in CAMERAS}, (100, 100), "clean")
        self.assertTrue(np.allclose(frame["raw6_uv"], expected["image_coord"]))
        self.assertTrue(np.array_equal(frame["raw6_mask"], expected["image_mask"]))
        self.assertTrue(np.allclose(frame["raw6_depth"], expected["lab_depth"]))
        # clean 图像路径的六列投影与经规范列序重排后的 raw6 完全一致
        self.assertTrue(np.allclose(frame["image_coord"], frame["raw6_uv"]))
        self.assertTrue(np.array_equal(frame["image_mask"], frame["raw6_mask"]))
        # 单相机条件：只读 1 张图、仅该规范列有效、raw6 保持条件无关
        reader.image_reads = 0
        reader.set_condition("only_back")
        single = reader(0)
        self.assertEqual(reader.image_reads, 1)
        self.assertTrue(np.array_equal(single["raw6_mask"], frame["raw6_mask"]))
        self.assertEqual(single["image_mask"].sum(0).tolist(), [0, 0, 0, 4, 0, 0])
        self.assertTrue(np.allclose(single["image_coord"][:, 3], frame["raw6_uv"][:, 3]))
        # zero_cam：0 次读图、无 image、mask 全 False、仍生成 raw6
        reader.image_reads = 0
        reader.set_condition("zero_cam")
        zero = reader(0)
        self.assertEqual(reader.image_reads, 0)
        self.assertNotIn("image", zero)
        self.assertFalse(bool(zero["image_mask"].any()))
        self.assertTrue(np.array_equal(zero["raw6_mask"], frame["raw6_mask"]))
        # exposure 口径：过曝抬亮并饱和，与 clean 图像不同
        image = np.full((6, 32, 32, 3), 100, np.uint8)
        exposed = pipeline.corrupt_cameras(image, "exposure")
        self.assertEqual(int(exposed.min()), 255)
        self.assertEqual(int(pipeline.corrupt_cameras(image, "clean").min()), 100)

    def test_fp32_student_dino_and_amp_only_head(self):
        """frozen student / DINO 显式 fp32；AMP 只包住修正头（源码级接线检查 + ensure_fp32 行为）。"""
        class DummyStudent(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Module()
                self.backbone.img_enc = nn.Module()
                self.seg_head = nn.Linear(3, 2)

        model = DummyStudent().double()
        frozen.ensure_fp32(model)
        self.assertTrue(all(parameter.dtype == torch.float32 for parameter in model.parameters()))
        frozen.freeze(model)
        self.assertFalse(model.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
        source = (EXP / "train.py").read_text(encoding="utf-8")
        body = source[source.index("def train_batch"):source.index("def save_checkpoint")]
        # 冻结学生前向与 DINO 特征提取都在 autocast disabled 块里
        self.assertIn('with torch.no_grad(), torch.autocast("cuda", enabled=False):\n            output = student(batch)', body)
        self.assertIn('image = frozen.image_batch(batch["image"], views=views).float()', body)
        self.assertIn('front, patch = frozen.front_tokens(student, api, {"image": image}', body)
        # AM 只放在 corrected_scores（CorrectionHead）周围，且质量系数在 head 的 delta 之后传入
        amp_block = body[body.index('with torch.autocast("cuda", enabled=amp):'):]
        amp_block = amp_block[:amp_block.index("check_finite_loss")]
        self.assertIn("corrected_scores", amp_block)
        self.assertNotIn("student(", amp_block)
        self.assertNotIn("front_tokens", amp_block)
        self.assertNotIn("aux_p", amp_block)
        self.assertNotIn("aux_v", amp_block)
        self.assertIn("quality=quality_g if head_kind", amp_block)
        # 冻结学生冻结后仍是 fp32
        self.assertIn("ensure_fp32(model)", (EXP / "frozen.py").read_text(encoding="utf-8"))

    def test_paired_dataset_same_random_stream_for_p_and_v(self):
        """P/V 两个 run 用相同 seed/epoch/index 时，点增强/图像变换的随机流逐位一致。"""
        class RngDataset:
            def __len__(self):
                return 3

            def __index__(self):
                raise NotImplementedError

            def __getitem__(self, index):
                return {"index": index, "draw": float(np.random.rand()), "torch": torch.rand(1).item(),
                        "py": float(__import__("random").random())}

        epoch = types.SimpleNamespace(value=4)
        first = pipeline.PairedDataset(RngDataset(), epoch, train.PROTOCOL["seed"])
        second = pipeline.PairedDataset(RngDataset(), epoch, train.PROTOCOL["seed"])
        for index in range(3):
            self.assertEqual(first[index], second[index])
        # 换 epoch/index 随机流改变
        self.assertNotEqual(first[0]["draw"], first[1]["draw"])
        other_epoch = types.SimpleNamespace(value=5)
        self.assertNotEqual(first[0]["draw"], pipeline.PairedDataset(RngDataset(), other_epoch,
                                                                     train.PROTOCOL["seed"])[0]["draw"])

    def test_multilayer_dino_layers_12_18_24_and_fp32(self):
        """front_tokens 支持第 12/18/24 层：同一次前向、hook 去特殊 token+vit.norm、通道拼接。"""
        token_dims, token_hw, prefix = 4, (2, 3), 1

        class Block(nn.Module):
            def __init__(self, marker):
                super().__init__()
                self.marker = float(marker)

            def forward(self, tokens):
                return tokens + self.marker

        blocks = nn.ModuleList([Block(i + 1) for i in range(24)])

        class Norm(nn.Module):
            def forward(self, tokens):
                return tokens * 1.0

        class RealishEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.vit = types.SimpleNamespace(num_prefix_tokens=prefix, blocks=blocks, norm=Norm())

            def forward(self, images):
                batch = images.shape[0]
                tokens = torch.zeros(batch, prefix + token_hw[0] * token_hw[1], token_dims)
                for block in self.vit.blocks:
                    tokens = block(tokens)
                return tokens, tokens[:, 0]

        encoder = RealishEncoder()
        model = types.SimpleNamespace(backbone=types.SimpleNamespace(img_enc=encoder))
        calls = {"n": 0}

        class Api:
            def get_image_feat(self, enc, data):
                calls["n"] += 1
                image = data["image"]
                batch, views = image.shape[0], image.shape[1]
                tokens, cls = enc(image.reshape(batch * views, *image.shape[2:]))
                spatial = tokens[:, prefix:].reshape(batch * views, token_hw[0], token_hw[1], token_dims)
                maps = spatial.permute(0, 3, 1, 2).reshape(batch, views, token_dims, *token_hw).float()
                return maps, cls, 14

        image = torch.zeros(1, 2, 3, 28, 42)            # [B=1,V=2,3,H,W]
        stats = {}
        features, patch = frozen.front_tokens(model, Api(), {"image": image}, token_hw=token_hw,
                                               token_dims=token_dims, layers=(12, 18, 24), stats=stats)
        self.assertEqual(patch, 14)
        self.assertEqual(tuple(features.shape), (1, 2, token_dims * 3, *token_hw))
        self.assertEqual(stats["image_encoder_calls"], 1, "三层必须来自同一次编码器前向")
        self.assertEqual(stats["encoded_images"], 2)
        # 第 12 块累加 1..12=78，第 18 块 171，第 24 块 300；特殊 token 不参与空间特征
        self.assertTrue(torch.allclose(features[:, :, :token_dims], torch.full_like(features[:, :, :token_dims], 78.0)))
        self.assertTrue(torch.allclose(features[:, :, token_dims:2 * token_dims],
                                       torch.full_like(features[:, :, token_dims:2 * token_dims], 171.0)))
        self.assertTrue(torch.allclose(features[:, :, 2 * token_dims:],
                                       torch.full_like(features[:, :, 2 * token_dims:], 300.0)))
        self.assertTrue(features.dtype == torch.float32)
        # 仅末层 / 仅中间层也支持；非法层报错
        last, _ = frozen.front_tokens(model, Api(), {"image": image}, token_hw=token_hw,
                                      token_dims=token_dims, layers=(24,))
        self.assertEqual(tuple(last.shape), (1, 2, token_dims, *token_hw))
        mid, _ = frozen.front_tokens(model, Api(), {"image": image}, token_hw=token_hw,
                                     token_dims=token_dims, layers=(12,))
        self.assertTrue(torch.allclose(mid, torch.full_like(mid, 78.0)))
        with self.assertRaises(ValueError):
            frozen.front_tokens(model, Api(), {"image": image}, token_hw=token_hw,
                                token_dims=token_dims, layers=(6,))
        with self.assertRaises(ValueError):
            frozen.front_tokens(model, Api(), {"image": image}, token_hw=token_hw,
                                token_dims=token_dims, layers=(12, 12))

    def test_checkpoint_best_last_resume_all_kept(self):
        cfg = load_config()
        head = nonzero_head(31)
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
        scaler = None
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            best_path, last_path, resume_path = (tmp / "model_best.pth", tmp / "model_last.pth",
                                                 tmp / "model_resume.pth")
            validation = {"miou_pct": 12.5}
            checkpoint.save_best(best_path, head, treatment="t0-p", protocol=cfg, epoch=2,
                                 validation=validation)
            checkpoint.save_last(last_path, head, treatment="t0-p", protocol=cfg, epoch=5,
                                 validation={"miou_pct": 11.0})
            checkpoint.save_training_checkpoint(resume_path, head, optimizer, scheduler, scaler,
                                                treatment="t0-p", protocol=cfg, epoch=5, next_batch=0,
                                                attempts=9, updates=8, best={"epoch": 2})
            self.assertTrue(best_path.is_file() and last_path.is_file() and resume_path.is_file())
            best_meta = checkpoint.load_best_metadata(best_path)
            last_meta = checkpoint.load_best_metadata(last_path)
            self.assertEqual((best_meta["epoch"], last_meta["epoch"]), (2, 5))
            loaded = checkpoint.load_best(best_path, expected_treatment="t0-p")
            self.assertEqual(loaded["epoch"], 2)
            # 模拟正常结束后不删除 resume；恢复时 best 仍取更优的较早轮
            restored = checkpoint.restore_training_checkpoint(
                resume_path, heads.build_head(), optimizer, scheduler, scaler,
                treatment="t0-p", protocol=cfg)
            self.assertEqual(restored[0], 5)
            self.assertEqual(restored[4]["epoch"], 2)
        # 源码层面：正常结束不再 unlink resume，并保存 last
        source = (EXP / "train.py").read_text(encoding="utf-8")
        self.assertNotIn("resume_path.unlink", source)
        self.assertIn("checkpoint.save_last", source)
        self.assertIn("last_checkpoint", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
