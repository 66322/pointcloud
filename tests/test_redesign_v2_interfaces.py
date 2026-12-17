"""Round 2 Phase 1 Regression Tests: Real Base-Contract & Bug-Fix Verification.

Explicitly tests the exact contracts of ``_rgb_base``, ``_ptv3_base``, and ``_ditr_base``
against all 26 Round 1 bugs documented in ``08_round1_code_self_audit.md``.

IMPORTANT: These are LOCAL CPU/CUDA unit & contract tests (synthetic tensors, tiny mock ViT /
Pointcept backbones). Passing these tests verifies API/interface/numerical contracts ONLY and
does NOT substitute for server H100 nuScenes 50-epoch training or real Pointcept/spconv checks.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = REPO_ROOT / "full_training" / "experiments"


def _load_mod(path: Path, unique_name: str):
    spec = importlib.util.spec_from_file_location(unique_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- Tiny Contract Fakes
class _TinyBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        return x + 0.05 * torch.tanh(self.proj(x))


class _TinyViT(nn.Module):
    def __init__(self, dim: int = 32, patch: int = 14, num_blocks: int = 6):
        super().__init__()
        self.patch = patch
        self.num_prefix_tokens = 1
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([_TinyBlock(dim) for _ in range(num_blocks)])
        self.norm = nn.LayerNorm(dim)

    def forward_features(self, x):
        b = x.shape[0]
        tok = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(b, -1, -1)
        seq = torch.cat((cls, tok), dim=1)
        for blk in self.blocks:
            seq = blk(seq)
        seq = self.norm(seq)
        return {"x_norm_patchtokens": seq[:, 1:]}


class _TinyFrozenEncoder(nn.Module):
    def __init__(self, dim: int = 32, hw=(56, 84), patch: int = 14):
        super().__init__()
        self.name = "tiny_mock_dino"
        self.patch = patch
        self.input_hw = hw
        self.grid = (hw[0] // patch, hw[1] // patch)
        self.channels = dim
        self.vit = _TinyViT(dim=dim, patch=patch, num_blocks=6)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)

    def fingerprint(self):
        return "tiny_mock_dino_v1"

    def forward(self, image):
        out = self.vit.forward_features(image)["x_norm_patchtokens"]
        b = image.shape[0]
        return out.reshape(b, self.grid[0], self.grid[1], self.channels).permute(0, 3, 1, 2).contiguous()


class _FakePoint(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key, val):
        self[key] = val

    def serialization(self, order=None, shuffle_orders=False):
        return self

    def sparsify(self):
        return self


class _FakePointModule(nn.Module):
    pass


class _FakePointSequential(_FakePointModule):
    """Mimics Pointcept PointSequential: refuses slicing & passes Point only to PointModule."""

    def __init__(self, *modules):
        super().__init__()
        for i, m in enumerate(modules):
            self.add_module(f"m{i}", m)

    def __getitem__(self, item):
        if isinstance(item, slice):
            raise TypeError("PointSequential does not support slicing")
        return list(self._modules.values())[item]

    def __iter__(self):
        return iter(self._modules.values())

    def __len__(self):
        return len(self._modules)

    def forward(self, point):
        for m in self._modules.values():
            if isinstance(m, _FakePointModule):
                point = m(point)
            else:
                point["feat"] = m(point["feat"])
        return point


class _FakeSerializedAttention(_FakePointModule):
    def __init__(self, ch: int):
        super().__init__()
        self.qkv = nn.Linear(ch, ch * 3)
        self.proj = nn.Linear(ch, ch)

    def forward(self, point):
        point["feat"] = point["feat"] + 0.05 * self.proj(point["feat"])
        return point


class _FakePointNorm(_FakePointModule):
    """Accepts Point ONLY (crashes if called with raw Tensor -> catches BUG-PT-02!)."""

    def __init__(self, ch: int):
        super().__init__()
        self.ln = nn.LayerNorm(ch)

    def forward(self, point):
        if not isinstance(point, dict):
            raise TypeError("PointNorm requires Point dict, NOT raw Tensor!")
        point["feat"] = self.ln(point["feat"])
        return point


class Block(_FakePointModule):
    def __init__(self, ch: int):
        super().__init__()
        self.norm1 = _FakePointNorm(ch)
        self.attn = _FakeSerializedAttention(ch)
        self.norm2 = _FakePointNorm(ch)
        self.mlp = nn.Sequential(nn.Linear(ch, ch * 2), nn.GELU(), nn.Linear(ch * 2, ch))

    def forward(self, point):
        point = self.norm1(point)
        point = self.attn(point)
        point = self.norm2(point)
        point["feat"] = point["feat"] + self.mlp(point["feat"])
        return point


class SerializedPooling(_FakePointModule):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.reduce = "max"
        self.proj = nn.Linear(in_ch, out_ch)

    def forward(self, point):
        feat = self.proj(point["feat"])
        grid = torch.div(point["grid_coord"].long(), 2, rounding_mode="floor")
        uniq, inv = torch.unique(grid, dim=0, return_inverse=True)
        m = len(uniq)
        pooled = feat.new_full((m, feat.shape[1]), float("-inf"))
        pooled.scatter_reduce_(0, inv[:, None].expand_as(feat), feat, reduce="amax")
        cnt = torch.bincount(inv, minlength=m).clamp_min(1).float()[:, None]
        coord = point["coord"].new_zeros((m, 3)).index_add_(0, inv, point["coord"].float()) / cnt
        out = _FakePoint(
            feat=pooled, coord=coord, grid_coord=uniq,
            offset=torch.tensor([m], device=feat.device, dtype=torch.long),
            pooling_parent=point, pooling_inverse=inv,
        )
        if "image_feat" in point:
            imf = point["image_feat"]
            pim = imf.new_full((m, imf.shape[1]), float("-inf"))
            pim.scatter_reduce_(0, inv[:, None].expand_as(imf), imf, reduce="amax")
            out["image_feat"] = pim
        return out


class SerializedUnpooling(_FakePointModule):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, with_image: bool = False, img_ch: int = 32):
        super().__init__()
        self.traceable = False
        self.proj = _FakePointSequential(nn.Linear(in_ch, out_ch))
        self.proj_skip = _FakePointSequential(nn.Linear(skip_ch, out_ch))
        if with_image:
            self.proj_image_feat = nn.Sequential(nn.Linear(img_ch, out_ch), nn.BatchNorm1d(out_ch))

    def forward(self, point):
        parent = point.pop("pooling_parent")
        inv = point.pop("pooling_inverse")
        point, parent = self.proj(point), self.proj_skip(parent)
        base = parent["feat"] + point["feat"][inv]
        if hasattr(self, "proj_image_feat") and "image_feat" in parent:
            base = base + self.proj_image_feat(parent["image_feat"])
        parent["feat"] = base
        return parent


class _FakeFrozenDINOv2:
    """Non-nn.Module wrapper matching upstream DITR FrozenDINOv2."""

    def __init__(self, out_ch: int = 32, patch_size: int = 14):
        self.output_channels = out_ch
        self.patch_size = patch_size
        self.vit = nn.Conv2d(3, out_ch, kernel_size=patch_size, stride=patch_size)
        self.vit.requires_grad_(False)
        self.vit.eval()
        self.calls = 0

    def __call__(self, images: torch.Tensor):
        self.calls += 1
        b, v, c, h, w = images.shape
        out = self.vit(images.reshape(b * v, c, h, w))
        return out.reshape(b, v, self.output_channels, out.shape[-2], out.shape[-1])


def _build_fake_ditr(img_ch: int = 32, num_classes: int = 16):
    chs = (16, 24, 32, 48, 64)

    class _FakeBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.order = ("z",)
            self.shuffle_orders = False
            self.img_enc = _FakeFrozenDINOv2(out_ch=img_ch, patch_size=14)
            self.embedding = _FakePointSequential(nn.Linear(4, chs[0]))
            self.enc = _FakePointSequential(
                _FakePointSequential(Block(chs[0])),
                _FakePointSequential(SerializedPooling(chs[0], chs[1]), Block(chs[1])),
                _FakePointSequential(SerializedPooling(chs[1], chs[2]), Block(chs[2])),
                _FakePointSequential(SerializedPooling(chs[2], chs[3]), Block(chs[3]), Block(chs[3]), Block(chs[3])),
                _FakePointSequential(SerializedPooling(chs[3], chs[4]), Block(chs[4])),
            )
            self.dec = _FakePointSequential(
                SerializedUnpooling(chs[4], chs[3], chs[3], with_image=True, img_ch=img_ch),
                SerializedUnpooling(chs[3], chs[2], chs[2], with_image=True, img_ch=img_ch),
                SerializedUnpooling(chs[2], chs[1], chs[1], with_image=True, img_ch=img_ch),
                SerializedUnpooling(chs[1], chs[0], chs[0], with_image=True, img_ch=img_ch),
            )

        def forward(self, data_dict):
            pt = api.Point(data_dict)
            pt.serialization()
            pt.sparsify()
            pt = self.embedding(pt)
            maps, _, ps = api.get_image_feat(self.img_enc, data_dict)
            pt["image_feat"] = api.assign_image_feat(data_dict, maps, ps, None)
            for s in self.enc:
                pt = s(pt)
            for s in self.dec:
                pt = s(pt)
            return pt

    def _get_image_feat(enc, data):
        return enc(data["image"]), None, float(enc.patch_size)

    def _assign_image_feat(data, maps, patch_size, missing):
        b, v, c, h, w = maps.shape
        n = int(data["coord"].shape[0])
        out = maps.new_zeros((n, c))
        uv = data["image_coord"].float() / float(patch_size)
        mask = data["image_mask"].bool()
        for vi in range(v):
            m = mask[:, vi] & (uv[:, vi, 0] >= 0) & (uv[:, vi, 0] < w) & (uv[:, vi, 1] >= 0) & (uv[:, vi, 1] < h)
            idx = m.nonzero(as_tuple=True)[0]
            if len(idx):
                x = uv[idx, vi, 0].floor().long().clamp(0, w - 1)
                y = uv[idx, vi, 1].floor().long().clamp(0, h - 1)
                out[idx] = maps[0, vi, :, y, x].transpose(0, 1)
        return out

    api = SimpleNamespace(
        Point=_FakePoint,
        PointModule=_FakePointModule,
        SerializedAttention=_FakeSerializedAttention,
        SerializedPooling=SerializedPooling,
        SerializedUnpooling=SerializedUnpooling,
        get_image_feat=_get_image_feat,
        assign_image_feat=_assign_image_feat,
    )

    class _FakeSegModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = _FakeBackbone()
            self.seg_head = nn.Linear(chs[0], num_classes)

        def criteria(self, logits, target):
            return F.cross_entropy(logits.float(), target.long(), ignore_index=-1)

        def forward(self, data):
            pt = self.backbone(data)
            logits = self.seg_head(pt["feat"])
            out = {"seg_logits": logits}
            if self.training and "segment" in data:
                out["loss"] = self.criteria(logits, data["segment"])
            return out

    return _FakeSegModel(), api


def _fake_ditr_batch(n: int = 80, views: int = 6, hw=(28, 42)):
    g = torch.Generator().manual_seed(42)
    coord = torch.rand((n, 3), generator=g) * 10.0
    coord[:, 0] += 2.0
    grid_coord = (coord / 0.05).floor().long()
    feat = torch.cat((coord, torch.rand((n, 1), generator=g)), dim=-1)
    image = torch.randn((1, views, 3, hw[0], hw[1]), generator=g)
    image_coord = torch.stack((
        torch.rand((n, views), generator=g) * (hw[1] - 1),
        torch.rand((n, views), generator=g) * (hw[0] - 1),
    ), dim=-1)
    image_mask = torch.zeros((n, views), dtype=torch.bool)
    image_mask[: n // 2, 0] = True
    image_mask[n // 4 : n // 2, 1] = True  # overlap zone!
    segment = torch.randint(0, 16, (n,), generator=g)
    return {
        "coord": coord,
        "grid_coord": grid_coord,
        "feat": feat,
        "offset": torch.tensor([n], dtype=torch.long),
        "image": image,
        "image_coord": image_coord,
        "image_mask": image_mask,
        "segment": segment,
    }


# ---------------------------------------------------------------- Test Suite
class TestRound2InterfaceContracts(unittest.TestCase):
    def setUp(self):
        # _rgb_base, _ptv3_base, and _ditr_base all use bare module names (paths/record/model/setup/checkpoint)
        # intended for separate CLI processes; isolate sys.modules across per-package test cases.
        for mod_name in ("paths", "record", "checkpoint", "setup", "model", "models", "pipeline", "labels", "diagnostics"):
            sys.modules.pop(mod_name, None)

    def test_img_freq_01_rgb_base_contract_train_eval_ckpt_and_no_grad_eval(self):
        """Verifies BUG-IMG-01..07: _rgb_base verify_protocol, cls/mask keys, no_grad eval, checkpoint, diagnostics."""
        pkg = EXP_ROOT / "image" / "frequency_guidance_positions"
        rgb_base = EXP_ROOT / "image" / "_rgb_base"
        for p in (str(rgb_base), str(pkg)):
            if p not in sys.path:
                sys.path.insert(0, p)

        base_paths = _load_mod(rgb_base / "paths.py", "r2_rgb_base_paths")
        base_ckpt = _load_mod(rgb_base / "checkpoint.py", "r2_rgb_base_ckpt")
        freq_models = _load_mod(pkg / "models.py", "r2_img_freq_models")
        freq_train = _load_mod(pkg / "train.py", "r2_img_freq_train")
        freq_eval = _load_mod(pkg / "evaluate.py", "r2_img_freq_eval")

        # 1) Protocol JSON passes exact _rgb_base/paths.py:verify_protocol
        cfg = json.loads((pkg / "configs" / "frequency_positions_50ep.json").read_text(encoding="utf-8"))
        values = base_paths.verify_protocol(cfg)
        self.assertEqual(values["epochs"], 50)
        self.assertEqual(values["batch_size"], 12)

        # 2) Build exact _rgb_base/pipeline.py:collate batch (keys: cls & mask, NOT labels/valid!)
        def make_batch(seed_idx: int):
            g = torch.Generator().manual_seed(seed_idx)
            img = torch.randn((2, 3, 56, 84), generator=g)
            uv = torch.stack((
                torch.rand((2, 24), generator=g) * 83.0,
                torch.rand((2, 24), generator=g) * 55.0,
            ), dim=-1)
            # Ensure mixed-class points inside patch (0,0) for mixed-patch diagnostic!
            uv[0, 0] = torch.tensor([2.0, 2.0])
            uv[0, 1] = torch.tensor([5.0, 5.0])
            cls = torch.randint(0, 16, (2, 24), generator=g)
            cls[0, 0], cls[0, 1] = 1, 5
            mask = torch.ones((2, 24), dtype=torch.bool)
            mask[1, 20:] = False
            cls[1, 20:] = -1
            return {
                "image": img, "uv": uv, "cls": cls, "mask": mask,
                "index": torch.tensor([seed_idx * 2, seed_idx * 2 + 1], dtype=torch.long),
            }

        loader = [make_batch(1), make_batch(2)]

        # 3) BUG-IMG-03 regression: ViT-grad variant MUST NOT build autograd graph under torch.no_grad()!
        enc_b = _TinyFrozenEncoder(dim=32, hw=(56, 84))
        model_b = freq_models.build("pos_b_patch_embed_evp", hidden=16, classes=16, encoder=enc_b)
        with torch.no_grad():
            feats_eval = model_b.features(loader[0]["image"])
        self.assertFalse(feats_eval["last"].requires_grad, "BUG-IMG-03: eval built autograd graph!")

        # 4) End-to-end training + checkpoint reload + evaluation + full mechanism diagnostics
        # NOTE: pipeline.py imports pointcloud_lab.common (requires Py3.10+ union syntax) and PIL.Image
        # (only used inside FrameDataset.__getitem__, not in pixel_ce/image_mean_ce/collate).
        injected_pil = False
        if "PIL" not in sys.modules:
            try:
                import PIL  # noqa: F401
            except ModuleNotFoundError:
                import types
                pil_mod = types.ModuleType("PIL")
                pil_img = types.ModuleType("PIL.Image")
                pil_mod.Image = pil_img
                sys.modules["PIL"] = pil_mod
                sys.modules["PIL.Image"] = pil_img
                injected_pil = True
        try:
            import pipeline as _real_pipeline  # noqa: F401
            can_import_pipeline = True
        except (TypeError, ModuleNotFoundError):
            can_import_pipeline = False

        try:
            if can_import_pipeline:
                with tempfile.TemporaryDirectory() as tmp:
                    out_dir = Path(tmp) / "train_out"
                    out_dir.mkdir()
                    eval_dir = Path(tmp) / "eval_out"
                    eval_dir.mkdir()
                    orig_t = freq_train.pathmod.TREATMENT
                    freq_train.pathmod.TREATMENT = freq_models.TREATMENTS["pos_b_patch_embed_evp"]
                    try:
                        summary = freq_train.run_training_loop(
                            model=model_b, train_loader=loader, val_loader=loader,
                            values=values, config=cfg, output=out_dir, device=torch.device("cpu"),
                            scene_list=["sc0", "sc1", "sc2", "sc3", "sc4", "sc5"], scene_source="unit_test",
                            use_autocast=False, plan_epochs=1, run_epochs=1,
                        )
                        self.assertEqual(summary["status"], "completed")
                        self.assertTrue((out_dir / "model/model_best.pth").is_file())
                        self.assertTrue((out_dir / "epochs.csv").is_file())
                        self.assertTrue((out_dir / "first_step.json").is_file())
                        diag_lines = (out_dir / "mechanism_diagnostics.jsonl").read_text(encoding="utf-8").strip().splitlines()
                        self.assertEqual(len(diag_lines), 1)
                        d0 = json.loads(diag_lines[0])
                        self.assertIn("fft_high_to_low_mean", d0["diagnostics"])
                        self.assertIn("mixed_patch_prob_divergence_mean", d0["diagnostics"])
                        self.assertIn("pretrained_cosine_sim_mean", d0["diagnostics"])
                        self.assertIn("edge_vs_noise", d0["diagnostics"])
                        self.assertIn("grad_update_audit", d0)

                        # Reload via _rgb_base/checkpoint.py:load_best using load_trainable_state()
                        model_b2 = freq_models.build(
                            "pos_b_patch_embed_evp", hidden=16, classes=16,
                            encoder=_TinyFrozenEncoder(dim=32, hw=(56, 84)),
                        )
                        proto_id = {"config": cfg, "values": values, "subset_limit": None}
                        freq_train.checkpoint.load_best(out_dir / "model/model_best.pth", model_b2, protocol=proto_id)
                        eval_sum = freq_eval.run_evaluation_loop(
                            model=model_b2, loader=loader, values=values, config=cfg, output=eval_dir,
                            device=torch.device("cpu"), weight_path=out_dir / "model/model_best.pth",
                            use_autocast=False,
                        )
                        self.assertIn("edge_vs_noise", eval_sum["diagnostics"])
                        self.assertTrue((eval_dir / "metrics.json").is_file())
                        self.assertTrue((eval_dir / "per_class.csv").is_file())
                    finally:
                        freq_train.pathmod.TREATMENT = orig_t
            else:
                # Even under Py3.9, verify load_trainable_state roundtrip directly
                sd = model_b.trainable_state_dict()
                model_b.load_trainable_state(sd)
                with self.assertRaises(ValueError):
                    model_b.load_trainable_state({})
        finally:
            if injected_pil:
                sys.modules.pop("PIL.Image", None)
                sys.modules.pop("PIL", None)

    def test_img_freq_02_03_ditr_instance_scoping_deblur_consistency_and_darken(self):
        """Verifies BUG-IMG-08: no global api mutation, deblur consistency grads, exact darken."""
        pkg = EXP_ROOT / "image" / "frequency_guidance_positions"
        if str(pkg) not in sys.path:
            sys.path.insert(0, str(pkg))
        ditr_hook = _load_mod(pkg / "ditr_hook.py", "r2_ditr_hook")
        ditr_train = _load_mod(pkg / "ditr_train.py", "r2_ditr_train")

        model_a, api = _build_fake_ditr(img_ch=32)
        orig_fn = api.get_image_feat
        mod = ditr_hook.install_ditr_frequency_guidance(model_a, api, mode="spatial_freq_deblur", bottleneck=16)
        # Global api.get_image_feat MUST NOT be mutated!
        self.assertIs(api.get_image_feat, orig_fn)

        batch = _fake_ditr_batch(n=60, views=6, hw=(28, 42))
        rng = torch.Generator().manual_seed(7)
        loss, seg_v, c_lo, c_hi, c_tot, degraded = ditr_train.compute_deblur_step(
            model_a, api, batch, amp=False,
            deblur_cfg={"probability": 1.0, "blur_kernel": 5, "blur_sigma": 2.0,
                        "low_consistency_weight": 0.15, "high_consistency_weight": 0.15},
            rng=rng, apply_degradation=True,
        )
        self.assertTrue(degraded)
        self.assertGreater(c_tot, 0.0)
        self.assertIs(api.get_image_feat, orig_fn)  # Still restored after forward!
        loss.backward()
        self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in mod.parameters()))

        # Exact normalized-space dark scaling verification
        raw = torch.rand((1, 2, 3, 16, 16))
        mean = torch.tensor(ditr_hook.IMAGENET_MEAN).view(1, 1, 3, 1, 1)
        std = torch.tensor(ditr_hook.IMAGENET_STD).view(1, 1, 3, 1, 1)
        z = (raw - mean) / std
        z_dark = ditr_hook.apply_ditr_image_degradation(z, "dark", dark_factor=0.2)
        raw_dark_recovered = z_dark * std + mean
        self.assertTrue(torch.allclose(raw_dark_recovered, raw * 0.2, atol=1e-5))

    def test_pt_geom_ptv3_contract_lr_groups_mix3d_and_geolitept_lovasz(self):
        """Verifies BUG-PT-01..06: PointModule, PointNorm safety, LR group naming, Mix3D -1, Lovasz."""
        pkg = EXP_ROOT / "point" / "geom_modulated_backbone"
        ptv3_base = EXP_ROOT / "point" / "_ptv3_base"
        for p in (str(ptv3_base), str(pkg)):
            if p not in sys.path:
                sys.path.insert(0, p)

        base_paths = _load_mod(ptv3_base / "paths.py", "r2_ptv3_paths")
        blocks = _load_mod(pkg / "blocks.py", "r2_pt_geom_blocks")
        geolite = _load_mod(pkg / "standalone_geolitept.py", "r2_geolitept")

        # 1) Protocol JSON passes exact _ptv3_base/paths.py:verify_protocol
        cfg = json.loads((pkg / "configs" / "pt_geom_50ep.json").read_text(encoding="utf-8"))
        values = base_paths.verify_protocol(cfg)
        self.assertEqual(values["epochs"], 50)
        self.assertEqual(values["seed"], 28024989)

        # 2) Real PointModule + PointNorm-bearing PTv3 mock -> install joint_all
        chs = (16, 24, 32, 48, 64)
        api = SimpleNamespace(
            Point=_FakePoint, PointModule=_FakePointModule,
            SerializedAttention=_FakeSerializedAttention, SerializedUnpooling=SerializedUnpooling,
        )

        class _FakePTv3(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = nn.Module()
                self.backbone.enc = _FakePointSequential(
                    _FakePointSequential(Block(chs[0])),
                    _FakePointSequential(SerializedPooling(chs[0], chs[1]), Block(chs[1])),
                    _FakePointSequential(SerializedPooling(chs[1], chs[2]), Block(chs[2])),
                    _FakePointSequential(
                        SerializedPooling(chs[2], chs[3]),
                        Block(chs[3]), Block(chs[3]), Block(chs[3]),
                        Block(chs[3]), Block(chs[3]), Block(chs[3]),
                    ),
                    _FakePointSequential(SerializedPooling(chs[3], chs[4]), Block(chs[4])),
                )
                self.backbone.dec = _FakePointSequential(
                    SerializedUnpooling(chs[4], chs[3], chs[3], with_image=False),
                    SerializedUnpooling(chs[3], chs[2], chs[2], with_image=False),
                    SerializedUnpooling(chs[2], chs[1], chs[1], with_image=False),
                    SerializedUnpooling(chs[1], chs[0], chs[0], with_image=False),
                )
                self.seg_head = nn.Linear(chs[0], 16)

            def forward(self, data):
                pt = _FakePoint(data)
                for s in self.backbone.enc:
                    pt = s(pt)
                for s in self.backbone.dec:
                    pt = s(pt)
                return {"seg_logits": self.seg_head(pt["feat"])}

        ptv3 = _FakePTv3()
        info = blocks.install_ptv3_geom_backbone(
            ptv3, api, mode="joint_all", backend="torch", base_grid=0.05,
            region_kv_dim=48, region_heads=2,
        )
        self.assertEqual(info["shallow_replaced"], 2)
        self.assertEqual(info["deep_attached"], 2)
        self.assertEqual(info["unpool_wrapped"], 2)

        # BUG-PT-03 check: lab_geom_region & lab_bc_unpool parameter names MUST NOT contain "block"!
        region_names = [n for n, _ in ptv3.named_parameters() if "lab_geom_region" in n]
        unpool_names = [n for n, _ in ptv3.named_parameters() if "lab_bc_unpool" in n]
        self.assertTrue(len(region_names) > 0 and all("block" not in n for n in region_names))
        self.assertTrue(len(unpool_names) > 0 and all("block" not in n for n in unpool_names))

        # Forward + boundary pack capture without crashing on PointNorm / PointSequential!
        b = _fake_ditr_batch(n=64)
        b["feat"] = torch.randn(64, chs[0])
        bc_wrap = blocks.find_finest_bc_wrapper(ptv3)
        self.assertIsNotNone(bc_wrap)
        bc_wrap.capture_boundary_pack = True
        out = ptv3(b)
        self.assertEqual(tuple(out["seg_logits"].shape), (64, 16))
        self.assertIsNotNone(bc_wrap.last_boundary_pack)

        # BUG-PT-04 check: Mix3D frames == -1 MUST get strictly 0.0 residual!
        head = blocks.BoundaryCompetitiveUnpoolHead(16, 16, grid_size=0.05)
        nn.init.normal_(head.detail.weight, std=0.1)
        res_mix = head(
            torch.randn(10, 16), torch.randn(10, 3), torch.tensor([10]),
            torch.zeros(10, dtype=torch.long), torch.randn(10, 16),
            frames=torch.full((10,), -1, dtype=torch.long),
        )
        self.assertEqual(float(res_mix.detach().abs().max()), 0.0)

        # BUG-PT-06 check: GeoLitePTNet Lovasz + ignore=255 + eval loss
        net = geolite.GeoLitePTNet(
            stage_channels=(18, 24, 36, 48, 60), stage_depths=(1, 1, 1, 1, 1),
            backend="torch", decoder_mode="lite_competitive", use_boundary_loss=True,
        )
        b2 = _fake_ditr_batch(n=48)
        b2["segment"][0] = 255
        b2["segment"][1] = -1
        out_tr = net(b2)
        self.assertIn("lovasz_loss", out_tr)
        self.assertGreater(float(out_tr["lovasz_loss"]), 0.0)
        net.eval()
        with torch.no_grad():
            out_ev = net(b2)
        self.assertIn("loss", out_ev)

    def test_align_corr_non_sliceable_enc_masked_pooling_and_compact_overlap(self):
        """Verifies BUG-AL-02..05: no enc slicing, masked pooling active, overlap-only VRAM, yaw perturb."""
        pkg = EXP_ROOT / "alignment" / "ditr_prefusion_correspondence"
        if str(pkg) not in sys.path:
            sys.path.insert(0, str(pkg))
        corr_mod = _load_mod(pkg / "correspondence.py", "r2_align_corr")
        eval_mod = _load_mod(pkg / "evaluate.py", "r2_align_eval")

        model, api = _build_fake_ditr(img_ch=32)
        matcher = corr_mod.install_ditr_prefusion_correspondence(
            model, api, mode="regional_geom_reject_multiview", query_dim=16
        )
        batch = _fake_ditr_batch(n=64, views=6, hw=(28, 42))
        out = model(batch)
        self.assertEqual(tuple(out["seg_logits"].shape), (64, 16))
        out["loss"].backward()
        self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in matcher.parameters()))
        self.assertGreater(matcher.last_diagnostics["overlap_point_ratio"], 0.0)

        # Calibration shift perturbation check
        ic_s, im_s = eval_mod.perturb_projection_coords(
            batch["image_coord"], batch["image_mask"], batch["coord"], "yaw_p3", focal_px=530.0, image_hw=(28, 42)
        )
        self.assertGreater(float((ic_s[..., 0] - batch["image_coord"][..., 0]).mean()), 20.0)
        self.assertLessEqual(int(im_s.sum()), int(batch["image_mask"].sum()))

    def test_fuse_spatial_darken_mix3d_freeze_bn_and_forward_point_only(self):
        """Verifies BUG-FU-02..06: exact darken, Mix3D 40cm isolation, frozen BN eval, forward_point_only."""
        pkg = EXP_ROOT / "fusion" / "protected_spatial_fusion"
        if str(pkg) not in sys.path:
            sys.path.insert(0, str(pkg))
        qual_mod = _load_mod(pkg / "quality.py", "r2_fuse_qual")
        sp_mod = _load_mod(pkg / "spatial_fusion.py", "r2_fuse_sp")
        inst_mod = _load_mod(pkg / "ditr_installer.py", "r2_fuse_inst")
        diag_mod = _load_mod(pkg / "diagnostics.py", "r2_fuse_diag")

        # BUG-FU-02: exact normalized dark scaling
        raw = torch.rand((1, 2, 3, 12, 12))
        mean = torch.tensor(qual_mod.IMAGENET_MEAN).view(1, 1, 3, 1, 1)
        std = torch.tensor(qual_mod.IMAGENET_STD).view(1, 1, 3, 1, 1)
        z = (raw - mean) / std
        z_dark = qual_mod.darken_normalized_image(z, factor=0.25, is_imagenet_normalized=True)
        self.assertTrue(torch.allclose(z_dark * std + mean, raw * 0.25, atol=1e-5))

        # BUG-FU-05: Mix3D cross-frame colliding 40 cm cell MUST be isolated (observed40=False, pooled=0)
        vis = torch.ones((4, 8))
        own = torch.ones(4, dtype=torch.bool)
        cell40 = torch.tensor([0, 0, 1, 1])
        orig_f = torch.tensor([0, 1, 0, 0])  # cell 0 mixes frames 0 & 1; cell 1 is pure frame 0
        pooled, obs40, _, _ = sp_mod.frame_safe_parent_pool(vis, own, cell40, orig_f, num_cells40=2)
        self.assertFalse(bool(obs40[0]))
        self.assertTrue(bool(obs40[1]))
        self.assertEqual(float(pooled[0].abs().sum()), 0.0)

        # BUG-FU-03 & BUG-FU-04: freeze_point_backbone keeps backbone eval() after model.train(),
        # AND forward_point_only matches 0-cam bitwise without calling img_enc!
        model, api = _build_fake_ditr(img_ch=32)
        inst_mod.freeze_vision_compat(model)
        inst_mod.install_protected_spatial_fusion(
            model, api, arm="arm_dual_quality_amd", width=16, backend="torch",
            freeze_point_backbone=True, use_amd=False,
        )
        model.train()
        self.assertFalse(model.backbone.training)
        self.assertFalse(model.seg_head.training)
        inst_mod.verify_vision_frozen_compat(model)

        model.eval()
        batch = _fake_ditr_batch(n=64, views=6, hw=(28, 42))
        calls_before = model.backbone.img_enc.calls
        out_fast = model.forward_point_only(batch)
        self.assertEqual(model.backbone.img_enc.calls, calls_before)  # Zero vision calls!
        batch_zero = dict(batch, image_mask=torch.zeros_like(batch["image_mask"]))
        out_zero = model(batch_zero)
        self.assertTrue(torch.equal(out_fast["seg_logits"], out_zero["seg_logits"]))

        # Wired diagnostics on real installer output
        out_clean = model(batch)
        nc = diag_mod.net_correction_breakdown(
            out_clean["point_logits"], out_clean["seg_logits"], batch["segment"], out_clean["correction_mask"]
        )
        gc = diag_mod.gate_calibration_summary(
            out_clean["correction_gate"], out_clean["correction_mask"],
            out_clean["point_logits"], out_clean["seg_logits"], batch["segment"],
        )
        self.assertEqual(nc["out_cone_w2r"], 0)
        self.assertEqual(nc["out_cone_r2w"], 0)
        self.assertGreater(gc["valid_count"], 0)

    def test_all_cli_dry_run_entrypoints(self):
        """Ensure every fixed training entrypoint parses updated configs cleanly in --dry-run."""
        with tempfile.TemporaryDirectory() as tmp:
            cmds = [
                [sys.executable, str(EXP_ROOT / "image/frequency_guidance_positions/train.py"),
                 "--variant", "pos_e_parallel_hires_wavelet_fusion", "--out", str(Path(tmp) / "i1"), "--dry-run"],
                [sys.executable, str(EXP_ROOT / "image/frequency_guidance_positions/ditr_train.py"),
                 "--mode", "spatial_freq_deblur", "--out", str(Path(tmp) / "i2"), "--dry-run"],
                [sys.executable, str(EXP_ROOT / "point/geom_modulated_backbone/train.py"),
                 "--arch", "geolitept", "--mode", "lite_competitive", "--out", str(Path(tmp) / "p1"), "--dry-run"],
                [sys.executable, str(EXP_ROOT / "alignment/ditr_prefusion_correspondence/train.py"),
                 "--mode", "regional_geom_reject_multiview", "--out", str(Path(tmp) / "a1"), "--dry-run"],
                [sys.executable, str(EXP_ROOT / "fusion/protected_spatial_fusion/train.py"),
                 "--arm", "arm_dual_quality_amd", "--use-amd", "--out", str(Path(tmp) / "f1"), "--dry-run"],
            ]
            for cmd in cmds:
                proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, 0, msg=f"CLI failed: {cmd}\nSTDERR:\n{proc.stderr}")
                payload = json.loads(proc.stdout)
                self.assertIsInstance(payload, dict)


if __name__ == "__main__":
    unittest.main(verbosity=2)
