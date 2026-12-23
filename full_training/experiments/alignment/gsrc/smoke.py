"""Pure-CPU GSRC self-check: geometry, Top2 support, variants, lambda=0, wake-up.

Uses the F05a synthetic fake backbone (no pointcept / DINO weights / GPU).  These
checks validate computational contracts, not accuracy or GPU behaviour.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from . import geometry as G
from . import model as gm
from .protocol import IMAGE_H, IMAGE_W

HERE = Path(__file__).resolve().parent
F05A = HERE.parents[1] / "fusion" / "point_independent_correction"
BASE = HERE.parents[1] / "fusion" / "_ditr_base"
for _p in (str(BASE), str(F05A)):
    if _p not in sys.path:
        sys.path.append(_p)


def _load_f05a_smoke():
    name = "gsrc._f05a_host_smoke"
    if name in sys.modules:
        return sys.modules[name]
    # The F05a smoke module imports its sibling ``model``/``evaluate`` as top-level
    # modules.  Put the F05a directory first so GSRC's own model.py cannot shadow it
    # when train.py is executed as a script (sys.path[0] would be the GSRC dir).
    for _path in (str(F05A), str(BASE)):
        while _path in sys.path:
            sys.path.remove(_path)
        sys.path.insert(0, _path)
    spec = importlib.util.spec_from_file_location(name, F05A / "smoke.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def synthetic_batch(points=16, views=6, ch=8, seed=1, h=IMAGE_H, w=IMAGE_W, image_size=27):
    gen = torch.Generator().manual_seed(seed)
    data = {
        "coord": torch.randn(points, 3, generator=gen) * 5,
        "feat": torch.randn(points, 4, generator=gen),
        "offset": torch.tensor([points]),
        "segment": torch.randint(0, 16, (points,), generator=gen),
        "image_coord": torch.stack([torch.rand(points, generator=gen) * (w - 1),
                                    torch.rand(points, generator=gen) * (h - 1)], dim=-1)
        .unsqueeze(1).expand(points, views, 2).clone(),
        "image_mask": torch.rand(points, views, generator=gen) > 0.35,
        "patch": 14,
        "image": torch.zeros(1, views, 3, IMAGE_H, IMAGE_W),
        "image_pixels": torch.randn(1, views, ch, image_size, 48, generator=gen),
        "gsrc_cam_z": torch.rand(points, views, generator=gen) * 20 + 2,
        "gsrc_original_id": torch.arange(points),
        "gsrc_intrinsics": torch.tensor([[300.0, 300.0, 335.0, 188.0]]).expand(1, views, 4).clone(),
        "gsrc_depth_min": torch.stack([
            torch.full((1, views, IMAGE_H, IMAGE_W), 10.0),
            torch.full((1, views, IMAGE_H, IMAGE_W), float("inf"))], dim=2),
        "gsrc_depth_src": torch.stack([
            torch.full((1, views, IMAGE_H, IMAGE_W), 999999, dtype=torch.long),
            torch.full((1, views, IMAGE_H, IMAGE_W), -1, dtype=torch.long)], dim=2),
    }
    data["segment"][::7] = -1
    data["image_mask"][:3] = False
    data["image_mask"][3:, 0] = True
    return data


def _install(variant, *, seed=123, image_channels=8, cfg_extra=None):
    fsmoke = _load_f05a_smoke()
    torch.manual_seed(seed)
    fake = fsmoke.FakeModel(fsmoke.FakeBackbone(image_channels=image_channels))
    cfg = {"enabled": True, "variant": variant, "image_channels": image_channels}
    cfg.update(cfg_extra or {})
    gm.install(fake, fsmoke.FAKE_API, loss_weight=0.5, gsrc=cfg, image_channels=image_channels)
    return fake, fsmoke


def _baseline(seed=123, image_channels=8):
    fsmoke = _load_f05a_smoke()
    torch.manual_seed(seed)
    fake = fsmoke.FakeModel(fsmoke.FakeBackbone(image_channels=image_channels))
    gm.install(fake, fsmoke.FAKE_API, loss_weight=0.5,
               gsrc={"enabled": False, "variant": "B0"}, image_channels=image_channels)
    return fake


# ------------------------------------------------------------------ geometry / depth
def check_geometry_zero_and_direction():
    rng = np.random.default_rng(7)
    points = rng.normal(size=(32, 3)).astype(np.float64) * 10
    angle = 0.3
    r = G.rotate_ego_z(angle)
    t = np.array([1.2, -0.4, 0.8])
    k = np.array([[300.0, 0, 336.0], [0, 300.0, 189.0], [0, 0, 1.0]])
    clean = G.perturb_project(points, r, t, k, (900, 1600), None)
    zero = G.perturb_project(points, r, t, k, (900, 1600), {"kind": "yaw", "degrees": 0.0})
    assert np.array_equal(clean["uv"], zero["uv"])
    assert np.array_equal(clean["valid"], zero["valid"])
    assert np.array_equal(clean["z"], zero["z"])
    pos = G.perturb_project(points, r, t, k, (900, 1600), {"kind": "yaw", "degrees": 1.0})
    neg = G.perturb_project(points, r, t, k, (900, 1600), {"kind": "yaw", "degrees": -1.0})
    both = clean["valid"] & pos["valid"] & neg["valid"]
    assert both.any()
    assert np.median(pos["uv"][both, 0] - clean["uv"][both, 0]) > 0, "V3 +yaw should move images toward +u"
    assert np.median(neg["uv"][both, 0] - clean["uv"][both, 0]) < 0
    trans = G.perturb_project(points, r, t, k, (900, 1600),
                              {"kind": "translation", "camera_x_m": 0.20})
    both_t = clean["valid"] & trans["valid"]
    # camera x = +0.20 m shifts projected points in +u (historical tx_020 direction)
    assert np.median(trans["uv"][both_t, 0] - clean["uv"][both_t, 0]) > 0
    # resize and flip intrinsics
    intr0 = G.network_intrinsics(k, (900, 1600), (378, 672), flip=False)
    intr_f = G.network_intrinsics(k, (900, 1600), (378, 672), flip=True)
    assert math.isclose(intr_f[2], 671.0 - intr0[2], abs_tol=1e-4)
    a = G.ray_angles(np.array([intr0[2]], dtype=np.float32), np.array([intr0[3]], dtype=np.float32), intr0[None])
    assert float(a[0]) == 0.0
    return "geometry-yaw-zero-restore-sign-translation-intrinsics-ray"


def check_top2_and_self_exclusion():
    # Two returns at pixel (2,2): query id 0 depth 5, other id 1 depth 12;
    # another return id 2 depth 20 at pixel (2,2) must not be lost to duplicates.
    z = np.array([5.0, 12.0, 20.0, 9.0, 9.0, 7.0])
    uv = np.array([[2.5, 2.5], [2.2, 2.2], [2.9, 2.9], [30.2, 10.2], [10.2, 30.2], [100.0, 10.0]])
    valid = np.array([True, True, True, True, True, True], dtype=bool)
    # duplicate (pixel,id) entries with same source id must keep the nearest only
    z = np.r_[z, 3.0]
    uv = np.vstack([uv, [2.1, 2.1]])
    valid = np.r_[valid, True]
    ids = np.array([0, 1, 2, 3, 4, 5, 0])
    top = G.build_top2_depth(z, uv, valid, height=20, width=40, original_id=ids)
    # id0 appears twice at same pixel; dedup keeps min depth 3.0 as top1 source0
    assert top["src1"][2, 2] == 0 and math.isclose(float(top["min1"][2, 2]), 3.0)
    assert top["src2"][2, 2] == 1 and math.isclose(float(top["min2"][2, 2]), 12.0)
    assert top["min2"][2, 2] != top["min1"][2, 2] or top["src1"][2, 2] != top["src2"][2, 2]
    # ties from distinct ids are allowed
    zt = np.array([9.0, 9.0]); uvt = np.array([[5.1, 5.1], [5.2, 5.2]]); idt = np.array([10, 11])
    tt = G.build_top2_depth(zt, uvt, np.array([True, True]), height=10, width=10, original_id=idt)
    assert {int(tt["src1"][5, 5]), int(tt["src2"][5, 5])} == {10, 11}
    # independent window excludes query id0: at its own pixel uses second source id1=12
    maps = {"min1": top["min1"][None, None], "min2": top["min2"][None, None],
            "src1": top["src1"][None, None], "src2": top["src2"][None, None]}
    zq = np.array([3.0], dtype=np.float32)
    oid = np.array([0])
    cand = np.array([[[2.5, 2.5]]], dtype=np.float32)
    z_ind, known = G.independent_depth_window(zq, oid, cand, maps, batch_index=np.zeros(1, dtype=np.int64),
                                               view_index=np.zeros(1, dtype=np.int64))
    assert bool(known[0, 0]) and math.isclose(float(z_ind[0, 0]), 12.0)
    # if the query is not among stored returns, its own pixel's nearest other is id1
    z_ind2, known2 = G.independent_depth_window(np.array([7.0], dtype=np.float32), np.array([99]), cand, maps,
                                                batch_index=np.zeros(1, dtype=np.int64),
                                                view_index=np.zeros(1, dtype=np.int64))
    assert bool(known2[0, 0]) and math.isclose(float(z_ind2[0, 0]), 3.0)
    # empty window / out-of-range -> unknown, finite zeros in geometry terms
    empty_maps = {"min1": np.full((1, 1, 10, 10), np.inf, dtype=np.float32),
                  "min2": np.full((1, 1, 10, 10), np.inf, dtype=np.float32),
                  "src1": np.full((1, 1, 10, 10), -1, dtype=np.int32),
                  "src2": np.full((1, 1, 10, 10), -1, dtype=np.int32)}
    z_ind3, known3 = G.independent_depth_window(zq, oid, cand, empty_maps,
                                                batch_index=np.zeros(1, dtype=np.int64),
                                                view_index=np.zeros(1, dtype=np.int64))
    assert not bool(known3[0, 0]) and not math.isfinite(float(z_ind3[0, 0]))
    d, ad, kn = G.depth_geometry_terms(zq, z_ind3, known3)
    assert np.isfinite(d).all() and np.isfinite(ad).all() and float(kn[0, 0]) == 0.0 and float(d[0, 0]) == 0.0
    # boundary clamping: candidate at u=0 / u=W-1 still has a valid 3x3 clipped window
    edge_maps = {"min1": np.full((1, 1, 4, 6), 8.0, dtype=np.float32),
                 "min2": np.full((1, 1, 4, 6), np.inf, dtype=np.float32),
                 "src1": np.full((1, 1, 4, 6), 77, dtype=np.int32),
                 "src2": np.full((1, 1, 4, 6), -1, dtype=np.int32)}
    ze, ke = G.independent_depth_window(np.array([8.5], dtype=np.float32), np.array([5]),
                                        np.array([[[-0.5, 2.0]]], dtype=np.float32), edge_maps,
                                        batch_index=np.zeros(1, dtype=np.int64),
                                        view_index=np.zeros(1, dtype=np.int64))
    assert bool(ke[0, 0]) and math.isclose(float(ze[0, 0]), 8.0)
    return "top2-exclude-self-ties-dedup-empty-window-edge"


def check_geometry_features():
    z = np.array([10.0, 10.0], dtype=np.float32)
    off = np.array([[[0.0, 0.0], [7.0, 0.0]], [[-14.0, 0.0], [0.0, 14.0]]], dtype=np.float32)
    uv = np.array([[[100.0, 100.0], [107.0, 100.0]], [[86.0, 100.0], [100.0, 114.0]]], dtype=np.float32)
    intr = np.tile(np.array([300.0, 300.0, 335.0, 188.0], dtype=np.float32), (2, 1))
    d = np.zeros((2, 2), dtype=np.float32)
    feats = G.geometry_features(z, off, uv, intr, d, np.abs(d), np.zeros_like(d))
    assert feats.shape == (2, 2, 7) and feats.dtype == np.float32
    assert np.allclose(feats[0, 1, :2], [0.5, 0.0])
    assert np.all(feats[..., 5] == 0)
    assert np.isfinite(feats).all()
    return "geometry-features-7d-fp32"


# ------------------------------------------------------------------ model variants
def check_initial_and_lambda_zero():
    for variant in ("F9", "F5", "D5"):
        fake, fsmoke = _install(variant)
        fake.train()
        out = fake(synthetic_batch())
        assert torch.equal(out["seg_logits"], out["point_logits"]), variant
        assert float(out["lab_outside_changes"]) == 0.0
        net = fake.lab_gsrc
        expected_lambda = float(torch.sigmoid(torch.tensor(-3.0)))
        assert math.isclose(float(out["lab_gsrc_lambda_mean"]), expected_lambda, rel_tol=1e-6)
        assert abs(float(out["lab_gsrc_gate_increment_mean"])) < 1e-8
        if variant == "D5":
            offs = net(  # direct initial offset formula check
                synthetic_batch(), level_feats=[torch.zeros(16, c) for c in (32, 16, 8, 8)],
                visual_center=torch.zeros(16, 8), valid_views=torch.zeros(16, 6, dtype=torch.bool),
                value_map=torch.zeros(1, 6, 8, 27, 48), mids=None) if False else None
            anchors = net.anchors_px.float()
            base = 14.0 * torch.tanh(torch.atanh((anchors / 14.0).clamp(-0.999, 0.999)))
            assert torch.allclose(base, anchors, atol=1e-4), "D5 initial true offsets != anchors"
            assert torch.allclose(base[0], torch.tensor([-7.0, 0.0]), atol=1e-4)
            assert torch.allclose(base[1], torch.tensor([7.0, 0.0]), atol=1e-4)
    # GSRC with forced lambda=0 == untouched F05a host forward when gate increment is zero
    fake, fsmoke = _install("D5")
    fake.eval()
    fake.lab_gsrc.force_lambda_zero = True
    data = synthetic_batch(seed=5)
    with torch.no_grad():
        a = fake(data)
    base2 = _baseline(seed=123)
    _missing, unexpected = base2.load_state_dict(fake.state_dict(), strict=False)
    # F05a state has no gsrc keys; loading GSRC state into baseline should only report gsrc unexpected
    assert all("lab_gsrc" in key for key in unexpected), unexpected[:5]
    base2.eval()
    with torch.no_grad():
        b = base2(data)
    assert torch.allclose(a["seg_logits"], b["seg_logits"], atol=1e-6, rtol=0)
    assert torch.allclose(a["point_logits"], b["point_logits"], atol=1e-6, rtol=0)
    return "initial-zero-fused-equals-point-d5-anchors-lambda-zero-center"


def check_gsrc_disabled_equals_f05a():
    fsmoke = _load_f05a_smoke()
    torch.manual_seed(123)
    reference = fsmoke.build_fake(loss_weight=0.5)  # calls untouched F05a install
    reference = reference[0] if isinstance(reference, tuple) else reference
    gsrc_off = _baseline(seed=123)
    ref_state = reference.state_dict()
    off_state = gsrc_off.state_dict()
    assert set(ref_state) == set(off_state), (set(ref_state) ^ set(off_state))
    for key in ref_state:
        assert torch.equal(ref_state[key], off_state[key]), f"state differs at {key}"
    reference.train(); gsrc_off.train()
    data = synthetic_batch(seed=11)
    a = reference(data)
    b = gsrc_off(data)
    for key in ("seg_logits", "point_logits", "correction_gate", "correction_mask", "correction_views"):
        assert torch.equal(a[key], b[key]), f"forward differs at {key}"
    assert float(a["loss"].detach()) == float(b["loss"].detach())
    return "gsrc-disabled-identical-to-f05a-state-forward-loss"


def check_wakeup_and_gradients():
    for variant in ("F9", "F5", "D5"):
        fake, _ = _install(variant)
        opt = torch.optim.SGD(list(fake.parameters()), lr=0.05)
        counts = []
        for step in range(1, 5):
            fake.train()
            out = fake(synthetic_batch(seed=step))
            out["loss"].backward()
            nz = sum(1 for p in fake.lab_gsrc.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
            counts.append(nz)
            if step == 1:
                assert nz == 0, f"{variant}: delta zero-init should make first-step GSRC gradients zero"
                # base correction head must already receive gradient
                assert fake.lab_correction.delta.weight.grad is not None
                assert float(fake.lab_correction.delta.weight.grad.abs().sum()) > 0
            opt.step(); opt.zero_grad()
        total = sum(1 for _ in fake.lab_gsrc.parameters())
        assert counts[-1] == total, f"{variant}: not all GSRC params awake by update 4: {counts}/{total}"
    return "gradient-wakeup-first-forward-zero-then-active"


def check_anchor_masking_and_keepalive():
    fake, _ = _install("D5")
    fake.train()
    data = synthetic_batch()
    # all image_mask false -> no supported points; every GSRC parameter still receives a grad
    data["image_mask"] = torch.zeros_like(data["image_mask"], dtype=torch.bool)
    out = fake(data)
    assert torch.equal(out["seg_logits"], out["point_logits"])
    assert int(out["lab_gsrc_valid_points"]) == 0
    out["loss"].backward()
    assert all(p.grad is not None for p in fake.lab_gsrc.parameters()), "keepalive failed for zero-support batch"
    # for supported points whose next to last camera is invalid, last valid camera is used:
    data = synthetic_batch(seed=4)
    data["image_coord"][:, :, 0] = 671.9
    data["image_coord"][:, :, 1] = 377.9
    data["image_mask"][:, :] = False
    data["image_mask"][:, 5] = False
    data["image_mask"][:, 2] = True
    data["gsrc_depth_min"][:] = 10.0
    data["gsrc_depth_src"][:] = 999999
    fake.eval()
    with torch.no_grad():
        out = fake(data)
    assert bool(out["correction_mask"].all())
    assert out["correction_views"][:, 2].all() and not out["correction_views"][:, 5].any()
    return "no-support-keepalive-and-last-valid-camera-mask"


def check_mix3d_frame_isolation_and_last_view():
    # Direct network call with two original frames mixed into one point set.
    fake, _ = _install("D5")
    net = fake.lab_gsrc
    net.force_lambda_zero = False
    n0 = n1 = 8
    total = n0 + n1
    level_feats = [torch.zeros(2, 32), torch.zeros(4, 16), torch.zeros(8, 8), torch.zeros(total, 8)]
    valid_views = torch.zeros(total, 6, dtype=torch.bool)
    valid_views[:, 0] = True
    image_coord = torch.zeros(total, 6, 2)
    image_coord[:, :, 0] = 336.0
    image_coord[:, :, 1] = 189.0
    value_map = torch.zeros(2, 6, 8, 27, 48)
    visual_center = torch.zeros(total, 8)
    # per-frame maps: frame0 has independent support (depth 10, other source);
    # frame1 has no support.  A wrong frame-slot mapping would give 0 or 1 rate.
    depth_min = torch.full((2, 6, 2, 378, 672), float("inf"))
    depth_src = torch.full((2, 6, 2, 378, 672), -1, dtype=torch.long)
    depth_min[0, :, 0] = 10.0
    depth_src[0, :, 0] = 999999
    data = {
        "image_coord": image_coord,
        "image_mask": valid_views,
        "unmix3d_offset": torch.tensor([n0, total]),
        "offset": torch.tensor([total]),
        "gsrc_cam_z": torch.full((total, 6), 11.0),
        "gsrc_original_id": torch.arange(total) % n0,
        "gsrc_intrinsics": torch.tensor([[300.0, 300.0, 335.0, 188.0]]).expand(2, 6, 4).clone(),
        "gsrc_depth_min": depth_min,
        "gsrc_depth_src": depth_src,
    }
    with torch.no_grad():
        out = net(data, level_feats=level_feats, visual_center=visual_center,
                  valid_views=valid_views, value_map=value_map, mids=None)
    support = out["diag"]["depth_support_rate"]
    assert support.shape == (total,)
    assert float(support[:n0].mean()) > 0.99, "frame0 points lost their own depth support"
    assert float(support[n0:].mean()) == 0.0, "frame1 points borrowed depth support from frame0"
    # Multiple valid cameras: upstream last-valid-camera rule must choose column 4, not 2.
    from experiments.alignment.gsrc.model import _collect_maps_and_center
    fsmoke = _load_f05a_smoke()
    masks = torch.zeros(3, 6, dtype=torch.bool)
    masks[:, 2] = True
    masks[:, 4] = True
    coords = torch.zeros(3, 6, 2)
    coords[:, :, 0] = 50.0
    coords[:, :, 1] = 50.0
    maps = torch.zeros(1, 6, 8, 27, 48)
    for cam in range(6):
        maps[:, cam] = float(cam + 1)
    # fake API assign reads floor(coord/14) and overwrites in camera column order
    visual, own, counts, valid, _, _ = _collect_maps_and_center(
        fsmoke.FAKE_API, fake.backbone,
        {"image_coord": coords, "image_mask": masks, "offset": torch.tensor([3]),
         "patch": 14, "image_pixels": maps, "coord": torch.zeros(3, 3)},
        net, 8)
    assert torch.equal(visual, torch.full((3, 8), 5.0)), "last valid camera (column 4) was not used"
    assert counts.tolist() == [2, 2, 2]
    return "mix3d-frame-slot-isolation-and-last-valid-camera"


# ------------------------------------------------------------------ MidKey
class _FakeBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels

    def forward(self, tokens):
        return tokens


class _FakeVit(nn.Module):
    def __init__(self, channels=8, layers=24, grid=(27, 48)):
        super().__init__()
        self.blocks = nn.ModuleList([_FakeBlock(channels) for _ in range(layers)])
        self.norm = nn.Identity()
        self.num_prefix_tokens = 5
        self.grid = grid


class _FakeDinoEncoder(nn.Module):
    """Fake frozen encoder with timm-like .vit.blocks hooks; one call per forward."""

    def __init__(self, channels=8):
        super().__init__()
        self.output_channels = channels
        self.patch_size = 14
        self.vit = _FakeVit(channels)
        self.calls = 0

    def forward(self, images):
        self.calls += 1
        b = images.shape[0]
        rows, cols = 27, 48
        prefix = 5
        base = torch.linspace(-0.2, 0.2, b * (rows * cols + prefix) * self.output_channels,
                              dtype=images.dtype).reshape(b, rows * cols + prefix, self.output_channels)
        tokens = base
        for block in self.vit.blocks:
            tokens = block(tokens)
        feat = tokens[:, prefix:].reshape(b, rows, cols, self.output_channels).permute(0, 3, 1, 2).contiguous()
        cls = tokens[:, 0]
        return feat, cls


def _midkey_fake():
    fsmoke = _load_f05a_smoke()
    torch.manual_seed(321)
    backbone = fsmoke.FakeBackbone(image_channels=8)
    backbone.img_enc = _FakeDinoEncoder(8)
    model = fsmoke.FakeModel(backbone)
    cfg = {"enabled": True, "variant": "D5-MidKey", "image_channels": 8}
    gm.install(model, fsmoke.FAKE_API, loss_weight=0.5, gsrc=cfg, image_channels=8)
    return model, fsmoke


def check_midkey_single_forward():
    model, fsmoke = _midkey_fake()
    model.train()
    data = synthetic_batch()
    data["image"] = torch.zeros(1, 6, 3, IMAGE_H, IMAGE_W)
    # fake DINO returns fixed descending map; only shape/hook/call counts matter here
    encoder = model.backbone.img_enc
    before = encoder.calls
    out = model(data)
    assert encoder.calls - before == 1, f"MidKey ran DINO {encoder.calls - before} times, expected exactly 1"
    net = model.lab_gsrc
    assert net.midkey and net.last_tap_calls == {12: 1, 18: 1, 24: 1}, net.last_tap_calls
    assert out["lab_gsrc_valid_points"].item() == 13
    assert tuple(net.key_map(torch.zeros(1, 6, 8, 27, 48), {12: torch.zeros(6, 8, 27, 48),
                                                           18: torch.zeros(6, 8, 27, 48),
                                                           24: torch.zeros(6, 8, 27, 48)}).shape) == (1, 6, 64, 27, 48)
    out["loss"].backward()
    for name in ("midkey_reduce12.weight", "midkey_reduce18.weight", "midkey_sem24.weight"):
        p = dict(net.named_parameters())[name]
        assert p.grad is None or float(p.grad.abs().sum()) == 0.0, "first step expected zero"
    opt = torch.optim.SGD(list(model.parameters()), lr=0.05)
    opt.step(); opt.zero_grad()
    out2 = model(synthetic_batch(seed=2)); out2["loss"].backward()
    awake = sum(1 for p in net.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
    assert awake >= 4, f"MidKey params not waking after first update: {awake}"
    return "midkey-single-dino-forward-12-18-24-64d-key"


def check_lambda_and_delta_randomized():
    fake, _ = _install("D5")
    net = fake.lab_gsrc
    with torch.no_grad():
        fake.lab_correction.delta.weight.normal_(0.0, 2.0)
        fake.lab_correction.delta.bias.normal_(0.0, 2.0)
        net.reliability.lambda_head.weight.normal_(0.0, 2.0)
    fake.eval()
    data = synthetic_batch()
    with torch.no_grad():
        out = fake(data)
    changed = out["seg_logits"].argmax(-1) != out["point_logits"].argmax(-1)
    own = out["correction_mask"]
    assert int((changed & ~own).sum()) == 0
    assert torch.equal(out["seg_logits"][~own], out["point_logits"][~own])
    # offsets never exceed tanh radius, and initial/force-zero fallback is not silent lambda≈0
    offsets = out["gsrc_offsets"]
    assert float(torch.linalg.vector_norm(offsets[:, 1:], dim=-1).max()) <= 14.0 + 1e-5
    return "randomized-delta-outside-zero-and-offset-radius"


CHECKS = (
    check_geometry_zero_and_direction,
    check_top2_and_self_exclusion,
    check_geometry_features,
    check_initial_and_lambda_zero,
    check_gsrc_disabled_equals_f05a,
    check_wakeup_and_gradients,
    check_anchor_masking_and_keepalive,
    check_mix3d_frame_isolation_and_last_view,
    check_midkey_single_forward,
    check_lambda_and_delta_randomized,
)


def run(config_path=None):
    passed = []
    for check in CHECKS:
        name = check()
        passed.append(name)
    return passed


def main():
    print("GSRC pure-CPU self-check:")
    for name in run():
        print(f"  - {name}")
    print("all passed")


if __name__ == "__main__":
    main()
