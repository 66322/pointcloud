"""GSRC cross-modal local-correspondence model on top of the F05a host.

The host architecture is *not* rewritten: :func:`install` first calls the untouched
F05a ``install`` (pure-point decoder path, four ancestor levels, masked-max pooling,
row projections, residual correction head and dual loss).  GSRC is inserted inside
``_collect_visual``-equivalent code, before visual assignment/pooling:

    upstream DINO final value map (B,V,1024,27,48)  ──►  bilinear candidate values
                        │                                      │
                        ├─ 64-D Key map (or MidKey 12/18/24)   ├─ S_sem, S_geo, S_pos
                        ▼                                      ▼
                  Q(F3D) · K  + geometry + position  ──► softmax weights
                                                           │
    F_match = Σ a_j V_j ;  F_corr = F_center + λ (F_match - F_center)
                                                           │
                   F05a masked-max pooling → original correction head → z + m g δ

``B0``/``B0-J`` use the original F05a forward unchanged.  New GSRC parameters are
initialised with the torch RNG state saved/restored so shared F05a parameters keep
the same initial values as the baseline for the same seed.
"""
from __future__ import annotations

import importlib.util
import math
from contextlib import nullcontext
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from . import geometry as G
from .protocol import (CLASSES, IMAGE_CHANNELS, IMAGE_H, IMAGE_W, PATCH_SIZE, ROOT,
                       VIEWS)

ROOT_STR = str(ROOT)
import sys

if ROOT_STR not in sys.path:
    sys.path.append(ROOT_STR)


def _load_f05a():
    path = (ROOT / "experiments/fusion/point_independent_correction/model.py").resolve()
    name = "gsrc._f05a_host_model"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


f05a = _load_f05a()

DEFAULT_GSRC = {
    "enabled": True,
    "variant": "D5",
    "query_dim": 64,
    "key_dim": 64,
    "geo_hidden": 32,
    "reliability_hidden": 32,
    "offset_hidden": 64,
    "chunk_points": 4096,
    "max_offset_px": 14.0,
    "anchors_px": [[-7.0, 0.0], [7.0, 0.0], [0.0, -7.0], [0.0, 7.0]],
    "lambda_bias_init": -3.0,
    "beta_init": 1.0,
    "midkey_layers": [12, 18, 24],
    "midkey_widths": [16, 16, 32],
    "force_lambda_zero": False,
}

F9_OFFSETS = [(0.0, 0.0), (-14.0, -14.0), (-14.0, 0.0), (-14.0, 14.0),
              (0.0, -14.0), (0.0, 14.0), (14.0, -14.0), (14.0, 0.0), (14.0, 14.0)]
F5_OFFSETS = [(0.0, 0.0), (-7.0, 0.0), (7.0, 0.0), (0.0, -7.0), (0.0, 7.0)]
D5_ANCHORS = [(-7.0, 0.0), (7.0, 0.0), (0.0, -7.0), (0.0, 7.0)]


def normalize_gsrc_config(protocol_or_block):
    """Return a complete GSRC config block from a protocol or a raw block."""
    if not isinstance(protocol_or_block, dict):
        raise TypeError("GSRC config must be a dict")
    if "gsrc" in protocol_or_block:
        raw = dict(protocol_or_block.get("gsrc") or {})
    elif "variant" in protocol_or_block:
        raw = dict(protocol_or_block)
    else:
        raw = {}
    cfg = dict(DEFAULT_GSRC)
    cfg.update(raw)
    variant = str(cfg.get("variant", "D5"))
    if variant in ("B0", "B0-J"):
        cfg["enabled"] = False
    if variant not in ("F9", "F5", "D5", "D5-MidKey", "D5-J"):
        if cfg.get("enabled", False):
            raise ValueError(f"unknown GSRC variant: {variant}")
    if cfg["variant"] == "F9":
        cfg["offsets_px"] = [list(item) for item in F9_OFFSETS]
        cfg["candidate_count"] = 9
    elif cfg["variant"] == "F5":
        cfg["offsets_px"] = [list(item) for item in F5_OFFSETS]
        cfg["candidate_count"] = 5
    elif cfg["variant"] in ("D5", "D5-MidKey", "D5-J"):
        cfg["anchors_px"] = [list(item) for item in D5_ANCHORS]
        cfg["candidate_count"] = 5
    else:
        cfg["candidate_count"] = 1
    cfg["midkey_layers"] = [int(v) for v in cfg.get("midkey_layers", [12, 18, 24])]
    cfg["midkey_widths"] = [int(v) for v in cfg.get("midkey_widths", [16, 16, 32])]
    cfg["chunk_points"] = max(1, int(cfg.get("chunk_points", 4096)))
    cfg["force_lambda_zero"] = bool(cfg.get("force_lambda_zero", False))
    return cfg


def rng_fork(device=None):
    """Fork CPU torch RNG around new-module construction.

    The GSRC modules are built on CPU before ``model.cuda()``; only the CPU stream
    matters for their initial values.  Forking CUDA RNG here would touch every
    visible device and is deliberately avoided.
    """
    return torch.random.fork_rng(devices=[], enabled=True)


def _lowpass_3x3(x):
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    return F.avg_pool2d(padded, kernel_size=3, stride=1)


def _bilinear_from_pixels(feature_map, batch_index, view_index, uv):
    """Bilinear read at input pixels (u,v) from a [B,V,C,27,48] map.

    Pixel-centre convention consistent with DINO patch sampling: normalized image
    coordinate ``g=(u+0.5)/W*2-1`` with ``align_corners=False`` is equivalent to
    feature coordinate ``x=(u+0.5)/14-0.5``.  Border replication keeps reads near
    the outer patch cells finite; candidate legality is enforced separately.
    """
    m = uv.shape[0]
    channels = feature_map.shape[2]
    if m == 0:
        return feature_map.new_zeros((0, channels), dtype=torch.float32)
    u = uv[:, 0].to(torch.float32)
    v = uv[:, 1].to(torch.float32)
    x = (u + 0.5) / float(PATCH_SIZE) - 0.5
    y = (v + 0.5) / float(PATCH_SIZE) - 0.5
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    y = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    x0 = torch.floor(x).to(torch.long)
    y0 = torch.floor(y).to(torch.long)
    x1 = x0 + 1
    y1 = y0 + 1
    wx = (x - x0.to(torch.float32)).unsqueeze(-1)
    wy = (y - y0.to(torch.float32)).unsqueeze(-1)
    width, height = feature_map.shape[-1], feature_map.shape[-2]
    x0 = x0.clamp(0, width - 1)
    x1 = x1.clamp(0, width - 1)
    y0 = y0.clamp(0, height - 1)
    y1 = y1.clamp(0, height - 1)
    f00 = feature_map[batch_index, view_index, :, y0, x0].float()
    f01 = feature_map[batch_index, view_index, :, y0, x1].float()
    f10 = feature_map[batch_index, view_index, :, y1, x0].float()
    f11 = feature_map[batch_index, view_index, :, y1, x1].float()
    top = f00 + (f01 - f00) * wx
    bottom = f10 + (f11 - f10) * wx
    return top + (bottom - top) * wy


def _in_bounds(uv, height=IMAGE_H, width=IMAGE_W):
    return (torch.isfinite(uv).all(dim=-1) & (uv[..., 0] >= 0) & (uv[..., 0] < width)
            & (uv[..., 1] >= 0) & (uv[..., 1] < height))


def _ray_angles_torch(u, v, intr):
    fx, fy, cx, cy = (intr[..., i].to(torch.float32) for i in range(4))
    fx = torch.where(torch.isfinite(fx) & (fx.abs() > 1e-6), fx, torch.ones_like(fx))
    fy = torch.where(torch.isfinite(fy) & (fy.abs() > 1e-6), fy, torch.ones_like(fy))
    x = (u.float() - cx) / fx
    y = (v.float() - cy) / fy
    angle = torch.atan(torch.sqrt(x * x + y * y))
    return torch.nan_to_num(angle, nan=0.0, posinf=0.0, neginf=0.0)


def _geometry_torch(z_query, offsets, cand_uv, intr, d, abs_d, known):
    z = torch.nan_to_num(z_query.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    m, c = offsets.shape[:2]
    feats = torch.empty((m, c, 7), dtype=torch.float32, device=offsets.device)
    feats[..., 0] = offsets[..., 0].float() / float(PATCH_SIZE)
    feats[..., 1] = offsets[..., 1].float() / float(PATCH_SIZE)
    feats[..., 2] = torch.log1p(z)[:, None]
    feats[..., 3] = d
    feats[..., 4] = abs_d
    feats[..., 5] = known
    feats[..., 6] = _ray_angles_torch(cand_uv[..., 0], cand_uv[..., 1], intr[:, None, :])
    return torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


class GeometryScorer(nn.Module):
    """``S_geo = MLP(7 → 32 → 1)`` (GELU hidden, FP32)."""

    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, int(hidden)), nn.GELU(), nn.Linear(int(hidden), 1))

    def forward(self, features):
        return self.net(features).squeeze(-1)


class ReliabilityGate(nn.Module):
    """Lightweight 6-D reliability MLP → λ logit (bias -3) + zero-init gate increment."""

    def __init__(self, *, hidden=32, lambda_bias=-3.0):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(6, int(hidden)), nn.GELU())
        self.lambda_head = nn.Linear(int(hidden), 1)
        nn.init.zeros_(self.lambda_head.weight)
        nn.init.constant_(self.lambda_head.bias, float(lambda_bias))
        self.gate_increment = nn.Linear(int(hidden), 1)
        nn.init.zeros_(self.gate_increment.weight)
        nn.init.zeros_(self.gate_increment.bias)

    def forward(self, summary):
        hidden = self.hidden(summary)
        return torch.sigmoid(self.lambda_head(hidden)), self.gate_increment(hidden)


class OffsetPredictor(nn.Module):
    """Predict a per-anchor 2-D input-pixel residual; last layer zero-initialised."""

    def __init__(self, input_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(int(input_dim), int(hidden)), nn.GELU(),
                                 nn.Linear(int(hidden), 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


class GsrsNetwork(nn.Module):
    """GSRC candidate scorer and centre-preserving visual aggregation."""

    def __init__(self, point_channels, *, image_channels=IMAGE_CHANNELS, cfg=None,
                 classes=CLASSES, views=VIEWS):
        super().__init__()
        self.cfg = normalize_gsrc_config({"gsrc": dict(cfg or {}, enabled=True,
                                                       variant=(cfg or {}).get("variant", "D5"))})
        self.variant = self.cfg["variant"]
        self.dynamic = self.variant in ("D5", "D5-MidKey", "D5-J")
        self.midkey = self.variant == "D5-MidKey"
        self.image_channels = int(image_channels)
        self.views = int(views)
        self.key_dim = int(self.cfg["key_dim"])
        self.query_dim = int(self.cfg["query_dim"])
        self.max_offset_px = float(self.cfg["max_offset_px"])
        if self.key_dim != 64 or self.query_dim != 64:
            raise ValueError("GSRC protocol fixes Q/K dimension to 64")
        fine_channels = int(point_channels[-1])
        self.query = nn.Linear(fine_channels, self.query_dim)
        if self.midkey:
            layers = tuple(int(v) for v in self.cfg["midkey_layers"])
            widths = tuple(int(v) for v in self.cfg["midkey_widths"])
            if layers != (12, 18, 24) or widths != (16, 16, 32):
                raise ValueError(f"MidKey protocol fixes layers/widths (12,18,24)/(16,16,32), "
                                 f"got {layers}/{widths}")
            if sum(widths) != self.key_dim:
                raise ValueError("MidKey widths must sum to 64")
            self.midkey_reduce12 = nn.Conv2d(self.image_channels, widths[0], 1)
            self.midkey_reduce18 = nn.Conv2d(self.image_channels, widths[1], 1)
            self.midkey_sem24 = nn.Conv2d(self.image_channels, widths[2], 1)
        else:
            self.key_proj = nn.Conv2d(self.image_channels, self.key_dim, 1)
        self.geo_mlp = GeometryScorer(self.cfg["geo_hidden"])
        beta_raw = math.log(math.expm1(float(self.cfg["beta_init"])))
        self.beta_raw = nn.Parameter(torch.tensor(beta_raw, dtype=torch.float32))
        if self.dynamic:
            anchors = torch.tensor(self.cfg["anchors_px"], dtype=torch.float32)
            if tuple(anchors.shape) != (4, 2):
                raise ValueError("D5 requires exactly four anchors")
            self.register_buffer("anchors_px", anchors, persistent=False)
            self.offset_predictor = OffsetPredictor(self.query_dim * 6 + 7,
                                                    self.cfg["offset_hidden"])
        else:
            offsets = torch.tensor(self.cfg["offsets_px"], dtype=torch.float32)
            self.register_buffer("fixed_offsets_px", offsets, persistent=False)
        self.reliability = ReliabilityGate(hidden=self.cfg["reliability_hidden"],
                                           lambda_bias=self.cfg["lambda_bias_init"])
        self.force_lambda_zero = bool(self.cfg["force_lambda_zero"])
        self._midkey_tap = None
        self.last_tap_calls = {}
        self.last_maps_source = "upstream_get_image_feat"

    # ------------------------------------------------------------------ properties
    @property
    def beta(self):
        return F.softplus(self.beta_raw)

    def describe(self):
        return {
            "variant": self.variant,
            "candidate_count": 9 if self.variant == "F9" else (
                5 if self.variant in ("F5", "D5", "D5-MidKey", "D5-J") else 1),
            "dynamic": self.dynamic,
            "midkey": self.midkey,
            "key_dim": self.key_dim,
            "query_dim": self.query_dim,
            "max_offset_px": self.max_offset_px,
            "anchors_px": self.cfg.get("anchors_px") if self.dynamic else None,
            "midkey_layers": self.cfg["midkey_layers"] if self.midkey else None,
            "midkey_widths": self.cfg["midkey_widths"] if self.midkey else None,
            "value_sampling": "bilinear at (u+0.5)/14-0.5; centre value is upstream exact",
            "lambda_init": float(torch.sigmoid(torch.tensor(self.cfg["lambda_bias_init"]))),
            "gate_increment_zero_init": True,
            "force_lambda_zero": bool(self.force_lambda_zero),
            "parameters": int(sum(p.numel() for p in self.parameters())),
        }

    # ------------------------------------------------------------------ feature maps
    def _image_maps(self, api, backbone, data):
        """Return ``(value_map, mid_maps, patch_size)`` from exactly one DINO forward."""
        encoder = backbone.img_enc
        if not self.midkey:
            self.last_maps_source = "api.get_image_feat"
            maps, _, patch = api.get_image_feat(encoder, data)
            return maps, None, patch
        from experiments.v3.conditions.visual_conditions import DinoIntermediateTap

        images = data["image"]
        if images.dim() == 5:
            batch, views = int(images.shape[0]), int(images.shape[1])
            flat_images = images.reshape(batch * views, *images.shape[-3:])
        else:
            raise ValueError(f"GSRC expects image [B,V,C,H,W], got {tuple(images.shape)}")
        layers = tuple(int(v) for v in self.cfg["midkey_layers"])
        tap = self._midkey_tap
        if tap is None or getattr(tap, "encoder", None) is not encoder:
            tap = DinoIntermediateTap(encoder, layers, grid=(27, 48),
                                      channels=self.image_channels, input_hw=(IMAGE_H, IMAGE_W))
            self._midkey_tap = tap
        with tap.capture() as store:
            final_map, _cls = encoder(flat_images)
        mids = tap.read(store, batch * views)
        self.last_tap_calls = dict(tap.calls)
        if not torch.is_tensor(final_map):
            raise TypeError("DINO encoder returned a non-tensor final map")
        if final_map.dim() != 4 or tuple(final_map.shape[1:]) != (self.image_channels, 27, 48):
            raise ValueError(f"unexpected final DINO map shape {tuple(final_map.shape)}")
        value_map = final_map.reshape(batch, views, *final_map.shape[1:])
        self.last_maps_source = "single_dino_forward_with_midkey_hooks"
        return value_map, mids, patch_size_of(encoder)

    def key_map(self, value_map, mids):
        if value_map.dim() != 5:
            raise ValueError(f"value_map must be [B,V,C,H,W], got {tuple(value_map.shape)}")
        batch, views = int(value_map.shape[0]), int(value_map.shape[1])
        if self.midkey:
            f12, f18, f24 = (mids[12], mids[18], mids[24])
            r12 = self.midkey_reduce12(f12)
            r18 = self.midkey_reduce18(f18)
            s24 = self.midkey_sem24(f24)
            h12 = r12 - _lowpass_3x3(r12)
            h18 = r18 - _lowpass_3x3(r18)
            key = torch.cat((h12, h18, s24), dim=1).float()
            return key.reshape(batch, views, self.key_dim, *key.shape[-2:])
        flat = value_map.reshape(batch * views, *value_map.shape[-3:])
        projected = self.key_proj(flat).float()
        return projected.reshape(batch, views, self.key_dim, *projected.shape[-2:])

    # ------------------------------------------------------------------ depth support
    def _independent_depth(self, z, oid, cand_uv, legal, bidx, vidx, depth_min, depth_src):
        """Torch version of independent 3x3 depth support for candidate pixels."""
        min1, min2 = depth_min[:, :, 0], depth_min[:, :, 1]
        src1, src2 = depth_src[:, :, 0].long(), depth_src[:, :, 1].long()
        m, candidates = cand_uv.shape[:2]
        device = cand_uv.device
        best = torch.full((m, candidates), float("inf"), dtype=torch.float32, device=device)
        finite_uv = torch.isfinite(cand_uv).all(dim=-1)
        u = torch.where(finite_uv, cand_uv[..., 0].float(), torch.zeros_like(cand_uv[..., 0], dtype=torch.float32))
        v = torch.where(finite_uv, cand_uv[..., 1].float(), torch.zeros_like(cand_uv[..., 1], dtype=torch.float32))
        base_x = torch.floor(u).long()
        base_y = torch.floor(v).long()
        oid = oid.long().view(m, 1)
        for dy in (-1, 0, 1):
            yy = (base_y + dy).clamp(0, min1.shape[-2] - 1)
            for dx in (-1, 0, 1):
                xx = (base_x + dx).clamp(0, min1.shape[-1] - 1)
                # advanced indexing: [B,V,H,W] with [m,1] selectors -> [m,C]
                b = bidx.view(m, 1).expand_as(yy)
                vw = vidx.view(m, 1).expand_as(yy)
                d1 = min1[b, vw, yy, xx].float()
                d2 = min2[b, vw, yy, xx].float()
                s1 = src1[b, vw, yy, xx]
                s2 = src2[b, vw, yy, xx]
                choose = torch.where((s1 != oid) & torch.isfinite(d1), d1,
                                     torch.where((s2 != oid) & torch.isfinite(d2), d2,
                                                 torch.full_like(d1, float("inf"))))
                best = torch.minimum(best, choose)
        known = torch.isfinite(best) & (best > 0) & legal & finite_uv
        z_ind = torch.where(known, best, torch.full_like(best, float("inf")))
        return z_ind, known

    # ------------------------------------------------------------------ chunk
    def _chunk(self, rows, *, data, level_feats, visual_center, last_view, center_uv,
               z_cam, original_id, intr_all, frame_slots, value_map, key_map,
               mean_map, gx_map, gy_map, depth_min, depth_src):
        """Process one chunk of supported points; returns corrected values + diagnostics."""
        device = value_map.device
        m = rows.numel()
        f3 = level_feats[-1][rows]
        q = self.query(f3).float()
        bidx = frame_slots[rows].long()
        vidx = last_view[rows].long()
        uv0 = center_uv[rows, vidx].float()
        z = z_cam[rows, vidx].float()
        oid = original_id[rows].long()
        intr = intr_all[bidx, vidx].float()
        dtype = visual_center.dtype
        center_value = visual_center[rows].float()  # [m,1024] FP32 for stable mixing

        if self.dynamic:
            anchors = self.anchors_px.to(device=device, dtype=torch.float32)  # [4,2]
            anchor_uv = uv0[:, None, :] + anchors[None, :, :]
            k_anchor = torch.stack([_bilinear_from_pixels(key_map, bidx, vidx, anchor_uv[:, i])
                                    for i in range(4)], dim=1)
            k_center = _bilinear_from_pixels(key_map, bidx, vidx, uv0)
            k_mean = torch.stack([_bilinear_from_pixels(mean_map, bidx, vidx, anchor_uv[:, i])
                                  for i in range(4)], dim=1)
            gx_a = torch.stack([_bilinear_from_pixels(gx_map, bidx, vidx, anchor_uv[:, i])
                                for i in range(4)], dim=1)
            gy_a = torch.stack([_bilinear_from_pixels(gy_map, bidx, vidx, anchor_uv[:, i])
                                for i in range(4)], dim=1)
            local_diff = k_anchor - k_mean
            legal_anchor = _in_bounds(anchor_uv)
            z_ind_a, known_a = self._independent_depth(z, oid, anchor_uv, legal_anchor,
                                                       bidx, vidx, depth_min, depth_src)
            d_a, ad_a, kn_a = self._depth_terms(z, z_ind_a, known_a)
            geom_a = _geometry_torch(z, anchors[None].expand(m, -1, -1), anchor_uv,
                                     intr, d_a, ad_a, kn_a)
            q_expand = q[:, None, :].expand(m, 4, -1)
            k_center_expand = k_center[:, None, :].expand(m, 4, -1)
            predictor_input = torch.cat((q_expand, k_anchor, k_center_expand, local_diff,
                                         gx_a, gy_a, geom_a), dim=-1)
            with torch.autocast(device.type, enabled=False):
                predicted = self.offset_predictor(predictor_input.float())
                anchor_norm = (anchors / self.max_offset_px).clamp(-0.999, 0.999)
                base = torch.atanh(anchor_norm)[None, :, :]
                dynamic_offsets = self.max_offset_px * torch.tanh(base + predicted.float())
            offsets = torch.cat((torch.zeros((m, 1, 2), dtype=torch.float32, device=device),
                                 dynamic_offsets), dim=1)
        else:
            offsets = self.fixed_offsets_px.to(device=device, dtype=torch.float32)[None].expand(m, -1, -1)

        cand_uv = uv0[:, None, :] + offsets
        legal = _in_bounds(cand_uv)
        # The centre candidate must remain legal for every supported point.  If a
        # malformed batch violates this, keep the point on the exact centre path.
        center_ok = legal[:, 0]
        legal = torch.cat((center_ok[:, None], legal[:, 1:]), dim=1)
        z_ind, known = self._independent_depth(z, oid, cand_uv, legal, bidx, vidx,
                                               depth_min, depth_src)
        d, ad, kn = self._depth_terms(z, z_ind, known)
        geom7 = _geometry_torch(z, offsets, cand_uv, intr, d, ad, kn)

        # keys at all candidates (centre bilinear at the same pixel mapping)
        k_cand = torch.stack([_bilinear_from_pixels(key_map, bidx, vidx, cand_uv[:, c])
                              for c in range(cand_uv.shape[1])], dim=1)
        with torch.autocast(device.type, enabled=False):
            s_geo = self.geo_mlp(geom7.float())
            s_sem = torch.einsum("md,mcd->mc", q.float(), k_cand.float()) / math.sqrt(float(self.key_dim))
            beta = self.beta.float()
            s_pos = -beta * (offsets.float() ** 2).sum(dim=-1) / (self.max_offset_px ** 2)
            scores = s_sem.float() + s_geo.float() + s_pos.float()
            scores = torch.where(legal, scores, torch.full_like(scores, float("-inf")))
            weights = torch.softmax(scores, dim=-1)
            weights = torch.where(legal, weights, torch.zeros_like(weights))
            # Softmax over only the centre when every other candidate is illegal.
            single = (legal.sum(dim=-1) == 1) | ~center_ok
            onehot = torch.zeros_like(weights)
            onehot[:, 0] = 1.0
            weights = torch.where(single[:, None], onehot, weights)

            # Value aggregation: weighted sum of 1024-D candidate features.  The
            # centre weight multiplies the exact upstream centre value.
            f_match = weights[:, 0:1] * center_value
            for c in range(1, cand_uv.shape[1]):
                v_c = _bilinear_from_pixels(value_map, bidx, vidx, cand_uv[:, c]).float()
                f_match = f_match + weights[:, c:c + 1] * v_c

            # Reliability summary (detached; λ MLP learns its own calibration).
            safe_z = z.clamp_min(0.0)
            dist_norm = (safe_z / 40.0).detach()
            best_score = scores.masked_fill(~legal, float("-inf")).max(dim=-1).values
            gap = (best_score - scores[:, 0]).detach()
            logw = torch.where(weights > 0, weights.clamp_min(1e-12).log(), torch.zeros_like(weights))
            entropy = (-(weights * logw).sum(dim=-1) / math.log(float(weights.shape[-1]))).detach()
            valid_count = legal.sum(dim=-1).clamp_min(1)
            support_rate = ((known & legal).sum(dim=-1).float() / valid_count.float()).detach()
            known_d = torch.where(known & legal, d.float(), torch.zeros_like(d))
            known_count = (known & legal).sum(dim=-1)
            d_hi = torch.where(known & legal, d.float(), torch.full_like(d, float("-inf"))).max(dim=-1).values
            d_lo = torch.where(known & legal, d.float(), torch.full_like(d, float("inf"))).min(dim=-1).values
            depth_span = torch.where(known_count >= 2, d_hi - d_lo, torch.zeros_like(d_hi)).clamp(0.0, 32.0).detach()
            cos = (F.normalize(center_value, dim=-1, eps=1e-8)
                   * F.normalize(f_match, dim=-1, eps=1e-8)).sum(dim=-1).clamp(-1.0, 1.0)
            feature_diff = (1.0 - cos).detach()
            summary = torch.stack((dist_norm, gap.clamp(-32.0, 32.0), entropy, support_rate,
                                   depth_span, feature_diff), dim=-1).float()
            lam, gate_inc = self.reliability(summary)
            if self.force_lambda_zero:
                lam = torch.zeros_like(lam)
                f_corr = center_value
            else:
                f_corr = center_value + lam * (f_match - center_value)

        # diagnostics (detached, device scalars or vectors passed to telemetry)
        diag = {
            "lambda": lam.detach().squeeze(-1),
            "center_weight": weights[:, 0].detach(),
            "entropy": entropy.detach(),
            "valid_candidates": valid_count.detach(),
            "depth_support_rate": support_rate.detach(),
            "depth_span": depth_span.detach(),
            "feature_diff": feature_diff.detach(),
            "gap": gap.detach(),
            "gate_increment": gate_inc.detach().squeeze(-1),
            "sem_scale": s_sem.detach().abs().masked_fill(~legal, 0.0),
            "geo_scale": s_geo.detach().abs().masked_fill(~legal, 0.0),
            "pos_scale": s_pos.detach().abs().masked_fill(~legal, 0.0),
            "offsets": offsets.detach(),
            "legal": legal.detach(),
        }
        return f_corr.to(dtype), diag, gate_inc

    @staticmethod
    def _depth_terms(z, z_ind, known):
        if z.dim() == 1 and z_ind.dim() == 2:
            z = z.unsqueeze(-1)
        z_safe = torch.where(torch.isfinite(z) & (z > 0), z.float(), torch.zeros_like(z, dtype=torch.float32))
        z_ind_safe = torch.where(known & torch.isfinite(z_ind), z_ind.float(), z_safe)
        tau = G.TAU_INTERCEPT + G.TAU_SLOPE * z_safe
        raw = (z_safe - z_ind_safe) / tau.clamp_min(1e-6)
        raw = torch.where(known & torch.isfinite(raw), raw, torch.zeros_like(raw)).float()
        return raw, raw.abs(), known.float()

    # ------------------------------------------------------------------ run
    def _prepare_key_maps(self, value_map, mids):
        key_map = self.key_map(value_map, mids)
        if self.dynamic:
            shape = key_map.shape
            flat = key_map.reshape(-1, shape[2], shape[3], shape[4])
            padded = F.pad(flat, (1, 1, 1, 1), mode="replicate")
            mean_map = F.avg_pool2d(padded, 3, stride=1).reshape(shape)
            gx = ((padded[:, :, 1:-1, 2:] - padded[:, :, 1:-1, :-2]) * 0.5).reshape(shape)
            gy = ((padded[:, :, 2:, 1:-1] - padded[:, :, :-2, 1:-1]) * 0.5).reshape(shape)
            return key_map, mean_map.contiguous(), gx.contiguous(), gy.contiguous()
        return key_map, None, None, None

    def forward(self, data, *, level_feats, visual_center, valid_views, value_map, mids):
        device = value_map.device
        own = valid_views.any(dim=-1)
        support_rows = own.nonzero(as_tuple=True)[0]
        count = len(valid_views)
        key_map, mean_map, gx_map, gy_map = self._prepare_key_maps(value_map, mids)

        # frame slot per point: always original-frame boundaries (Mix3D-safe)
        original_offsets = data.get("unmix3d_offset", data["offset"]).to(device=device, dtype=torch.long)
        counts = torch.diff(torch.cat([original_offsets.new_zeros(1), original_offsets]))
        frame_slots = torch.repeat_interleave(torch.arange(len(original_offsets), device=device), counts)
        if int(frame_slots.numel()) != count:
            raise RuntimeError(f"original-frame boundaries cover {int(frame_slots.numel())} points, "
                               f"batch has {count}")
        if int(value_map.shape[0]) != len(original_offsets):
            raise RuntimeError(f"image batch {int(value_map.shape[0])} != original frames {len(original_offsets)}")
        views = valid_views.shape[1]
        if views != self.views:
            raise ValueError(f"expected {self.views} views, got {views}")
        last_view = (self.views - 1) - valid_views.flip(1).to(torch.long).argmax(dim=-1)
        center_uv = data["image_coord"].float()
        z_cam = data["gsrc_cam_z"].float()
        original_id = data["gsrc_original_id"].long()
        intr_all = data["gsrc_intrinsics"].float()
        depth_min = data["gsrc_depth_min"].float()
        depth_src = data["gsrc_depth_src"].long()
        if depth_min.shape[:2] != (len(original_offsets), views) or depth_src.shape != depth_min.shape:
            raise ValueError(f"depth maps shape {tuple(depth_min.shape)} does not match "
                             f"frames/views {(len(original_offsets), views)}")

        corrected = torch.zeros((count, value_map.shape[2]), dtype=visual_center.dtype, device=device)
        gate_inc_full = torch.zeros((count, 1), dtype=torch.float32, device=device)
        diag_parts = {key: [] for key in ("lambda", "center_weight", "entropy", "valid_candidates",
                                           "depth_support_rate", "depth_span", "feature_diff",
                                           "gap", "gate_increment", "sem_scale", "geo_scale",
                                           "pos_scale")}
        offset_parts = []
        legal_parts = []
        chunk = int(self.cfg["chunk_points"])
        for start in range(0, len(support_rows), chunk):
            rows = support_rows[start:start + chunk]
            if len(rows) == 0:
                continue
            f_corr, diag, live_gate_inc = self._chunk(
                rows, data=data, level_feats=level_feats, visual_center=visual_center,
                last_view=last_view, center_uv=center_uv, z_cam=z_cam,
                original_id=original_id, intr_all=intr_all, frame_slots=frame_slots,
                value_map=value_map, key_map=key_map, mean_map=mean_map,
                gx_map=gx_map, gy_map=gy_map, depth_min=depth_min, depth_src=depth_src)
            corrected = corrected.index_copy(0, rows, f_corr)
            gate_inc_full = gate_inc_full.index_copy(0, rows, live_gate_inc.float())
            for key in diag_parts:
                if key in diag:
                    diag_parts[key].append(diag[key])
            offset_parts.append(diag["offsets"])
            legal_parts.append(diag["legal"])

        if len(offset_parts):
            offsets_all = torch.cat(offset_parts, dim=0)
            legal_all = torch.cat(legal_parts, dim=0)
            diag_flat = {key: (torch.cat(parts, dim=0) if parts else None)
                         for key, parts in diag_parts.items()}
        else:
            # Every supported point can be absent (e.g. none condition).  Touch the
            # new parameters so DDP (find_unused_parameters=False) still sees them.
            keepalive = sum(parameter.sum() * 0.0 for parameter in self.parameters())
            corrected = corrected + keepalive.to(corrected.dtype)
            offsets_all = None
            legal_all = None
            diag_flat = {key: None for key in diag_parts}
        return {
            "visual": corrected,
            "gate_increment": gate_inc_full,
            "supported_rows": support_rows,
            "offsets": offsets_all,
            "legal": legal_all,
            "diag": diag_flat,
            "key_map_shape": tuple(key_map.shape),
            "value_map_shape": tuple(value_map.shape),
        }


def patch_size_of(encoder):
    patch = getattr(encoder, "patch_size", None)
    if patch is None:
        patch = getattr(getattr(encoder, "vit", None), "patch_embed", None)
        patch = getattr(patch, "patch_size", None)
        patch = patch[0] if isinstance(patch, (tuple, list)) else patch
    if patch is None:
        return PATCH_SIZE
    return int(patch)


def _collect_maps_and_center(api, backbone, data, network, image_channels):
    """GSRC replacement for F05a ``_collect_visual`` that also returns maps/mid maps."""
    value_map, mids, patch = network._image_maps(api, backbone, data)
    if not torch.is_tensor(patch):
        patch = int(patch)
    else:
        patch = int(patch)
    valid_views = f05a.point_validity(data["image_coord"], data["image_mask"], value_map, patch)
    if valid_views.shape[1] != VIEWS:
        raise ValueError(f"protocol requires six cameras, got {valid_views.shape[1]}")
    own = valid_views.any(dim=-1)
    view_counts = valid_views.sum(dim=-1)
    count = len(own)
    if count != int(len(data["coord"])):
        raise RuntimeError("visual points and point cloud disagree")
    coord = data["image_coord"]
    safe_coord = torch.where(valid_views.unsqueeze(-1) & torch.isfinite(coord),
                             coord, torch.zeros_like(coord))
    visual_center = api.assign_image_feat(
        dict(data, image_coord=safe_coord, image_mask=valid_views), value_map, patch, None)
    if visual_center.shape != (count, image_channels):
        raise RuntimeError(f"unexpected centre visual shape {tuple(visual_center.shape)}")
    return visual_center, own, view_counts, valid_views, value_map, mids


def gsrc_scalar_diagnostics(gsrc_out, *, beta, forced_lambda_zero):
    """Aggregate detached per-point diagnostics into device scalars for telemetry."""
    diag = gsrc_out["diag"]
    out = {}
    supported = int(len(gsrc_out["supported_rows"]))
    out["lab_gsrc_valid_points"] = torch.as_tensor(float(supported), device=gsrc_out["visual"].device)
    def mean_abs(name):
        value = diag.get(name)
        if value is None or value.numel() == 0:
            return torch.zeros((), device=gsrc_out["visual"].device)
        return value.detach().float().mean()
    for name in ("lambda", "center_weight", "entropy", "depth_support_rate",
                 "depth_span", "feature_diff", "gap", "gate_increment", "valid_candidates"):
        value = diag.get(name)
        if value is not None and value.numel():
            out[f"lab_gsrc_{name}_mean"] = value.detach().float().mean()
            if name in ("lambda", "center_weight", "entropy"):
                out[f"lab_gsrc_{name}_std"] = value.detach().float().std(unbiased=False)
    for name in ("sem_scale", "geo_scale", "pos_scale"):
        value = diag.get(name)
        if value is not None and value.numel():
            out[f"lab_gsrc_{name}_mean"] = value.detach().float().mean()
    offsets = gsrc_out.get("offsets")
    legal = gsrc_out.get("legal")
    if offsets is not None and offsets.numel():
        # offsets includes the fixed centre (zero).  Non-centre offsets are the
        # dynamic/fixed candidates that actually move; report both.
        moving = offsets[:, 1:, :]
        norm = torch.linalg.vector_norm(moving.float(), dim=-1)
        abs_values = norm.reshape(-1)
        out["lab_gsrc_offset_abs_mean"] = abs_values.mean()
        if abs_values.numel() >= 1:
            try:
                out["lab_gsrc_offset_abs_p90"] = torch.quantile(abs_values, 0.90)
            except RuntimeError:
                out["lab_gsrc_offset_abs_p90"] = abs_values.mean()
            out["lab_gsrc_offset_saturation_rate"] = (
                abs_values > 0.95 * float(G.PATCH_SIZE)).float().mean()
        # pairwise distances among moving candidates (mean over points) + overlap
        if moving.shape[1] >= 2:
            deltas = moving[:, :, None, :] - moving[:, None, :, :]
            distances = torch.linalg.vector_norm(deltas.float(), dim=-1)
            pair_mask = torch.triu(torch.ones(moving.shape[1], moving.shape[1], dtype=torch.bool,
                                              device=moving.device), diagonal=1)
            pair_dist = distances[:, pair_mask]
            out["lab_gsrc_pairwise_distance_mean"] = pair_dist.mean()
            out["lab_gsrc_pairwise_distance_min"] = pair_dist.min()
            out["lab_gsrc_overlap_rate"] = (pair_dist < 1.0).float().mean()
        out["lab_gsrc_candidates_mean"] = torch.as_tensor(
            float(offsets.shape[1]), device=offsets.device)
        if legal is not None:
            valid_ratio = legal.float().mean()
            out["lab_gsrc_candidate_valid_ratio"] = valid_ratio
    else:
        out["lab_gsrc_valid_points"] = torch.zeros((), device=gsrc_out["visual"].device)
    out["lab_gsrc_beta"] = beta.detach().float().reshape(())
    out["lab_gsrc_forced_lambda_zero"] = torch.as_tensor(
        float(bool(forced_lambda_zero)), device=gsrc_out["visual"].device)
    return out


def install(model, api, *, loss_weight=0.5, gsrc=None, width=32, hidden=64,
            image_channels=None, conditions=()):
    """Install F05a host, then GSRC when ``gsrc.enabled``.

    Returns the F05a ``PointIndependentCorrection`` (kept as ``model.lab_correction``);
    the GSRC network, when present, is ``model.lab_gsrc``.  For B0/B0-J this is
    exactly the untouched F05a installation.
    """
    if gsrc is None:
        gsrc = {"enabled": False, "variant": "B0"}
    cfg = normalize_gsrc_config(protocol_or_block={"gsrc": gsrc})
    baseline = not bool(cfg.get("enabled", False))
    if baseline:
        model.lab_gsrc = None
        return f05a.install(model, api, loss_weight=loss_weight, width=width, hidden=hidden,
                            image_channels=image_channels, conditions=conditions)

    # 1) untouched F05a installation (same RNG consumption/order as B0)
    correction = f05a.install(model, api, loss_weight=loss_weight, width=width, hidden=hidden,
                              image_channels=image_channels, conditions=conditions)
    backbone = model.backbone
    if image_channels is None:
        image_channels = int(backbone.img_enc.output_channels)
    image_channels = int(image_channels)
    point_channels = tuple(int(layer.proj[0].out_features) for layer in
                           [layer for layer in backbone.dec.modules()
                            if isinstance(layer, api.SerializedUnpooling)])
    # 2) new GSRC modules: save/restore global RNG so shared initialisation and
    #    subsequent data/dropout streams are untouched by the extra parameters.
    with rng_fork():
        network = GsrsNetwork(point_channels, image_channels=image_channels, cfg=cfg)
    model.lab_gsrc = network
    model.lab_gsrc_config = network.cfg
    model.lab_fusion = dict(model.lab_fusion)
    model.lab_fusion["gsrc"] = network.describe()
    model.lab_gsrc_parameters = int(sum(p.numel() for p in network.parameters()))

    def forward(self, data):
        level_feats, inverses = f05a._run_point_backbone(self, api, data)
        point_logits = self.seg_head(level_feats[-1])
        point_count = int(len(data["coord"]))
        if level_feats[-1].shape[0] != point_count:
            raise RuntimeError("finest decoder rows != input points; per-point mask assumption broken")
        sizes = [int(feat.shape[0]) for feat in level_feats]
        cells = f05a.ancestor_cells(inverses, sizes)
        network = self.lab_gsrc
        visual_center, own, view_counts, valid_views, value_map, mids = _collect_maps_and_center(
            api, self.backbone, data, network, self.lab_image_channels)
        gsrc_out = network(data, level_feats=level_feats, visual_center=visual_center,
                           valid_views=valid_views, value_map=value_map, mids=mids)
        visual = gsrc_out["visual"]
        gate_increment = gsrc_out["gate_increment"]
        pooled, observed = f05a._pool_visual(visual, own, cells, sizes)

        # F05a correction with the *original* gate logit plus a zero-initialised
        # reliability increment (initial gate calculation is unchanged).
        base = self.lab_correction
        hidden, _parts = base.encode(level_feats, pooled, observed, cells)
        with torch.autocast(hidden.device.type, enabled=False):
            delta = base.delta(hidden)
            entropy = f05a.point_head_entropy(point_logits).to(hidden.dtype)
            views = (view_counts.float() / base.views).clamp(0.0, 1.0).unsqueeze(-1).detach()
            gate_logit = base.gate(torch.cat((hidden, entropy, views.to(hidden.dtype)), dim=1))
            gate_logit = gate_logit + gate_increment.to(hidden.dtype)
            gate = torch.sigmoid(gate_logit)
            correction_value = delta * gate * own.float().unsqueeze(-1)
        fused_logits = torch.where(own.unsqueeze(-1), point_logits + correction_value.to(point_logits.dtype),
                                   point_logits)

        changed = fused_logits.detach().argmax(-1) != point_logits.detach().argmax(-1)
        inside = (changed & own).sum()
        outside = (changed & ~own).sum()
        if bool(outside.detach()):
            raise RuntimeError(f"GSRC changed {int(outside.detach())} points without visual support")

        result = {
            "seg_logits": fused_logits,
            "point_logits": point_logits,
            "correction_mask": own.detach(),
            "correction_views": valid_views.detach(),
            "correction_gate": gate.detach(),
            "lab_corrected_points": inside.detach(),
            "lab_outside_changes": outside.detach(),
            "lab_gate_mean": gate.detach().mean(),
            "lab_valid_points": own.detach().sum().float(),
            "gsrc_diagnostics": {key: (value.detach() if torch.is_tensor(value) else value)
                                 for key, value in gsrc_out["diag"].items() if torch.is_tensor(value)},
            "gsrc_supported_rows": gsrc_out["supported_rows"].detach(),
            "gsrc_offsets": (None if gsrc_out["offsets"] is None else gsrc_out["offsets"].detach()),
            "gsrc_legal": (None if gsrc_out["legal"] is None else gsrc_out["legal"].detach()),
        }
        result.update(gsrc_scalar_diagnostics(gsrc_out, beta=network.beta,
                                              forced_lambda_zero=network.force_lambda_zero))
        for index, (rows, valid) in enumerate(zip(sizes, observed)):
            result[f"lab_layer_rows_{f05a.LEVEL_NAMES[index]}"] = torch.as_tensor(
                float(rows), device=fused_logits.device)
            result[f"lab_layer_valid_{f05a.LEVEL_NAMES[index]}"] = valid.detach().sum().float()
        if self.training:
            target = data["segment"].reshape(-1)
            fused_loss = self.criteria(fused_logits, target)
            point_loss = self.criteria(point_logits, target)
            loss = fused_loss + self.lab_point_loss_weight * point_loss
            result["loss"] = loss
            result["lab_fused_loss"] = fused_loss.detach()
            result["lab_point_loss"] = point_loss.detach()
            result["lab_point_loss_weighted"] = (self.lab_point_loss_weight * point_loss).detach()
        else:
            result["loss"] = fused_logits.new_zeros(())
        return result

    model.forward = MethodType(forward, model)
    return correction


__all__ = [
    "DEFAULT_GSRC", "F9_OFFSETS", "F5_OFFSETS", "D5_ANCHORS", "GeometryScorer",
    "ReliabilityGate", "OffsetPredictor", "GsrsNetwork", "normalize_gsrc_config",
    "install", "gsrc_scalar_diagnostics", "patch_size_of", "_bilinear_from_pixels",
]
