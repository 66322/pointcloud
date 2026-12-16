"""PT-GEOM-01 & PT-GEOM-02 core blocks and drop-in PTv3 installer.

1. ``GeoModLocalBlock``:
   3x3x3 Submanifold Sparse Convolution (spconv or pure-torch exact 27-neighbor backend)
   + FiLM channel affine modulation driven by 9-D continuous local geometric anisotropy
   (Linearity / Planarity / Sphericity / |n_z| / sub-voxel offset). Strictly zero-initialized
   affine head => exact identity to standard LocalConvolutionBlock at step 0.
2. ``PointROPERegionAttention``:
   4x4x4 coarse same-frame region summary cross-attention equipped with parameter-free
   3D Cartesian PointROPE (LitePT CVPR 2026) + range-adaptive distance bias, zero-init residual.
3. ``BoundaryCompetitiveUnpool``:
   Parent-child unpooling (20->10, 10->5 cm) with intra-parent competitive boundary saliency
   attention (separating minority thin foreground children from dominant background mean),
   strictly Mix3D frame-safe and zero-initialized.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
LOCAL_GLOBAL = HERE.parent / "local_global_encoder"
if str(LOCAL_GLOBAL) not in sys.path:
    sys.path.insert(0, str(LOCAL_GLOBAL))

import model as e_model  # noqa: E402  reuses spconv / TorchSubmanifold3x3 & frame_ranges

from geometry_ops import (  # noqa: E402
    apply_point_rope_3d,
    compute_local_anisotropy,
    frame_ids_from_offset,
    scatter_softmax,
)


class GeoModLocalBlock(nn.Module):
    """PT-GEOM-01 Shallow Block: SubMConv3x3 + Continuous Local Anisotropy FiLM Modulation."""

    def __init__(
        self,
        channels: int,
        grid_size: float,
        backend: str = "torch",
        *,
        mlp_ratio: float = 4.0,
        indice_key: Optional[str] = None,
        use_geom_mod: bool = True,
        norm1: Optional[nn.Module] = None,
        norm2: Optional[nn.Module] = None,
        mlp: Optional[nn.Module] = None,
        drop_path: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.channels = int(channels)
        self.grid_size = float(grid_size)
        self.use_geom_mod = bool(use_geom_mod)

        self.norm1 = norm1 if norm1 is not None else nn.LayerNorm(channels)
        self.conv = e_model.build_submanifold(channels, backend, indice_key or f"geomod_{channels}")
        self.norm_local = nn.BatchNorm1d(channels)
        self.channel_mix = nn.Linear(channels, channels)
        self.norm2 = norm2 if norm2 is not None else nn.LayerNorm(channels)
        self.mlp = mlp if mlp is not None else nn.Sequential(
            nn.Linear(channels, int(channels * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(channels * mlp_ratio), channels),
        )
        self.drop_path = drop_path if drop_path is not None else nn.Identity()

        if self.use_geom_mod:
            self.geom_film = nn.Sequential(
                nn.Linear(9, 32),
                nn.GELU(),
                nn.Linear(32, channels * 2),
            )
            # Zero-init FiLM head => gamma=0, beta=0 => exact identity to discrete E block at step 0!
            nn.init.zeros_(self.geom_film[-1].weight)
            nn.init.zeros_(self.geom_film[-1].bias)
        else:
            self.geom_film = None

        self.last_diagnostics: Dict[str, float] = {}

    def forward(self, point: dict) -> dict:
        feat = point["feat"]
        grid_coord = point["grid_coord"]
        offset = point.get("offset")
        coord = point.get("coord")

        h = self.conv(self.norm1(feat), grid_coord, offset)
        h = self.norm_local(h)

        if self.geom_film is not None and coord is not None:
            frames = point.get("source_frame")
            desc, geo_stats = compute_local_anisotropy(
                coord, grid_coord, offset, self.grid_size, neighborhood_stride=2, frames=frames
            )
            film = self.geom_film(desc.to(h.dtype))
            gamma, beta = film.chunk(2, dim=-1)
            h = h * (1.0 + torch.tanh(gamma)) + beta
            with torch.no_grad():
                lin_m = desc[:, 3] > 0.5
                pln_m = desc[:, 4] > 0.5
                self.last_diagnostics = {
                    **geo_stats,
                    "gamma_abs_mean": float(gamma.detach().abs().mean()),
                    "beta_abs_mean": float(beta.detach().abs().mean()),
                    "gamma_linear_mean": float(gamma.detach()[lin_m].abs().mean()) if bool(lin_m.any()) else 0.0,
                    "gamma_planar_mean": float(gamma.detach()[pln_m].abs().mean()) if bool(pln_m.any()) else 0.0,
                }

        h = self.channel_mix(F.gelu(h))
        feat = feat + self.drop_path(h)
        feat = feat + self.drop_path(self.mlp(self.norm2(feat)))
        point["feat"] = feat
        if "sparse_conv_feat" in point and hasattr(point["sparse_conv_feat"], "replace_feature"):
            point["sparse_conv_feat"] = point["sparse_conv_feat"].replace_feature(feat)
        return point


class PointROPERegionAttention(nn.Module):
    """PT-GEOM-01 Deep Cross-Window Block: 4x4x4 Region Summary Cross-Attention with 3D PointROPE."""

    def __init__(
        self,
        channels: int,
        *,
        kv_dim: int = 96,  # Divisible by 6*num_heads (4 heads * 24 dim/head -> 4 pairs/axis!)
        num_heads: int = 4,
        region_stride: int = 4,
    ):
        super().__init__()
        if kv_dim % (num_heads * 6) != 0:
            raise ValueError(f"kv_dim ({kv_dim}) must be divisible by 6 * num_heads ({6 * num_heads})")
        self.channels = int(channels)
        self.kv_dim = int(kv_dim)
        self.num_heads = int(num_heads)
        self.head_dim = kv_dim // num_heads
        self.region_stride = int(region_stride)

        self.norm = nn.LayerNorm(channels)
        self.q_proj = nn.Linear(channels, kv_dim, bias=False)
        self.k_proj = nn.Linear(channels, kv_dim, bias=False)
        self.v_proj = nn.Linear(channels, kv_dim, bias=False)
        self.dist_scale = nn.Parameter(torch.zeros(num_heads))
        self.out_proj = nn.Linear(kv_dim, channels)
        # Strict zero-init residual output
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.last_diagnostics: Dict[str, float] = {}

    def forward(self, point: dict) -> dict:
        feat = point["feat"]
        coord = point["coord"]
        grid_coord = point["grid_coord"]
        offset = point.get("offset")
        n = int(feat.shape[0])
        if n == 0:
            return point

        x = self.norm(feat)
        out = torch.zeros_like(feat)
        summary_counts = []
        attn_entropies = []

        for start, end in e_model.frame_ranges(offset, n):
            if end <= start:
                continue
            xf = x[start:end]
            cf = coord[start:end].float()
            gf = torch.div(grid_coord[start:end].long(), self.region_stride, rounding_mode="floor")

            _, inv, cnt = torch.unique(gf, dim=0, return_inverse=True, return_counts=True)
            k_num = int(cnt.numel())
            summary_counts.append(k_num)
            cnt_f = cnt.to(xf.dtype).clamp_min(1.0)[:, None]

            reg_feat = xf.new_zeros((k_num, self.channels)).index_add_(0, inv, xf) / cnt_f
            reg_cent = cf.new_zeros((k_num, 3)).index_add_(0, inv, cf) / cnt.float().clamp_min(1.0)[:, None]

            q = self.q_proj(xf).reshape(-1, self.num_heads, self.head_dim)
            k = self.k_proj(reg_feat).reshape(-1, self.num_heads, self.head_dim)
            v = self.v_proj(reg_feat).reshape(-1, self.num_heads, self.head_dim)

            # Parameter-free 3D PointROPE on Q (per point) and K (per region centroid)
            q_rot = apply_point_rope_3d(q, cf.unsqueeze(1).expand(-1, self.num_heads, -1))
            k_rot = apply_point_rope_3d(k, reg_cent.unsqueeze(1).expand(-1, self.num_heads, -1))

            # (H, N_f, D_h) @ (H, D_h, K) -> (H, N_f, K)
            scores = torch.matmul(
                q_rot.transpose(0, 1), k_rot.permute(1, 2, 0)
            ) / math.sqrt(self.head_dim)

            # Mild learnable log-distance decay bias (stabilizes far-range sparse retrieval)
            dist = torch.cdist(cf, reg_cent)  # (N_f, K)
            scores = scores - F.softplus(self.dist_scale)[:, None, None] * torch.log1p(dist).unsqueeze(0)

            attn = torch.softmax(scores.float(), dim=-1).to(v.dtype)
            agg = torch.matmul(attn, v.transpose(0, 1)).transpose(0, 1).reshape(-1, self.kv_dim)
            out[start:end] = self.out_proj(agg)

            with torch.no_grad():
                ent = -(attn.float() * attn.float().clamp_min(1e-8).log()).sum(dim=-1).mean()
                attn_entropies.append(float(ent / math.log(max(k_num, 2))))

        point["feat"] = feat + out
        if "sparse_conv_feat" in point and hasattr(point["sparse_conv_feat"], "replace_feature"):
            point["sparse_conv_feat"] = point["sparse_conv_feat"].replace_feature(point["feat"])
        self.last_diagnostics = {
            "summaries_per_frame_mean": sum(summary_counts) / max(len(summary_counts), 1),
            "attn_norm_entropy": sum(attn_entropies) / max(len(attn_entropies), 1),
            "residual_abs_mean": float(out.detach().abs().mean()),
        }
        return point


class BoundaryCompetitiveUnpoolHead(nn.Module):
    """PT-GEOM-02 Core Head: Intra-Parent Boundary-Competitive Child Detail Recovery.

    Extends U-group parent-child residual by computing an intra-parent competitive saliency
    softmax over sibling children sharing the same ``(orig_frame, parent_cell)``. Minority
    thin foreground points inside mixed parent cells receive sharp contrast against both the
    dominant parent mean and the competitive boundary prototype.
    """

    def __init__(self, child_channels: int, out_channels: int, grid_size: float, hidden: int = 48):
        super().__init__()
        self.child_channels = int(child_channels)
        self.out_channels = int(out_channels)
        self.grid_size = float(grid_size)
        self.hidden = int(hidden)

        # Competitive saliency scorer: [f_i - mean_f, dp/grid, dz_geo, dr_geo] -> scalar score
        self.saliency_scorer = nn.Sequential(
            nn.Linear(child_channels + 5, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )
        # Dual contrast trunk: [f_i - mean_f, f_i - comp_f, dp/grid (3), dr (1), log(cnt) (1)]
        trunk_in = child_channels * 2 + 5
        self.trunk = nn.Sequential(
            nn.Linear(trunk_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.detail = nn.Linear(hidden, out_channels)
        self.gate = nn.Linear(hidden + out_channels, out_channels)
        nn.init.zeros_(self.detail.weight)
        nn.init.zeros_(self.detail.bias)
        nn.init.zeros_(self.gate.bias)
        self.last_diagnostics: Dict[str, float] = {}

    def forward(
        self,
        child_feat: torch.Tensor,
        child_coord: torch.Tensor,
        child_offset: Optional[torch.Tensor],
        inverse: torch.Tensor,
        parent_base_feat: torch.Tensor,
        frames: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n = int(child_feat.shape[0])
        device = child_feat.device
        inv = inverse.reshape(-1).long()
        f_ids = frame_ids_from_offset(child_offset, n, device) if frames is None else frames.long()
        num_parent = int(inv.max().item()) + 1 if n > 0 else 1
        # Mix3D-safe grouping by (orig_frame, parent_cell)
        key = f_ids * num_parent + inv
        _, g_idx, g_cnt = torch.unique(key, return_inverse=True, return_counts=True)
        num_g = int(g_cnt.numel())
        cnt_f = g_cnt.float().clamp_min(1.0)
        support = g_cnt[g_idx]

        with torch.autocast(device_type=device.type, enabled=False):
            cf = child_feat.float()
            cp = child_coord.float()
            pb = parent_base_feat.float()

            mean_f = torch.zeros((num_g, self.child_channels), device=device).index_add_(0, g_idx, cf) / cnt_f[:, None]
            cent_p = torch.zeros((num_g, 3), device=device).index_add_(0, g_idx, cp) / cnt_f[:, None]
            ranges = cp.norm(dim=-1, keepdim=True)
            mean_r = torch.zeros((num_g, 1), device=device).index_add_(0, g_idx, ranges) / cnt_f[:, None]

            df_mean = cf - mean_f[g_idx]
            dp = (cp - cent_p[g_idx]) / max(self.grid_size, 1e-4)
            dr = ranges - mean_r[g_idx]
            dz_abs = dp[:, 2:3].abs()
            dr_abs = dr.abs() / max(self.grid_size, 1e-4)

            sal_in = torch.cat((df_mean, dp, dz_abs, dr_abs), dim=-1)
            sal_scores = self.saliency_scorer(sal_in).squeeze(-1)
            alpha = scatter_softmax(sal_scores, g_idx, num_g)  # (N,) sums to 1 per parent

            comp_f = torch.zeros((num_g, self.child_channels), device=device).index_add_(
                0, g_idx, cf * alpha[:, None]
            )
            df_comp = cf - comp_f[g_idx]

            log_sup = torch.log(support.float()).unsqueeze(-1)
            trunk_in = torch.cat((df_mean, df_comp, dp, dr, log_sup), dim=-1)
            h = self.trunk(trunk_in)
            detail = self.detail(h)
            gate = torch.sigmoid(self.gate(torch.cat((h, pb), dim=-1)))
            residual = gate * detail
            residual = residual.masked_fill((support <= 1).unsqueeze(-1), 0.0)

        with torch.no_grad():
            multi = support > 1
            self.last_diagnostics = {
                "multi_child_point_frac": float(multi.float().mean()),
                "saliency_max_mean": float(alpha[multi].max().item()) if bool(multi.any()) else 0.0,
                "residual_abs_mean": float(residual.detach().abs().mean()),
                "gate_mean": float(gate.detach().mean()),
            }
        return residual.to(parent_base_feat.dtype)


def install_ptv3_geom_backbone(
    model: nn.Module,
    api,
    *,
    mode: str = "joint_encoder",
    backend: str = "spconv",
    base_grid: float = 0.05,
) -> Dict[str, object]:
    """Install PT-GEOM-01/02 modules cleanly onto real PTv3 with single-variable ablation modes.

    Modes:
    - ``shallow_geomod``: Only replaces 5/10 cm blocks with ``GeoModLocalBlock`` (isolates shallow geom).
    - ``deep_rope``: Only adds 40 cm ``PointROPERegionAttention`` at blocks 3 & 6 (isolates deep RoPE).
    - ``joint_encoder``: Both ``shallow_geomod`` and ``deep_rope``.
    - ``bc_unpool``: Only upgrades 20->10 and 10->5 cm unpooling with ``BoundaryCompetitiveUnpoolHead``.
    - ``joint_all``: Full PT-GEOM-01 + PT-GEOM-02.
    """
    valid_modes = ("shallow_geomod", "deep_rope", "joint_encoder", "bc_unpool", "joint_all")
    if mode not in valid_modes:
        raise ValueError(f"Unknown mode {mode!r}; expected {valid_modes}")
    backbone = model.backbone
    installed = {"mode": mode, "shallow_replaced": 0, "deep_attached": 0, "unpool_wrapped": 0}

    if mode in ("shallow_geomod", "joint_encoder", "joint_all"):
        for stage_idx in (0, 1):
            stage = backbone.enc[stage_idx]
            grid_size = base_grid * (2 ** stage_idx)
            for name, child in list(stage.named_children()):
                if hasattr(child, "attn") or type(child).__name__ == "Block":
                    ch = int(child.norm1.normalized_shape[0])
                    rep = GeoModLocalBlock(
                        ch, grid_size=grid_size, backend=backend,
                        indice_key=f"geomod_s{stage_idx}",
                        norm1=getattr(child, "norm1", None),
                        norm2=getattr(child, "norm2", None),
                        mlp=getattr(child, "mlp", None),
                        drop_path=getattr(child, "drop_path", None),
                    )
                    setattr(stage, name, rep)
                    installed["shallow_replaced"] += 1

    if mode in ("deep_rope", "joint_encoder", "joint_all"):
        stage3 = backbone.enc[3]
        blocks = [(name, m) for name, m in stage3.named_children() if hasattr(m, "attn") or type(m).__name__ == "Block"]
        for target_idx in (2, 5):  # 3rd and 6th block (0-based)
            if target_idx < len(blocks):
                bname, blk = blocks[target_idx]
                ch = int(blk.norm1.normalized_shape[0])
                rope_mod = PointROPERegionAttention(ch, kv_dim=96, num_heads=4, region_stride=4)
                wrapped = nn.Sequential(blk, rope_mod)
                setattr(stage3, bname, wrapped)
                installed["deep_attached"] += 1

    if mode in ("bc_unpool", "joint_all"):
        unpool_cls = getattr(api, "SerializedUnpooling", None) if api is not None else None
        stages = [
            m for m in backbone.dec.modules()
            if (unpool_cls is not None and isinstance(m, unpool_cls)) or type(m).__name__ == "SerializedUnpooling"
        ]
        for dec_idx in (2, 3):  # 20->10 and 10->5 cm
            if dec_idx < len(stages):
                st = stages[dec_idx]
                child_ch = int(next(m for m in st.proj_skip.modules() if isinstance(m, nn.Linear)).in_features)
                out_ch = int(next(m for m in st.proj.modules() if isinstance(m, nn.Linear)).out_features)
                grid_s = base_grid * (2 ** (len(stages) - 1 - dec_idx))
                head = BoundaryCompetitiveUnpoolHead(child_ch, out_ch, grid_size=grid_s)
                orig_fwd = st.forward

                def make_fwd(orig_fn, bc_head):
                    def _wrapped(point):
                        child = point["pooling_parent"]
                        inv = point["pooling_inverse"]
                        c_feat, c_coord, c_off = child["feat"], child["coord"], child.get("offset")
                        frames = child.get("source_frame")
                        res = orig_fn(point)
                        delta = bc_head(c_feat, c_coord, c_off, inv, res["feat"], frames=frames)
                        res["feat"] = res["feat"] + delta
                        if "sparse_conv_feat" in res and hasattr(res["sparse_conv_feat"], "replace_feature"):
                            res["sparse_conv_feat"] = res["sparse_conv_feat"].replace_feature(res["feat"])
                        return res
                    return _wrapped

                st.add_module("lab_bc_unpool_head", head)
                st.forward = make_fwd(orig_fwd, head)
                installed["unpool_wrapped"] += 1

    return installed
