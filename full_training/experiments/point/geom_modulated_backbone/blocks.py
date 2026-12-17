"""PT-GEOM-01 & PT-GEOM-02 core blocks and real-PTv3-compatible drop-in installer.

1. ``GeoModLocalBlock``:
   3x3x3 Submanifold Sparse Convolution (spconv or pure-torch exact 27-neighbor backend)
   + FiLM channel affine modulation driven by 9-D continuous local geometric anisotropy
   (Linearity / Planarity / Sphericity / |n_z| / sub-voxel offset). Strictly zero-initialized
   affine head => exact identity to standard LocalConvolutionBlock at step 0.
2. ``PointROPERegionAttention``:
   4x4x4 coarse same-frame region summary cross-attention equipped with parameter-free
   3D Cartesian PointROPE (LitePT CVPR 2026) + range-adaptive distance bias, zero-init residual.
   Registered at ``model.lab_geom_region`` (path contains NO ``block``) so it receives full
   peak LR (0.002) under ``_ptv3_base`` optimizer grouping!
3. ``BoundaryCompetitiveUnpoolHead`` + ``BoundaryCompetitiveUnpoolWrapper``:
   Parent-child unpooling (20->10, 10->5 cm) with intra-parent competitive boundary saliency
   attention, strictly Mix3D frame-safe via ``_ptv3_base/source_frames.py``, isolating mixed-frame
   cells (``frames < 0``) as singletons, and exposing the 5 cm decoded features & ``pooling_inverse``
   for optional ``gpu_multiscale_boundary_loss``.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
LOCAL_GLOBAL = HERE.parent / "local_global_encoder"
PTV3_BASE = HERE.parent / "_ptv3_base"
for _p in (str(LOCAL_GLOBAL), str(PTV3_BASE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load_file_mod(path: Path, unique_name: str):
    if unique_name in sys.modules:
        return sys.modules[unique_name]
    spec = importlib.util.spec_from_file_location(unique_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = mod
    spec.loader.exec_module(mod)
    return mod


e_model = _load_file_mod(LOCAL_GLOBAL / "model.py", "_pt_geom_local_global_model")
ptv3_source_frames = _load_file_mod(PTV3_BASE / "source_frames.py", "_pt_geom_source_frames").source_frames

from geometry_ops import (  # noqa: E402
    apply_point_rope_3d,
    compute_local_anisotropy,
    frame_ids_from_offset,
    scatter_softmax,
)


def resolve_point_frames(point: dict) -> Optional[torch.Tensor]:
    """Recover Mix3D-safe per-point original frame IDs via ``_ptv3_base/source_frames.py``."""
    sf = ptv3_source_frames(point)
    if sf is not None:
        return sf
    return point.get("source_frame")


def _is_tensor_module(mod: Optional[nn.Module]) -> bool:
    """True only for plain Tensor->Tensor modules (excludes PointSequential/PointModule)."""
    if not isinstance(mod, nn.Module):
        return False
    cls_name = type(mod).__name__
    if "Point" in cls_name:
        return False
    return True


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

        self.norm1 = norm1 if _is_tensor_module(norm1) else nn.LayerNorm(channels)
        self.conv = e_model.build_submanifold(channels, backend, indice_key or f"geomod_{channels}")
        self.norm_local = nn.BatchNorm1d(channels)
        self.channel_mix = nn.Linear(channels, channels)
        self.norm2 = norm2 if _is_tensor_module(norm2) else nn.LayerNorm(channels)
        self.mlp = mlp if _is_tensor_module(mlp) else nn.Sequential(
            nn.Linear(channels, int(channels * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(channels * mlp_ratio), channels),
        )
        self.drop_path = drop_path if _is_tensor_module(drop_path) else nn.Identity()

        if self.use_geom_mod:
            self.geom_film = nn.Sequential(
                nn.Linear(9, 32),
                nn.GELU(),
                nn.Linear(32, channels * 2),
            )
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
        if h.shape[0] == 1 and self.training:
            h = F.batch_norm(
                h, self.norm_local.running_mean, self.norm_local.running_var,
                self.norm_local.weight, self.norm_local.bias, False, 0.0, self.norm_local.eps,
            )
        else:
            h = self.norm_local(h)

        if self.geom_film is not None and coord is not None:
            frames = resolve_point_frames(point)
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
        kv_dim: int = 96,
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
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.last_diagnostics: Dict[str, float] = {}

    def _compute_group(
        self,
        xf: torch.Tensor,
        cf: torch.Tensor,
        gf_raw: torch.Tensor,
        summary_counts: List[int],
        attn_entropies: List[float],
    ) -> torch.Tensor:
        gf = torch.div(gf_raw.long(), self.region_stride, rounding_mode="floor")
        _, inv, cnt = torch.unique(gf, dim=0, return_inverse=True, return_counts=True)
        k_num = int(cnt.numel())
        summary_counts.append(k_num)
        cnt_f = cnt.to(xf.dtype).clamp_min(1.0)[:, None]

        reg_feat = xf.new_zeros((k_num, self.channels)).index_add_(0, inv, xf) / cnt_f
        reg_cent = cf.new_zeros((k_num, 3)).index_add_(0, inv, cf) / cnt.float().clamp_min(1.0)[:, None]

        q = self.q_proj(xf).reshape(-1, self.num_heads, self.head_dim)
        k = self.k_proj(reg_feat).reshape(-1, self.num_heads, self.head_dim)
        v = self.v_proj(reg_feat).reshape(-1, self.num_heads, self.head_dim)

        q_rot = apply_point_rope_3d(q, cf.unsqueeze(1).expand(-1, self.num_heads, -1))
        k_rot = apply_point_rope_3d(k, reg_cent.unsqueeze(1).expand(-1, self.num_heads, -1))

        scores = torch.matmul(
            q_rot.transpose(0, 1), k_rot.permute(1, 2, 0)
        ) / math.sqrt(self.head_dim)
        dist = torch.cdist(cf, reg_cent)
        scores = scores - F.softplus(self.dist_scale)[:, None, None] * torch.log1p(dist).unsqueeze(0)

        attn = torch.softmax(scores.float(), dim=-1).to(v.dtype)
        agg = torch.matmul(attn, v.transpose(0, 1)).transpose(0, 1).reshape(-1, self.kv_dim)
        with torch.no_grad():
            ent = -(attn.float() * attn.float().clamp_min(1e-8).log()).sum(dim=-1).mean()
            attn_entropies.append(float(ent / math.log(max(k_num, 2))))
        return self.out_proj(agg)

    def forward_residual(self, point: dict) -> torch.Tensor:
        """Compute residual tensor without mutating ``point`` (used by ``RegionPointBlock``)."""
        feat = point["feat"]
        coord = point["coord"]
        grid_coord = point["grid_coord"]
        offset = point.get("offset")
        n = int(feat.shape[0])
        if n == 0:
            return torch.zeros_like(feat)

        x = self.norm(feat)
        out = torch.zeros_like(feat)
        summary_counts: List[int] = []
        attn_entropies: List[float] = []

        frames = resolve_point_frames(point)
        if frames is not None:
            for fid in frames[frames >= 0].unique().tolist():
                rows = (frames == fid).nonzero(as_tuple=True)[0]
                if len(rows) > 0:
                    out = out.index_copy(
                        0, rows,
                        self._compute_group(
                            x[rows], coord[rows].float(), grid_coord[rows], summary_counts, attn_entropies
                        ).to(out.dtype),
                    )
        else:
            for start, end in e_model.frame_ranges(offset, n):
                if end <= start:
                    continue
                out[start:end] = self._compute_group(
                    x[start:end], coord[start:end].float(), grid_coord[start:end],
                    summary_counts, attn_entropies,
                ).to(out.dtype)

        self.last_diagnostics = {
            "summaries_per_frame_mean": sum(summary_counts) / max(len(summary_counts), 1),
            "attn_norm_entropy": sum(attn_entropies) / max(len(attn_entropies), 1),
            "residual_abs_mean": float(out.detach().abs().mean()),
        }
        return out

    def forward(self, point: dict) -> dict:
        out = self.forward_residual(point)
        point["feat"] = point["feat"] + out
        if "sparse_conv_feat" in point and hasattr(point["sparse_conv_feat"], "replace_feature"):
            point["sparse_conv_feat"] = point["sparse_conv_feat"].replace_feature(point["feat"])
        return point


class RegionROPEWrapper(nn.Module):
    """Wraps an existing PTv3 block and adds PointROPERegionAttention without registering it under `block`."""

    def __init__(self, original: nn.Module):
        super().__init__()
        self.original = original

    def bind_region(self, region: PointROPERegionAttention) -> None:
        self.__dict__["_region_residual"] = region.forward_residual

    def forward(self, point: dict) -> dict:
        res = self.original(point)
        point = res if res is not None else point
        point["feat"] = point["feat"] + self._region_residual(point)
        if "sparse_conv_feat" in point and hasattr(point["sparse_conv_feat"], "replace_feature"):
            point["sparse_conv_feat"] = point["sparse_conv_feat"].replace_feature(point["feat"])
        return point


class BoundaryCompetitiveUnpoolHead(nn.Module):
    """PT-GEOM-02 Core Head: Intra-Parent Boundary-Competitive Child Detail Recovery."""

    def __init__(self, child_channels: int, out_channels: int, grid_size: float, hidden: int = 48):
        super().__init__()
        self.child_channels = int(child_channels)
        self.out_channels = int(out_channels)
        self.grid_size = float(grid_size)
        self.hidden = int(hidden)

        self.saliency_scorer = nn.Sequential(
            nn.Linear(child_channels + 5, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )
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
        if frames is None:
            f_ids = frame_ids_from_offset(child_offset, n, device)
        else:
            # Isolate mixed-frame cells (frames < 0) into unique singletons -> support == 1 -> residual == 0
            f_ids = frames.long()
            f_ids = torch.where(f_ids < 0, -1 - torch.arange(n, device=device, dtype=torch.long), f_ids)
        num_parent = int(inv.max().item()) + 1 if n > 0 else 1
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
            alpha = scatter_softmax(sal_scores, g_idx, num_g)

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


class BoundaryCompetitiveUnpoolWrapper(nn.Module):
    """Module wrapper around PTv3 ``SerializedUnpooling`` exposing 5 cm features for boundary loss."""

    def __init__(self, grid_size: float, child_channels: int, out_channels: int, hidden: int = 48, name: str = ""):
        super().__init__()
        self.grid_size = float(grid_size)
        self.child_channels = int(child_channels)
        self.out_channels = int(out_channels)
        self.name = str(name)
        self.head = BoundaryCompetitiveUnpoolHead(child_channels, out_channels, grid_size=grid_size, hidden=hidden)
        self.base_forward = None
        self.capture_boundary_pack = False
        self.last_boundary_pack = None

    def forward(self, point: dict) -> dict:
        if self.base_forward is None:
            raise RuntimeError(f"{self.name}: base_forward not bound")
        child = point["pooling_parent"]
        inv = point["pooling_inverse"].reshape(-1).long()
        c_feat, c_coord, c_off = child["feat"], child["coord"], child.get("offset")
        frames = resolve_point_frames(child)
        res = self.base_forward(point)
        delta = self.head(c_feat, c_coord, c_off, inv, res["feat"], frames=frames)
        res["feat"] = res["feat"] + delta
        if "sparse_conv_feat" in res and hasattr(res["sparse_conv_feat"], "replace_feature"):
            res["sparse_conv_feat"] = res["sparse_conv_feat"].replace_feature(res["feat"])
        if self.capture_boundary_pack:
            self.last_boundary_pack = (res["feat"], inv, c_off, frames)
        else:
            self.last_boundary_pack = None
        return res


def _infer_channels(module: nn.Module) -> int:
    """Infer feature width robustly from norm1/proj/Linear/LayerNorm without assuming bare LN."""
    norm1 = getattr(module, "norm1", None)
    if isinstance(norm1, nn.LayerNorm):
        return int(norm1.normalized_shape[0])
    if isinstance(norm1, nn.BatchNorm1d):
        return int(norm1.num_features)
    for sub in module.modules():
        if isinstance(sub, nn.LayerNorm):
            return int(sub.normalized_shape[0])
        if isinstance(sub, nn.BatchNorm1d):
            return int(sub.num_features)
        if isinstance(sub, nn.Linear):
            return int(sub.in_features)
    raise RuntimeError(f"Cannot infer channel width from block {type(module).__name__}")


def _linear_dims(module: nn.Module, where: str) -> Tuple[int, int]:
    for sub in module.modules():
        if isinstance(sub, nn.Linear):
            return int(sub.in_features), int(sub.out_features)
    raise RuntimeError(f"{where}: no nn.Linear found to infer channels")


def _discover_stage_blocks(stage: nn.Module, attention_cls) -> List[Tuple[str, nn.Module]]:
    """Find outer Blocks in registration order (works on both PointSequential and simple Sequential)."""
    found_attn = [
        (path, mod) for path, mod in stage.named_modules()
        if path and (
            (attention_cls is not None and isinstance(mod, attention_cls))
            or type(mod).__name__ == "SerializedAttention"
        )
    ]
    if found_attn:
        blocks = []
        seen = set()
        for path, mod in found_attn:
            if path.endswith(".attn") and type(stage.get_submodule(path[:-5])).__name__ == "Block":
                bpath = path[:-5]
                bmod = stage.get_submodule(bpath)
            else:
                bpath, bmod = path, mod
            if bpath not in seen:
                seen.add(bpath)
                blocks.append((bpath, bmod))
        return blocks
    # Fallback for mock PTv3 blocks in local tests
    return [
        (name, child) for name, child in stage.named_children()
        if hasattr(child, "attn") or type(child).__name__ == "Block"
    ]


def _replace_submodule(root: nn.Module, path: str, replacement: nn.Module) -> None:
    parent_path, _, name = path.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    setattr(parent, name, replacement)


def install_ptv3_geom_backbone(
    model: nn.Module,
    api,
    *,
    mode: str = "joint_encoder",
    backend: str = "spconv",
    base_grid: float = 0.05,
    bc_hidden: int = 48,
    region_kv_dim: int = 96,
    region_heads: int = 4,
    region_stride: int = 4,
) -> Dict[str, object]:
    """Install PT-GEOM-01/02 cleanly onto real PTv3 (PointModule-safe + LR-group-safe!).

    Modes:
    - ``shallow_geomod``: Only replaces 5/10 cm blocks with ``GeoModLocalBlock``.
    - ``deep_rope``: Only adds 40 cm ``PointROPERegionAttention`` at blocks 3 & 6 (registered on
      ``model.lab_geom_region`` so its path contains NO ``block`` -> peak LR 0.002).
    - ``joint_encoder``: Both ``shallow_geomod`` and ``deep_rope``.
    - ``bc_unpool``: Only upgrades 20->10 and 10->5 cm unpooling with ``BoundaryCompetitiveUnpoolWrapper``.
    - ``joint_all``: Full PT-GEOM-01 + PT-GEOM-02.
    """
    valid_modes = ("shallow_geomod", "deep_rope", "joint_encoder", "bc_unpool", "joint_all")
    if mode not in valid_modes:
        raise ValueError(f"Unknown mode {mode!r}; expected {valid_modes}")
    if getattr(model, "lab_pt_geom_installed", None) is not None:
        raise RuntimeError(f"PT-GEOM already installed ({model.lab_pt_geom_installed})")
    backbone = model.backbone
    enc_stages = list(backbone.enc)
    attention_cls = getattr(api, "SerializedAttention", None) if api is not None else None
    point_cls = getattr(api, "PointModule", None) if api is not None else None

    local_cls = GeoModLocalBlock
    region_wrap_cls = RegionROPEWrapper
    if point_cls is not None:
        class GeoModPointBlock(GeoModLocalBlock, point_cls):
            pass

        class RegionROPEPointBlock(RegionROPEWrapper, point_cls):
            pass

        local_cls = GeoModPointBlock
        region_wrap_cls = RegionROPEPointBlock

    installed: Dict[str, object] = {
        "mode": mode, "backend": backend, "base_grid": float(base_grid),
        "shallow_replaced": 0, "deep_attached": 0, "unpool_wrapped": 0,
    }

    if mode in ("shallow_geomod", "joint_encoder", "joint_all"):
        for stage_idx in (0, 1):
            stage = enc_stages[stage_idx]
            grid_size = float(base_grid) * (2 ** stage_idx)
            for bpath, child in _discover_stage_blocks(stage, attention_cls):
                ch = _infer_channels(child)
                rep = local_cls(
                    ch, grid_size=grid_size, backend=backend,
                    indice_key=f"geomod_s{stage_idx}",
                    norm1=getattr(child, "norm1", None),
                    norm2=getattr(child, "norm2", None),
                    mlp=getattr(child, "mlp", None),
                    drop_path=getattr(child, "drop_path", None),
                )
                _replace_submodule(stage, bpath, rep)
                installed["shallow_replaced"] += 1

    if mode in ("deep_rope", "joint_encoder", "joint_all"):
        stage3 = enc_stages[3]
        blocks = _discover_stage_blocks(stage3, attention_cls)
        regions = nn.ModuleDict()
        for target_idx in (2, 5):  # 3rd and 6th block (0-based)
            if target_idx < len(blocks):
                bpath, blk = blocks[target_idx]
                ch = _infer_channels(blk)
                rope_mod = PointROPERegionAttention(
                    ch, kv_dim=int(region_kv_dim), num_heads=int(region_heads),
                    region_stride=int(region_stride),
                )
                # Registered at model.lab_geom_region (NO 'block' in name -> peak LR 0.002!)
                regions[f"stage3_region_{target_idx + 1}"] = rope_mod
                wrapper = region_wrap_cls(blk)
                wrapper.bind_region(rope_mod)
                _replace_submodule(stage3, bpath, wrapper)
                installed["deep_attached"] += 1
        model.add_module("lab_geom_region", regions)

    if mode in ("bc_unpool", "joint_all"):
        unpool_cls = getattr(api, "SerializedUnpooling", None) if api is not None else None
        stages = [
            m for m in backbone.dec.modules()
            if (unpool_cls is not None and isinstance(m, unpool_cls)) or type(m).__name__ == "SerializedUnpooling"
        ]
        for dec_idx in (2, 3):  # 20->10 and 10->5 cm
            if dec_idx < len(stages):
                st = stages[dec_idx]
                if getattr(st, "proj_image_feat", None) is not None:
                    raise RuntimeError("PT-GEOM-02 pure-point unpool cannot wrap an image-injected SerializedUnpooling")
                child_ch, _ = _linear_dims(st.proj_skip, f"dec[{dec_idx}].proj_skip")
                _, out_ch = _linear_dims(st.proj, f"dec[{dec_idx}].proj")
                grid_s = float(base_grid) * (2 ** (len(stages) - 1 - dec_idx))
                holder = BoundaryCompetitiveUnpoolWrapper(
                    grid_size=grid_s, child_channels=child_ch, out_channels=out_ch,
                    hidden=int(bc_hidden), name=f"bc_unpool_{dec_idx}_grid_{grid_s:g}m",
                )
                holder.base_forward = st.forward
                st.add_module("lab_bc_unpool", holder)
                st.forward = holder.forward
                installed["unpool_wrapped"] += 1

    model.lab_pt_geom_installed = installed
    return installed


def find_finest_bc_wrapper(model: nn.Module) -> Optional[BoundaryCompetitiveUnpoolWrapper]:
    """Return the 10->5 cm BoundaryCompetitiveUnpoolWrapper if installed (for boundary loss)."""
    wrappers = [m for m in model.modules() if isinstance(m, BoundaryCompetitiveUnpoolWrapper)]
    return wrappers[-1] if wrappers else None


def collect_geom_diagnostics(model: nn.Module) -> Dict[str, object]:
    """Collect lightweight mechanism diagnostics across all installed PT-GEOM blocks."""
    shallow, region, unpool = [], [], []
    for name, mod in model.named_modules():
        if isinstance(mod, GeoModLocalBlock) and mod.last_diagnostics:
            shallow.append({"module": name, **mod.last_diagnostics})
        elif isinstance(mod, PointROPERegionAttention) and mod.last_diagnostics:
            region.append({"module": name, **mod.last_diagnostics})
        elif isinstance(mod, BoundaryCompetitiveUnpoolHead) and mod.last_diagnostics:
            unpool.append({"module": name, **mod.last_diagnostics})
    return {"shallow_geomod": shallow, "deep_rope_region": region, "bc_unpool": unpool}
