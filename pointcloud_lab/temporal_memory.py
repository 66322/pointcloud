"""Batch 7 (B21-B22): Causal online spatiotemporal memory with ego-motion alignment, quality write-gating, and static/dynamic separation."""
import torch
from torch import nn
import torch.nn.functional as F


from .point_branch import chunked_nearest_neighbor


def ego_motion_align(xyz_prev, T_prev_to_curr):
    """Rigid-body transform previous-frame 3D points (N, 3) into current frame using 4x4 SE(3) matrix."""
    ones = torch.ones(len(xyz_prev), 1, device=xyz_prev.device, dtype=xyz_prev.dtype)
    hom = torch.cat((xyz_prev, ones), dim=-1)
    return (hom @ T_prev_to_curr.T)[:, :3]


class CausalTemporalMemory(nn.Module):
    """Causal online temporal fusion supporting EMA, temporal attention, and exploratory LaCT fast-weight memory."""

    MODES = ("single_frame", "ema_memory", "temporal_attn", "lact_4d_memory")

    def __init__(self, channels, mode="single_frame", hidden=32, decay=0.85):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported temporal mode: {mode}")
        self.mode = mode
        self.decay = decay
        self.scene_token = None
        self.mem_xyz = None
        self.mem_feat = None
        self.fast_w = None

        if mode == "temporal_attn":
            self.q_proj = nn.Linear(channels, hidden, bias=False)
            self.k_proj = nn.Linear(channels, hidden, bias=False)
            self.v_proj = nn.Linear(channels, channels, bias=False)
            self.out_proj = nn.Linear(channels, channels)
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        elif mode == "lact_4d_memory":
            # Exploratory PoinTTT LaCT fast-weight memory (arXiv:2611.29059) with zero-init tanh(lambda)
            self.k_proj = nn.Linear(channels, hidden, bias=False)
            self.v_proj = nn.Linear(channels, channels, bias=False)
            self.q_proj = nn.Linear(channels, hidden, bias=False)
            self.base_w = nn.Parameter(torch.zeros(hidden, channels))
            self.lambda_gate = nn.Parameter(torch.tensor(0.0))

    def reset_scene(self, scene_token):
        """Strictly reset all memory state on scene boundary to prevent cross-scene leakage."""
        self.scene_token = scene_token
        self.mem_xyz = None
        self.mem_feat = None
        self.fast_w = None

    def forward(self, feat, xyz, scene_token, T_prev_to_curr=None, write_quality=None, is_dynamic=None):
        """Causal update & read. write_quality in [0,1] prevents corrupted frames from polluting memory."""
        if scene_token != self.scene_token:
            self.reset_scene(scene_token)
        if self.mode == "single_frame":
            return feat

        # Static/dynamic separation: dynamic points avoid stale world-coordinate memory read
        read_gate = (~is_dynamic).float()[:, None] if is_dynamic is not None else 1.0
        q_ok = (write_quality.mean() > 0.3) if write_quality is not None else True

        if self.mode == "ema_memory":
            out = feat
            if self.mem_xyz is not None and self.mem_feat is not None and T_prev_to_curr is not None:
                aligned = ego_motion_align(self.mem_xyz, T_prev_to_curr)
                min_d, nn_idx = chunked_nearest_neighbor(xyz, aligned, chunk_size=1024)
                valid_nn = (min_d < 1.5).float()[:, None]
                out = feat + read_gate * valid_nn * (1.0 - self.decay) * (self.mem_feat[nn_idx] - feat)
            if q_ok:
                self.mem_xyz = xyz.detach()
                self.mem_feat = out.detach()
            return out

        if self.mode == "temporal_attn":
            out = feat
            if self.mem_xyz is not None and self.mem_feat is not None and T_prev_to_curr is not None:
                aligned = ego_motion_align(self.mem_xyz, T_prev_to_curr)
                # Windowed cross-attention on chunked nearest neighbor to avoid O(N^2) matrix
                min_d, nn_idx = chunked_nearest_neighbor(xyz, aligned, chunk_size=1024)
                k_nn = self.k_proj(self.mem_feat[nn_idx])
                v_nn = self.v_proj(self.mem_feat[nn_idx])
                q = self.q_proj(feat)
                w_gate = torch.sigmoid((q * k_nn).sum(dim=-1, keepdim=True) / (q.shape[-1] ** 0.5) - min_d[:, None] * 0.5)
                ctx = w_gate * v_nn
                out = feat + read_gate * self.out_proj(ctx)
            if q_ok:
                self.mem_xyz = xyz.detach()
                self.mem_feat = out.detach()
            return out

        # lact_4d_memory
        if self.fast_w is None:
            self.fast_w = self.base_w.detach().clone()
        else:
            self.fast_w = self.decay * self.fast_w
        q = F.silu(self.q_proj(feat))
        mem_read = q @ (self.base_w + self.fast_w)
        out = feat + read_gate * torch.tanh(self.lambda_gate) * mem_read
        if q_ok:
            # Write only high-quality observations into fast weight
            mask = (write_quality > 0.3).squeeze(-1) if write_quality is not None else torch.ones(len(feat), dtype=torch.bool, device=feat.device)
            if mask.any():
                kv = F.silu(self.k_proj(feat[mask].detach()))
                vv = self.v_proj(feat[mask].detach())
                self.fast_w = self.fast_w + 0.05 * (kv.T @ vv) / max(1, kv.shape[0])
        return out
