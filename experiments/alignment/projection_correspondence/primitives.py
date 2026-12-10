"""本实验用到的共享原语（复制自 pointcloud_lab，逐字未改）。

复制而非导入的理由：本目录必须是**真正独立**的实验 —— 不依赖 `pointcloud_lab` 中的
实现即可运行。来源与版本记录在此，便于日后核对：

- ``ANCHOR_PRESETS`` / ``get_anchors`` / ``splat_depth_buffer`` / ``MultiViewAggregator``
  复制自 ``pointcloud_lab/primitives.py``（2026-12-10）
- ``SEARAFTOutlierRejector`` 复制自 ``pointcloud_lab/fusion_correspondence.py``（2026-12-10）

若上游原语修复了缺陷，需要同步到这里（或反过来把实验里的实现提回原语层）。
"""
import torch
from torch import nn
import torch.nn.functional as F


ANCHOR_PRESETS = {
    "center": [[0.0, 0.0]],
    "vertical_5": [[0.0, 0.0], [0.0, -1.0], [0.0, 1.0], [0.0, -2.0], [0.0, 2.0]],
    "horizontal_5": [[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-2.0, 0.0], [2.0, 0.0]],
    "isotropic_5": [[0.0, 0.0], [-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]],
    "ring_9": [[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0],
               [-2.0, 0.0], [2.0, 0.0], [0.0, -2.0], [0.0, 2.0]],
}


def get_anchors(preset="vertical_5", device=None):
    if preset not in ANCHOR_PRESETS:
        raise ValueError(f"Unknown anchor preset: {preset}")
    return torch.tensor(ANCHOR_PRESETS[preset], dtype=torch.float32, device=device)


def splat_depth_buffer(xy, z, valid, h, w, mode="depth_splat", radius_scale=15.0, max_radius=2):
    """B13 遮挡深度缓冲：single_pixel / min_pool_3x3 / 按 1/z 半径的 depth_splat。"""
    if mode not in {"single_pixel", "min_pool_3x3", "depth_splat"}:
        raise ValueError(f"Unknown depth buffer mode: {mode}")
    buf = z.float().new_full((h * w,), torch.inf)
    if not valid.any():
        return buf.view(h, w)
    xy_v = xy[valid]
    z_v = z[valid].float()
    pix = (xy_v + 0.5).floor().long()
    px = pix[:, 0].clamp(0, w - 1)
    py = pix[:, 1].clamp(0, h - 1)

    if mode == "single_pixel":
        buf.scatter_reduce_(0, py * w + px, z_v, reduce="amin")
        return buf.view(h, w)

    if mode == "min_pool_3x3":
        buf.scatter_reduce_(0, py * w + px, z_v, reduce="amin")
        grid = buf.view(1, 1, h, w)
        return -F.max_pool2d(-grid, kernel_size=3, stride=1, padding=1)[0, 0]

    # depth_splat：越近的点按 ~ radius_scale / z 覆盖更大像素半径
    buf.scatter_reduce_(0, py * w + px, z_v, reduce="amin")
    radii = torch.clamp((radius_scale / z_v.clamp_min(1.0)).floor().long(), 0, max_radius)
    for dy in range(-max_radius, max_radius + 1):
        for dx in range(-max_radius, max_radius + 1):
            if dx == 0 and dy == 0:
                continue
            r_need = max(abs(dx), abs(dy))
            active = radii >= r_need
            if not active.any():
                continue
            nx = (px[active] + dx).clamp(0, w - 1)
            ny = (py[active] + dy).clamp(0, h - 1)
            buf.scatter_reduce_(0, ny * w + nx, z_v[active], reduce="amin")
    return buf.view(h, w)


class MultiViewAggregator(nn.Module):
    """B23 多视角特征聚合：last / first / mean / center_weighted / quality_weighted / topk_attn。"""

    MODES = ("last", "first", "mean", "center_weighted", "quality_weighted", "topk_attn")

    def __init__(self, channels, mode="mean", topk=2):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported multi-view mode: {mode}")
        self.mode = mode
        self.topk = topk
        if mode == "topk_attn":
            self.scorer = nn.Linear(channels, 1)

    def forward(self, view_feats, valid_mask, center_dist=None, quality=None):
        """view_feats: (N, V, C)，valid_mask: (N, V)。"""
        # 无效视角可能带非有限占位值：学习打分器之前也要先掩掉，梯度才保持有限。
        view_feats = view_feats.masked_fill(~valid_mask[..., None], 0)
        if self.mode == "last":
            idx = torch.arange(valid_mask.shape[1], device=valid_mask.device)[None].expand_as(valid_mask)
            chosen = torch.where(valid_mask, idx, -1).argmax(dim=1)
            return view_feats[torch.arange(len(view_feats), device=view_feats.device), chosen] * valid_mask.any(1, keepdim=True).float()
        if self.mode == "first":
            idx = torch.arange(valid_mask.shape[1], device=valid_mask.device)[None].expand_as(valid_mask)
            chosen = torch.where(valid_mask, idx, 999).argmin(dim=1)
            return view_feats[torch.arange(len(view_feats), device=view_feats.device), chosen] * valid_mask.any(1, keepdim=True).float()
        if self.mode == "mean":
            cnt = valid_mask.sum(dim=1, keepdim=True).clamp_min(1).float()
            return ((view_feats.float() * valid_mask[..., None]).sum(dim=1) / cnt).to(view_feats.dtype)
        if self.mode == "center_weighted":
            distances = (center_dist.masked_fill(~valid_mask, 0) if center_dist is not None
                         else torch.zeros_like(valid_mask).float())
            raw_w = torch.exp(-2.0 * distances)
            w = raw_w.masked_fill(~valid_mask, 0.0)
            w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
            return (view_feats * w[..., None].to(view_feats.dtype)).sum(dim=1)
        if self.mode == "quality_weighted":
            raw_w = quality if quality is not None else torch.ones_like(valid_mask).float()
            w = raw_w.masked_fill(~valid_mask, 0.0)
            w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
            return (view_feats * w[..., None].to(view_feats.dtype)).sum(dim=1)
        # topk_attn
        scores = self.scorer(view_feats).squeeze(-1).masked_fill(~valid_mask, -1e4)
        k = scores.shape[1] if self.topk is None else min(self.topk, scores.shape[1])
        vals, idx = scores.topk(k, dim=1)
        w = torch.softmax(vals.float(), dim=1) * valid_mask.gather(1, idx)
        w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        gathered = view_feats.gather(1, idx[..., None].expand(-1, -1, view_feats.shape[-1]))
        return (gathered * w[..., None].to(gathered.dtype)).sum(dim=1)


class SEARAFTOutlierRejector(nn.Module):
    """B14: Dual-Laplace mixture likelihood outlier weight alpha_p in (0, 1) (SEA-RAFT Eq. 2)."""

    def __init__(self, feat_channels, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_channels + 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2),  # [logit_alpha, log_b2]
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -2.0)  # start near inlier

    def forward(self, point_feat, mean_depth_rel, max_sim, valid_count):
        cues = torch.stack((mean_depth_rel, max_sim, valid_count), dim=-1)
        out = self.net(torch.cat((point_feat.float(), cues.float()), dim=-1))
        alpha = torch.sigmoid(out[:, 0:1])  # outlier probability
        log_b2 = out[:, 1:2].clamp(-3.0, 3.0)
        return alpha, log_b2

    @staticmethod
    def mixture_nll(residual, alpha, log_b2, b1=0.1):
        """Dual Laplace mixture negative log-likelihood: (1-a)*Laplace(0, b1) + a*Laplace(0, b2)."""
        b2 = torch.exp(log_b2)
        ll1 = -residual.abs() / b1 - torch.log(torch.tensor(2.0 * b1, device=residual.device))
        ll2 = -residual.abs() / b2 - log_b2 - 0.693147
        log_mix = torch.logaddexp(torch.log((1.0 - alpha).clamp_min(1e-6)) + ll1,
                                  torch.log(alpha.clamp_min(1e-6)) + ll2)
        return -log_mix.mean()
