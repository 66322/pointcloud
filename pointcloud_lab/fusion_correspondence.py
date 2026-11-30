"""Batch 4 (B9-B14): Multi-level/late fusion, PathFusion, MSCR, anchor presets, Depth-Splat, and SEA-RAFT/RoMa uncertainty."""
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
    """B13: Occlusion depth buffer (single_pixel, min_pool_3x3, or 1/d radius Depth-Splat)."""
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

    # depth_splat: closer points splat over a larger pixel radius (~ radius_scale / z)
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


def occlusion_rejection_mask(xy, z, valid, depth_buf, margin=0.8):
    """Identify points occluded by a closer foreground surface in depth_buf."""
    h, w = depth_buf.shape
    pix = (xy + 0.5).floor().long()
    px = pix[:, 0].clamp(0, w - 1)
    py = pix[:, 1].clamp(0, h - 1)
    surf_z = depth_buf[py, px]
    occluded = valid & surf_z.isfinite() & ((z - surf_z) > margin)
    return occluded


class PathConsistencyLoss(nn.Module):
    """B9: PathFusion-inspired path consistency regularization between direct 3D and 2D-fused predictions."""

    def __init__(self, temp=2.0):
        super().__init__()
        self.temp = temp

    def forward(self, logits_fused, logits_3d_aux, valid_mask):
        if not valid_mask.any():
            return logits_fused.sum() * 0.0
        p = F.log_softmax(logits_fused[valid_mask].float() / self.temp, dim=-1)
        q = F.softmax(logits_3d_aux[valid_mask].detach().float() / self.temp, dim=-1)
        return (self.temp ** 2) * F.kl_div(p, q, reduction="batchmean")


class MSCRSynergyLoss(nn.Module):
    """B10: MSCR gradient-detached synergy loss (L_syn) + dominance loss (L_dom) on fusion head."""

    def __init__(self):
        super().__init__()

    def forward(self, logits_fused, logits_lidar, logits_img, targets, observed=None):
        valid = targets >= 0
        if observed is not None:
            valid = valid & observed
        if not valid.any():
            return logits_fused.sum() * 0.0
        lf, ll, li, y = logits_fused[valid].float(), logits_lidar[valid].detach().float(), logits_img[valid].detach().float(), targets[valid]
        ce_f = F.cross_entropy(lf, y, reduction="none")
        ce_l = F.cross_entropy(ll, y, reduction="none")
        ce_i = F.cross_entropy(li, y, reduction="none")
        additive = F.cross_entropy((ll + li) / 2, y, reduction="none")
        weight = torch.sigmoid(additive - .5)
        synergy = torch.relu(ce_f - additive + .05)
        dominance = torch.relu(ce_f - torch.minimum(ce_l, ce_i))
        return (weight * (synergy + .5 * dominance)).mean()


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
