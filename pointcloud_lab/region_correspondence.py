"""Match projected visual observations to bounded 3D regions before late fusion."""
import torch
from torch import nn
from torch.nn import functional as F


def local_visual_detail(maps, patch, sizes_hw=None):
    """Return the token-wise residual from a masked 3x3 image-neighborhood mean."""
    h, w = maps.shape[-2:]
    flat = maps.flatten(0, 1).float()
    if sizes_hw is None:
        local_mean = F.avg_pool2d(flat, 3, stride=1, padding=1, count_include_pad=False)
    else:
        sizes = sizes_hw.flatten(0, 1)
        y = torch.arange(h, device=maps.device) * patch
        x = torch.arange(w, device=maps.device) * patch
        valid = ((y[None, :, None] < sizes[:, 0, None, None])
                 & (x[None, None, :] < sizes[:, 1, None, None]))[:, None].float()
        means = F.avg_pool2d(flat * valid, 3, stride=1, padding=1)
        support = F.avg_pool2d(valid, 3, stride=1, padding=1)
        local_mean = means / support.clamp_min(1 / 9)
    return (flat - local_mean).reshape_as(maps).to(maps.dtype)


def sibling_mean(feature, xyz, frames, visible, size):
    """Average other directly observed points in the same 3D cell and source frame."""
    keys = torch.cat((frames[:, None], (xyz.float() / size).floor().long()), dim=1)
    cells, inverse = torch.unique(keys, dim=0, return_inverse=True)
    active = visible.nonzero(as_tuple=True)[0]
    group = inverse[active]
    values = feature.float()[active]
    totals = values.new_zeros((len(cells), feature.shape[1])).index_add_(0, group, values)
    counts = values.new_zeros(len(cells)).index_add_(0, group, torch.ones_like(group, dtype=values.dtype))
    valid = visible & (counts[inverse] > 1)
    numerator = totals[inverse] - torch.where(visible[:, None], feature.float(), 0.)
    pooled = numerator / (counts[inverse] - 1).clamp_min(1)[:, None]
    return pooled.masked_fill(~valid[:, None], 0).to(feature), valid


class RegionalVisualFusion(nn.Module):
    """A same-capacity point, mean or affinity correspondence probe with a visual-only auxiliary path."""

    def __init__(self, point_width, image_width, classes, hidden=64):
        super().__init__()
        self.geometry = nn.Linear(point_width, hidden)
        self.semantic = nn.Linear(image_width, hidden)
        self.detail = nn.Linear(image_width, hidden)
        self.visual_head = nn.Linear(hidden, classes)
        self.fused_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, classes))

    def forward(self, point, semantic, detail, xyz, offsets, visible, mode, stats=None):
        geom = self.geometry(point)
        semantic = self.semantic(semantic)
        detail = self.detail(detail) if detail is not None else torch.zeros_like(semantic)
        visual_only = self.visual_head(F.gelu(semantic + detail))
        if mode in {"semantic", "point"}:
            context = semantic
        else:
            lengths = offsets.diff(prepend=offsets.new_zeros(1))
            frames = torch.arange(len(offsets), device=xyz.device).repeat_interleave(lengths, output_size=len(xyz))
            fine, fine_valid = sibling_mean(semantic, xyz, frames, visible, .4)
            coarse, coarse_valid = sibling_mean(semantic, xyz, frames, visible, 1.2)
            candidates = torch.stack((semantic, fine, coarse), dim=1)
            mask = torch.stack((torch.ones_like(visible), fine_valid, coarse_valid), dim=1)
            if mode == "mean":
                weights = mask.float() / mask.sum(dim=1, keepdim=True)
            elif mode == "affinity":
                scores = (F.normalize(geom.float(), dim=1)[:, None]
                          * F.normalize(candidates.float(), dim=2)).sum(dim=2) / .2
                weights = scores.masked_fill(~mask, -torch.inf).softmax(dim=1)
            else:
                raise ValueError(f"Unknown region correspondence mode: {mode}")
            context = (candidates * weights.to(candidates.dtype)[..., None]).sum(1)
            if stats is not None:
                stats.update(region_fine_points=fine_valid.sum().detach(),
                             region_coarse_points=coarse_valid.sum().detach(),
                             region_max_weight=weights.max(dim=1).values.mean().detach())
        visual = F.gelu(context + detail)
        delta = self.fused_head(torch.cat((geom, visual), dim=1)) + self.visual_head(visual)
        return delta, visual_only
