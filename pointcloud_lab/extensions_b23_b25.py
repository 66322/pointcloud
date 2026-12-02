"""Batch 8 (B23-B25): Multi-view aggregation, long-tail/small-object loss, and invalid-point isolation."""
import torch
from torch import nn
import torch.nn.functional as F


class MultiViewAggregator(nn.Module):
    """B23: Multi-view feature aggregation (last, first, mean, center_weighted, quality_weighted, topk_attn)."""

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
        """view_feats: (N, V, C), valid_mask: (N, V)."""
        # Invalid views can contain nonfinite placeholders. Mask before the
        # learned scorer as well as before reductions so its gradients stay finite.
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


def semantic_boundary(data, cell_size=1.0):
    xyz, labels = data["coord"], data["segment"]
    offset = data.get("unmix3d_offset", data["offset"]).long()
    lengths = offset.diff(prepend=offset.new_zeros(1))
    frames = torch.arange(len(offset), device=xyz.device).repeat_interleave(lengths, output_size=len(labels))
    cells = torch.cat((frames[:, None], torch.floor(xyz.float() / cell_size).long()), -1)
    groups, inverse = torch.unique(cells, dim=0, return_inverse=True)
    valid = labels >= 0
    largest = torch.iinfo(labels.dtype).max
    lo = labels.new_full((len(groups),), largest)
    hi = labels.new_full((len(groups),), -1)
    lo.scatter_reduce_(0, inverse[valid], labels[valid], reduce="amin")
    hi.scatter_reduce_(0, inverse[valid], labels[valid], reduce="amax")
    return valid & (lo[inverse] != hi[inverse])


class LongTailSmallObjectLoss(nn.Module):
    """B24: Focal, class-reweighted, boundary-weighted, and small-object boosted loss."""

    MODES = ("ce", "focal", "small_object_boost", "boundary_weighted", "class_reweighted", "hard_ce",
             "within_class_uniform", "within_class_hard")

    def __init__(self, mode="ce", gamma=2.0, small_ids=(1, 5, 6, 7), small_weight=2.0):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported loss mode: {mode}")
        self.mode = mode
        self.gamma = gamma
        self.small_ids = set(small_ids)
        self.small_weight = small_weight

    def forward(self, logits, targets, boundary_mask=None):
        valid = targets >= 0
        if not valid.any():
            return logits.sum() * 0.0
        lg, y = logits[valid].float(), targets[valid]
        ce = F.cross_entropy(lg, y, reduction="none")
        if self.mode == "ce":
            return ce.mean()
        if self.mode == "focal":
            pt = torch.exp(-ce)
            return (((1.0 - pt) ** self.gamma) * ce).mean()
        if self.mode == "class_reweighted":
            counts = torch.bincount(y, minlength=logits.shape[1]).float()
            weights = counts.clamp_min(1).rsqrt()[y]
            return (weights * ce).sum() / weights.sum()
        if self.mode == "hard_ce":
            return ce.topk((len(ce) + 3) // 4).values.mean()
        if self.mode in {"within_class_uniform", "within_class_hard"}:
            # Each present class retains its original frequency weight; only
            # the selected points within that class differ between the arms.
            selected = []
            for label in y.unique():
                values = ce[y == label]
                take = (len(values) + 3) // 4
                sample = (values.topk(take).values if self.mode == "within_class_hard" else
                          values[torch.randperm(len(values), device=values.device)[:take]])
                selected.append(sample.mean() * len(values))
            return torch.stack(selected).sum() / len(ce)
        if self.mode == "small_object_boost":
            w = torch.ones_like(ce)
            for cid in self.small_ids:
                w[y == cid] = self.small_weight
            return (w * ce).mean()
        # boundary_weighted
        if boundary_mask is not None:
            bm = boundary_mask[valid].float()
            return ((1.0 + bm) * ce).mean()
        return ce.mean()


class InvalidFeatureIsolator(nn.Module):
    """B25: Isolate invalid/unprojected points from Linear/BN bias and provide learnable missing token / Seq-IB gate."""

    MODES = ("valid_mask", "learnable_missing_token", "sequential_ib_gate")

    def __init__(self, channels, mode="valid_mask"):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unsupported isolator mode: {mode}")
        self.mode = mode
        if mode == "learnable_missing_token":
            self.missing_token = nn.Parameter(torch.zeros(1, channels))
        elif mode == "sequential_ib_gate":
            self.ib_gate = nn.Sequential(nn.Linear(channels * 2, channels), nn.Sigmoid())

    def forward(self, point_feat, img_feat, valid_mask):
        if self.mode == "valid_mask":
            return torch.where(valid_mask[:, None], img_feat, torch.zeros_like(img_feat))
        if self.mode == "learnable_missing_token":
            tok = self.missing_token.expand(len(img_feat), -1).to(img_feat.dtype)
            return torch.where(valid_mask[:, None], img_feat, tok)
        # sequential_ib_gate: bottleneck conditioning on point_feat first
        g = self.ib_gate(torch.cat((point_feat.float(), img_feat.float()), dim=-1)).to(img_feat.dtype)
        return torch.where(valid_mask[:, None], g * img_feat, torch.zeros_like(img_feat))
