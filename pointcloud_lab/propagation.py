"""Controlled visible-to-blind propagation in a single scan."""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from .point_branch import BlindZonePropagator, chunked_nearest_neighbor
from .sampling import point_validity
from .phase4_multimodal import model_result

BOUNDARY_MODES = {
    "b30_geo_soft": "geo_soft", "b30_geo_hard": "geo_hard",
    "b30_sem_aux_control": "sem_control", "b30_sem_soft": "sem_soft", "b30_sem_hard": "sem_hard",
    "b30_uncertainty": "uncertainty",
}
PROTOTYPE_MODES = {
    "b31_global": "global", "b31_online": "online", "b31_online_no_reject": "online_no_reject",
}


class BoundaryPropagation(BlindZonePropagator):
    """Reuse the B6 KNN update and vary the edge multiplier."""
    def __init__(self, channels, mode, hidden=32):
        super().__init__(channels, mode="local_knn_prop", hidden=hidden)
        self.boundary_mode = mode
        if mode.startswith("sem_"):
            self.edge = nn.Sequential(nn.Linear(channels + 2, hidden), nn.GELU(), nn.Linear(hidden, 1))
            nn.init.zeros_(self.edge[-1].weight)
            nn.init.constant_(self.edge[-1].bias, -1.)

    def forward(self, feat, xyz, visible, *, scores=None, labels=None):
        if not visible.any() or visible.all():
            return feat, None
        blind = ~visible
        distance, rows = chunked_nearest_neighbor(xyz[blind], xyz[visible], chunk_size=1024)
        source = feat[visible][rows]
        target = feat[blind]
        base = self.gate(torch.cat((target, source, distance[:, None] / 10.), dim=1))
        radial = (xyz[blind].float().norm(dim=1) - xyz[visible][rows].float().norm(dim=1)).abs()
        auxiliary = None
        mode = self.boundary_mode
        if mode.startswith("geo_"):
            evidence = torch.maximum(distance / 1.5, radial / .75)
            gain = (evidence < 1).float() if mode.endswith("hard") else torch.exp(-evidence)
        elif mode == "uncertainty":
            confidence = scores.detach().float().softmax(dim=1).amax(1)
            gain = confidence[visible][rows] * (1. - confidence[blind])
        else:
            edge = self.edge(torch.cat(((target - source).abs(), distance[:, None], radial[:, None]), 1)).flatten()
            gain = {"sem_control": lambda: torch.ones_like(edge),
                    "sem_soft": lambda: (-edge).sigmoid(),
                    "sem_hard": lambda: (edge < 0).float()}[mode]()
            if self.training and labels is not None:
                a, b = labels[blind], labels[visible][rows]
                valid = (a >= 0) & (b >= 0)
                losses = F.binary_cross_entropy_with_logits(edge.float(), (a != b).float(), reduction="none")
                auxiliary = (losses * valid).sum() / valid.sum().clamp_min(1)
        output = feat.clone()
        output[blind] = target + (base * gain[:, None] * self.proj(source)).to(feat.dtype)
        return output, auxiliary


class PrototypePropagation(nn.Module):
    """Match the predicted class only, with per-frame support and cosine rejection."""
    def __init__(self, channels, classes, mode, *, minimum=2, confidence=.5, similarity=.25):
        super().__init__()
        self.mode, self.classes = mode, classes
        self.minimum, self.confidence, self.similarity = minimum, confidence, similarity
        if mode == "global":
            self.prototypes = nn.Parameter(torch.randn(classes, channels) * channels**-.5)
        self.projection = nn.Linear(channels, channels, bias=False)
        nn.init.zeros_(self.projection.weight)
        self.totals = None

    def forward(self, feat, visible, scores):
        if visible.all():
            return feat
        confidence, classes = scores.detach().float().softmax(dim=1).max(1)
        blind = ~visible
        query = feat[blind].float()
        if self.mode == "global":
            prototypes = self.prototypes.float()
            support = torch.ones(self.classes, dtype=torch.bool, device=feat.device)
        else:
            # Early training can have low confidence everywhere. Fit the residual on
            # same-class support before imposing the hard inference confidence cutoff.
            eligible = visible if self.training else visible & (confidence >= self.confidence)
            group = classes[eligible]
            count = torch.bincount(group, minlength=self.classes)
            support = count >= self.minimum
            prototypes = feat.new_zeros((self.classes, feat.shape[1]), dtype=torch.float32)
            prototypes = prototypes.index_add(0, group, feat[eligible].float()) / count.clamp_min(1)[:, None]
        target_class = classes[blind]
        matched = prototypes[target_class]
        similarity = F.cosine_similarity(query, matched, dim=1)
        supported = support[target_class]
        # A missing predicted class never borrows a different class prototype.
        accept = supported if self.mode == "online_no_reject" else supported & (similarity >= self.similarity)
        gain = accept.float()
        if self.training and self.mode != "online_no_reject":
            gain = supported * ((similarity - self.similarity) * 8.).sigmoid()
        output = feat.clone()
        residual = self.projection(matched.to(feat.dtype)) * gain[:, None].to(feat.dtype)
        output[blind] = feat[blind] + residual
        if not self.training:
            stats = torch.stack((blind.sum(), support.sum(), supported.sum(), accept.sum(),
                                 (similarity * accept).sum().double(), feat.new_tensor(1).double())).detach()
            self.totals = stats if self.totals is None else self.totals + stats
        return output

    def statistics(self):
        if self.totals is None:
            return None
        blind, prototypes, supported, accepted, cos, frames = self.totals.cpu().tolist()
        return {"blind_queries": int(blind), "supported": int(supported), "accepted": int(accepted),
                "mean_supported_prototypes_per_fragment": prototypes / frames,
                "accepted_cosine_mean": cos / accepted if accepted else None,
                "fragments_with_blind_queries": int(frames)}


class RegionPropagation(nn.Module):
    """Bounded geometric grid regions; aggregate only visible support in each cell."""
    def __init__(self, channels, cell_size=1.):
        super().__init__()
        self.cell_size = cell_size
        self.projection = nn.Linear(channels, channels, bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self, feat, xyz, visible):
        if not visible.any() or visible.all():
            return feat
        cells, inverse = torch.unique(torch.floor(xyz.detach().float() / self.cell_size).long(),
                                      dim=0, return_inverse=True)
        count = torch.bincount(inverse[visible], minlength=len(cells))
        pooled = feat.new_zeros((len(cells), feat.shape[1]), dtype=torch.float32)
        pooled = pooled.index_add(0, inverse[visible], feat[visible].float()) / count.clamp_min(1)[:, None]
        target = ~visible
        values = pooled[inverse[target]].to(feat.dtype)
        output = feat.clone()
        output[target] = feat[target] + self.projection(values)
        return output


def propagate_frames(module, feat, xyz, visible, offsets, *, classifier=None, labels=None):
    """Do not mix points across scans even when the point backbone mixes batches."""
    parts, losses = [], []
    start = 0
    for end in offsets.tolist():
        if end <= start:
            continue
        points = slice(start, end)
        if isinstance(module, BoundaryPropagation):
            scores = classifier(feat[points]) if module.boundary_mode == "uncertainty" else None
            result, loss = module(feat[points], xyz[points], visible[points], scores=scores,
                                  labels=labels[points] if labels is not None else None)
            if loss is not None:
                losses.append(loss)
        elif isinstance(module, PrototypePropagation):
            result = module(feat[points], visible[points], classifier(feat[points]))
        else:
            result = module(feat[points], xyz[points], visible[points])
        parts.append(result)
        start = end
    if start != len(feat):
        raise ValueError("Propagation frame offsets do not cover the decoded points")
    return torch.cat(parts) if parts else feat, torch.stack(losses).mean() if losses else None


def install_decoder_propagation(model, api, method):
    channels, classes = model.seg_head.in_features, model.seg_head.out_features
    if method in BOUNDARY_MODES:
        module = BoundaryPropagation(channels, BOUNDARY_MODES[method])
    elif method in PROTOTYPE_MODES:
        module = PrototypePropagation(channels, classes, PROTOTYPE_MODES[method])
    else:
        module = RegionPropagation(channels)
    model.add_module("lab_phase4", module)
    original = api.assign_image_feat

    def assign(data, maps, patch, missing=None):
        data["lab_image_valid"] = point_validity(data, maps, patch).any(1)
        return original(data, maps, patch, missing)

    def forward(self, data):
        point = self.backbone(data)
        # Evaluation uses no target labels to choose sources, edges, gates or prototypes.
        labels = data["segment"].reshape(-1) if self.training and "segment" in data else None
        feat, extra = propagate_frames(module, point.feat, point.coord, point["lab_image_valid"],
                                       data.get("unmix3d_offset", data["offset"]),
                                       classifier=self.seg_head, labels=labels)
        result = model_result(self, self.seg_head(feat), data if self.training else {})
        if extra is not None:
            result["loss"] = result["loss"] + .1 * extra
        return result

    api.assign_image_feat = assign
    model.forward = MethodType(forward, model)
