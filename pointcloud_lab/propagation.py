"""Controlled visible-to-blind propagation in a single scan."""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from .point_branch import BlindZonePropagator, chunked_nearest_neighbor, exact_neighbors
from .neighbors import research_neighbors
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

BOUNDARY_K_MODES = {
    **{f"b30_knn{k}": (k, "none", False) for k in (1, 4, 8, 16)},
    "b30_k8_geo_soft": (8, "geo_soft", False),
    "b30_k8_geo_hard": (8, "geo_hard", False),
    "b30_k8_radius": (8, "radius", False),
    "b30_k8_sem_aux": (8, "sem_control", True),
    "b30_k8_sem_soft": (8, "sem_soft", False),
    "b30_k8_sem_soft_aux": (8, "sem_soft", True),
    "b30_k8_sem_hard_aux": (8, "sem_hard", True),
}
PROTOTYPE_CANDIDATES = {
    "b31_online_top3": ("online", 3, 2, True),
    "b31_online_all": ("online", None, 2, True),
    "b31_global_online": ("hybrid", 1, 2, True),
    "b31_online_super": ("super", 1, 2, True),
    "b31_online_support1": ("online", 1, 1, True),
}
PROTOTYPE_SOURCE_RULES = {"b37_negative": "negative", "b37_distance": "distance",
                          "b37_region": "region", "b37_reliable_source": "reliable"}
# Explicit project grouping in the nuScenes train-ID order. No cross-dataset transfer is implied.
NUSCENES_SUPERCLASSES = (0, 1, 2, 2, 2, 1, 3, 0, 2, 2, 4, 4, 4, 5, 0, 5)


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


class BoundaryKPropagation(BoundaryPropagation):
    """Exact candidates and the same per-edge residual for every K and gate control."""

    def __init__(self, channels, k, mode, auxiliary):
        super().__init__(channels, mode)
        self.k, self.auxiliary = k, auxiliary
        self.totals = None

    def forward(self, feat, xyz, visible, *, scores=None, labels=None):
        if not visible.any() or visible.all():
            return feat, None
        distance, rows = exact_neighbors(xyz[~visible], xyz[visible], self.k)
        source, target = feat[visible], feat[~visible]
        radial = (xyz[~visible].float().norm(dim=1, keepdim=True)
                  - xyz[visible].float().norm(dim=1)[rows]).abs()
        train_labels = self.training and self.auxiliary and labels is not None
        losses, valid_count = [], []
        updates, nonempty = [], []
        for start in range(0, len(target), 1024):
            sl = slice(start, start + 1024)
            src = source[rows[sl]]
            dst = target[sl, None].expand_as(src)
            dist, rad = distance[sl], radial[sl]
            edge_gain = torch.ones_like(dist)
            mode = self.boundary_mode
            if mode in {"geo_soft", "geo_hard", "radius"}:
                evidence = dist / 1.5 if mode == "radius" else torch.maximum(dist / 1.5, rad / .75)
                edge_gain = (-evidence).exp() if mode == "geo_soft" else (evidence < 1).float()
            elif mode.startswith("sem_"):
                logits = self.edge(torch.cat(((dst - src).abs(), dist[..., None], rad[..., None]), -1))[..., 0]
                if mode == "sem_soft":
                    edge_gain = (-logits.float()).sigmoid()
                elif mode == "sem_hard":
                    edge_gain = (logits < 0).float()
                if train_labels:
                    a, b = labels[~visible][sl, None], labels[visible][rows[sl]]
                    valid = (a >= 0) & (b >= 0)
                    bce = F.binary_cross_entropy_with_logits(logits.float(), (a != b).float(), reduction="none")
                    losses.append((bce * valid).sum())
                    valid_count.append(valid.sum())
            base = self.gate(torch.cat((dst, src, dist[..., None] / 10.), -1))
            weight = (1 + dist).reciprocal()
            weight = edge_gain * (weight / weight.sum(1, keepdim=True))
            updates.append((self.proj(src).float() * base.float() * weight[..., None]).sum(1).to(feat.dtype))
            if not self.training:
                nonempty.append((edge_gain > 0).any(1).sum())
        if nonempty:
            stats = torch.stack((visible.new_tensor(len(target), dtype=torch.int64),
                                 visible.new_tensor(rows.numel(), dtype=torch.int64),
                                 torch.stack(nonempty).sum())).detach()
            self.totals = stats if self.totals is None else self.totals + stats
        out = feat.clone()
        out[~visible] = target + torch.cat(updates)
        auxiliary_loss = torch.stack(losses).sum() / torch.stack(valid_count).sum().clamp_min(1) if losses else None
        return out, auxiliary_loss

    def statistics(self):
        if self.totals is None:
            return None
        blind, edges, supported = self.totals.cpu().tolist()
        return {"requested_neighbors": self.k, "blind_queries": blind, "candidate_edges": edges,
                "queries_with_nonzero_edge": supported, "queries_rejected_all_edges": blind - supported}


class PrototypeCandidatePropagation(PrototypePropagation):
    """Match candidates in the same frame, keeping support, class search and similarity separate."""

    def __init__(self, channels, classes, mode, k, minimum, reject, *, superclasses=None, similarity=.25,
                 source_rule=None):
        super().__init__(channels, classes, "global" if mode == "hybrid" else "online",
                         minimum=minimum, similarity=similarity)
        self.mode, self.k, self.reject = mode, k, reject
        self.source_rule = source_rule
        if mode == "super":
            mapping = NUSCENES_SUPERCLASSES if superclasses is None else superclasses
            if len(mapping) != classes or min(mapping) < 0:
                raise ValueError("Superclass fallback requires a complete dataset-specific map")
            self.register_buffer("superclasses", torch.as_tensor(mapping, dtype=torch.long))
            self.super_count = max(mapping) + 1
        self.by_class = None

    def forward(self, feat, visible, scores, xyz=None):
        if visible.all():
            return feat
        confidence, predicted = scores.detach().float().softmax(1).max(1)
        blind = ~visible
        has_visible = bool(visible.any())
        if not has_visible and self.mode != "hybrid":
            if not self.training:
                zeros = torch.zeros(self.classes, device=feat.device, dtype=torch.long)
                count = torch.bincount(predicted, minlength=self.classes)
                self.record_candidates(count, count, zeros, zeros, count)
            return feat
        eligible = visible if self.training else visible & (confidence >= self.confidence)
        if self.source_rule == "reliable":
            ranks = scores.detach().float().softmax(1).topk(2, dim=1).values
            margin = ranks[:, 0] - ranks[:, 1]
            # Compare sources within the actual visible set for this frame.
            eligible = eligible & (margin >= margin[visible].median())
        classes = predicted[eligible]
        count = torch.bincount(classes, minlength=self.classes)
        supported = count >= self.minimum
        sums = feat.new_zeros((self.classes, feat.shape[1]), dtype=torch.float32)
        sums = sums.index_add(0, classes, feat[eligible].float())
        online = sums / count.clamp_min(1)[:, None]
        prototypes = online
        if self.mode == "hybrid":
            global_bank = self.prototypes.float()
            prototypes = torch.where(supported[:, None], (global_bank + online) * .5, global_bank)
        support = torch.ones_like(supported) if self.mode == "hybrid" else supported
        initial = predicted[blind]
        query = feat[blind].float()
        # Normalize before the dot product and disable AMP so candidate ordering uses FP32 cosine.
        with torch.autocast(device_type=feat.device.type, enabled=False):
            cosine = F.normalize(query, dim=1) @ F.normalize(prototypes, dim=1).T
        if self.k == 1:
            candidates = initial[:, None]
        elif self.k is None:
            candidates = torch.arange(self.classes, device=feat.device).expand(len(initial), -1)
        else:
            candidates = scores[blind].detach().topk(min(self.classes, self.k), dim=1).indices
        candidate_support = support[candidates]
        candidate_score = cosine.gather(1, candidates)
        if self.source_rule == "negative":
            eligible_negatives = (torch.arange(self.classes, device=feat.device) != candidates[..., None])
            negatives = cosine[:, None].masked_fill(~(eligible_negatives & support), -2).amax(2)
            candidate_score = candidate_score - .5 * negatives.clamp_min(0)
        elif self.source_rule == "distance":
            positions = xyz.new_zeros(self.classes, 3, dtype=torch.float32).index_add_(
                0, classes, xyz[eligible].float()) / count.clamp_min(1)[:, None]
            distance = (xyz[blind, None].float() - positions[candidates]).norm(dim=2)
            candidate_score = candidate_score - .15 * (distance / 30).clamp_max(1)
        elif self.source_rule == "region":
            _, regions = torch.unique((xyz.detach().float() / 8.).floor().long(), dim=0, return_inverse=True)
            width = int(regions.max()) + 1
            sp = torch.bincount(regions[eligible] * self.classes + classes, minlength=width * self.classes)
            candidate_support &= sp[regions[blind, None] * self.classes + candidates] > 0
        sim, rank = candidate_score.masked_fill(~candidate_support, -2).max(1)
        picked = candidates.gather(1, rank[:, None])[:, 0]
        have = candidate_support.any(1)
        selected = prototypes[picked]
        use_super = torch.zeros_like(have)
        if self.mode == "super":
            grouping = self.superclasses
            group_count = count.new_zeros(self.super_count).index_add_(0, grouping, count)
            grouped = sums.new_zeros((self.super_count, sums.shape[1])).index_add_(0, grouping, sums)
            coarse = grouping[initial]
            use_super = ~have & (group_count[coarse] >= self.minimum)
            pooled = grouped[coarse] / group_count[coarse].clamp_min(1)[:, None]
            selected = torch.where(use_super[:, None], pooled, selected)
            sim = torch.where(use_super, F.cosine_similarity(query, pooled, 1), sim)
        reliable = have | use_super
        accept = reliable & ((sim >= self.similarity) if self.reject else True)
        gain = (reliable * ((sim - self.similarity) * 8).sigmoid()
                if self.training and self.reject else accept.float())
        output = feat.clone()
        output[blind] = feat[blind] + self.projection(selected.to(feat.dtype)) * gain[:, None].to(feat.dtype)
        if not self.training:
            def counts(mask):
                return torch.bincount(initial[mask], minlength=self.classes)

            total = torch.bincount(initial, minlength=self.classes)
            self.record_candidates(total, counts(~supported[initial]), counts(accept), counts(accept & use_super),
                                   torch.zeros_like(total) if has_visible else total)
        return output

    def record_candidates(self, queries, unsupported, accepted, coarse, no_source):
        row = torch.stack((queries, unsupported, accepted, coarse, no_source)).detach()
        self.by_class = row if self.by_class is None else self.by_class + row

    def statistics(self):
        if self.by_class is None:
            return None
        names = ("queries", "initial_class_absent", "accepted", "superclass_accepted", "no_visible_source")
        return dict(zip(names, self.by_class.cpu().tolist()))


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


class VisualEvidencePropagation(nn.Module):
    """Send only projected image evidence to nearby, unobserved points in a single scan."""

    def __init__(self, image_channels, channels, mode):
        super().__init__()
        if mode not in {"off", "fixed", "reliable"}:
            raise ValueError("Unknown visual propagation mode")
        self.mode = mode
        self.project = nn.Linear(image_channels, channels, bias=False)

    def forward(self, visual, point, xyz, visible, offsets):
        features = self.project(visual.masked_fill(~visible[:, None], 0))
        if self.mode == "off":
            return features, visible
        ends = offsets.tolist()
        if not ends or ends[-1] != len(xyz) or ends != sorted(ends) or ends[0] < 0:
            raise ValueError("Visual propagation requires the original frame offsets")
        propagated = features.clone()
        has_evidence = visible.clone()
        # Search and gates use detached geometry. Their source rows are real projections only.
        xyz, point = xyz.detach().float(), point.detach().float()
        for start, end in zip([0, *ends[:-1]], ends, strict=True):
            local = visible[start:end]
            sources = local.nonzero(as_tuple=True)[0] + start
            targets = (~local).nonzero(as_tuple=True)[0] + start
            if not len(sources) or not len(targets):
                continue
            distance, index = research_neighbors(xyz[targets], xyz[sources], 4)
            for rows, distances, neighbors in zip(targets.split(2048), distance.split(2048), index.split(2048),
                                                  strict=True):
                source_rows = sources[neighbors]
                keep = distances <= 2.
                if self.mode == "reliable":
                    radial_gap = (xyz[source_rows].norm(dim=-1) - xyz[rows].norm(dim=-1)[:, None]).abs()
                    match = F.cosine_similarity(point[source_rows], point[rows, None], dim=-1)
                    keep &= (radial_gap <= .75) & (match >= .5)
                weight = keep / (1 + distances)
                weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-8)
                propagated[rows] = (features[source_rows] * weight[..., None]).sum(1).to(features.dtype)
                has_evidence[rows] = keep.any(1)
        return propagated, has_evidence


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
        elif isinstance(module, PrototypeCandidatePropagation):
            result = module(feat[points], visible[points], classifier(feat[points]), xyz[points])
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
    elif method in BOUNDARY_K_MODES:
        module = BoundaryKPropagation(channels, *BOUNDARY_K_MODES[method])
    elif method in PROTOTYPE_MODES:
        module = PrototypePropagation(channels, classes, PROTOTYPE_MODES[method])
    elif method in PROTOTYPE_CANDIDATES:
        module = PrototypeCandidatePropagation(channels, classes, *PROTOTYPE_CANDIDATES[method])
    elif method in PROTOTYPE_SOURCE_RULES:
        module = PrototypeCandidatePropagation(channels, classes, "online", 3, 2, True,
                                               source_rule=PROTOTYPE_SOURCE_RULES[method])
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
        if not self.training and data.get("lab_capture_pre_propagation", False):
            result["pre_propagation_logits"] = self.seg_head(point.feat)
        if extra is not None:
            result["loss"] = result["loss"] + .1 * extra
        return result

    api.assign_image_feat = assign
    model.forward = MethodType(forward, model)
