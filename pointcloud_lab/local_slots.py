"""Point-only semantic slots on PTv3 decoder features."""
import math

import torch
from torch import nn

from .redesign import frame_index


class LocalSlotHead(nn.Module):
    def __init__(self, channels, classes, mode, *, slots=4, width=32):
        super().__init__()
        if mode not in {"ancestor", "grid", "pointwise"}:
            raise ValueError("Unknown local slot grouping")
        self.mode, self.slots, self.width = mode, slots, width
        self.queries = nn.Parameter(torch.empty(slots, width))
        nn.init.orthogonal_(self.queries)
        self.key = nn.Linear(channels, width, bias=False)
        self.value = nn.Linear(channels, width, bias=False)
        self.query = nn.Linear(width, width, bias=False)
        self.update = nn.GRUCell(width, width)
        self.classify = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, classes))

    def assignments(self, keys, queries, groups):
        projected = self.query(queries)
        scores = torch.stack([(keys * projected[groups, slot]).sum(-1) for slot in range(self.slots)], dim=1)
        return torch.softmax(scores.float() / math.sqrt(self.width), dim=1)

    def within_groups(self, features, groups, counts):
        keys, values = self.key(features), self.value(features).float()
        queries = self.queries.expand(len(counts), -1, -1)
        for _ in range(2):
            weights = self.assignments(keys, queries, groups)
            mass = weights.new_zeros(len(counts), self.slots).index_add_(0, groups, weights)
            totals = torch.stack([
                values.new_zeros(len(counts), self.width).index_add_(0, groups, values * weights[:, k, None])
                for k in range(self.slots)
            ], dim=1)
            updates = totals / mass.clamp_min(1.)[..., None]
            queries = self.update(updates.flatten(0, 1), queries.reshape(-1, self.width)).reshape_as(queries)
        weights = self.assignments(keys, queries, groups)
        semantic = self.classify(queries).float()
        logits = sum(weights[:, k, None] * semantic[groups, k] for k in range(self.slots))
        mass = weights.new_zeros(len(counts), self.slots).index_add_(0, groups, weights) / counts[:, None]
        balance = (mass - 1 / self.slots).square().sum(1).mean()
        entropy = -(weights * weights.clamp_min(1e-8).log()).sum(1) / math.log(self.slots)
        entropy = (entropy.new_zeros(len(counts)).index_add_(0, groups, entropy) / counts).mean()
        return logits, .05 * balance + .01 * entropy

    def forward(self, point, offsets):
        features = point.feat
        if not len(features):
            return features.new_zeros(0, self.classify[-1].out_features), features.sum()
        if self.mode == "pointwise":
            # Independent singletons use the same parameters and objective.
            # Chunk the control so the recurrent slot tensors fit at Batch 6.
            from torch.utils.checkpoint import checkpoint

            parts, penalties = [], []
            for part in features.split(16384):
                indices = torch.arange(len(part), device=features.device)
                args = (part, indices, torch.ones_like(indices))
                values, penalty = (checkpoint(self.within_groups, *args, use_reentrant=False) if self.training
                                   and torch.is_grad_enabled() else self.within_groups(*args))
                parts.append(values)
                penalties.append(penalty * len(part))
            return torch.cat(parts), sum(penalties) / len(features)

        frames = frame_index(offsets.long(), len(features))[:, None]
        if self.mode == "ancestor":
            depth = min(2, int(point.serialized_depth))
            cells = (point.serialized_code[0].long() >> (3 * depth))[:, None]
        else:
            cells = point.coord.float().floor().long()
        _, groups, counts = torch.unique(torch.cat((frames, cells), dim=1), dim=0,
                                         return_inverse=True, return_counts=True)
        selected = counts[groups] >= self.slots
        logits = features.new_zeros(len(features), self.classify[-1].out_features, dtype=torch.float32)
        if not selected.any():
            return logits, features.sum() * 0
        _, groups, counts = torch.unique(groups[selected], return_inverse=True, return_counts=True)
        logits[selected], penalty = self.within_groups(features[selected], groups, counts)
        return logits, penalty
