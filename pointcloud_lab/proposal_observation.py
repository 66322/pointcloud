"""Propagate counts of geometry and camera availability through PTv3 pooling."""
import torch
from torch import nn


STATE = "lab_observation_counts"


def observation_counts(mask, keep, offsets):
    lengths = offsets.diff(prepend=offsets.new_zeros(1))
    if len(lengths) != len(keep) or mask.shape[1] != keep.shape[1]:
        raise ValueError("Observation state requires point and camera frame alignment")
    geometry = mask.bool().any(dim=1)
    available = (mask.bool() & keep.bool().repeat_interleave(lengths.long(), dim=0,
                                                            output_size=len(mask))).any(1)
    return torch.stack((available, ~geometry, geometry & ~available), dim=1).float()


def pool_observation(_layer, inputs, point):
    original = inputs[0][STATE]
    inverse = point["pooling_inverse"].long()
    point[STATE] = original.new_zeros((len(point.feat), 3)).index_add_(0, inverse, original)


def missing_context(counts, *, distinguish):
    fractions = counts[:, 1:] / counts.sum(-1, keepdim=True).clamp_min(1.)
    if not distinguish:
        return torch.cat((fractions.sum(-1, keepdim=True), torch.zeros_like(fractions[:, :1])), dim=1)
    return fractions


def observation_residual(layer, parent, coarse, inverse, dtype):
    method = layer.lab_state_method
    local = missing_context(parent[STATE], distinguish=method != "p_state_uniform")
    if method == "p_state_pool":
        pooled = missing_context(coarse[STATE], distinguish=True)[inverse]
        # Only points with local missing support accept a learned coarse missing context.
        local = torch.lerp(local, pooled, .5) * (local.sum(dim=-1, keepdim=True) > 0)
    return layer.lab_state_token(local).to(dtype)


def install_observation(backbone, api, method):
    pools = [module for module in backbone.modules() if isinstance(module, api.SerializedPooling)]
    unpools = [module for module in backbone.modules() if isinstance(module, api.SerializedUnpooling)]
    if len(pools) != 4 or len(unpools) != 4:
        raise ValueError("Observation state requires the four registered PTv3 pooling pairs")
    for pool in pools:
        pool.register_forward_hook(pool_observation)
    for layer in unpools:
        width = next(child.out_features for child in layer.proj.modules() if isinstance(child, nn.Linear))
        layer.lab_state_method = method
        layer.lab_state_token = nn.Linear(2, width, bias=False)
        nn.init.zeros_(layer.lab_state_token.weight)
