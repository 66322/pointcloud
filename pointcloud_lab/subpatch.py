"""Low-rank subpatch decoding at the finest DITR visual injection."""
from types import MethodType

import torch
from torch import nn

from .redesign import frame_index
from .sampling import point_validity


def patch_geometry(uv, depth, patch_id, patch_size):
    """Projective depth moments and a regularized depth plane per camera patch."""
    _, group, count = torch.unique(patch_id, return_inverse=True, return_counts=True)
    moments = torch.cat((uv, depth[:, None]), dim=1)
    mean = moments.new_zeros(len(count), 3).index_add_(0, group, moments) / count[:, None]
    x, y, z = (moments - mean[group]).unbind(1)
    terms = torch.stack((x.square(), y.square(), x * y, x * z, y * z, z.square()), dim=1)
    xx, yy, xy, xz, yz, zz = (terms.new_zeros(len(count), 6).index_add_(0, group, terms) / count[:, None]).unbind(1)
    xx, yy = xx + 1e-3, yy + 1e-3
    divisor = (xx * yy - xy.square()).clamp_min(1e-6) * mean[:, 2].clamp_min(1.)
    slopes = torch.stack(((yy * xz - xy * yz) / divisor, (xx * yz - xy * xz) / divisor), dim=1)
    maximum = depth.new_full((len(count),), -torch.inf).scatter_reduce_(0, group, depth, reduce="amax")
    minimum = depth.new_full((len(count),), torch.inf).scatter_reduce_(0, group, depth, reduce="amin")
    stats = torch.stack((mean[:, 2].log1p(), zz.clamp_min(0).sqrt().log1p(),
                         count.float().div(patch_size ** 2).log1p(), (maximum - minimum).log1p()), dim=1)
    return torch.cat((stats, slopes.clamp(-4, 4)), dim=1)[group]


class SubpatchResidual(nn.Module):
    def __init__(self, channels, out, *, subpatch, use_geometry, rank=32):
        super().__init__()
        self.subpatch, self.use_geometry = subpatch, use_geometry
        self.content = nn.Linear(channels, 16)
        self.coefficients = nn.Sequential(nn.Linear(24, 64), nn.GELU(), nn.Linear(64, rank))
        self.basis = nn.Linear(rank, out, bias=False)
        nn.init.zeros_(self.coefficients[-1].weight)
        nn.init.zeros_(self.coefficients[-1].bias)
        nn.init.normal_(self.basis.weight, std=.001)

    def encode(self, data, maps, patch):
        depth = data["lab_depth"].float()
        valid = point_validity(data, maps, patch) & depth.isfinite() & (depth > 0)
        offsets = data.get("unmix3d_offset", data["offset"])
        if len(offsets) != len(maps):
            raise ValueError("SPCD needs one visual feature grid per original frame")
        views, height, width = maps.shape[1], *maps.shape[-2:]
        ids = torch.arange(views, device=maps.device)
        last = torch.where(valid, ids, -1).amax(dim=1)
        rows = (last >= 0).nonzero(as_tuple=True)[0]
        if not len(rows):
            return rows, maps.new_zeros(0, self.basis.in_features)
        camera = last[rows]
        frame = frame_index(offsets.long(), len(last))[rows]
        uv = data["image_coord"][rows, camera].float() / patch
        x, y = uv.long().unbind(1)
        fractional = uv - uv.floor() - .5
        patch_id = ((frame * views + camera) * height + y) * width + x
        geometry = (patch_geometry(fractional, depth[rows, camera], patch_id, patch) if self.use_geometry
                    else uv.new_zeros(len(rows), 6))
        coordinates = fractional if self.subpatch else torch.zeros_like(fractional)
        content = self.content(maps.movedim(2, -1))[frame, camera, y, x]
        return rows, self.coefficients(torch.cat((content, coordinates.to(content), geometry.to(content)), dim=1))


def install_subpatch(model, api, method):
    decoder = [layer for layer in model.backbone.dec.modules() if isinstance(layer, api.SerializedUnpooling)]
    if len(decoder) != 4:
        raise ValueError("SPCD expects the four-stage pinned DITR decoder")
    layer = decoder[-1]
    linear = next(module for module in layer.proj_image_feat.modules() if isinstance(module, nn.Linear))
    adapter = SubpatchResidual(linear.in_features, linear.out_features,
                               subpatch=method == "i1_spcd_subpatch", use_geometry=method != "i1_spcd_patch")
    model.add_module("lab_phase4", adapter)
    original_assign = api.assign_image_feat
    original_unpool = layer.forward

    def assign(data, maps, patch, missing=None):
        data["lab_spcd_rows"], data["lab_spcd_coefficients"] = adapter.encode(data, maps, patch)
        return original_assign(data, maps, patch, missing)

    def inject(self, point):
        parent = original_unpool(point)
        rows = parent.pop("lab_spcd_rows")
        coefficients = parent.pop("lab_spcd_coefficients")
        if len(rows):
            parent.feat = parent.feat.index_add(0, rows, adapter.basis(coefficients).to(parent.feat.dtype))
        return parent

    api.assign_image_feat = assign
    layer.forward = MethodType(inject, layer)
