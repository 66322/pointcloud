"""Appearance controls and a LiDAR local-structure residual for December research."""
import torch
from torch import nn
from torch.nn import functional as F

from .phase4_methods import REDESIGN_BLUR_METHODS


def visual_placebo(extract, mode, seed):
    def wrapped(encoder, data):
        maps, auxiliary, patch = extract(encoder, data)
        if mode == "real":
            return maps, auxiliary, patch
        flat = maps.flatten(-2)
        if mode == "camera_mean":
            flat = flat.float().mean(-1, keepdim=True).to(maps).expand_as(flat)
        else:
            # The same mask, coordinates and feature multiset survive. Each
            # camera gets its own permutation, shared across frames and TTA.
            generator = torch.Generator().manual_seed(seed)
            permutation = torch.stack([
                torch.randperm(flat.shape[-1], generator=generator) for _ in range(maps.shape[1])
            ]).to(maps.device)
            flat = flat.gather(-1, permutation[None, :, None].expand_as(flat))
        return flat.reshape_as(maps), auxiliary, patch
    return wrapped


def center_blur(images):
    """Apply the registered central 31x31 Gaussian to model-space RGB."""
    h, w = images.shape[-2:]
    region = images[..., h // 4:3 * h // 4, w // 4:3 * w // 4]
    if min(region.shape[-2:]) <= 15:
        raise ValueError("Redesign blur requires central image support wider than its radius")
    channels = images.shape[-3]
    coordinates = torch.arange(-15, 16, device=images.device, dtype=torch.float32)
    kernel = (-coordinates.square() / 128).exp()
    kernel = (kernel / kernel.sum()).to(images.dtype)
    views = region.flatten(0, 1)
    horizontal = F.conv2d(F.pad(views, (15, 15, 0, 0), mode="reflect"),
                          kernel.expand(channels, 1, 1, 31), groups=channels)
    blurred = F.conv2d(F.pad(horizontal, (0, 0, 15, 15), mode="reflect"),
                       kernel.reshape(1, 1, 31, 1).expand(channels, 1, 31, 1), groups=channels)
    output = images.clone()
    output[..., h // 4:3 * h // 4, w // 4:3 * w // 4] = blurred.reshape_as(region)
    return output


class TokenResidual(nn.Module):
    def __init__(self, channels, width=64):
        super().__init__()
        self.project = nn.Sequential(nn.Conv2d(channels, width, 1), nn.GELU(), nn.Conv2d(width, channels, 1))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, maps):
        return maps + self.project(maps.flatten(0, 1)).reshape_as(maps)


def appearance_consistency(student, target, support):
    """Match corresponding projected patch rows. The reference has no gradient."""
    left = student.movedim(2, -1)[support].float()
    right = target.movedim(2, -1)[support].detach().float()
    return F.smooth_l1_loss(left, right, reduction="sum") / max(1, left.numel())


def supported_tokens(data, maps, patch):
    from .sampling import point_validity

    valid = point_validity(data, maps, patch)
    offsets = data.get("unmix3d_offset", data["offset"]).long()
    frame = frame_index(offsets, len(valid))
    if len(offsets) != len(maps):
        raise ValueError("Token consistency requires original camera batch offsets")
    rows, cameras = valid.nonzero(as_tuple=True)
    x, y = (data["image_coord"][rows, cameras] / patch).long().unbind(-1)
    support = torch.zeros((*maps.shape[:2], *maps.shape[-2:]), device=maps.device, dtype=torch.bool)
    support[frame[rows], cameras, y, x] = True
    return support


def frame_index(offsets, count):
    sizes = torch.diff(offsets, prepend=offsets.new_zeros(1))
    return torch.repeat_interleave(torch.arange(len(offsets), device=offsets.device), sizes, output_size=count)


def install_blur_consistency(model, api, method, generator):
    from types import MethodType

    from .phase4_multimodal import model_result
    from .training_models import run_point_backbone

    backbone = model.backbone
    model.lab_token_residual = TokenResidual(backbone.img_enc.output_channels)

    def forward(self, data):
        from .sampling import point_validity

        use_blur = self.training and (data.get("lab_validate_appearance", False)
                                     or torch.rand((), generator=generator).item() < .5)
        use_blur = use_blur and method != REDESIGN_BLUR_METHODS[0]
        image_data = dict(data, image=center_blur(data["image"])) if use_blur else data
        with torch.no_grad():
            raw, _, patch = api.get_image_feat(backbone.img_enc, image_data)
        maps = self.lab_token_residual(raw)
        # Same checked projection and decoder in all arms.
        inputs = dict(data, image_mask=point_validity(data, maps, patch))
        inputs["image_feat"] = api.assign_image_feat(inputs, maps, patch, backbone.missing_feature_embedding)
        logits = self.seg_head(run_point_backbone(backbone, api.Point, inputs).feat)
        extra = None
        if use_blur and method == REDESIGN_BLUR_METHODS[2]:
            support = supported_tokens(inputs, maps, patch)
            with torch.no_grad():
                clean, _, _ = api.get_image_feat(backbone.img_enc, data)
                target = self.lab_token_residual(clean)
            extra = .25 * appearance_consistency(maps, target, support)
        result = model_result(self, logits, data, extra)
        if extra is not None:
            result["lab_appearance_loss"] = extra.detach()
            if data.get("lab_validate_appearance"):
                result["lab_appearance_graph"] = (extra, maps)
            if data.get("lab_mechanism_stats"):
                result["lab_mechanism_stats"] = {"appearance_target_patches": support.sum().detach()}
        return result

    model.forward = MethodType(forward, model)


def residual_logits(head, geometry, visual, point_logits, visible, *, isolated):
    conditioning = geometry.detach() if isolated else geometry
    delta = head(torch.cat((conditioning[visible], visual[visible]), dim=1))
    logits = point_logits.clone()
    # The point head has the same all-point objective in both arms.
    logits[visible] = point_logits[visible].detach() + delta.to(point_logits.dtype)
    return logits


class LocalStructureResidual(nn.Module):
    """Per-frame Cartesian neighborhoods, using local scatter rather than global KNN."""
    def __init__(self, channels, *, centered, cell_size=1.0):
        super().__init__()
        self.centered, self.cell_size = centered, cell_size
        self.net = nn.Sequential(nn.Linear(channels + 5, 64), nn.GELU(), nn.Linear(64, channels))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, xyz, offsets):
        xyz = xyz.float()
        grid = torch.floor(xyz / self.cell_size)
        if self.centered:
            frame = frame_index(offsets.long(), len(xyz))
            cells, inverse, counts = torch.unique(torch.cat((frame[:, None], grid.long()), dim=1),
                                                   dim=0, return_inverse=True, return_counts=True)
            mean = xyz.new_zeros(len(cells), 3).index_add_(0, inverse, xyz) / counts[:, None]
            displacement = xyz - mean[inverse]
            squared = displacement.square().sum(-1)
            radius = xyz.new_zeros(len(cells)).index_add_(0, inverse, squared) / counts
            geometry = torch.cat((displacement / self.cell_size, counts[inverse, None].float().log1p(),
                                  radius[inverse, None].clamp_min(1e-8).sqrt() / self.cell_size), dim=1)
        else:
            # Identical parameter count and a useful pointwise control.
            fractional = xyz / self.cell_size - grid - .5
            geometry = torch.cat((fractional, fractional.square().sum(-1, keepdim=True),
                                  torch.ones_like(fractional[:, :1])), dim=1)
        return self.net(torch.cat((features, geometry.to(features)), dim=1))
