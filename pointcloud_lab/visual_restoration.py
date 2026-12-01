"""Paired synthetic restoration treatments and label-free LiDAR patch filtering."""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from .phase4_multimodal import model_result, paired_decode
from .sampling import point_validity


def darken_center(image):
    """Registered B15 synthetic degradation in ImageNet-normalized space."""
    corrupt = image.clone()
    h, w = image.shape[-2:]
    region = corrupt[..., h // 4:3 * h // 4, w // 4:3 * w // 4]
    black = image.new_tensor([-2.1179, -2.0357, -1.8044])[None, None, :, None, None]
    region.mul_(.25).add_(.75 * black)
    return corrupt


def rgb_squared_error(before, after):
    # The normalized offset cancels. Report RGB in the original [0, 1] scale.
    std = before.new_tensor([.229, .224, .225])[None, None, :, None, None]
    return ((before.float() - after.float()) * std.float()).square().mean()


def projected_range_keep(data, maps, patch, margin_m=1.):
    """Use relative LiDAR range inside a projected token, with no semantic labels."""
    valid = point_validity(data, maps, patch)
    keep = valid.clone()
    xy = data["image_coord"]
    offsets = data.get("unmix3d_offset", data["offset"]).long()
    batch = torch.arange(len(offsets), device=offsets.device).repeat_interleave(
        offsets.diff(prepend=offsets.new_zeros(1)), output_size=len(valid))
    height, width = maps.shape[-2:]
    rows, views = valid.nonzero(as_tuple=True)
    if not len(rows):
        return keep
    x, y = (xy[rows, views].float().clamp_min(0) / patch).long().unbind(-1)
    x, y = x.clamp_max(width - 1), y.clamp_max(height - 1)
    cells = ((batch[rows] * maps.shape[1] + views) * height + y) * width + x
    ranges = data["coord"].float().norm(dim=1)[rows]
    nearest = ranges.new_full((maps.shape[0] * maps.shape[1] * height * width,), float("inf"))
    nearest.scatter_reduce_(0, cells, ranges, reduce="amin")
    keep[rows, views] = ranges <= nearest[cells] + margin_m
    return keep


def install_dino_skip(model, api):
    """Reuse the measured B29 encoder short circuit with a matched UNI-4 checkpoint."""
    from .inference_profile import deploy_path

    deploy_path(model, api, "fusion_skip_encoder")

    def forward(self, data):
        return {"seg_logits": self.seg_head(self.backbone(data).feat)}

    model.forward = MethodType(forward, model)


def install_restoration(model, api, method):
    features = method == "b35_feature_restore"
    restore = None
    if method != "b35_depth_filter":
        channels, hidden = (model.backbone.img_enc.output_channels, 16) if features else (3, 16)
        restore = nn.Sequential(nn.Conv2d(channels, hidden, 3, padding=1), nn.GELU(),
                                nn.Conv2d(hidden, channels, 1))
        nn.init.zeros_(restore[-1].weight)
        nn.init.zeros_(restore[-1].bias)
        model.add_module("lab_phase4", restore)

    def forward(self, data):
        clean = data["image"]
        image = darken_center(clean) if self.training else clean
        encoder = self.backbone.img_enc
        extra = None
        if restore is not None and not features:
            image = image + restore(image.flatten(0, 1)).reshape_as(image)
            if self.training:
                extra = .2 * F.l1_loss(image.float(), clean.float())
            elif "lab_synthetic_clean_rgb" in data:
                error = rgb_squared_error(image, data["lab_synthetic_clean_rgb"]).detach()
                previous, count = getattr(encoder, "lab_rgb_restored_error", (0., 0))
                encoder.lab_rgb_restored_error = (previous + error, count + 1)
        maps, _, patch = api.get_image_feat(encoder, dict(data, image=image))
        if features:
            maps = maps + restore(maps.flatten(0, 1)).reshape_as(maps)
            if self.training:
                with torch.no_grad():
                    target, _, _ = api.get_image_feat(encoder, data)
                extra = .2 * F.smooth_l1_loss(maps.float(), target.float())
        elif method == "b35_depth_filter":
            data = dict(data, image_mask=projected_range_keep(data, maps, patch))
        logits = self.seg_head(paired_decode(self.backbone, api, data, maps, patch).feat)
        return model_result(self, logits, data if self.training else {}, extra)

    model.forward = MethodType(forward, model)
