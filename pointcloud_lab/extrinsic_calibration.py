"""Predict one camera-frame SE(3) correction from LiDAR and image evidence."""
import math

import torch
from torch import nn
import torch.nn.functional as F


def rotation_matrix(vector):
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1)
    skew = skew.unflatten(-1, (3, 3))
    length = vector.norm(dim=-1)[..., None, None]
    identity = torch.eye(3, dtype=vector.dtype, device=vector.device)
    return (identity + torch.sinc(length / math.pi) * skew
            + .5 * torch.sinc(length / (2 * math.pi)).square() * (skew @ skew))


def project(points, intrinsics, twist):
    restored = points @ rotation_matrix(twist[..., :3]).transpose(-1, -2) + twist[..., None, 3:]
    image = restored @ intrinsics.transpose(-1, -2)
    divisor = image[..., 2:]
    xy = image[..., :2] / torch.where(divisor.abs() > 1e-5, divisor, torch.ones_like(divisor))
    return xy, restored[..., 2]


def in_front(xy, z, height, width, margin=0):
    return (z > 1e-5) & (xy[..., 0] >= -margin) & (xy[..., 0] < width + margin) & (
        xy[..., 1] >= -margin) & (xy[..., 1] < height + margin)


class CameraCalibrator(nn.Module):
    """Pool camera-wide alignment evidence over zero and ± probes of each SE(3) axis."""
    def __init__(self, point_channels, image_channels, hidden=32, samples=384):
        super().__init__()
        self.samples = samples
        self.point = nn.Linear(point_channels, 16)
        self.image = nn.Conv2d(image_channels, 16, 1)
        self.head = nn.Sequential(nn.Linear(13 * 3, hidden), nn.GELU(), nn.Linear(hidden, 6))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        scale = torch.tensor([math.radians(4)] * 3 + [.26] * 3)
        self.register_buffer("scale", scale)
        probes = torch.eye(6) * torch.tensor([math.radians(2)] * 3 + [.15] * 3)
        self.register_buffer("probes", torch.cat((torch.zeros(1, 6), probes, -probes)))

    def forward(self, point, grid, points, intrinsics, patch):
        width, height = grid.shape[-1] * patch, grid.shape[-2] * patch
        with torch.autocast(point.device.type, enabled=False):
            initial, depth = project(points.float(), intrinsics.float(), self.probes[0])
            eligible = torch.where(in_front(initial, depth, height, width, margin=2 * patch) & (depth > 1))[0]
            if not len(eligible):
                return self.scale.new_zeros(6), False
            if len(eligible) > self.samples:
                stride = torch.arange(self.samples, device=point.device) * len(eligible) // self.samples
                eligible = eligible[stride]
            xy, z = project(points[eligible].float(), intrinsics.float(), self.probes)
            valid = in_front(xy, z, height, width)
            pixels = 2 * (xy + .5) / xy.new_tensor([width, height]) - 1
            pixels = pixels.masked_fill(~valid[..., None], 0.)
        queries = self.point(point[eligible]).float()
        guide = self.image(grid[None]).float()
        with torch.autocast(point.device.type, enabled=False):
            keys = F.grid_sample(guide, pixels[None], align_corners=False, padding_mode="border")[0]
            keys = keys.permute(1, 2, 0)
            score = (F.normalize(queries, dim=-1)[None] * F.normalize(keys, dim=-1)).sum(-1)
            support = valid.float().mean(1)
            count = valid.sum(1).clamp_min(1)
            average = score.masked_fill(~valid, 0).sum(1) / count
            dispersion = (score - average[:, None]).square().masked_fill(~valid, 0).sum(1) / count
            statistics = torch.cat((average, dispersion, support))
        return self.head(statistics).float().tanh() * self.scale, True


def reproject_frame(points, intrinsics, twist, height, width):
    xy, depth = project(points.transpose(0, 1), intrinsics, twist)
    visible = in_front(xy, depth, height, width)
    radius = ((xy + .5) / xy.new_tensor([width, height]) - .5).square().sum(-1)
    primary = radius.masked_fill(~visible, torch.inf).argmin(0)
    return xy.transpose(0, 1), visible.transpose(0, 1), depth.transpose(0, 1), primary


@torch.no_grad()
def correction_statistics(points, intrinsics, estimate, applied, target, support, height, width):
    relative = rotation_matrix(estimate[:, :3]) @ rotation_matrix(target[:, :3]).transpose(-1, -2)
    sine = torch.stack((relative[:, 2, 1] - relative[:, 1, 2], relative[:, 0, 2] - relative[:, 2, 0],
                        relative[:, 1, 0] - relative[:, 0, 1]), dim=-1).norm(dim=-1) * .5
    cosine = (relative.diagonal(dim1=-1, dim2=-2).sum(-1) - 1) * .5
    rotation = torch.rad2deg(torch.atan2(sine, cosine))
    translation = (estimate[:, 3:] - target[:, 3:]).norm(dim=-1) * 100
    clean, visible, _, _ = reproject_frame(points, intrinsics, target, height, width)
    before, in_view, _, _ = reproject_frame(points, intrinsics, torch.zeros_like(target), height, width)
    after, remapped, _, _ = reproject_frame(points, intrinsics, applied, height, width)
    use = visible & in_view & remapped & support[None]
    return torch.stack((support.sum(), rotation[support].sum(), translation[support].sum(), use.sum(),
                        (before[use] - clean[use]).norm(dim=-1).sum(),
                        (after[use] - clean[use]).norm(dim=-1).sum())).double()
