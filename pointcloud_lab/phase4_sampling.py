"""Bounded point-to-image search and view aggregation for DITR."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .extensions_b23_b25 import MultiViewAggregator
from .fusion_correspondence import SEARAFTOutlierRejector, get_anchors, splat_depth_buffer
from .phase4_methods import RAW_DEPTH_METHODS
from .sampling import point_validity

SEARCH = {
    "b12_center": "center", "b12_anchors_vert": "vertical_5",
    "b12_anchors_horiz": "horizontal_5", "b12_anchors_iso": "isotropic_5",
    "b12_anchors_ring9": "ring_9", "b12_dynamic": "ring_9",
    "b12_coarse_to_fine": "ring_9",
}
OCCLUSION = {
    "b13_single_pixel": "single_pixel", "b13_min_pool_3x3": "min_pool_3x3",
    "b13_depth_splat": "depth_splat",
    "b13_raw_depth_3x3": "min_pool_3x3",
    "b13_adaptive_depth": "single_pixel",
}
REJECTION = {"b14_softmax", "b14_null", "b14_sigmoid", "b14_searaft_reject",
             "b14_geometry_only", "b14_semantic_only"}
SINGLE_CUE = {"b14_geometry_only", "b14_semantic_only"}
LEARNED_VIEWS = {"b23_attn", "b23_topk_attn"}
VIEWS = LEARNED_VIEWS | {"b23_valid_mean", "b23_quality_weighted", "b23_depth_weighted", "b23_consensus", "b23_incidence",
                         "b23_center_weighted"}


def adaptive_depth_surface(depth, view, x, y, distance):
    """Optical-axis depth determines a bounded radius in the resized image."""
    axis = torch.arange(-3, 4, device=x.device)
    dy, dx = torch.meshgrid(axis, axis, indexing="ij")
    offsets = torch.stack((dx, dy), -1).reshape(-1, 2)
    radius = (30 / distance.float().clamp_min(1)).ceil().clamp(1, 3)
    nx = x[..., None] + offsets[:, 0]
    ny = y[..., None] + offsets[:, 1]
    allowed = ((offsets.abs().amax(-1) <= radius[..., None, None])
               & (nx >= 0) & (nx < depth.shape[-1]) & (ny >= 0) & (ny < depth.shape[-2]))
    gathered = depth[view[..., None], ny.clamp(0, depth.shape[-2] - 1), nx.clamp(0, depth.shape[-1] - 1)]
    return gathered.masked_fill(~allowed, float("inf")).amin(-1)


def view_consensus(features, support):
    """Leave-one-view-out cosine; missing views cannot vote or receive weight."""
    votes = F.normalize(features.float().masked_fill(~support[..., None], 0), dim=-1)
    other = votes.sum(1, keepdim=True) - votes
    agreement = F.cosine_similarity(votes, other, dim=-1)
    neutral = (support.sum(-1, keepdim=True) < 2) | (other.square().sum(-1) < 1e-10)
    return (2 * agreement.masked_fill(neutral, 0)).exp().masked_fill(~support, 0)


def finite_bilinear_support(grid, pixel_finite, view):
    """Require the full border-padded stencil, including zero-weight neighbours."""
    _, height, width = pixel_finite.shape
    with torch.no_grad():
        x = (((grid[..., 0] + 1) * width - 1) / 2).clamp(0, width - 1)
        y = (((grid[..., 1] + 1) * height - 1) / 2).clamp(0, height - 1)
        left, top = x.long(), y.long()
        right, bottom = (left + 1).clamp_max(width - 1), (top + 1).clamp_max(height - 1)
        return (pixel_finite[view, top, left] & pixel_finite[view, top, right]
                & pixel_finite[view, bottom, left] & pixel_finite[view, bottom, right])


class CorrespondenceAssignment(nn.Module):
    def __init__(self, method, channels, point_inputs, classes, chunk_size=256):
        super().__init__()
        self.method = method
        self.chunk_size = chunk_size
        self.register_buffer("anchors", get_anchors(SEARCH.get(method, "isotropic_5" if method in REJECTION else "center")))
        if len(self.anchors) > 1 and method not in SINGLE_CUE:
            self.query = nn.Linear(point_inputs, 32)
            self.key = nn.Linear(channels, 32)
        if method == "b12_dynamic":
            self.offset = nn.Linear(point_inputs, 2 * len(self.anchors))
            nn.init.zeros_(self.offset.weight)
            nn.init.zeros_(self.offset.bias)
        if method == "b14_geometry_only":
            self.log_scale = nn.Parameter(torch.tensor(0.0))
        elif method in REJECTION:
            self.image_classes = nn.Linear(channels, classes)
            self.point_classes = nn.Linear(point_inputs, classes)
            if method == "b14_searaft_reject":
                self.reject = SEARAFTOutlierRejector(point_inputs)
            elif method not in {"b14_softmax", "b14_semantic_only"}:
                self.reject = nn.Linear(3, 1)
        if method in LEARNED_VIEWS:
            self.views = MultiViewAggregator(
                channels, mode="topk_attn", topk=2 if method == "b23_topk_attn" else None)
        elif method in VIEWS:
            self.views = MultiViewAggregator(
                channels, mode="mean" if method == "b23_valid_mean" else "quality_weighted")

    def sample(self, maps, raw, uv, visible, z, depth, targets, quality, patch, pixel_finite=None):
        cameras, height, width, channels = maps.shape
        view = torch.arange(cameras, device=uv.device)[None, :, None]
        shift = self.anchors
        if self.method == "b12_dynamic":
            shift = shift + 2 * self.offset(raw).float().tanh().reshape(len(uv), 1, -1, 2)

        def normalized_grid(x, y):
            return torch.stack(((x + .5) / (width * patch) * 2 - 1,
                                (y + .5) / (height * patch) * 2 - 1), -1)

        def grid_values(grid):
            return F.grid_sample(maps.permute(0, 3, 1, 2).float(), grid.transpose(0, 1),
                                 padding_mode="border", align_corners=False).permute(2, 0, 3, 1).to(maps.dtype)

        if self.method == "b12_coarse_to_fine":
            coarse_shift = self.anchors * 4
            coarse = uv[..., None, :].float() + coarse_shift
            x_coarse, y_coarse = coarse.unbind(-1)
            eligible = (visible[..., None] & (x_coarse >= 0) & (x_coarse < width * patch)
                        & (y_coarse >= 0) & (y_coarse < height * patch))
            x_coarse = x_coarse.masked_fill(~eligible, 0)
            y_coarse = y_coarse.masked_fill(~eligible, 0)
            keys = F.normalize(self.key(grid_values(normalized_grid(x_coarse, y_coarse))).float(), dim=-1)
            query = F.normalize(self.query(raw).float(), dim=-1)
            logits = (keys * query[:, None, None]).sum(-1) / .2
            posterior = logits.masked_fill(~eligible, -1e4).softmax(-1).masked_fill(~eligible, 0)
            center = (posterior[..., None] * coarse_shift).sum(-2, keepdim=True)
            shift = center + self.anchors
        pixels = uv[..., None, :].float() + shift
        finite = torch.isfinite(pixels).all(-1)
        valid = (finite & visible[..., None] & (pixels[..., 0] >= 0)
                 & (pixels[..., 0] < width * patch) & (pixels[..., 1] >= 0)
                 & (pixels[..., 1] < height * patch))
        safe = pixels.masked_fill(~finite[..., None], 0)
        x = safe[..., 0]
        y = safe[..., 1]

        residual = None
        if depth.numel():
            depth_x = (x + .5).floor().long().clamp(0, depth.shape[-1] - 1)
            depth_y = (y + .5).floor().long().clamp(0, depth.shape[-2] - 1)
            surface = (adaptive_depth_surface(depth, view, depth_x, depth_y, z)
                       if self.method == "b13_adaptive_depth" else depth[view, depth_y, depth_x])
            known = surface.isfinite() & z[..., None].isfinite() & valid
            residual = torch.where(known, z[..., None] - surface, 0)
            if self.method in OCCLUSION:
                valid = valid & ~(known & (residual > .8))

        # Flatten camera and point for bilinear sampling, which also trains offsets.
        if self.method in SEARCH:
            grid = normalized_grid(x, y)
            if self.method == "b12_dynamic":
                if pixel_finite is None:
                    pixel_finite = maps.isfinite().all(-1)
                    maps = maps.masked_fill(~pixel_finite[..., None], 0)
                valid = valid & finite_bilinear_support(grid, pixel_finite, view)
                # Grid backward reads the input stencil even with zero upstream
                # gradient. Give it finite maps and disconnect rejected coordinates.
                grid = grid.masked_fill(~valid[..., None], 0)
            values = grid_values(grid)
        else:
            x_idx = (x / patch).long().clamp(0, width - 1)
            y_idx = (y / patch).long().clamp(0, height - 1)
            values = maps[view, y_idx, x_idx]
        values = values.masked_fill(~valid[..., None], 0)

        observed = valid.any(-1)
        scores = x.new_zeros(x.shape)
        if len(self.anchors) > 1 and self.method not in SINGLE_CUE:
            key = F.normalize(self.key(values).float(), dim=-1)
            query = F.normalize(self.query(raw).float(), dim=-1)
            scores = (key * query[:, None, None]).sum(-1) / .2
        aux = scores.sum() * 0
        support = observed
        if self.method == "b14_geometry_only":
            scale = self.log_scale.exp().clamp_max(100)
            depth_error = torch.where(known, residual.abs() / .8, .5)
            scores = -depth_error * scale
            weights = scores.masked_fill(~valid, -1e4).softmax(-1).masked_fill(~valid, 0)
            weights = weights * scores.exp()
        elif self.method == "b14_semantic_only":
            image_logits = self.image_classes(values).float()
            point_logits = self.point_classes(raw).float()
            scores = F.cosine_similarity(image_logits.softmax(-1),
                                         point_logits.softmax(-1)[:, None, None], dim=-1) / .2
            weights = scores.masked_fill(~valid, -1e4).softmax(-1).masked_fill(~valid, 0)
            labeled = (targets[:, None] >= 0) & valid[..., 0]
            if self.training and labeled.any():
                aux = .1 * (F.cross_entropy(point_logits[labeled.any(1)], targets[labeled.any(1)])
                            + F.cross_entropy(image_logits[:, :, 0][labeled],
                                              targets[:, None].expand_as(labeled)[labeled]))
        elif self.method in REJECTION:
            # Point-sampled semantic supervision uses only available LiDAR labels.
            image_logits = self.image_classes(values).float()
            point_logits = self.point_classes(raw).float()
            similarity = F.cosine_similarity(image_logits.softmax(-1), point_logits.softmax(-1)[:, None, None], dim=-1)
            distance = residual.abs() / z.abs().clamp_min(1)[..., None]
            distance = torch.where(known, distance, 0)
            scores = scores + similarity - distance
            count = valid.sum(-1)
            info = torch.stack(((distance * valid).sum(-1) / count.clamp_min(1),
                                similarity.masked_fill(~valid, 0).amax(-1),
                                count / len(self.anchors)), -1)
            if self.method == "b14_searaft_reject":
                reject, scale = self.reject(raw[:, None].expand(-1, cameras, -1).flatten(0, 1),
                                            *info.flatten(0, 1).unbind(-1))
                reject, scale = reject.reshape_as(count), scale.reshape_as(count)
                supervised = known.any(-1)
                if self.training and supervised.any():
                    depth_error = distance.masked_fill(~known, 0).amax(-1)
                    aux = aux + .1 * self.reject.mixture_nll(
                        depth_error[supervised], reject[supervised], scale[supervised])
            elif self.method != "b14_softmax":
                reject = self.reject(info).squeeze(-1).float().sigmoid()
                supervised = known.any(-1)
                if self.training and supervised.any():
                    occluded = (residual.masked_fill(~known, -torch.inf).amax(-1) > .8)
                    aux = aux + .1 * F.binary_cross_entropy(reject[supervised], occluded[supervised].float())
            eligible = (targets >= 0) & observed.any(1)
            if self.training and eligible.any():
                aux = aux + .1 * F.cross_entropy(point_logits[eligible], targets[eligible])
                labeled = (targets[:, None] >= 0) & valid[..., 0] & ~(known[..., 0] & (residual[..., 0] > .8))
                if labeled.any():
                    aux = aux + .1 * F.cross_entropy(image_logits[:, :, 0][labeled],
                                                    targets[:, None].expand_as(labeled)[labeled])
            if self.method == "b14_null":
                null_score = torch.logit(reject.clamp(1e-5, 1 - 1e-5))
                weights = torch.cat((scores.masked_fill(~valid, -1e4), null_score[..., None]), -1).softmax(-1)[..., :-1]
            elif self.method != "b14_softmax":
                weights = scores.masked_fill(~valid, -1e4).softmax(-1) * (1 - reject[..., None])
            else:
                weights = scores.masked_fill(~valid, -1e4).softmax(-1)
            weights = weights.masked_fill(~valid, 0)
            support = observed & (weights.sum(-1) > 0)
        else:
            weights = scores.masked_fill(~valid, -1e4).softmax(-1).masked_fill(~valid, 0)
        features = (values * weights[..., None].to(values.dtype)).sum(-2)
        if self.method in VIEWS:
            view_quality = None
            if self.method == "b23_quality_weighted":
                view_quality = quality[view, y_idx, x_idx].squeeze(-1)
            elif self.method == "b23_depth_weighted":
                view_quality = torch.exp(-residual[..., 0].abs() / .8)
            elif self.method == "b23_consensus":
                view_quality = view_consensus(features, support)
            elif self.method == "b23_incidence":
                view_quality = .05 + .95 * z.float().clamp(0, 1)
            elif self.method == "b23_center_weighted":
                clipped = torch.stack((x[..., 0], y[..., 0]), -1) + .5
                relative = clipped / clipped.new_tensor((width * patch, height * patch))
                view_quality = (-2 * (2 * relative - 1).square().sum(-1)).exp()
            result = self.views(features, support, quality=view_quality)
        else:
            last = (support * torch.arange(1, cameras + 1, device=uv.device)).argmax(1)
            result = features[torch.arange(len(uv), device=uv.device), last]
        return result, support.any(1), aux

    def forward(self, data, maps, patch, missing=None):
        bounds = data.get("unmix3d_offset", data["offset"]).tolist()
        if (len(bounds) != len(maps) or (bounds and bounds[-1] != len(data["coord"]))
                or bounds != sorted(bounds)):
            raise ValueError("Point and image batches have different offsets")
        valid = point_validity(data, maps, patch)
        depth_mode = OCCLUSION.get(self.method, "single_pixel" if self.method in
                                   (REJECTION - {"b14_semantic_only"}) | {"b23_depth_weighted"} else None)
        if depth_mode and ("lab_depth" not in data or data["lab_depth"].shape != valid.shape):
            raise ValueError(f"{self.method} requires aligned camera-axis depth for every point and view")
        incidence = data.get("lab_incidence") if self.method == "b23_incidence" else None
        if self.method == "b23_incidence" and (incidence is None or incidence.shape != valid.shape):
            raise ValueError("Incidence weighting requires a raw geometry cosine per point and camera")
        targets = data.get("segment", torch.full((len(valid),), -1, device=maps.device, dtype=torch.long))
        raw = data["feat"]
        results, masks, losses = [], [], []
        start = 0
        for batch, (end, frame) in enumerate(zip(bounds, maps)):
            xyz_depth = data["lab_depth"][start:end].float() if depth_mode else valid[start:end].float()
            if incidence is not None:
                xyz_depth = incidence[start:end]
            uv = data["image_coord"][start:end]
            frame_valid = valid[start:end]
            depth = maps.new_empty(0)
            if depth_mode:
                frame_valid = frame_valid & xyz_depth.isfinite() & (xyz_depth > 0)
                h, w = (size * patch for size in frame.shape[-2:])
                if self.method in RAW_DEPTH_METHODS:
                    depth = data["lab_raw_depth_buffer"][batch].float()
                    if depth.shape != (len(frame), h, w):
                        raise ValueError("Original-depth raster does not match the resized camera geometry")
                else:
                    depth = torch.stack([
                        splat_depth_buffer(uv[:, cam], xyz_depth[:, cam], frame_valid[:, cam], h, w, mode=depth_mode)
                        for cam in range(len(frame))])
            quality = maps.new_empty(0)
            if self.method == "b23_quality_weighted":
                rgb = data["image"][batch].float()
                mean = rgb.new_tensor([.485, .456, .406])[None, :, None, None]
                std = rgb.new_tensor([.229, .224, .225])[None, :, None, None]
                linear = (rgb * std + mean).clamp(0, 1)
                intensity = linear.mean(dim=1, keepdim=True)
                # Downweight locally underexposed and saturated tokens.
                quality = F.adaptive_avg_pool2d(
                    (1 - (2 * intensity - 1).abs()).clamp_min(.02), frame.shape[-2:])[:, 0]
            indices = torch.arange(end - start, device=maps.device)
            frame_maps = frame.permute(0, 2, 3, 1)
            pixel_finite = None
            if self.method == "b12_dynamic":
                pixel_finite = frame_maps.isfinite().all(-1)
                frame_maps = frame_maps.masked_fill(~pixel_finite[..., None], 0)
            for idx in indices.split(self.chunk_size):
                if not len(idx):
                    continue
                args = (frame_maps, raw[start:end][idx], uv[idx], frame_valid[idx],
                        xyz_depth[idx], depth, targets[start:end][idx], quality, patch, pixel_finite)
                if self.training and torch.is_grad_enabled() and self.method not in OCCLUSION:
                    result, mask, aux = checkpoint(self.sample, *args, use_reentrant=False,
                                                   preserve_rng_state=False)
                else:
                    result, mask, aux = self.sample(*args)
                results.append(result)
                masks.append(mask)
                if self.method in REJECTION:
                    losses.append(aux * len(idx))
            start = end
        observed = torch.cat(masks) if masks else valid.new_zeros((0,))
        result = torch.cat(results) if results else maps.new_zeros((0, maps.shape[2]))
        if missing is not None:
            result = torch.where(observed[:, None], result, missing.to(result.dtype))
        data["lab_image_valid"] = observed
        if losses:
            data["lab_candidate_loss"] = torch.stack(losses).sum() / len(observed)
        return result
