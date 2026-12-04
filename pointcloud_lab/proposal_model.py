"""Late fusion on image-independent PTv3 features for the proposal experiments."""
from math import radians
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from .training_protocol import (ADAPTIVE_METRIC_METHOD, CALIBRATION_METHODS, INDEPENDENT_GATE_METHOD,
                                CALIBRATED_OFFSET_METHODS, COVARIANCE_OFFSET_METHODS, METRIC_OFFSET_METHODS,
                                FACTORED_GATE_METHODS, OBSERVATION_METHODS, RANGE_CONTEXT_METHODS,
                                RGB_DETAIL_METHODS, TOKEN_TEMPLATE_METHOD)

INDEPENDENT_RETURN = {INDEPENDENT_GATE_METHOD, *FACTORED_GATE_METHODS}
BIDIRECTIONAL = {"p_shared", "p_blind", "p_asym", "p_neighbor", "p_prior", "p_distill", *INDEPENDENT_RETURN}
QUALITY_GATES = BIDIRECTIONAL | {"p_oneway"}
IMAGE_DEPTH = QUALITY_GATES | {"p_imgdepth", "p_reject"}
NEIGHBORS = {"p_neighbor", "p_prior", "p_distill"}
PRIOR = {"p_prior", "p_distill"}
CENTER = {"p_center", *CALIBRATION_METHODS, *RGB_DETAIL_METHODS, *RANGE_CONTEXT_METHODS, *OBSERVATION_METHODS}
LEARNED_CALIBRATION = {"p_calib_aux", "p_calib_se3"}
OFFSET_ONLY = {"p_offset", *CALIBRATED_OFFSET_METHODS}
METRIC_RADIUS_M = .5
METRIC_RADIUS_BINS_M = (.125, .25, .375, .5, .625, .75)


def local_structure(xyz, points=None):
    cells = torch.floor(xyz.float()).long()
    _, index, counts = torch.unique(cells, dim=0, return_inverse=True, return_counts=True)
    n = len(counts)
    count = counts.float()[:, None]
    local = xyz.float() - cells.float()
    mean = local.new_zeros(n, 3).index_add_(0, index, local) / count
    spread = (local - mean[index]).square().sum(1, keepdim=True)
    variance = local.new_zeros(n, 1).index_add_(0, index, spread) / count
    stats = torch.cat((count[index].log1p(), variance[index].sqrt(),
                       spread.sqrt(), xyz.float().norm(dim=1, keepdim=True) / 50), dim=1)
    if points is None:
        return stats, None
    values = points.float()
    pooled = values.new_zeros(n, values.shape[1]).index_add_(0, index, values) / count
    maximum = values.new_full(pooled.shape, torch.finfo(values.dtype).min)
    maximum = maximum.scatter_reduce(0, index[:, None].expand_as(values), values, reduce="amax")
    return stats, torch.cat((points, pooled[index], maximum[index]), dim=1)


def image_statistics(normalized, patch):
    rgb = (normalized.float() * normalized.new_tensor([.229, .224, .225])[:, None, None]
           + normalized.new_tensor([.485, .456, .406])[:, None, None]).clamp(0, 1)
    gray = (rgb * rgb.new_tensor([.299, .587, .114])[:, None, None]).sum(0, keepdim=True)
    padded = F.pad(gray[None], (1, 1, 1, 1), mode="replicate")[0]
    dx = padded[:, 1:-1, 2:] - gray
    dy = padded[:, 2:, 1:-1] - gray
    lap = dx + dy + padded[:, 1:-1, :-2] + padded[:, :-2, 1:-1] - 2 * gray
    moments = F.avg_pool2d(torch.cat((rgb, gray, gray.square(), dx.abs() + dy.abs(), lap.abs())), patch)
    quality = torch.cat((moments[3:4], (moments[4:5] - moments[3:4].square()).clamp_min(0).sqrt(),
                         moments[5:7]))
    return torch.cat((moments[:3], quality)), quality


def grid_values(grid, xy):
    # xy is in token-center coordinates. Accumulate and interpolate in fp32 under AMP.
    _, height, width = grid.shape
    unit = 2 * (xy.float() + .5) / xy.new_tensor([width, height]).float() - 1
    return F.grid_sample(grid[None].float(), unit[None], padding_mode="border",
                         align_corners=False)[0].permute(1, 2, 0)


def depth_buffer(xy, z, valid, h, w):
    pix = (xy[valid] + .5).floor().long()
    ids = pix[:, 1].clamp(0, h - 1) * w + pix[:, 0].clamp(0, w - 1)
    return z.new_full((h * w,), torch.inf).scatter_reduce(0, ids, z[valid], reduce="amin")


def local_metric_radius(depths, xy):
    """Reduce the radius near large front-surface LiDAR depth changes."""
    grid = depths[None, None]
    known = grid.isfinite()
    far = F.max_pool2d(grid.masked_fill(~known, -torch.inf), 3, stride=1, padding=1)[0, 0]
    near = -F.max_pool2d((-grid).masked_fill(~known, -torch.inf), 3, stride=1, padding=1)[0, 0]
    pixels = (xy + .5).floor().long()
    span = (far - near)[pixels[:, 1], pixels[:, 0]]
    span = torch.where(span.isfinite(), span.clamp_min(0), 0.)
    return METRIC_RADIUS_M - .25 * span / (1. + span)


def projection_std_tokens(coordinates, depth, intrinsic, patch, *, point_dependent):
    """Propagate an isotropic SE(3) research prior through the pinhole Jacobian."""
    signed_focal = intrinsic.float().diagonal()[:2]
    if point_dependent:
        x, y = ((coordinates.float() - intrinsic[:2, 2].float()) / signed_focal).unbind(-1)
        z = depth.float().clamp_min(.1)
    else:
        x = y = depth.new_zeros((), dtype=torch.float32)
        z = depth.new_tensor(20., dtype=torch.float32)
    # These are covariance parameters, not the known injected error of a test sample.
    translation = (.08 / z).square()
    rotation = radians(.5)**2
    common = (x * y).square()
    xvar = translation * (1 + x.square()) + rotation * (common + (1 + x.square()).square() + y.square())
    yvar = translation * (1 + y.square()) + rotation * (common + (1 + y.square()).square() + x.square())
    return (torch.stack((xvar, yvar), dim=-1).sqrt() * signed_focal.abs() / patch).clamp_max(2.)


def detail_rows(priority, geometry):
    """Select the same quarter of supported points at either spatial priority."""
    count = (len(priority) + 3) // 4
    if not count:
        return torch.empty(0, dtype=torch.long, device=priority.device)
    ordered = torch.argsort(priority, descending=True, stable=True) if geometry else None
    return (ordered[:count] if geometry else
            (torch.arange(count, device=priority.device) * len(priority) + len(priority) // 2) // count)


def pixel_details(rgb, pixel, coarse_color):
    pixel_offsets = pixel.new_tensor([[0., 0.], [-1., 0.], [1., 0.], [0., -1.], [0., 1.]])
    fine = grid_values(rgb, pixel[:, None] + pixel_offsets)
    fine = (fine * fine.new_tensor([.229, .224, .225]) + fine.new_tensor([.485, .456, .406])).clamp(0, 1)
    center, left, right, up, down = fine.unbind(1)
    return torch.cat((center - coarse_color, (right - left) * .5, (down - up) * .5), dim=-1)


def point_view_reliability(depth, near):
    error = (depth - torch.where(near.isfinite(), near, depth)).relu()
    return torch.exp(-error / (.5 + .03 * depth))


def view_selection(uv, valid, keep, primary, pose, h, w, allow_neighbors):
    if not valid.shape[1]:
        return torch.full_like(primary, -1), torch.zeros_like(primary, dtype=torch.bool)
    rows = torch.arange(len(primary), device=primary.device)
    available = valid & keep
    current = available[rows, primary]
    adjacent = available & pose[primary, :, 0].bool()
    neighbor = ~current & adjacent.any(1) & allow_neighbors
    cost = ((uv + .5) / uv.new_tensor([w, h]) - .5).square().sum(-1)
    nearest = cost.masked_fill(~adjacent, torch.inf).argmin(1)
    camera = torch.where(current, primary, torch.where(neighbor, nearest, -1))
    return camera, neighbor


class ProposalFusion(nn.Module):
    def __init__(self, method, image_channels, width, hidden):
        super().__init__()
        self.method = method
        self.visual = nn.Conv2d(image_channels, width, 1)
        self.detail = nn.Conv2d(7, width, 1, bias=False)
        self.query = nn.Linear(width, width)
        self.offset = nn.Linear(width, 10)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.geometry = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.image_depth = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.image_depth.weight)
        nn.init.constant_(self.image_depth.bias, 3.)
        self.null = nn.Linear(width, 1)
        self.gates = nn.Sequential(nn.Linear(2 * width + 9, hidden), nn.GELU(), nn.Linear(hidden, 2))
        self.to_image = nn.Linear(width, width, bias=False)
        self.inject = nn.Linear(width, width, bias=False)
        self.pose_gate = nn.Linear(3, 1)
        self.prior = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, width))
        self.register_buffer("anchors", torch.tensor([[0, 0], [-1, 0], [1, 0], [0, -2], [0, 2.]]))
        self.totals = None
        self.calibration_totals = None
        self.metric_totals = None
        self.detail_totals = None
        self.reliability_totals = None
        active = {"visual", "detail", "inject"} if method != "p_lidar" else set()
        if method not in {"p_lidar", *CENTER}:
            active |= {"query", "offset"}
        if method not in {"p_lidar", *OFFSET_ONLY, *CENTER}:
            active.add("geometry")
        if method in LEARNED_CALIBRATION:
            from .extrinsic_calibration import CameraCalibrator

            self.calibrator = CameraCalibrator(width, image_channels, hidden)
            active.add("calibrator")
        if method in IMAGE_DEPTH:
            active.add("image_depth")
        if method in QUALITY_GATES or method == "p_reject":
            active.add("null")
        if method in FACTORED_GATE_METHODS:
            self.appearance = nn.Sequential(nn.Linear(4, hidden), nn.GELU(), nn.Linear(hidden, 2))
            active.add("appearance")
        elif method in QUALITY_GATES:
            active.add("gates")
        if method in RGB_DETAIL_METHODS:
            self.pixel_refine = nn.Linear(9, width, bias=False)
            nn.init.zeros_(self.pixel_refine.weight)
            active.add("pixel_refine")
        if method in BIDIRECTIONAL:
            active.add("to_image")
        if method in NEIGHBORS:
            active.add("pose_gate")
        if method in PRIOR:
            active.add("prior")
        if method in RANGE_CONTEXT_METHODS:
            from .point_branch import RangeDensityContext

            self.context = RangeDensityContext(width, method == "p_context_adaptive")
            active.add("context")
        for name, module in self.named_children():
            module.requires_grad_(name in active)

    def candidates(self, p, grid, xy, z, depths, neighbor, predicted_depth, *, meters_per_token=None, radius_m=METRIC_RADIUS_M,
                   calibration_std=None):
        h, w = grid.shape[-2:]
        if self.method in CENTER:
            samples = xy[:, None]
            weights = p.new_ones(len(p), 1).float()
            return samples, weights, grid_values(grid, samples)[:, 0]
        delta = self.offset(p).float().reshape(-1, 5, 2).tanh()
        # Preserve the center as a valid candidate even near an image boundary.
        delta = torch.cat((torch.zeros_like(delta[:, :1]), delta[:, 1:]), dim=1)
        if self.method in CALIBRATED_OFFSET_METHODS:
            relative = ((self.anchors + delta) / delta.new_tensor([1., 2.])).clamp(-1., 1.)
            if self.method == TOKEN_TEMPLATE_METHOD:
                samples = xy[:, None] + relative
            else:
                if meters_per_token is None:
                    raise ValueError("Metric offsets require calibrated camera depth and focal lengths")
                radius_tokens = radius_m / meters_per_token[:, None]
                if self.method in COVARIANCE_OFFSET_METHODS:
                    if calibration_std is None:
                        raise ValueError("Covariance offsets require projected calibration uncertainty")
                    radius_tokens = torch.hypot(radius_tokens, calibration_std.unsqueeze(-2))
                samples = xy[:, None] + relative * radius_tokens
        else:
            samples = xy[:, None] + self.anchors + delta
        pix = (samples + .5).floor().long()
        valid = ((pix[..., 0] >= 0) & (pix[..., 0] < w)
                 & (pix[..., 1] >= 0) & (pix[..., 1] < h))
        # Neighbor compensation only considers center and the two short-range candidates.
        valid[:, 3:] &= ~neighbor[:, None]
        values = grid_values(grid, samples)
        score = (F.normalize(self.query(p).float(), dim=-1)[:, None]
                 * F.normalize(values, dim=-1)).sum(-1) * 5
        if self.method not in OFFSET_ONLY:
            sample_depth = depths[pix[..., 1].clamp(0, h - 1) * w + pix[..., 0].clamp(0, w - 1)]
            known = sample_depth.isfinite()
            diff = (z[:, None] - torch.where(known, sample_depth, z[:, None])).abs()
            rel = (diff / (.5 + .03 * z[:, None])).clamp_max(10)
            geom = torch.stack((known.float(), rel, (samples - xy[:, None]).norm(dim=-1)), -1)
            score = score + self.geometry(geom).squeeze(-1).float() - rel
        score = score.masked_fill(~valid, -torch.inf)
        if predicted_depth is not None:
            image_log_z = grid_values(predicted_depth, samples).squeeze(-1)
            score = score - (image_log_z - z.clamp_min(.1).log()[:, None]).abs() / .25
        if self.method in QUALITY_GATES or self.method == "p_reject":
            score = torch.cat((score, self.null(p).float()), dim=1)
        weights = score.softmax(-1)[:, :5]
        return samples, weights, (values * weights[..., None]).sum(1)

    def frame(self, p, xyz, coords, masks, z, primary, keep, pose, maps, rgb, patch, supervise_depth,
              intrinsics=None, sensor_coord=None):
        if self.method in RANGE_CONTEXT_METHODS:
            p = self.context(p, sensor_coord)
        h, w = maps.shape[-2:]
        focal = None
        if self.method in METRIC_OFFSET_METHODS or intrinsics is not None:
            if intrinsics is None or intrinsics.shape != (len(maps), 3, 3):
                raise ValueError("Metric offsets require one transformed intrinsic matrix per camera")
            focal = intrinsics.float().diagonal(dim1=-2, dim2=-1)[:, :2].abs()
            if not (focal.isfinite() & (focal > 0)).all():
                raise ValueError("Metric offsets require finite nonzero focal lengths")
        xy = (coords.float() + .5) / patch - .5
        valid = (masks.bool() & torch.isfinite(xy).all(-1) & z.isfinite() & (z > 0)
                 & (coords[..., 0] >= 0) & (coords[..., 0] < w * patch)
                 & (coords[..., 1] >= 0) & (coords[..., 1] < h * patch))
        xy = torch.stack((xy[..., 0].clamp(0, w - 1), xy[..., 1].clamp(0, h - 1)), dim=-1)
        owner, neighbor = view_selection(coords, valid, keep, primary, pose, h * patch,
                                         w * patch, self.method in NEIGHBORS)
        q3, pooled = (local_structure(xyz, p if self.method in PRIOR else None)
                      if self.method in QUALITY_GATES and self.method not in FACTORED_GATE_METHODS else (None, None))
        fallback = owner < 0
        result = p.clone()
        if pooled is not None:
            result[fallback] = p[fallback] + self.prior(pooled[fallback]).to(p.dtype)
        counters = [p.new_zeros((), dtype=torch.float32) for _ in range(3)]
        depth_losses = []
        for camera, imap in enumerate(maps):
            idx = torch.where(owner == camera)[0]
            if not len(idx):
                continue
            detail, q2 = image_statistics(rgb[camera], patch)
            grid = self.visual(imap) + self.detail(detail)
            center = xy[idx, camera]
            depth = depth_buffer(xy[:, camera], z[:, camera], valid[:, camera], h, w)
            predicted_depth = self.image_depth(grid) if self.method in IMAGE_DEPTH else None
            if supervise_depth and predicted_depth is not None:
                known = depth.isfinite()
                target_depth = depth[known]
                if target_depth.numel():
                    depth_losses.append(F.smooth_l1_loss(
                        predicted_depth.flatten()[known].float(), target_depth.clamp_min(.1).log()))
            meters_per_token = None if focal is None else z[idx, camera].float()[:, None] * (patch / focal[camera])
            radius = (local_metric_radius(depth.reshape(h, w), center)[:, None, None]
                      if self.method == ADAPTIVE_METRIC_METHOD else METRIC_RADIUS_M)
            calib_std = None
            if self.method in COVARIANCE_OFFSET_METHODS:
                calib_std = projection_std_tokens(coords[idx, camera], z[idx, camera], intrinsics[camera], patch,
                                                  point_dependent=self.method == "p_offset_cov_geometry")
            samples, weights, visual = self.candidates(
                p[idx], grid, center, z[idx, camera], depth, neighbor[idx], predicted_depth,
                meters_per_token=meters_per_token, radius_m=radius, calibration_std=calib_std)
            if meters_per_token is not None and not self.training:
                self.record_metric_candidates(samples, center, meters_per_token, h, w)
            if self.method in RGB_DETAIL_METHODS:
                priority = local_metric_radius(depth.reshape(h, w), center)
                rows = detail_rows(-priority, self.method == "p_detail_geometry")
                coarse_color = grid_values(detail[:3], center[rows, None])[:, 0]
                fine = pixel_details(rgb[camera], coords[idx[rows], camera], coarse_color)
                visual = visual.index_add(0, rows, self.pixel_refine(fine).float())
                if not self.training:
                    count = visual.new_tensor([len(rows), len(idx)], dtype=torch.int64)
                    self.detail_totals = count if self.detail_totals is None else self.detail_totals + count
            mass = weights.sum(-1, keepdim=True)
            reliability = None
            if self.method in QUALITY_GATES:
                qi = grid_values(q2, center[:, None])[:, 0]
                if self.method in FACTORED_GATE_METHODS:
                    gates = self.appearance(qi).sigmoid()
                    pix = (center + .5).floor().long()
                    near = depth[pix[:, 1] * w + pix[:, 0]]
                    reliability = point_view_reliability(z[idx, camera], near)
                    if self.method == "p_gate_appearance":
                        reliability = torch.ones_like(reliability)
                    if not self.training:
                        count = torch.stack((reliability.sum(dtype=torch.float64),
                                             reliability.new_tensor(len(idx), dtype=torch.float64)))
                        self.reliability_totals = count if self.reliability_totals is None else self.reliability_totals + count
                else:
                    cues = torch.cat((qi, q3[idx]), dim=1)
                    if self.method == "p_blind":
                        cues = torch.zeros_like(cues)
                    gates = self.gates(torch.cat((p[idx], visual, cues, mass), dim=1)).sigmoid()
                if self.method == "p_shared":
                    gates = gates.mean(1, keepdim=True).expand(-1, 2)
                incoming, outgoing = gates.float().split(1, dim=1)
            returned = None
            if self.method in BIDIRECTIONAL:
                pix = (center + .5).floor().long()
                cells = pix[:, 1].clamp(0, h - 1) * w + pix[:, 0].clamp(0, w - 1)
                values = self.to_image(p[idx]).float() * outgoing * mass
                summed = values.new_zeros(h * w, values.shape[1]).index_add(0, cells, values)
                counts = torch.bincount(cells, minlength=h * w).clamp_min(1)
                message = (summed / counts[:, None]).T.reshape(-1, h, w)
                returned = (grid_values(message, samples) * weights[..., None]).sum(1)
                if self.method not in INDEPENDENT_RETURN:
                    visual = visual + returned
                counters[2] = counters[2] + outgoing.detach().sum()
            if self.method in QUALITY_GATES:
                visual = visual * incoming
                if reliability is not None:
                    visual = visual * reliability[:, None]
                counters[1] = counters[1] + incoming.detach().sum()
                if self.method in INDEPENDENT_RETURN:
                    visual = visual + returned
            if self.method in NEIGHBORS:
                pose_weight = self.pose_gate(pose[primary[idx], camera, 1:]).sigmoid()
                visual = visual * torch.where(neighbor[idx, None], pose_weight, 1.)
            result[idx] = p[idx] + self.inject(visual).to(p.dtype)
            counters[0] = counters[0] + mass.detach().sum()
        if not self.training:
            stats = torch.stack([(~fallback).sum(), neighbor.sum(), fallback.sum(), *counters]).detach().double()
            self.totals = stats if self.totals is None else self.totals + stats
        return result, fallback, depth_losses

    def record_metric_candidates(self, samples, center, meters_per_token, height, width):
        pixels = (samples[:, 1:] + .5).floor()
        valid = ((pixels >= 0) & (pixels < pixels.new_tensor([width, height]))).all(-1)
        radius = ((samples[:, 1:] - center[:, None]) * meters_per_token[:, None]).norm(dim=-1)
        valid_radius = radius[valid]
        # The physical anchor is exactly 0.5 m before fp32 projection roundoff.
        bins = torch.bucketize(valid_radius, radius.new_tensor(METRIC_RADIUS_BINS_M) + 1e-6)
        histogram = torch.bincount(bins, minlength=len(METRIC_RADIUS_BINS_M) + 1)
        counts = torch.cat((histogram, histogram.new_tensor([radius.numel()]), valid.any(1).sum()[None],
                            histogram.new_tensor([len(radius)])))
        self.metric_totals = counts if self.metric_totals is None else self.metric_totals + counts

    def reset_diagnostics(self):
        self.totals = self.calibration_totals = self.metric_totals = None
        self.detail_totals = self.reliability_totals = None

    def calibrate(self, p, maps, patch, points, intrinsics, target, keep):
        from .extrinsic_calibration import correction_statistics, reproject_frame

        height, width = maps.shape[-2] * patch, maps.shape[-1] * patch
        loss = None
        if self.method in LEARNED_CALIBRATION:
            estimates, observed = [], []
            for camera, enabled in enumerate(keep.tolist()):
                pose, used = (self.calibrator(p, maps[camera], points[:, camera], intrinsics[camera], patch)
                              if enabled else (points.new_zeros(6), False))
                estimates.append(pose)
                observed.append(used)
            estimate = torch.stack(estimates)
            support = torch.tensor(observed, dtype=torch.bool, device=p.device)
            if self.training and any(observed):
                if target is None:
                    raise ValueError("Camera calibration training requires the applied synthetic transform")
                scale = self.calibrator.scale
                loss = F.smooth_l1_loss(estimate[support] / scale, target[support] / scale, beta=.2)
        else:
            if target is None:
                raise ValueError("The known-transform reference requires the applied synthetic transform")
            estimate, support = target, keep.bool()
        applied = torch.zeros_like(estimate) if self.method == "p_calib_aux" else estimate
        with torch.autocast(p.device.type, enabled=False):
            if not self.training and target is not None:
                stats = correction_statistics(points.float(), intrinsics.float(), estimate.float(), applied.float(),
                                              target.float(), support, height, width)
                self.calibration_totals = stats if self.calibration_totals is None else self.calibration_totals + stats
            corrected = reproject_frame(points.float(), intrinsics.float(), applied.float(), height, width)
        return corrected, loss

    def forward(self, p, data, maps, patch, full=False):
        starts = [0, *data.get("unmix3d_offset", data["offset"]).tolist()]
        if len(starts) != len(maps) + 1 or starts[-1] != len(p):
            raise ValueError("Source frame offsets do not match image features")
        intrinsics = data.get("lab_camera_intrinsics") if self.method in OFFSET_ONLY else None
        sensor_coord = data.get("lab_sensor_coord") if self.method in RANGE_CONTEXT_METHODS else None
        features, missing, losses, calibration_losses = [], [], [], []
        for b, (start, end) in enumerate(zip(starts, starts[1:])):
            s = slice(start, end)
            keep = data["lab_keep"][b]
            fields = (data["image_coord"][s], data["image_mask"][s], data["lab_depth"][s], data["lab_primary"][s])
            if self.method in CALIBRATION_METHODS and len(keep):
                target = data.get("lab_calib_target")
                corrected, loss = self.calibrate(p[s], maps[b], patch, data["lab_camera_xyz"][s],
                                                 data["lab_camera_intrinsics"][b],
                                                 target[b] if target is not None else None, keep)
                if self.method != "p_calib_aux":
                    fields = corrected
                if loss is not None:
                    calibration_losses.append(loss)
            out, mask, depth_losses = self.frame(p[s], data["coord"][s], *fields, torch.ones_like(keep)
                                   if full else keep, data["lab_pose"][b], maps[b], data["image"][b], patch,
                                   self.training and not full and bool(data["lab_depth_ok"][b]),
                                   intrinsics[b] if intrinsics is not None else None,
                                   sensor_coord[s] if sensor_coord is not None else None)
            features.append(out)
            missing.append(mask)
            losses.extend(depth_losses)
        auxiliary = torch.stack(losses).mean() if losses else None
        if calibration_losses:
            auxiliary = torch.stack(calibration_losses).mean() * 2
        return torch.cat(features), torch.cat(missing), auxiliary

    def diagnostics(self):
        if self.totals is None:
            return {}
        observed, neighbor, fallback, mass, incoming, outgoing = self.totals.tolist()
        result = {"unit": "point visits across TTA fragments", "direct_visits": int(observed - neighbor),
                "neighbor_visits": int(neighbor), "fallback_visits": int(fallback),
                "mean_visual_mass": mass / observed if observed else None,
                "mean_image_to_point": incoming / observed if observed and self.method in QUALITY_GATES else None,
                "mean_point_to_image": outgoing / observed if observed and self.method in BIDIRECTIONAL else None}
        if self.detail_totals is not None:
            sampled, supported = self.detail_totals.tolist()
            result["pixel_detail"] = {"sampled_points": sampled, "supported_points": supported}
        if self.reliability_totals is not None:
            total, count = self.reliability_totals.tolist()
            result["mean_correspondence_reliability"] = total / count
        if self.metric_totals is not None:
            *histogram, total, covered, points = self.metric_totals.tolist()
            result["metric_candidates"] = {
                "radius_bin_upper_edges_m": list(METRIC_RADIUS_BINS_M),
                "valid_noncentral_radius_counts": histogram,
                "valid_noncentral_fraction": sum(histogram) / total,
                "points_with_valid_noncentral_fraction": covered / points,
            }
        if self.calibration_totals is not None:
            cameras, rotation, translation, projections, before, after = self.calibration_totals.tolist()
            result["calibration"] = {"camera_visits": int(cameras), "point_camera_visits": int(projections),
                                     "mean_rotation_error_deg": rotation / cameras if cameras else None,
                                     "mean_translation_error_cm": translation / cameras if cameras else None,
                                     "common_projection_before_px": before / projections if projections else None,
                                     "common_projection_after_px": after / projections if projections else None}
        return result


def point_only_unpool(self, point):
    parent = point.pop("pooling_parent")
    inverse = point.pop("pooling_inverse")
    coarse = self.proj(point)
    parent = self.proj_skip(parent)
    parent.feat = parent.feat + coarse.feat[inverse]
    if hasattr(self, "lab_state_token"):
        from .proposal_observation import observation_residual

        parent.feat = parent.feat + observation_residual(self, parent, coarse, inverse, parent.feat.dtype)
    if self.traceable:
        parent["unpooling_parent"] = coarse
    return parent


def encode_views(encoder, extract, data, full_teacher):
    image, keep = data["image"], data["lab_keep"].bool()
    if image.shape[1] and (full_teacher or keep.all()):
        maps, _, patch = extract(encoder, data)
        return maps, patch
    b, v, _, h, w = image.shape
    indices = torch.where(keep.flatten())[0]
    if not len(indices):
        patch = encoder.patch_size
        return image.new_zeros(()).expand(b, v, encoder.output_channels, h // patch, w // patch), patch
    # Encode only actual student observations. Every DINO input is an independent image.
    selected = image.flatten(0, 1).index_select(0, indices)
    subset, _, patch = extract(encoder, {"image": selected[None]})
    restored = subset.new_zeros(b * v, *subset.shape[2:])
    restored.index_copy_(0, indices, subset[0])
    return restored.reshape(b, v, *subset.shape[2:]), patch


def install_proposal(model, image_module, method, protocol):
    backbone = model.backbone
    fusion = ProposalFusion(method, backbone.img_enc.output_channels, model.seg_head.in_features,
                            protocol["gate_hidden"])
    model.add_module("lab_fusion", fusion)
    if method in OBSERVATION_METHODS:
        from .proposal_observation import STATE, install_observation, observation_counts

        install_observation(backbone, image_module, method)
    count = 0
    for module in backbone.modules():
        if isinstance(module, image_module.SerializedUnpooling):
            module.proj_image_feat.requires_grad_(False)
            module.forward = MethodType(point_only_unpool, module)
            count += 1
    if count != 4:
        raise ValueError(f"Expected four DITR decoder stages, found {count}")

    def forward(self, data):
        point = image_module.Point({k: data[k] for k in ("coord", "grid_coord", "offset", "feat")})
        if method in OBSERVATION_METHODS:
            valid = data["image_mask"].bool() & data["lab_depth"].isfinite() & (data["lab_depth"] > 0)
            offsets = data.get("unmix3d_offset", data["offset"])
            point[STATE] = observation_counts(valid, data["lab_keep"], offsets)
        point.serialization(order=backbone.order, shuffle_orders=backbone.shuffle_orders)
        point.sparsify()
        base = backbone.dec(backbone.enc(backbone.embedding(point))).feat
        aux = None
        depth_loss = None
        if method == "p_lidar":
            logits = self.seg_head(base)
        else:
            maps, patch = encode_views(backbone.img_enc, image_module.get_image_feat, data,
                                       self.training and method == "p_distill")
            features, fallback, depth_loss = fusion(base, data, maps, patch)
            logits = self.seg_head(features)
            if self.training and method == "p_distill":
                eligible = fallback & data["image_mask"].any(1) & (data["segment"] >= 0)
                if eligible.any():
                    with torch.no_grad():
                        teacher, _, _ = fusion(base.detach(), data, maps, patch, full=True)
                        target = (self.seg_head(teacher[eligible]).float() / 2).softmax(-1)
                    aux = 4 * F.kl_div((logits[eligible].float() / 2).log_softmax(-1),
                                       target, reduction="batchmean")
        result = {"seg_logits": logits}
        if "segment" in data:
            loss = self.criteria(logits, data["segment"])
            if depth_loss is not None:
                loss = loss + .1 * depth_loss
                if method in LEARNED_CALIBRATION:
                    result["lab_calibration_loss"] = (depth_loss * .5).detach()
            result["loss"] = loss if aux is None else loss + .5 * aux
        return result

    model.forward = MethodType(forward, model)
