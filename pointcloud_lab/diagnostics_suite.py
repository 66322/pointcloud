"""Shared diagnostic suite for Phase 4 experiments (Section 5: D0-D4, stratification, positive/negative fusion, DITR internals, calibration, counterfactuals)."""
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import CLASS_NAMES, confusion

SMALL_OBJECT_IDS = (1, 5, 6, 7)  # bicycle, motorcycle, pedestrian, traffic_cone


def _safe_miou(cm, class_ids=None):
    ids = np.arange(cm.shape[0]) if class_ids is None else np.asarray(class_ids)
    truth = cm.sum(1)[ids]
    correct = cm.diagonal()[ids]
    union = (cm.sum(0) + cm.sum(1) - cm.diagonal())[ids]
    valid = union > 0
    if not valid.any():
        return {"miou_pct": None, "oa_pct": None, "labelled_points": int(truth.sum())}
    iou = np.divide(100.0 * correct, union, out=np.zeros(len(ids)), where=valid)
    oa = float(100.0 * correct.sum() / truth.sum()) if truth.sum() else None
    return {
        "miou_pct": float(iou[valid].mean()),
        "oa_pct": oa,
        "labelled_points": int(truth.sum()),
    }


def compute_strata_masks(xyz, image_mask, depth=None, label=None, cell_size=1.0):
    """Build boolean masks for visibility, camera count, distance, density, boundary, and depth-jump."""
    n = len(xyz)
    cam_count = image_mask.astype(np.int32).sum(axis=1)
    dist = np.linalg.norm(xyz, axis=1)

    # Local voxel cell point density
    cells = np.floor(xyz / cell_size).astype(np.int64)
    _, inv, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    density = counts[inv]

    masks = {
        "visible": cam_count > 0,
        "invisible": cam_count == 0,
        "cam_0": cam_count == 0,
        "cam_1": cam_count == 1,
        "cam_multi": cam_count >= 2,
        "dist_0_15": dist < 15.0,
        "dist_15_35": (dist >= 15.0) & (dist < 35.0),
        "dist_35_plus": dist >= 35.0,
        "density_sparse": density <= 3,
        "density_medium": (density > 3) & (density <= 15),
        "density_dense": density > 15,
    }

    if label is not None and n > 0:
        valid_lbl = label >= 0
        # Boundary proxy: cell contains >= 2 distinct valid classes
        boundary = np.zeros(n, dtype=bool)
        if valid_lbl.any():
            lo = np.full(len(counts), np.iinfo(np.int64).max, dtype=np.int64)
            hi = np.full(len(counts), -1, dtype=np.int64)
            np.minimum.at(lo, inv[valid_lbl], label[valid_lbl])
            np.maximum.at(hi, inv[valid_lbl], label[valid_lbl])
            boundary = (hi > lo)[inv]
        masks["boundary"] = boundary
        masks["interior"] = ~boundary

    if depth is not None and n > 0:
        # Depth-jump proxy: cell depth spread > 1.5m among visible points
        min_d = np.where(image_mask & np.isfinite(depth), depth, np.inf).min(axis=1)
        jump = np.zeros(n, dtype=bool)
        fin = np.isfinite(min_d)
        if fin.any():
            lo = np.full(len(counts), np.inf)
            hi = np.full(len(counts), -np.inf)
            np.minimum.at(lo, inv[fin], min_d[fin])
            np.maximum.at(hi, inv[fin], min_d[fin])
            jump = ((hi - lo) > 1.5)[inv]
        masks["depth_jump"] = jump
    return masks


def stratified_eval(pred, label, masks, num_classes=16):
    """Evaluate overall, small-object, and per-stratum mIoU/OA."""
    valid = (label >= 0) & (label < num_classes)
    overall_cm = confusion(pred[valid], label[valid], num_classes) if valid.any() else np.zeros((num_classes, num_classes), dtype=np.int64)
    strata = {name: confusion(pred[valid & mask], label[valid & mask], num_classes)
              for name, mask in masks.items()}
    return summarize_strata(overall_cm, strata)


def summarize_strata(overall_cm, strata):
    return {
        "overall": _safe_miou(overall_cm),
        "small_objects": _safe_miou(overall_cm, SMALL_OBJECT_IDS),
        "per_class": {CLASS_NAMES[c]: _safe_miou(overall_cm, [c])["miou_pct"] for c in range(len(overall_cm))},
        "strata": {name: _safe_miou(cm) for name, cm in strata.items()},
    }


def fusion_oracle_and_intervention_stats(pred_lidar, pred_fusion, label, masks=None):
    """Compute positive/negative fusion & CR / CR_rec ratios aligned point-by-point."""
    valid = label >= 0
    if not valid.any():
        return {"total": 0}
    l_ok = (pred_lidar == label) & valid
    f_ok = (pred_fusion == label) & valid
    l_bad = (pred_lidar != label) & valid
    f_bad = (pred_fusion != label) & valid

    def _summarize(sub):
        n = int(sub.sum())
        if n == 0:
            return {"count": 0, "both_correct": 0, "negative_fusion_cr": 0, "positive_fusion_cr_rec": 0, "both_wrong": 0,
                    "cr_pct": None, "cr_rec_pct": None}
        bc = int((l_ok & f_ok & sub).sum())
        nf = int((l_ok & f_bad & sub).sum())
        pf = int((l_bad & f_ok & sub).sum())
        bw = int((l_bad & f_bad & sub).sum())
        return {
            "count": n,
            "both_correct": bc,
            "negative_fusion_cr": nf,
            "positive_fusion_cr_rec": pf,
            "both_wrong": bw,
            "cr_pct": float(100.0 * nf / n),
            "cr_rec_pct": float(100.0 * pf / n),
        }

    res = {"overall": _summarize(valid), "strata": {}}
    if masks:
        for k, m in masks.items():
            res["strata"][k] = _summarize(valid & m)
    return res


def compute_ece_nll(probs, labels, n_bins=15):
    """Compute Expected Calibration Error (ECE) and Negative Log-Likelihood (NLL)."""
    valid = labels >= 0
    if not valid.any():
        return {"ece_pct": None, "nll": None, "count": 0}
    p = np.asarray(probs[valid], dtype=np.float64)
    y = np.asarray(labels[valid], dtype=np.int64)
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    acc = (pred == y).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if in_bin.any():
            ece += (in_bin.sum() / len(y)) * abs(acc[in_bin].mean() - conf[in_bin].mean())
    true_p = np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)
    nll = float(-np.log(true_p).mean())
    return {"ece_pct": float(100.0 * ece), "nll": nll, "count": int(len(y))}


class StagewiseInjectionController:
    """Selectively enable/disable each of the 4 DITR SerializedUnpooling image injections."""

    def __init__(self, active_stages=(True, True, True, True)):
        if len(active_stages) != 4:
            raise ValueError("active_stages must have length 4")
        self.active_stages = list(active_stages)


def install_stagewise_injection(model, image_module, active_stages=(True, True, True, True)):
    """Wrap the 4 SerializedUnpooling modules in PTv3 decoder for layer-by-layer ablation."""
    ctrl = StagewiseInjectionController(active_stages)
    unpools = [m for m in model.backbone.modules() if isinstance(m, image_module.SerializedUnpooling)]
    if len(unpools) != 4:
        raise ValueError(f"Expected 4 SerializedUnpooling stages, found {len(unpools)}")

    for stage_idx, mod in enumerate(unpools):
        if not ctrl.active_stages[stage_idx]:
            mod.proj_image_feat.requires_grad_(False)
        orig_forward = mod.forward

        def make_wrapped(idx, orig_fn):
            def wrapped(self_mod, point):
                if ctrl.active_stages[idx]:
                    return orig_fn(point)
                parent = point.pop("pooling_parent")
                inverse = point.pop("pooling_inverse")
                p_out = self_mod.proj(point)
                par_out = self_mod.proj_skip(parent)
                par_out.feat = par_out.feat + p_out.feat[inverse]
                if getattr(self_mod, "traceable", False):
                    par_out["unpooling_parent"] = p_out
                return par_out
            return wrapped

        mod.forward = MethodType(make_wrapped(stage_idx, orig_forward), mod)
    return ctrl


def dino_norm_and_patch_aliasing_stats(features, image_coord, image_mask, label, patch_size=14, norm_sigma=3.0):
    stats, _ = visual_patch_diagnostics(features, image_coord, image_mask, label, patch_size, norm_sigma)
    return stats

def visual_patch_diagnostics(features, image_coord, image_mask, label, patch_size=14, norm_sigma=3.0,
                             degraded=None):
    """Measure token anomalies and mixed labels on occupied image patches."""
    v, _, h, w = features.shape
    norms = torch.linalg.vector_norm(features.float(), dim=1)
    camera_threshold = norms.mean((1, 2), keepdim=True) + norm_sigma * norms.std((1, 2), keepdim=True,
                                                                                unbiased=False)
    high_mask = norms > camera_threshold
    uv = (image_coord.float() / patch_size).floor().long()
    x, y = uv.unbind(-1)
    valid = image_mask.bool() & (label[:, None] >= 0) & (label[:, None] < len(CLASS_NAMES))
    valid &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
    view = torch.arange(v, device=features.device)
    patch = view * h * w + y.clamp(0, h - 1) * w + x.clamp(0, w - 1)
    classes = len(CLASS_NAMES)
    pairs = patch[valid] * classes + label[:, None].expand_as(patch)[valid]
    distinct = torch.bincount(pairs, minlength=v * h * w * classes).reshape(-1, classes).gt(0).sum(1)
    occupied = int(distinct.gt(0).sum())
    aliased = int(distinct.gt(1).sum())
    masks = {
        "patch_high_norm": (high_mask.reshape(-1)[patch] & valid).any(1),
        "patch_mixed_labels": ((distinct[patch] > 1) & valid).any(1),
        "patch_visible": valid.any(1),
    }
    stats = {
        "mean_patch_norm": float(norms.mean()),
        "max_patch_norm": float(norms.max()),
        "high_norm_patch_ratio": float(high_mask.float().mean()),
        "high_norm_patches": int(high_mask.sum()), "total_patches": norms.numel(),
        "points_in_high_norm": int(masks["patch_high_norm"].sum()),
        "active_patches": occupied,
        "aliased_multi_class_patches": aliased,
        "aliased_patch_ratio": float(aliased / occupied) if occupied else 0.0,
    }
    if degraded is not None:
        drift = 1 - F.cosine_similarity(features.float(), degraded.float(), dim=1)
        q75 = drift.quantile(.75)
        masks["patch_high_dark_drift"] = ((drift.reshape(-1)[patch] > q75) & valid).any(1)
        stats.update(mean_dark_cosine_drift=float(drift.mean()), dark_cosine_drift_q75=float(q75))
    return stats, masks


def apply_counterfactual_2d(images, image_coord, image_mask, target_mask, mode="mean_fill"):
    """HalluSegBench-style 2D counterfactual intervention on projected target pixels."""
    out = images.clone()
    _, _, h, w = out.shape
    pix = image_coord.round().long()
    px = pix[..., 0].clamp(0, w - 1)
    py = pix[..., 1].clamp(0, h - 1)
    for cam in range(out.shape[0]):
        m = image_mask[:, cam] & target_mask
        if not m.any():
            continue
        ys, xs = py[m, cam], px[m, cam]
        if mode == "zero":
            out[cam, :, ys, xs] = 0.0
        elif mode == "mean_fill":
            fill = out[cam].mean(dim=(1, 2), keepdim=True).expand(-1, len(ys))
            out[cam, :, ys, xs] = fill
        elif mode == "shuffle":
            perm = torch.randperm(len(ys), device=out.device)
            out[cam, :, ys, xs] = out[cam, :, ys[perm], xs[perm]]
    return out


def feature_drift_stats(feat_clean, feat_corrupt):
    """Measure L2 & cosine drift between clean and degraded image features."""
    fc = feat_clean.float().flatten(1)
    fd = feat_corrupt.float().flatten(1)
    l2 = torch.linalg.norm(fc - fd, dim=1)
    cos = F.cosine_similarity(fc, fd, dim=1)
    return {
        "mean_l2_drift": float(l2.mean()),
        "max_l2_drift": float(l2.max()),
        "mean_cosine_sim": float(cos.mean()),
    }
