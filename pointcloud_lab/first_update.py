"""Trace numerical boundaries on the first actual DITR training batch."""
from collections.abc import Mapping
from contextlib import contextmanager
import hashlib
import math

import torch

from .common import write_json


def tensor_fingerprints(tensors):
    digests = {}
    for key, tensor in tensors.items():
        tensor = tensor.detach().cpu().contiguous()
        digests[key] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                        "sha256": hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy()).hexdigest()}
    return digests


def first_batch_fingerprint(batch):
    """Hash only the actual diagnostic batch before H2D and model mutation."""
    tensors = {}
    for key in ("coord", "grid_coord", "feat", "segment", "offset", "unmix3d_offset",
                "image", "image_coord", "image_mask", "lab_depth"):
        if key in batch:
            tensors[key] = batch[key]
    return tensor_fingerprints(tensors)


def first_update_failure(audit):
    if not audit["finite_loss"]:
        return "Non-finite first training loss"
    if not audit["first_forward_finite"]:
        return "Non-finite boundary in the first training forward"
    if not (audit["finite_unscaled_gradients"] and audit["point_backbone_gradient"]
            and audit["head_gradient_nonzero"]):
        return "First training backward has missing or non-finite gradients"
    if not audit["first_attempt_updated"]:
        return "AMP skipped the first attempted update"
    if not audit["segmentation_head_changed"]:
        return "The first attempted update did not change segmentation head weights"
    if "candidate_boundaries" in audit:
        if not audit["amp"]:
            return "The visual candidate audit requires CUDA AMP"
        grid = audit.get("grid_gradient")
        if audit["method"] == "b12_dynamic" and (not grid or grid["first_nonfinite_hook"] is not None):
            return "The bilinear sampling grid gradient is missing or non-finite"
        return None
    required = {"control": (), "valid_pool": ("masked_pool",),
                "valid_both": ("masked_pool", "post_projection_mask")}[audit["method"]]
    for name in required:
        rows = audit["visual_boundaries"].get(name, ())
        if len(rows) != 4 or any(row["unexpected_nonzero_rows"] for row in rows):
            return f"Visual mask failed or missing at {name}"
        if not any(row["unobserved_rows"] for row in rows) or not any(row["observed_rows"] for row in rows):
            return f"The first batch does not verify mixed observation support at {name}"
    return None


def candidate_coverage_failure(audit):
    candidates = audit["candidate_boundaries"]
    mask = candidates.get("final_valid", {})
    if not mask.get("true_count") or not mask.get("false_count"):
        return "This batch did not exercise both valid and invalid visual candidates"
    if (audit["method"] == "b13_min_pool_3x3"
            and candidates["geometric_valid"]["true_count"] == candidates["depth_valid"]["true_count"]):
        return "This batch did not exercise B13 depth rejection"
    if audit["method"] == "b23_attn" and not mask["multiple_views"]:
        return "This batch did not exercise attention across multiple visible views"
    if audit.get("candidate_parameters") and not any(
            row["nonzero_gradient"] and row["changed"] for row in audit["candidate_parameters"].values()):
        return "This batch did not verify an update of the target visual parameters"
    return None


@contextmanager
def trace_first_forward(model, api, batch, output, *, audit_assignment=False):
    rows = []
    values = []
    hooks = []
    traced = []
    visual = []
    candidates = []
    grid_gradients = []
    ranges = []
    report = {}

    def record(name, tensor, *, diagnostic_only=False):
        if not isinstance(tensor, torch.Tensor) or not tensor.numel():
            return
        tensor = tensor.detach()
        metadata = {"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype)}
        if diagnostic_only:
            metadata["diagnostic_only"] = True
        if tensor.is_floating_point():
            smallest, largest = torch.aminmax(tensor)
            value = (torch.isfinite(smallest) & torch.isfinite(largest)).long()
            if name == "seg_head" or name.endswith((".seg_logits", ".loss")):
                ranges.append((metadata, smallest.float(), largest.float()))
            key = "finite"
        elif tensor.dtype == torch.bool:
            value = tensor.sum()
            key = "true_count"
        else:
            return
        rows.append((metadata, key))
        values.append(value)

    def record_output(name, value):
        if isinstance(value, Mapping):
            for key in ("image_feat", "lab_image_valid", "feat", "seg_logits", "loss"):
                record(f"{name}.{key}", value.get(key))
            sparse = value.get("sparse_conv_feat")
            if sparse is not None:
                record(f"{name}.sparse_features", sparse.features)
        elif isinstance(value, (tuple, list)):
            for i, tensor in enumerate(value):
                record(f"{name}.{i}", tensor)
        else:
            record(name, value)

    def after(name):
        def hook(_module, _args, value):
            if audit_assignment and name == "backbone.img_enc":
                tensors = value if isinstance(value, (tuple, list)) else (value,)
                for i, tensor in enumerate(tensors):
                    record(f"{name}.{i}", tensor, diagnostic_only=True)
            else:
                record_output(name, value)

        return hook

    def candidate_boundary(name, value, valid=None):
        if name == "grid_backward":
            if value.requires_grad:
                def observe(grad):
                    grid_gradients.append(torch.isfinite(grad.detach()).all())

                value.register_hook(observe)
            return
        with torch.no_grad():
            prefix = f"assignment.{name}"
            if valid is not None:
                nonfinite = ~value.detach().isfinite().all(-1)
                record(prefix, value, diagnostic_only=name == "sampled")
                candidates.append((name, {
                    "valid_nonfinite": (nonfinite & valid).sum(),
                    "invalid_nonfinite": (nonfinite & ~valid).sum(),
                }))
            elif value.dtype == torch.bool:
                candidates.append((name, {
                    "true_count": value.sum(), "false_count": (~value).sum(),
                    "multiple_views": (value.any(-1).sum(-1) > 1).sum(),
                }))
            else:
                record(prefix, value)

    def raw_maps(_module, args):
        for view in range(args[1].shape[1]):
            record(f"assignment.raw_visual_features.cam{view}", args[1][:, view], diagnostic_only=True)

    with torch.no_grad():
        for key in ("feat", "coord", "image", "image_mask"):
            record(f"batch.{key}", batch.get(key))
        if "image_coord" in batch and "image_mask" in batch:
            coords = batch["image_coord"].masked_fill(~batch["image_mask"].bool()[..., None], 0)
            record("batch.visible_image_coord", coords)

    assignment = model.lab_phase4 if audit_assignment else None
    try:
        if assignment is not None:
            hooks.append(assignment.register_forward_pre_hook(raw_maps))
            assignment._lab_trace_candidates = candidate_boundary
        for name, layer in model.named_modules():
            if isinstance(layer, api.SerializedPooling):
                def before(_module, args, name=name):
                    record_output(name + ".input", args[0])

                hooks.append(layer.register_forward_pre_hook(before))
            if (isinstance(layer, (api.SerializedPooling, api.SerializedUnpooling))
                    or name in {"backbone.img_enc", "backbone.embedding", "backbone.enc",
                                "backbone.dec", "backbone", "seg_head", ""}
                    or ".proj_image_feat" in name
                    or (audit_assignment and name.startswith("lab_phase4."))):
                hooks.append(layer.register_forward_hook(after(name or "segmentor")))
            if isinstance(layer, (api.SerializedPooling, api.SerializedUnpooling)):
                def audit(kind, value, valid, name=name):
                    detached = value.detach()
                    invalid_nonzero = detached.ne(0).any(-1) & ~valid
                    visual.append((kind, name, valid.numel(), valid.sum(), invalid_nonzero.sum()))

                layer._lab_trace_visual = audit
                traced.append(layer)
        for index, criterion in enumerate(getattr(getattr(model, "criteria", None), "criteria", ())):
            if isinstance(criterion, torch.nn.Module):
                name = f"criteria.{index}.{type(criterion).__name__}"
                hooks.append(criterion.register_forward_hook(after(name)))
        yield report
    finally:
        if assignment is not None:
            del assignment._lab_trace_candidates
        for hook in hooks:
            hook.remove()
        for layer in traced:
            del layer._lab_trace_visual
        # All observations are scalars from the same device. Copy them once.
        scalars = torch.stack(values).tolist() if values else []
        if ranges:
            endpoints = torch.stack([value for item in ranges for value in item[1:]]).tolist()
            for (row, _, _), low, high in zip(ranges, endpoints[::2], endpoints[1::2]):
                row["min"] = low if math.isfinite(low) else None
                row["max"] = high if math.isfinite(high) else None
        records = [{**row, key: bool(value) if key == "finite" else value}
                   for (row, key), value in zip(rows, scalars)]
        boundaries = {}
        visual_counts = torch.stack([count for row in visual for count in row[-2:]]).tolist() if visual else []
        for (kind, name, size, _, _), count, invalid in zip(visual, visual_counts[::2], visual_counts[1::2]):
            boundaries.setdefault(kind, []).append({"stage": name, "observed_rows": count,
                                                     "unobserved_rows": size - count,
                                                     "unexpected_nonzero_rows": invalid})
        first_bad = next((row["name"] for row in records if row.get("finite") is False), None)
        first_uncontained = next((row["name"] for row in records
                                  if row.get("finite") is False and not row.get("diagnostic_only")), None)
        report.update(first_nonfinite_boundary=first_bad, first_uncontained_boundary=first_uncontained,
                      tensors=records, visual_boundaries=boundaries)
        if audit_assignment:
            totals = {}
            counts = [(name, key, value) for name, entries in candidates for key, value in entries.items()]
            sums = torch.stack([value for _, _, value in counts]).tolist() if counts else []
            for (name, key, _), value in zip(counts, sums):
                fields = totals.setdefault(name, {})
                fields[key] = fields.get(key, 0) + value
            report["candidate_boundaries"] = totals
        write_json(output / "first_step_trace.json", report)
        if audit_assignment:
            report["grid_gradient_hook_values"] = grid_gradients


def grid_gradient_audit(forward):
    """Report the first nonfinite grid VJP in the order observed during backward."""
    values = forward.get("grid_gradient_hook_values")
    if not values:
        return None
    finite = torch.stack(values).tolist()
    first_bad = next((i for i, item in enumerate(finite, 1) if not item), None)
    return {"boundary": "grid_sample.grad_grid", "hooks_seen": len(finite),
            "first_nonfinite_hook": first_bad, "stage": "backward_before_optimizer_unscale"}
