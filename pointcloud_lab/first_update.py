"""Trace numerical boundaries on the first actual DITR training batch."""
from collections.abc import Mapping
from contextlib import contextmanager
import hashlib

import torch

from .common import write_json


def first_batch_fingerprint(batch):
    """Hash only the actual diagnostic batch before H2D and model mutation."""
    digests = {}
    for key in ("coord", "grid_coord", "feat", "segment", "offset", "unmix3d_offset",
                "image", "image_coord", "image_mask"):
        if key in batch:
            tensor = batch[key].detach().contiguous()
            digests[key] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                            "sha256": hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy()).hexdigest()}
    return digests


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
    required = {"control": (), "valid_pool": ("masked_pool",),
                "valid_both": ("masked_pool", "post_projection_mask")}[audit["method"]]
    for name in required:
        rows = audit["visual_boundaries"].get(name, ())
        if len(rows) != 4 or any(row["unexpected_nonzero_rows"] for row in rows):
            return f"Visual mask failed or missing at {name}"
        if not any(row["unobserved_rows"] for row in rows) or not any(row["observed_rows"] for row in rows):
            return f"The first batch does not verify mixed observation support at {name}"
    return None


@contextmanager
def trace_first_forward(model, api, batch, output):
    rows = []
    values = []
    hooks = []
    traced = []
    visual = []
    report = {}

    def record(name, tensor):
        if not isinstance(tensor, torch.Tensor) or not tensor.numel():
            return
        tensor = tensor.detach()
        metadata = {"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype)}
        if tensor.is_floating_point():
            smallest, largest = torch.aminmax(tensor)
            value = (torch.isfinite(smallest) & torch.isfinite(largest)).long()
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
            record_output(name, value)

        return hook

    with torch.no_grad():
        for key in ("feat", "coord", "image", "image_mask"):
            record(f"batch.{key}", batch.get(key))
        if "image_coord" in batch and "image_mask" in batch:
            coords = batch["image_coord"].masked_fill(~batch["image_mask"].bool()[..., None], 0)
            record("batch.visible_image_coord", coords)

    try:
        for name, layer in model.named_modules():
            if isinstance(layer, api.SerializedPooling):
                def before(_module, args, name=name):
                    record_output(name + ".input", args[0])

                hooks.append(layer.register_forward_pre_hook(before))
            if (isinstance(layer, (api.SerializedPooling, api.SerializedUnpooling))
                    or name in {"backbone.img_enc", "backbone.embedding", "backbone.enc",
                                "backbone.dec", "backbone", "seg_head", ""}
                    or ".proj_image_feat" in name):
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
        for hook in hooks:
            hook.remove()
        for layer in traced:
            del layer._lab_trace_visual
        # All observations are scalars from the same device. Copy them once.
        scalars = torch.stack(values).tolist() if values else []
        records = [{**row, key: bool(value) if key == "finite" else value}
                   for (row, key), value in zip(rows, scalars)]
        boundaries = {}
        visual_counts = torch.stack([count for row in visual for count in row[-2:]]).tolist() if visual else []
        for (kind, name, size, _, _), count, invalid in zip(visual, visual_counts[::2], visual_counts[1::2]):
            boundaries.setdefault(kind, []).append({"stage": name, "observed_rows": count,
                                                     "unobserved_rows": size - count,
                                                     "unexpected_nonzero_rows": invalid})
        first_bad = next((row["name"] for row in records if row.get("finite") is False), None)
        report.update(first_nonfinite_boundary=first_bad, tensors=records, visual_boundaries=boundaries)
        write_json(output / "first_step_trace.json", report)
