"""Observe a bounded prefix of the real training loop on the authorized H800."""
import os
from importlib.metadata import PackageNotFoundError, version

import torch

from .campaign import atomic_json
from .phase4_methods import POINT_ONLY_METHODS, SLOT_METHODS, SPCD_METHODS


def value_range(value):
    value = value.detach()
    finite = torch.isfinite(value)
    count = int(finite.sum())
    return {"shape": list(value.shape), "dtype": str(value.dtype), "finite": count,
            "min": float(value.masked_fill(~finite, torch.inf).amin()) if count else None,
            "max": float(value.masked_fill(~finite, -torch.inf).amax()) if count else None}


def tensor_metadata(value):
    return value_range(value if value.is_floating_point() else value.float()) | {"dtype": str(value.dtype)}


class TrainingQualification:
    def __init__(self, output, model, cfg, protocol, method, gpu, cursor, loader):
        from spconv.pytorch.modules import is_spconv_module
        from .unified_runner import VIEW_SMOKE_TARGETS

        device = torch.cuda.get_device_name(0)
        if "H800" not in device or torch.cuda.device_count() != 1 or protocol["batch_size"] != 6 or not cfg.enable_amp:
            raise RuntimeError("Training qualification needs one H800, Batch 6 and production AMP")
        self.output = output
        self.method = method
        self.mechanism_target = VIEW_SMOKE_TARGETS.get(method)
        if method in SLOT_METHODS:
            self.mechanism_target = "lab_phase4.semantic_slots."
        if method in SPCD_METHODS:
            self.mechanism_target = "lab_phase4.coefficients."
        self.cursor = cursor
        self.sparse = {}
        self.handles = [layer.register_forward_pre_hook(self.sparse_hook(name))
                        for name, layer in model.named_modules() if is_spconv_module(layer) and hasattr(layer, "algo")]
        self.rows = []
        self.report = {"method": method, "physical_gpu": gpu, "cuda_device": device, "batch_size": loader.batch_size,
                       "amp": True, "amp_dtype": str(torch.get_autocast_dtype("cuda")), "mix_prob": cfg.mix_prob,
                       "torch_version": str(torch.__version__), "torch_cuda": torch.version.cuda,
                       "clip_grad": cfg.clip_grad, "capability": list(torch.cuda.get_device_capability(0)),
                       "resume_cursor": list(cursor), "protocol": protocol, "attempts": self.rows,
                       "spconv_environment": {key: value for key, value in os.environ.items() if key in {
                           "SPCONV_ALGO", "SPCONV_DISABLE_JIT", "SPCONV_ALLOW_TF32", "CUMM_DISABLE_JIT", "CUMM_CUDA_ARCH_LIST"}}}
        for name in ("spconv-cu124", "spconv", "cumm-cu124", "cumm", "transformers", "huggingface-hub"):
            try:
                self.report[name] = version(name)
            except PackageNotFoundError:
                continue

    def close(self):
        for handle in self.handles:
            handle.remove()

    def sparse_hook(self, name):
        def observe(layer, args):
            sparse = args[0]
            self.sparse = {"layer": name, "algo": str(layer.algo), "spatial_shape": list(sparse.spatial_shape),
                           "batch_size": sparse.batch_size, "kernel_size": list(layer.kernel_size),
                           "indice_key": layer.indice_key, "weight_dtype": str(layer.weight.dtype),
                           "features": sparse.features.detach(), "indices": sparse.indices.detach()}
        return observe

    def begin(self, batch, scaler, attempt):
        offsets = batch.get("unmix3d_offset", batch["offset"])
        if offsets.numel() != self.report["batch_size"]:
            raise RuntimeError(f"Expected six real samples before Mix3D, got {offsets.numel()}")
        labels = batch["segment"]
        if labels.shape != batch["coord"].shape[:1] or not bool((labels >= 0).any()):
            raise ValueError("Expected aligned nuScenes-lidarseg training labels")
        if self.method in POINT_ONLY_METHODS and "image" in batch:
            # Distillation is allowed to use RGB only as a training teacher.
            from .phase4_methods import LIDAR_DISTILL_METHODS

            if self.method not in LIDAR_DISTILL_METHODS:
                raise RuntimeError("Pure point training unexpectedly received RGB")
        self.sparse = {}
        self.rows.append({"attempt": attempt, "batch_frames": offsets.numel(), "amp_scale_before": scaler.get_scale(),
                          "labeled_points": int((labels >= 0).sum()), "points": len(labels),
                          "inputs": {key: tensor_metadata(batch[key]) for key in
                                     ("coord", "grid_coord", "feat", "image", "image_coord") if key in batch}})

    def gradients(self, model, loss):
        row = self.rows[-1]
        row["loss"] = float(loss.detach()) if bool(torch.isfinite(loss.detach())) else None
        grads = [(name, param) for name, param in model.named_parameters() if param.requires_grad and param.grad is not None]
        norms = torch.stack([torch.linalg.vector_norm(param.grad.detach(), dtype=torch.float64)
                             for _, param in grads]) if grads else loss.new_empty((0,))
        finite = norms.isfinite().tolist()
        first_bad = next((name for (name, _), good in zip(grads, finite) if not good), None)
        row.update(gradient_tensors=len(grads), first_nonfinite_gradient=first_bad,
                   finite_gradients=bool(grads) and first_bad is None,
                   gradient_norm=float(norms.norm()) if grads and first_bad is None else None)
        if not row["finite_gradients"] or not row["gradient_norm"]:
            return None
        # Prefer a small, nonzero, trainable tensor so detecting a real update
        # does not require cloning the entire model.
        candidates = sorted(zip(grads, norms.tolist()), key=lambda item: item[0][1].numel())
        targets = [(name, p) for (name, p), norm in candidates
                   if norm > 0 and self.mechanism_target and self.mechanism_target in name][:8]
        candidates = [(name, p) for (name, p), norm in candidates if norm > 0][:8]
        head = model.seg_head.weight
        if head.requires_grad and head.grad is not None:
            candidates.append(("seg_head.weight", head))
        return [(name, param, param.detach().clone()) for name, param in dict(candidates + targets).items()]

    def finish_attempt(self, scaler, successful, watched, updates):
        row = self.rows[-1]
        changed = [name for name, param, before in watched or () if not torch.equal(param.detach(), before)]
        row.update(amp_scale_after=scaler.get_scale(), amp_skipped=not successful,
                   optimizer_updates=updates, parameter_updates=changed)
        self.write("running")
        if successful and (not row["finite_gradients"] or not changed):
            raise RuntimeError("Qualification optimizer step had no verified finite parameter update")
        if (successful and self.mechanism_target and self.cursor[-1] == 0
                and not any(self.mechanism_target in name for name in changed)):
            raise RuntimeError(f"Qualification did not update the named mechanism {self.mechanism_target}")

    def check_views(self, model, sample, names):
        # Evaluate the actual model with the deployed view-removal path. Sample
        # is a real single frame, kept separate from Batch 6 training.
        from .unified_runner import predictions

        if self.method in POINT_ONLY_METHODS:
            logits = predictions(model, sample, amp=True)
            self.report["views"] = {"lidar_only": {"finite_logits": bool(logits.isfinite().all())}}
        else:
            from .unified_runner import check_paired_view_predictions, paired_view_batches

            cases = paired_view_batches(sample, names,
                                       proposal=bool(self.report["protocol"].get("proposal_inputs")))
            self.report["views"], _ = check_paired_view_predictions(
                model, cases, amp=True, proposal=bool(self.report["protocol"].get("proposal_inputs")))
        if not all(row["finite_logits"] for row in self.report["views"].values()):
            raise RuntimeError("Qualification inference produced non-finite logits")

    def write(self, status, **fields):
        sparse = dict(self.sparse)
        for key in ("features", "indices"):
            if key in sparse:
                value = sparse.pop(key)
                sparse[key] = {"shape": list(value.shape), "dtype": str(value.dtype)}
                if status == "failed" and value.numel():
                    sparse[key].update(tensor_metadata(value))
        atomic_json(self.output, dict(self.report, **fields, status=status, last_spconv_input=sparse,
                                     peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                     peak_reserved_bytes=torch.cuda.max_memory_reserved()))
