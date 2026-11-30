"""Two-pass SAM and modality-aware SAM for paired DITR supervision."""
from contextlib import contextmanager

import torch
from torch import nn


@torch.no_grad()
def contribution_weights(fused, point, image, targets, visible):
    valid = visible & targets.ge(0)
    if not valid.any():
        return fused.new_tensor([1., 0.], dtype=torch.float32)
    labels = targets[valid, None]
    joint, lidar, rgb = [logits[valid].float().softmax(-1).gather(1, labels).mean()
                        for logits in (fused, point, image)]
    # Two-player Shapley response with an empty coalition of zero. Clip negative
    # contributions before normalizing the proportions of the segmentation loss.
    values = .5 * torch.stack((lidar + joint - rgb, rgb + joint - lidar)).clamp_min(0)
    return values / values.sum().clamp_min(1e-12)


@contextmanager
def freeze_batchnorm_updates(model):
    tracked = [module for module in model.modules()
               if isinstance(module, nn.modules.batchnorm._BatchNorm) and module.training
               and module.track_running_stats]
    try:
        for module in tracked:
            module.track_running_stats = False
        yield
    finally:
        for module in tracked:
            module.track_running_stats = True


def loss_replay(model, data):
    device = data["coord"].device
    devices = [device.index] if device.type == "cuda" else []
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if devices else None
    autocast = torch.is_autocast_enabled(device.type)
    dtype = torch.get_autocast_dtype(device.type)

    def replay():
        with torch.random.fork_rng(devices=devices), freeze_batchnorm_updates(model), torch.autocast(
                device.type, enabled=autocast, dtype=dtype):
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, device)
            return model(data)

    return replay


def backward_sam(model, result, scale, factor, rho=.05):
    primary, auxiliary, weights, replay = result["lab_sam"]
    plain = weights is None
    dominant = None if plain else weights.max()
    parameters = [p for p in model.parameters() if p.requires_grad]
    target = result["loss"] if plain else dominant * primary
    first = torch.autograd.grad(scale(target), parameters, retain_graph=not plain, allow_unused=True)
    if not plain:
        scale((1 - dominant) * primary + auxiliary).backward()
        result["lab_sam_weights"] = {"lidar": weights[0], "image": weights[1]}
    norms = [(g.detach().float() / factor).norm() for g in first if g is not None]
    gradients = first
    if norms:
        norm = torch.linalg.vector_norm(torch.stack(norms))
        if norm.isfinite() and norm > 1e-12:
            saved = []
            try:
                with torch.no_grad():
                    for parameter, gradient in zip(parameters, first):
                        if gradient is not None:
                            saved.append((parameter, parameter.detach().clone()))
                            parameter.add_((gradient.detach().float() / factor) * (rho / norm))
                shifted = replay()
                second = shifted["loss"] if plain else dominant * shifted["lab_sam"][0]
                gradients = torch.autograd.grad(scale(second), parameters, allow_unused=True)
            finally:
                with torch.no_grad():
                    for parameter, value in saved:
                        parameter.copy_(value)
    for parameter, gradient in zip(parameters, gradients):
        if gradient is not None:
            if parameter.grad is None:
                parameter.grad = gradient
            else:
                parameter.grad.add_(gradient)
