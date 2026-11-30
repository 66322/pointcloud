"""Diagonal state-space residual on per-frame DITR point sequences."""
import math

import torch
from torch import nn


class DiagonalPointSSM(nn.Module):
    def __init__(self, channels, hidden=24, states=8, history=128):
        super().__init__()
        self.history = history
        self.input = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, hidden))
        self.log_step = nn.Parameter(torch.full((hidden, 1), math.log(.05)))
        self.log_decay = nn.Parameter(torch.full((hidden, states), math.log(.5)))
        self.phase = nn.Parameter(torch.arange(states).float().mul(math.pi).expand(hidden, -1).clone())
        self.readout = nn.Parameter(torch.randn(hidden, states, 2) / math.sqrt(states))
        self.output = nn.Linear(hidden, channels)
        nn.init.normal_(self.output.weight, std=.001)
        nn.init.zeros_(self.output.bias)

    def kernel(self, taps):
        step = self.log_step.float().clamp(-9, 1).exp()
        pole = torch.complex(-self.log_decay.float().clamp(-8, 4).exp(), self.phase.float())
        discrete = step * pole
        times = torch.arange(taps, device=pole.device)
        # Zero-order hold of x[t+1] = A x[t] + B u[t], with diagonal A and B=1.
        drive = discrete.expm1() / pole
        readout = torch.view_as_complex(self.readout.float())
        return (2 * torch.einsum("hs,hst->ht", readout * drive, (discrete[..., None] * times).exp()).real)

    @staticmethod
    def convolve(values, weights):
        length = values.shape[-1]
        if weights.shape[-1] == 1:
            return values * weights
        size = 1 << (length + weights.shape[-1] - 2).bit_length()
        spectrum = torch.fft.rfft(values, n=size) * torch.fft.rfft(weights, n=size)
        return torch.fft.irfft(spectrum, n=size)[..., :length]

    def forward(self, features, *, memoryless):
        values = self.input(features).transpose(0, 1)
        taps = 1 if memoryless else min(self.history, values.shape[-1])
        with torch.autocast(values.device.type, enabled=False):
            kernel = self.kernel(taps)
            forward = self.convolve(values.float(), kernel)
            if not memoryless:
                backward = self.convolve(values.float().flip((-1,)), kernel).flip((-1,))
                forward = (forward + backward) * .5
        return features + self.output(forward.transpose(0, 1).to(values.dtype)).to(features.dtype)


def install_serialized_ssm(model, api, method):
    sequence = DiagonalPointSSM(model.seg_head.in_features)
    model.add_module("lab_phase4", sequence)
    order = "hilbert" if method == "b6_ssm_hilbert" else "z"
    memoryless = method == "b6_ssm_memoryless"

    def apply(_, _inputs, point):
        offsets = point.get("unmix3d_offset", point.offset)
        serial = api.Point(coord=point.coord, offset=offsets)
        if "grid_coord" in point:
            serial["grid_coord"] = point["grid_coord"]
        else:
            serial["grid_size"] = point.get("grid_size", .05)
        serial.serialization(order=(order,), shuffle_orders=False)
        permutation = serial.serialized_order[0]
        inverse = serial.serialized_inverse[0]
        ordered = point.feat[permutation]
        starts = [0, *offsets.tolist()]
        result = [sequence(ordered[start:end], memoryless=memoryless)
                  for start, end in zip(starts[:-1], starts[1:]) if end > start]
        if result:
            point.feat = torch.cat(result)[inverse]
        return point

    model.backbone.dec.register_forward_hook(apply)
