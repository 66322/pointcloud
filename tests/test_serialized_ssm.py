import unittest

import torch

from pointcloud_lab.serialized_ssm import DiagonalPointSSM


class SerializedSSMTest(unittest.TestCase):
    def test_fft_filter_matches_diagonal_state_update(self):
        layer = DiagonalPointSSM(3, hidden=2, states=3)
        series = torch.arange(14.).reshape(2, 7) / 7
        step = layer.log_step.exp()
        pole = torch.complex(-layer.log_decay.exp(), layer.phase)
        transition = (step * pole).exp()
        drive = (transition - 1) / pole
        readout = torch.view_as_complex(layer.readout)
        state = torch.zeros_like(pole)
        expected = []
        for input_value in series.T:
            state = transition * state + drive * input_value[:, None]
            expected.append(2 * (readout * state).sum(1).real)
        actual = layer.convolve(series, layer.kernel(series.shape[-1]))
        torch.testing.assert_close(actual, torch.stack(expected, dim=1), rtol=1e-5, atol=1e-6)
        actual.square().mean().backward()
        self.assertTrue(layer.log_decay.grad.isfinite().all())

    def test_only_the_state_variant_uses_neighboring_points(self):
        torch.manual_seed(20261101)
        layer = DiagonalPointSSM(4, hidden=4, states=3)
        original = torch.randn(7, 4)
        changed = original.clone()
        changed[3] *= -4
        plain = layer(original, memoryless=True)
        plain_changed = layer(changed, memoryless=True)
        torch.testing.assert_close(plain[2], plain_changed[2], rtol=0., atol=0.)
        recurrent = layer(original, memoryless=False)
        recurrent_changed = layer(changed, memoryless=False)
        self.assertGreater((recurrent[2] - recurrent_changed[2]).abs().max(), 1e-7)
