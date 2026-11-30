import unittest

import torch

from pointcloud_lab.modality_sam import backward_sam, contribution_weights, loss_replay


class ModalitySAMTest(unittest.TestCase):
    def test_dominant_gradient_is_perturbed_and_scaled_but_clean_auxiliary_is_not(self):
        model = torch.nn.Linear(1, 1, bias=False)
        parameter = model.weight
        parameter.data.fill_(1.)
        primary = parameter.square().sum()
        auxiliary = .2 * (parameter - 2).square().sum()
        weights = torch.tensor([.7, .3])

        def replay():
            torch.testing.assert_close(parameter, torch.tensor([[1.05]]))
            return {"lab_sam": (parameter.square().sum(),)}

        result = {"loss": primary + auxiliary, "lab_sam": (primary, auxiliary, weights, replay)}
        backward_sam(model, result, lambda loss: 8 * loss, factor=8.)
        torch.testing.assert_close(parameter, torch.tensor([[1.]]))
        torch.testing.assert_close(parameter.grad, torch.tensor([[8 * (2 * .7 * 1.05 + 2 * .3 - .4)]]))

    def test_failure_at_perturbed_parameters_restores_original_values(self):
        model = torch.nn.Linear(1, 1, bias=False)
        parameter = model.weight
        parameter.data.fill_(1.)
        loss = parameter.square().sum()

        def fail():
            raise RuntimeError("simulated second-pass failure")

        with self.assertRaisesRegex(RuntimeError, "second-pass failure"):
            backward_sam(model, {"loss": loss, "lab_sam": (loss, None, None, fail)}, lambda x: x, factor=1.)
        torch.testing.assert_close(parameter, torch.tensor([[1.]]))

    def test_replay_keeps_dropout_and_batchnorm_state(self):
        class Net(torch.nn.Sequential):
            def forward(self, data):
                return super().forward(data["coord"])

        model = Net(torch.nn.BatchNorm1d(3), torch.nn.Dropout(.4)).train()
        data = {"coord": torch.arange(24.).reshape(8, 3)}
        replay = loss_replay(model, data)
        expected = model(data)
        state = torch.get_rng_state()
        counter = model[0].num_batches_tracked.clone()
        torch.testing.assert_close(replay(), expected)
        torch.testing.assert_close(model[0].num_batches_tracked, counter)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        self.assertTrue(model[0].track_running_stats)

    def test_dominance_comes_from_projected_label_support(self):
        fused = torch.tensor([[3., 0.], [0., 3.]])
        image = torch.tensor([[0., 3.], [0., 3.]])
        target = torch.tensor([0, -1])
        weights = contribution_weights(fused, fused, image, target, torch.tensor([True, True]))
        self.assertGreater(weights[0], weights[1])
        torch.testing.assert_close(weights.sum(), torch.tensor(1.))
        torch.testing.assert_close(contribution_weights(fused, fused, image, target, target.lt(0)),
                                   torch.tensor([1., 0.]))
