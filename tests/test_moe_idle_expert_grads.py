import unittest

import torch

from model.model_minimind import MiniMindConfig, MOEFeedForward


class IdleExpertGradientTests(unittest.TestCase):
    def make_moe(self, dtype):
        config = MiniMindConfig(
            hidden_size=16,
            num_hidden_layers=1,
            use_moe=True,
            num_experts=4,
            num_experts_per_tok=1,
            moe_intermediate_size=64,
            router_aux_loss_coef=0.0,
        )
        moe = MOEFeedForward(config).to(dtype=dtype).train()
        with torch.no_grad():
            moe.gate.weight.zero_()
            moe.gate.weight[0].fill_(0.25)
            for parameter in moe.experts[0].parameters():
                parameter.fill_(0.01)
        return moe

    def assert_idle_gradients(self, moe):
        for expert in moe.experts[1:]:
            for parameter in expert.parameters():
                self.assertIsNotNone(parameter.grad)
                self.assertEqual(torch.count_nonzero(parameter.grad).item(), 0)

    def test_finite_half_weights_cannot_poison_selected_expert(self):
        moe = self.make_moe(torch.float16)
        with torch.no_grad():
            for expert in moe.experts[1:]:
                for parameter in expert.parameters():
                    parameter.fill_(128)
                    parameter.view(-1)[0] = torch.finfo(torch.float16).max
                    self.assertTrue(torch.isfinite(parameter).all())
                    self.assertFalse(torch.isfinite(parameter.sum()))

        inputs = torch.ones(1, 2, 16, dtype=torch.float16, requires_grad=True)
        expected = moe.experts[0](inputs)
        actual = moe(inputs)
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual, expected)

        actual.float().sum().backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())
        self.assert_idle_gradients(moe)

    def test_idle_parameters_keep_full_zero_gradients(self):
        moe = self.make_moe(torch.float32)
        inputs = torch.ones(2, 3, 16, requires_grad=True)
        actual = moe(inputs)
        torch.testing.assert_close(actual, moe.experts[0](inputs))

        actual.square().sum().backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())
        for parameter in moe.experts[0].parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(torch.count_nonzero(parameter.grad).item(), 0)
        self.assert_idle_gradients(moe)


if __name__ == "__main__":
    unittest.main()
