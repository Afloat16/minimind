"""Check the public MoE path against independent routing counts and updates.

Run with: python scripts/test_moe_aux_histograms.py -v
"""

import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM, MOEFeedForward


def reference_load(indices, num_experts):
    counts = [[0] * num_experts for _ in range(indices.shape[1])]
    for assignments in indices.tolist():
        for slot, expert in enumerate(assignments):
            counts[slot][expert] += 1
    return torch.tensor(counts, dtype=torch.float32, device=indices.device) / len(indices)


def reference_auxiliary(module, x):
    scores = module.gate(x.reshape(-1, x.shape[-1])).softmax(-1)
    indices = scores.topk(module.config.num_experts_per_tok, sorted=False).indices
    load = reference_load(indices, module.config.num_experts)
    return (load * scores.mean(0)).sum() * module.config.num_experts * module.config.router_aux_loss_coef


class AllocationShapes(TorchDispatchMode):
    def __init__(self):
        self.shapes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        values = result if isinstance(result, (tuple, list)) else (result,)
        self.shapes.extend(tuple(value.shape) for value in values if isinstance(value, torch.Tensor))
        return result


class AuxiliaryHistogramTests(unittest.TestCase):
    def test_public_layer_does_not_materialize_token_slot_expert_tensor(self):
        config = MiniMindConfig(hidden_size=32, use_moe=True, num_experts=7,
                               num_experts_per_tok=3, moe_intermediate_size=48)
        layer = MOEFeedForward(config).train()
        with AllocationShapes() as allocations:
            output = layer(torch.randn(1, 19, 32))
        self.assertEqual(output.shape, (1, 19, 32))
        self.assertNotIn((19, 3, 7), allocations.shapes)

    def test_auxiliary_values_and_router_input_gradients_match_manual_counts(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for experts, top_k, tokens in ((1, 1, 1), (4, 1, 19), (4, 2, 17),
                                          (4, 4, 23), (7, 3, 29)):
                with self.subTest(dtype=dtype, experts=experts, top_k=top_k):
                    torch.manual_seed(31)
                    config = MiniMindConfig(hidden_size=32, use_moe=True,
                                           num_experts=experts, num_experts_per_tok=top_k,
                                           moe_intermediate_size=48, router_aux_loss_coef=0.125)
                    layer = MOEFeedForward(config).to(dtype).train()
                    reference = copy.deepcopy(layer)
                    x = torch.randn(1, tokens, 32, dtype=dtype).requires_grad_()
                    xr = x.detach().clone().requires_grad_()
                    layer(x)
                    expected = reference_auxiliary(reference, xr)
                    torch.testing.assert_close(layer.aux_loss, expected, rtol=0, atol=0)
                    layer.aux_loss.backward()
                    expected.backward()
                    torch.testing.assert_close(x.grad, xr.grad, rtol=0, atol=0)
                    torch.testing.assert_close(layer.gate.weight.grad,
                                               reference.gate.weight.grad, rtol=0, atol=0)

    def test_full_causal_model_and_three_optimizer_steps_match_reference(self):
        for top_k in (1, 2, 4):
            with self.subTest(top_k=top_k):
                torch.manual_seed(17)
                config = MiniMindConfig(hidden_size=32, num_hidden_layers=2, use_moe=True,
                                       vocab_size=64, num_attention_heads=4,
                                       num_key_value_heads=2, max_position_embeddings=64,
                                       num_experts=4, num_experts_per_tok=top_k,
                                       moe_intermediate_size=48, router_aux_loss_coef=0.125)
                current = MiniMindForCausalLM(config).train()
                reference = copy.deepcopy(current)
                actual_optimizer = torch.optim.AdamW(current.parameters(), lr=0.001)
                reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.001)
                for _ in range(3):
                    ids = torch.randint(0, config.vocab_size, (2, 11))
                    actual_optimizer.zero_grad(set_to_none=True)
                    reference_optimizer.zero_grad(set_to_none=True)
                    actual = current(ids, labels=ids)
                    # Replace only the discrete counts. Re-evaluating the router
                    # would change float gradient accumulation order in the oracle.
                    with patch('model.model_minimind._moe_expert_load', reference_load, create=True):
                        expected = reference(ids, labels=ids)
                    for name in ('logits', 'loss', 'aux_loss'):
                        torch.testing.assert_close(getattr(actual, name), getattr(expected, name),
                                                   rtol=0, atol=0)
                    (actual.loss + actual.aux_loss).backward()
                    (expected.loss + expected.aux_loss).backward()
                    for a, b in zip(current.parameters(), reference.parameters()):
                        self.assertIsNotNone(a.grad)
                        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
                    actual_optimizer.step()
                    reference_optimizer.step()
                    for a, b in zip(current.parameters(), reference.parameters()):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                        sa, sb = actual_optimizer.state[a], reference_optimizer.state[b]
                        self.assertEqual(sa.keys(), sb.keys())
                        for key in sa:
                            torch.testing.assert_close(sa[key], sb[key], rtol=0, atol=0)

    def test_disabled_and_eval_paths_reset_auxiliary_loss(self):
        config = MiniMindConfig(hidden_size=32, use_moe=True, num_experts=4,
                               num_experts_per_tok=2, moe_intermediate_size=48)
        layer = MOEFeedForward(config).train()
        x = torch.randn(2, 7, 32)
        layer(x)
        self.assertGreater(layer.aux_loss.item(), 0)
        layer.eval()(x)
        self.assertEqual(layer.aux_loss.item(), 0)
        layer.train()
        config.router_aux_loss_coef = 0
        layer(x)
        self.assertEqual(layer.aux_loss.item(), 0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
