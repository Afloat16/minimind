"""Check inactive-expert gradients and two-rank optimizer updates on CPU."""
import copy
import datetime
import os
from pathlib import Path
import sys
import tempfile
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.model_minimind import MiniMindConfig, MOEFeedForward


def make_model(dtype=torch.float32):
    torch.manual_seed(19)
    model = MOEFeedForward(MiniMindConfig(
        hidden_size=16, use_moe=True, num_experts=4,
        num_experts_per_tok=1, moe_intermediate_size=32,
    )).to(dtype).train()
    with torch.no_grad():
        model.gate.weight.zero_()
        for index in range(4):
            model.gate.weight[index, index] = 1
    return model


def dense_reference(model, inputs):
    flat = inputs.reshape(-1, inputs.shape[-1])
    scores = F.softmax(model.gate(flat), dim=-1)
    indices = scores.argmax(-1)
    selected = F.one_hot(indices, model.config.num_experts).to(scores.dtype)
    detached_scores = F.softmax(model.gate(flat.detach()), dim=-1)
    selected_scores = (detached_scores * selected).sum(-1, keepdim=True)
    weights = selected * (selected_scores - selected_scores.detach() + 1)
    outputs = torch.stack([expert(flat) for expert in model.experts], dim=1)
    output = (outputs * weights.unsqueeze(-1)).sum(1).reshape_as(inputs)
    load = selected.float().mean(0)
    auxiliary = (load * scores.mean(0)).sum() * model.config.num_experts * model.config.router_aux_loss_coef
    return output, auxiliary


def assert_optimizer_equal(actual, expected):
    torch.testing.assert_close(actual.state_dict(), expected.state_dict(), rtol=1e-6, atol=1e-7)


def distributed_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + rendezvous,
        rank=rank, world_size=2, timeout=datetime.timedelta(seconds=60),
    )
    try:
        model = make_model()
        reference = copy.deepcopy(model)
        wrapped = DistributedDataParallel(model)
        optimizer = torch.optim.AdamW(wrapped.parameters(), lr=1e-3, weight_decay=0.1)
        reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3, weight_decay=0.1)
        for step in range(3):
            inputs = torch.zeros(1, 4, 16)
            inputs[:, :, rank] = 4 + 0.1 * step
            optimizer.zero_grad(set_to_none=True)
            reference_optimizer.zero_grad(set_to_none=True)
            output = wrapped(inputs)
            expected, auxiliary = dense_reference(reference, inputs)
            torch.testing.assert_close(output, expected)
            (output.square().mean() + model.aux_loss).backward()
            (expected.square().mean() + auxiliary).backward()
            for parameter, ref_parameter in zip(model.parameters(), reference.parameters()):
                assert parameter.grad is not None
                assert ref_parameter.grad is not None
                dist.all_reduce(ref_parameter.grad)
                ref_parameter.grad.div_(2)
                torch.testing.assert_close(parameter.grad, ref_parameter.grad, rtol=1e-5, atol=1e-7)
            for expert in model.experts[2:]:
                for parameter in expert.parameters():
                    assert torch.count_nonzero(parameter.grad).item() == 0
            optimizer.step()
            reference_optimizer.step()
            torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=1e-6, atol=1e-7)
            assert_optimizer_equal(optimizer, reference_optimizer)
            for parameter in model.parameters():
                rank_zero = parameter.detach().clone()
                dist.broadcast(rank_zero, src=0)
                torch.testing.assert_close(parameter, rank_zero, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


class FullWeightReductions(TorchDispatchMode):
    def __init__(self, parameters):
        self.weights = {p.untyped_storage().data_ptr(): p.numel() for p in parameters}
        self.elements = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten.sum.default:
            value = args[0]
            size = self.weights.get(value.untyped_storage().data_ptr())
            if size is not None and value.numel() == size:
                self.elements += value.numel()
        return func(*args, **(kwargs or {}))


class InactiveExpertTests(unittest.TestCase):
    def test_values_gradients_and_optimizer_match_dense_reference(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                model = make_model(dtype)
                reference = copy.deepcopy(model)
                inputs = torch.zeros(1, 4, 16, dtype=dtype)
                inputs[:, :, 0] = 4
                actual_input = inputs.clone().requires_grad_()
                expected_input = inputs.clone().requires_grad_()
                actual = model(actual_input)
                expected, auxiliary = dense_reference(reference, expected_input)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(model.aux_loss, auxiliary)
                (actual.square().mean() + model.aux_loss).backward()
                (expected.square().mean() + auxiliary).backward()
                torch.testing.assert_close(actual_input.grad, expected_input.grad)
                for parameter, ref_parameter in zip(model.parameters(), reference.parameters()):
                    self.assertIsNotNone(parameter.grad)
                    torch.testing.assert_close(parameter.grad, ref_parameter.grad)
                for expert in model.experts[1:]:
                    for parameter in expert.parameters():
                        self.assertEqual(torch.count_nonzero(parameter.grad).item(), 0)
                # Float32 AdamW verifies that zero gradients retain weight decay and state creation.
                if dtype == torch.float32:
                    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
                    expected_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3, weight_decay=0.1)
                    optimizer.step()
                    expected_optimizer.step()
                    torch.testing.assert_close(model.state_dict(), reference.state_dict())
                    assert_optimizer_equal(optimizer, expected_optimizer)

    def test_inactive_experts_do_not_reduce_full_weight_matrices(self):
        model = make_model()
        inputs = torch.zeros(1, 4, 16)
        inputs[:, :, 0] = 4
        reductions = FullWeightReductions(p for expert in model.experts[1:] for p in expert.parameters())
        with reductions:
            model(inputs)
        self.assertEqual(reductions.elements, 0)

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires CPU Gloo")
    def test_two_ranks_with_different_active_experts(self):
        with tempfile.TemporaryDirectory(prefix="minimind-moe-ddp-") as directory:
            mp.spawn(distributed_worker, args=(os.path.join(directory, "rendezvous"),), nprocs=2, join=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
