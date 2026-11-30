import importlib
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from model.model_lora import apply_lora
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


class RecordingSGD(torch.optim.SGD):
    def __init__(self, parameters):
        super().__init__(parameters, lr=0.01, momentum=0.9)
        self.gradients = []
        self.updates = []

    def step(self, closure=None):
        parameters = self.param_groups[0]['params']
        self.gradients.append(torch.cat([p.grad.detach().flatten().clone() for p in parameters]))
        result = super().step(closure)
        self.updates.append(torch.cat([p.detach().flatten().clone() for p in parameters]))
        return result


def average_gradient(state, bucket):
    state.append(bucket.buffer().numel())
    dist.all_reduce(bucket.buffer())
    bucket.buffer().div_(dist.get_world_size())
    future = torch.futures.Future()
    future.set_result(bucket.buffer())
    return future


def run_trainer(rank, world_size, rendezvous, module_name):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=60))
    trainer = importlib.import_module('trainer.' + module_name)
    trainer.is_main_process = lambda: False  # The test exercises updates, not checkpoint file ownership.
    trainer.Logger = lambda *_: None
    try:
        for start, iters, accumulation, use_moe in [(0, 8, 4, False), (0, 5, 2, False), (2, 7, 3, False),
                                                   (0, 3, 1, False), (0, 5, 2, True)]:
            histories = []
            reductions = []
            for defer in (False, True):
                torch.manual_seed(101)
                config = MiniMindConfig(hidden_size=16, num_hidden_layers=2, num_attention_heads=4,
                                        num_key_value_heads=2, intermediate_size=32, vocab_size=64,
                                        max_position_embeddings=32, use_moe=use_moe,
                                        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=24)
                model = MiniMindForCausalLM(config)
                if module_name == 'train_lora':
                    apply_lora(model, rank=4)
                    for name, parameter in model.named_parameters():
                        parameter.requires_grad_('.lora.' in name)
                ddp = DistributedDataParallel(model, bucket_cap_mb=100)
                calls = []
                ddp.register_comm_hook(calls, average_gradient)
                if not defer:
                    ddp.no_sync = nullcontext  # Full-communication reference with identical forward/loss code.
                parameters = [p for p in ddp.parameters() if p.requires_grad]
                optimizer = RecordingSGD(parameters)
                trainer.args = SimpleNamespace(
                    device='cpu', epochs=1, learning_rate=0.01, warmup_ratio=0.0,
                    accumulation_steps=accumulation, grad_clip=0.1, log_interval=100, save_interval=100,
                )
                trainer.model, trainer.optimizer, trainer.lm_config = ddp, optimizer, config
                trainer.scaler = torch.amp.GradScaler('cpu', init_scale=128.0, growth_interval=2)
                trainer.autocast_ctx = nullcontext()
                batches = []
                for step in range(start + 1, iters + 1):
                    ids = (torch.arange(24).reshape(2, 12) + rank * 7 + step * 3) % config.vocab_size
                    labels = ids.clone()
                    labels[:, :3] = -100
                    if module_name == 'train_dpo':
                        rejected = ids.flip(-1)
                        batches.append(dict(x_chosen=ids[:, :-1], y_chosen=ids[:, 1:],
                                            mask_chosen=torch.ones_like(ids[:, 1:]),
                                            x_rejected=rejected[:, :-1], y_rejected=rejected[:, 1:],
                                            mask_rejected=torch.ones_like(ids[:, 1:])))
                    else:
                        batches.append((ids, labels))
                if module_name in ('train_dpo', 'train_distillation'):
                    teacher = MiniMindForCausalLM(config).eval().requires_grad_(False)
                    if module_name == 'train_dpo':
                        trainer.train_epoch(0, batches, iters, teacher, config, start_step=start)
                    else:
                        trainer.train_epoch(0, batches, iters, teacher, config, start_step=start,
                                            alpha=0.5, temperature=1.5)
                elif module_name == 'train_lora':
                    trainer.train_epoch(0, batches, iters, parameters, start_step=start)
                else:
                    trainer.train_epoch(0, batches, iters, start_step=start)
                histories.append((optimizer.gradients, optimizer.updates, trainer.scaler.get_scale()))
                reductions.append(calls)
                gathered = [torch.empty_like(optimizer.updates[-1]) for _ in range(world_size)]
                dist.all_gather(gathered, optimizer.updates[-1])
                torch.testing.assert_close(gathered[0], gathered[1], rtol=0, atol=0)
            expected_updates = sum(step % accumulation == 0 or step == iters
                                   for step in range(start + 1, iters + 1))
            assert len(reductions[0]) == iters - start
            assert len(reductions[1]) == expected_updates, (
                f'expected {expected_updates} reductions, got {len(reductions[1])}: '
                f'{module_name}, start={start}, iters={iters}, accumulation={accumulation}'
            )
            assert sum(reductions[1]) == reductions[0][0] * expected_updates
            assert len(histories[0][0]) == len(histories[1][0]) == expected_updates
            for reference_group, actual_group in zip(histories[0][:2], histories[1][:2], strict=True):
                for reference, actual in zip(reference_group, actual_group, strict=True):
                    torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-7)
                    assert torch.isfinite(actual).all()
            assert histories[0][2] == histories[1][2]
            if rank == 0:
                print(f'{module_name}: start={start}, iters={iters}, accumulation={accumulation}, '
                      f'moe={use_moe}, reductions={len(reductions[0])}->{len(reductions[1])}, '
                      f'reduced_elements={sum(reductions[0])}->{sum(reductions[1])}', flush=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('module_name', [
    'train_pretrain', 'train_full_sft', 'train_lora', 'train_dpo', 'train_distillation',
])
@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason='Gloo is required')
def test_deferred_ddp_reduction_matches_full_communication(tmp_path, module_name):
    rendezvous = (tmp_path / 'gloo-store').as_uri()
    mp.spawn(run_trainer, args=(2, rendezvous, module_name), nprocs=2, join=True)

