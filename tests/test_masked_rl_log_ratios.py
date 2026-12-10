import math
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from transformers import BatchEncoding

from trainer import train_grpo, train_ppo


class Tokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, prompts, **kwargs):
        ids = torch.ones(len(prompts), 1, dtype=torch.long)
        return BatchEncoding({"input_ids": ids, "attention_mask": ids})


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(4, 5))

    def forward(self, input_ids, attention_mask):
        batch, length = input_ids.shape
        return SimpleNamespace(logits=self.logits[:length].expand(batch, -1, -1))


class Critic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.zeros(()))

    def forward(self, input_ids, attention_mask):
        return self.value.expand_as(input_ids)


def update(monkeypatch, objective, tail, overflow):
    ppo = objective == "ppo"
    trainer = train_ppo if ppo else train_grpo
    policy, reference = Policy(), Policy()
    outputs = torch.tensor([[1, 3, 2], [1, 4, 2]])
    if tail is not None:
        outputs = torch.nn.functional.pad(outputs, (0, 1), value=tail)
    completions = outputs[:, 1:]
    old_logps = torch.full(completions.shape, -math.log(5))
    if tail is not None:
        if overflow == "reference":
            with torch.no_grad():
                policy.logits[2, tail] = -120
        else:
            old_logps[:, -1] = -120
    rollout = SimpleNamespace(output_ids=outputs, completion_ids=completions,
                              completion_mask=completions.ne(0), per_token_logps=old_logps,
                              prompt_lens=torch.ones(2, dtype=torch.long), completions=["a", "b"])
    engine = SimpleNamespace(rollout=lambda **kwargs: rollout)
    args = SimpleNamespace(device="cpu", max_seq_len=8, max_gen_len=3, num_generations=2,
                           loss_type=objective, beta=0.1, epsilon=0.2, epsilon_high=1.2,
                           debug_mode=False, debug_log_ratio=False, grad_clip=1.0,
                           accumulation_steps=1, log_interval=10, save_interval=10,
                           gamma=0.99, lam=0.95, mini_batch_size=2, ppo_update_iters=1,
                           early_stop_kl=1.0, clip_epsilon=0.2, cliprange_value=0.2,
                           kl_coef=0.1, vf_coef=0.5)
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
    scheduler = SimpleNamespace(step=lambda: None)
    monkeypatch.setattr(trainer, "args", args, raising=False)
    monkeypatch.setattr(trainer, "tokenizer", Tokenizer(), raising=False)
    monkeypatch.setattr(trainer, "lm_config", SimpleNamespace(use_moe=False), raising=False)
    monkeypatch.setattr(trainer, "autocast_ctx", nullcontext(), raising=False)
    monkeypatch.setattr(trainer, "calculate_rewards", lambda *args: torch.tensor([-1., 1.]))
    monkeypatch.setattr(trainer, "is_main_process", lambda: False)
    before = policy.logits.detach().clone()
    if ppo:
        critic = Critic()
        monkeypatch.setattr(trainer, "actor_model", policy, raising=False)
        monkeypatch.setattr(trainer, "actor_optimizer", optimizer, raising=False)
        monkeypatch.setattr(trainer, "critic_model", critic, raising=False)
        monkeypatch.setattr(trainer, "critic_optimizer", torch.optim.SGD(critic.parameters(), lr=0.1), raising=False)
        trainer.ppo_train_epoch(0, [{"prompt": ["a", "b"]}], 2, engine, reference, scheduler, scheduler, None)
    else:
        monkeypatch.setattr(trainer, "model", policy, raising=False)
        monkeypatch.setattr(trainer, "optimizer", optimizer, raising=False)
        monkeypatch.setattr(trainer, "scheduler", scheduler, raising=False)
        trainer.grpo_train_epoch(0, [{"prompt": ["a"]}], 2, engine, reference, None)
    return policy.logits.detach() - before


@pytest.mark.parametrize("objective", ["ppo", "grpo", "cispo"])
@pytest.mark.parametrize("tail", [0, 2], ids=["padding", "after-eos"])
@pytest.mark.parametrize("overflow", ["reference", "old"])
def test_masked_tail_cannot_change_policy_update(monkeypatch, objective, tail, overflow):
    expected = update(monkeypatch, objective, None, overflow)
    actual = update(monkeypatch, objective, tail, overflow)
    assert expected[0].abs().sum() > 0
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)
