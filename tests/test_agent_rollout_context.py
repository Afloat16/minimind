"""Agent trajectories must keep their sampling context in the policy update."""
import json
import random
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer import train_agent
from trainer.rollout_engine import RolloutResult, TorchRolloutEngine, compute_per_token_logps


@pytest.fixture
def tokenizer():
    return AutoTokenizer.from_pretrained(Path(__file__).parents[1] / "model")


def make_model(seed):
    torch.manual_seed(seed)
    return MiniMindForCausalLM(MiniMindConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, intermediate_size=64,
        max_position_embeddings=2048, dropout=0.0,
    ))


class RecordingEngine(TorchRolloutEngine):
    def __init__(self, model, tokenizer):
        super().__init__(model, tokenizer, device="cpu")
        self.calls = []

    def rollout(self, **kwargs):
        result = super().rollout(**kwargs)
        self.calls.append((kwargs, result))
        return result


@pytest.mark.parametrize("long_prompt", [False, True])
def test_native_agent_update_keeps_behavior_context(monkeypatch, tokenizer, long_prompt):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = make_model(17)
        # A separate, frozen policy represents the reference after an earlier update.
        reference = make_model(29).eval().requires_grad_(False)
        engine = RecordingEngine(model, tokenizer)
        args = SimpleNamespace(
            num_generations=2, max_gen_len=48, max_seq_len=64,
            max_total_len=96, thinking_ratio=0.0, device="cpu",
            debug_mode=False, accumulation_steps=1, grad_clip=1.0,
            log_interval=100, save_interval=100, epochs=1,
            loss_type="grpo", epsilon=0.2, beta=0.1,
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        for name, value in dict(args=args, tokenizer=tokenizer, model=model,
                                lm_config=model.config, optimizer=optimizer,
                                scheduler=scheduler, autocast_ctx=nullcontext()).items():
            monkeypatch.setattr(train_agent, name, value, raising=False)

        training = []
        gradients = []

        def record_forward(module, inputs, output):
            if torch.is_grad_enabled():
                training.append((inputs[0].detach().clone(), output.logits.detach().clone()))

        forward_handle = model.register_forward_hook(record_forward)
        grad_handle = model.lm_head.weight.register_hook(lambda grad: gradients.append(grad.detach().clone()))
        before = model.lm_head.weight.detach().clone()
        question = ("The blue notebook contains the experiment results. " * 32
                    if long_prompt else "Explain why the sky is blue.")
        batch = dict(messages=[[dict(role="user", content=question)]], tools=[[]], gt=[[]])
        torch.manual_seed(123)
        random.seed(123)
        try:
            # iters=2 avoids checkpoint I/O; the first real optimizer step still runs.
            train_agent.rl_train_epoch(0, [batch], 2, engine, reference)
        finally:
            forward_handle.remove()
            grad_handle.remove()

        assert len(training) == 1 and len(engine.calls) == args.num_generations
        ids, logits = training[0]
        policy_logps = logits[:, :-1].log_softmax(-1).gather(
            2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        max_delta = 0.0
        for row, (call, result) in enumerate(engine.calls):
            completion_len = result.completion_ids.shape[1]
            retained_len = min(result.output_ids.shape[1], args.max_total_len)
            current = policy_logps[row, retained_len - completion_len - 1:retained_len - 1]
            max_delta = max(max_delta, (current - result.per_token_logps[0]).abs().max().item())
        print(json.dumps(dict(long_prompt=long_prompt,
                              rollout_prompt_lengths=[c[0]["prompt_ids"].shape[1] for c in engine.calls],
                              rollout_total_lengths=[c[1].output_ids.shape[1] for c in engine.calls],
                              training_length=ids.shape[1], max_logp_delta=max_delta,
                              gradient_norm=gradients[0].norm().item())))

        # Check the probability invariant first: a length-only guard would miss it.
        assert max_delta < 2e-6
        assert all(call["prompt_ids"].shape[1] <= args.max_seq_len for call, _ in engine.calls)
        for row, (_, result) in enumerate(engine.calls):
            assert result.output_ids.shape[1] <= args.max_total_len
            torch.testing.assert_close(ids[row, :result.output_ids.shape[1]], result.output_ids[0])
        assert gradients and torch.isfinite(gradients[0]).all() and gradients[0].norm() > 0
        assert not torch.equal(before, model.lm_head.weight)
    finally:
        torch.set_num_threads(previous_threads)


class PrescribedActionsEngine:
    """Exercise tool-turn boundaries with fixed actions scored by the native model.

    The tests above cover actual sampling and the production training loop. Here
    fixed actions ensure that the boundary cases always include a tool call.
    """
    def __init__(self, model, tokenizer):
        self.model, self.tokenizer, self.calls = model, tokenizer, []
        self.turns = [
            '<tool_call>{"name":"calculate_math","arguments":{"expression":"6*7"}}</tool_call>',
            "The answer is 42.",
        ]

    def rollout(self, **kwargs):
        prompt = kwargs["prompt_ids"]
        text = self.turns[len(self.calls)]
        tokens = self.tokenizer(text, add_special_tokens=False)["input_ids"] + [self.tokenizer.eos_token_id]
        tokens = tokens[:kwargs["max_new_tokens"]]
        completion = prompt.new_tensor([tokens])
        output = torch.cat([prompt, completion], dim=1)
        with torch.no_grad():
            logps = compute_per_token_logps(self.model, output, len(tokens), torch.ones_like(output))
        result = RolloutResult(output, completion, logps,
                               self.tokenizer.batch_decode(completion, skip_special_tokens=True),
                               prompt.new_tensor([prompt.shape[1]]), torch.ones_like(completion))
        self.calls.append((kwargs, result))
        return result


@pytest.mark.parametrize("remaining", [-3, 0, 1, 3, 32])
def test_tool_observation_preserves_prefix_and_remaining_budget(tokenizer, remaining):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = make_model(17)
        messages = [dict(role="user", content="Please calculate six times seven.")]
        tools = train_agent.TOOLS[:1]
        unbounded = PrescribedActionsEngine(model, tokenizer)
        train_agent.rollout_single(unbounded, tokenizer, [dict(m) for m in messages], tools,
                                   thinking_ratio=0, device="cpu", max_prompt_len=64)
        assert len(unbounded.calls) == 2
        # The exact observation boundary leaves either zero or a known number of
        # positions for the next sampled action, including its stopping token.
        limit = unbounded.calls[1][0]["prompt_ids"].shape[1] + remaining
        engine = PrescribedActionsEngine(model, tokenizer)
        result = train_agent.rollout_single(
            engine, tokenizer, [dict(m) for m in messages], tools,
            thinking_ratio=0, device="cpu", max_prompt_len=64, max_total_len=limit)
        _, _, prompt, response, mask, old_logps, _, unfinished = result
        assert len(prompt) + len(response) <= limit
        assert len(response) == len(mask) == len(old_logps)
        assert len(engine.calls) == (1 if remaining <= 0 else 2)
        if remaining <= 0:
            assert unfinished
            assert response == engine.calls[0][1].completion_ids[0].tolist()
        else:
            assert engine.calls[1][0]["max_new_tokens"] == remaining
            assert not unfinished
            torch.testing.assert_close(engine.calls[1][0]["prompt_ids"],
                                       unbounded.calls[1][0]["prompt_ids"])
        ids = torch.tensor([prompt + response])
        current_logps = compute_per_token_logps(model, ids, len(response), torch.ones_like(ids))[0]
        action_mask = torch.tensor(mask, dtype=torch.bool)
        torch.testing.assert_close(current_logps[action_mask], torch.tensor(old_logps)[action_mask],
                                   rtol=0, atol=2e-6)
        (-current_logps[action_mask].mean()).backward()
        assert torch.isfinite(model.lm_head.weight.grad).all()
        assert model.lm_head.weight.grad.norm() > 0
    finally:
        torch.set_num_threads(previous_threads)


def test_total_budget_smaller_than_prompt_limit_keeps_one_action(tokenizer):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        engine = RecordingEngine(make_model(17), tokenizer)
        result = train_agent.rollout_single(
            engine, tokenizer, [dict(role="user", content="A long question. " * 50)], [],
            thinking_ratio=0, device="cpu", max_prompt_len=64, max_total_len=8)
        _, _, prompt, response, mask, old_logps, _, _ = result
        assert len(prompt) == 7 and len(response) == 1
        assert len(mask) == len(old_logps) == 1
        assert engine.calls[0][0]["max_new_tokens"] == 1
    finally:
        torch.set_num_threads(previous_threads)
