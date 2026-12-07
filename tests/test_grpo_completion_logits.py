from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer import train_grpo
from trainer.rollout_engine import SGLangRolloutEngine, TorchRolloutEngine


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(Path(__file__).resolve().parents[1] / "model")


def _full_sequence_logps(model, output_ids, attention_mask, logp_pos, logits_to_keep=0):
    outputs = model(output_ids, attention_mask=attention_mask)
    logps = F.log_softmax(outputs.logits[:, :-1], dim=-1)
    logps = (
        logps.gather(2, output_ids[:, 1:].unsqueeze(-1)).squeeze(-1).gather(1, logp_pos)
    )
    return logps, outputs.aux_loss


def _train_one_step(
    monkeypatch, tokenizer, loss_type, use_moe, use_sglang, full_sequence
):
    torch.manual_seed(123)
    config = MiniMindConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        max_position_embeddings=128,
        dropout=0.1,
        use_moe=use_moe,
        num_experts=4,
        num_experts_per_tok=2,
    )
    model = MiniMindForCausalLM(config)
    reference = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    gradients = {}
    optimizer_step = optimizer.step

    def record_step():
        gradients.update(
            {
                name: parameter.grad.detach().clone()
                if parameter.grad is not None
                else None
                for name, parameter in model.named_parameters()
            }
        )
        optimizer_step()

    optimizer.step = record_step
    policy_shapes, reference_shapes = [], []
    model.lm_head.register_forward_hook(
        lambda _m, _args, output: policy_shapes.append(output.shape)
    )
    reference.lm_head.register_forward_hook(
        lambda _m, _args, output: reference_shapes.append(output.shape)
    )
    logs = []
    args = SimpleNamespace(
        device="cpu",
        max_seq_len=64,
        num_generations=2,
        max_gen_len=3,
        debug_mode=False,
        loss_type=loss_type,
        epsilon=0.2,
        epsilon_high=5.0,
        beta=0.1,
        accumulation_steps=1,
        grad_clip=0.0,
        log_interval=1,
        save_interval=1000,
        epochs=1,
        save_dir="unused",
        save_weight="grpo",
    )
    if use_sglang:
        engine = SGLangRolloutEngine(
            "http://unused.invalid", str(Path(__file__).resolve().parents[1] / "model")
        )

        def post(_url, json, timeout):
            # Exercise the real SGLang packing path with unequal prompt/completion lengths.
            results = []
            for idx, _prompt in enumerate(json["input_ids"]):
                completion = (
                    [10 + idx, tokenizer.eos_token_id]
                    if idx % 2
                    else [10 + idx, 20, tokenizer.eos_token_id]
                )
                results.append(
                    {
                        "meta_info": {
                            "output_ids": completion,
                            "output_token_logprobs": [-8.0] * len(completion),
                        }
                    }
                )
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: results)

        engine.http = SimpleNamespace(post=post)
        engine.update_policy = lambda _model: None
    else:
        engine = TorchRolloutEngine(
            model, tokenizer, device="cpu", autocast_ctx=nullcontext()
        )
    rollout_results = []
    rollout = engine.rollout

    def record_rollout(**kwargs):
        result = rollout(**kwargs)
        rollout_results.append(result)
        return result

    engine.rollout = record_rollout
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for text in ["你好", "请解释为什么天空看起来是蓝色的。"]
    ]
    with monkeypatch.context() as context:
        context.setattr(train_grpo, "args", args, raising=False)
        context.setattr(train_grpo, "model", model, raising=False)
        context.setattr(train_grpo, "tokenizer", tokenizer, raising=False)
        context.setattr(train_grpo, "lm_config", config, raising=False)
        context.setattr(train_grpo, "optimizer", optimizer, raising=False)
        context.setattr(
            train_grpo, "scheduler", SimpleNamespace(step=lambda: None), raising=False
        )
        context.setattr(train_grpo, "autocast_ctx", nullcontext(), raising=False)
        context.setattr(
            train_grpo,
            "calculate_rewards",
            lambda *_args: torch.tensor([1.0, -0.5, 0.75, -1.0]),
        )
        context.setattr(train_grpo, "is_main_process", lambda: True)
        context.setattr(train_grpo, "lm_checkpoint", lambda *args, **kwargs: None)
        context.setattr(torch, "save", lambda *args, **kwargs: None)
        if full_sequence:
            context.setattr(
                train_grpo, "_completion_logps", _full_sequence_logps, raising=False
            )
        train_grpo.grpo_train_epoch(
            0,
            [{"prompt": prompts}],
            1,
            engine,
            reference,
            None,
            wandb=SimpleNamespace(log=logs.append),
            use_sglang=use_sglang,
        )
    return SimpleNamespace(
        loss=logs[0]["policy_loss"],
        gradients=gradients,
        rng_state=torch.get_rng_state(),
        policy_shape=policy_shapes[-1],
        reference_shape=reference_shapes[-1],
        rollout=rollout_results[0],
    )


@pytest.mark.parametrize("loss_type", ["grpo", "cispo"])
@pytest.mark.parametrize("use_moe", [False, True])
@pytest.mark.parametrize("use_sglang", [False, True])
def test_grpo_training_projects_only_completion_logits(
    monkeypatch, tokenizer, loss_type, use_moe, use_sglang
):
    expected = _train_one_step(
        monkeypatch, tokenizer, loss_type, use_moe, use_sglang, full_sequence=True
    )
    actual = _train_one_step(
        monkeypatch, tokenizer, loss_type, use_moe, use_sglang, full_sequence=False
    )

    assert actual.loss == pytest.approx(expected.loss, rel=3e-5, abs=1e-7)
    assert torch.equal(actual.rng_state, expected.rng_state)
    assert actual.gradients.keys() == expected.gradients.keys()
    for name, expected_gradient in expected.gradients.items():
        actual_gradient = actual.gradients[name]
        if expected_gradient is None:
            assert actual_gradient is None, name
        else:
            torch.testing.assert_close(
                actual_gradient, expected_gradient, rtol=3e-5, atol=1e-7, msg=name
            )
    assert any(
        gradient is not None and gradient.abs().sum() > 0
        for gradient in actual.gradients.values()
    )

    if use_sglang:
        assert actual.rollout.prompt_lens.unique().numel() > 1
        expected_length = actual.rollout.output_ids.size(1)
    else:
        expected_length = actual.rollout.completion_ids.size(1) + 1
        assert expected_length < actual.rollout.output_ids.size(1)
    assert actual.policy_shape[1] == expected_length
    assert actual.reference_shape[1] == expected_length
