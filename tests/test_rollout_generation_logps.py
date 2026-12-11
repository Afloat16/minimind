"""Native rollout reuses the raw policy scores already computed while decoding."""

import copy
from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.rollout_engine import TorchRolloutEngine, compute_per_token_logps


class RecordingModel(MiniMindForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        self.forward_lengths = []
        self.raw_logits = []

    def forward(self, input_ids, *args, **kwargs):
        result = super().forward(input_ids, *args, **kwargs)
        self.forward_lengths.append(input_ids.shape[1])
        self.raw_logits.append(result.logits[:, -1].detach().clone())
        return result


class Tokenizer:
    pad_token_id = 0
    eos_token_id = None

    def batch_decode(self, ids, **kwargs):
        return [" ".join(map(str, row)) for row in ids.tolist()]


def make_model(dtype=torch.float32, dropout=0.0, flash=True, use_moe=False):
    torch.manual_seed(7)
    config = MiniMindConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, intermediate_size=48, vocab_size=97,
        max_position_embeddings=64, dropout=dropout, flash_attn=flash,
        use_moe=use_moe, num_experts=3, num_experts_per_tok=2, moe_intermediate_size=32,
    )
    return RecordingModel(config).to(dtype)


def prompts(padded=True):
    ids = torch.tensor([[0, 0, 1, 7], [1, 11, 13, 17]])
    if not padded:
        ids[0, :2] = torch.tensor([19, 23])
    return ids, (ids != 0).long()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize("do_sample", [False, True])
@pytest.mark.parametrize("padded", [False, True])
def test_returned_logps_use_the_raw_distribution_without_changing_tokens(
    dtype, use_cache, do_sample, padded
):
    model = make_model(dtype)
    input_ids, mask = prompts(padded)
    kwargs = dict(
        input_ids=input_ids, attention_mask=mask, max_new_tokens=5,
        do_sample=do_sample, use_cache=use_cache, temperature=0.7,
        top_k=13, top_p=0.6, repetition_penalty=1.3, eos_token_id=None,
    )
    torch.manual_seed(11)
    ordinary = model.generate(**kwargs)
    model.raw_logits.clear()
    torch.manual_seed(11)
    result = model.generate(**kwargs, return_token_logps=True)
    torch.testing.assert_close(result["generated_ids"], ordinary)

    completion = ordinary[:, input_ids.shape[1]:]
    raw_logits = torch.stack(model.raw_logits, dim=1).double()
    # Independent selected log probabilities: selected logit minus log partition.
    expected = raw_logits.gather(2, completion.unsqueeze(-1)).squeeze(-1) - raw_logits.logsumexp(-1)
    torch.testing.assert_close(result["per_token_logps"].double(), expected, rtol=1e-6, atol=1e-6)

    full_mask = torch.cat([mask, torch.ones_like(completion)], dim=1)
    with torch.no_grad():
        recomputed = compute_per_token_logps(model, ordinary.clone(), completion.shape[1], full_mask)
    torch.testing.assert_close(result["per_token_logps"], recomputed, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("autocast_dtype", [None, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("use_moe", [False, True])
def test_rollout_reuses_only_full_precision_projection_scores(autocast_dtype, padded, use_moe):
    model = make_model(use_moe=use_moe)
    input_ids, mask = prompts(padded)
    context = torch.autocast("cpu", dtype=autocast_dtype) if autocast_dtype else nullcontext()
    engine = TorchRolloutEngine(model, Tokenizer(), device="cpu", autocast_ctx=context)
    torch.manual_seed(31)
    result = engine.rollout(input_ids, mask, num_generations=2, max_new_tokens=5)

    expected_lengths = [4, 1, 1, 1, 1] + ([9] if autocast_dtype else [])
    assert model.forward_lengths == expected_lengths
    assert not result.output_ids.is_inference()
    assert not result.per_token_logps.is_inference()
    assert not result.per_token_logps.requires_grad
    torch.testing.assert_close(result.output_ids[:, :4], input_ids.repeat_interleave(2, 0))
    torch.testing.assert_close(result.completion_ids, result.output_ids[:, 4:])
    torch.testing.assert_close(result.prompt_lens, torch.full((4,), 4))
    torch.testing.assert_close(result.completion_mask, torch.ones(4, 5, dtype=mask.dtype))
    full_mask = torch.cat([mask.repeat_interleave(2, 0), result.completion_mask], dim=1)
    with torch.no_grad(), context:
        recomputed = compute_per_token_logps(model, result.output_ids, 5, full_mask)
    torch.testing.assert_close(result.per_token_logps, recomputed, rtol=0, atol=0 if autocast_dtype else 1e-6)


def test_eos_padding_is_scored_without_changing_return_kv():
    model = make_model().eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        for name, parameter in model.named_parameters():
            if "norm" in name:
                parameter.fill_(1)
        model.model.embed_tokens.weight[3, 0] = 1
        model.model.embed_tokens.weight[4, 1] = 1
        model.model.embed_tokens.weight[5, 0] = 1
        # Untie the head for a deterministic two-step transition.
        model.lm_head.weight = torch.nn.Parameter(torch.zeros_like(model.lm_head.weight))
        model.lm_head.weight[2, 0] = 10
        model.lm_head.weight[5, 1] = 10
    ids = torch.tensor([[3], [4]])
    result = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
        max_new_tokens=5, eos_token_id=2, return_token_logps=True, return_kv=True,
    )
    torch.testing.assert_close(result["generated_ids"], torch.tensor([[3, 2, 2], [4, 5, 2]]))
    assert result["past_kv"][0][0].shape[1] == 2
    with torch.no_grad():
        recomputed = compute_per_token_logps(model, result["generated_ids"].clone(), 2)
    torch.testing.assert_close(result["per_token_logps"], recomputed)


def test_zero_length_completion_needs_no_model_forward():
    model = make_model()
    ids, mask = prompts()
    result = TorchRolloutEngine(model, Tokenizer(), device="cpu").rollout(ids, mask, 2, 0)
    assert model.forward_lengths == []
    assert result.per_token_logps.shape == (4, 0)
    assert result.per_token_logps.dtype == torch.float32
    torch.testing.assert_close(result.output_ids, ids.repeat_interleave(2, 0))


def test_active_dropout_keeps_the_existing_scoring_path():
    model = make_model(dropout=0.1)
    ids, mask = prompts()
    result = TorchRolloutEngine(model, Tokenizer(), device="cpu").rollout(ids, mask, 1, 3)
    assert model.forward_lengths == [4, 1, 1, 7]
    assert result.per_token_logps.shape == (2, 3)
    assert model.training


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_model_keeps_full_sequence_scoring_without_autocast(dtype):
    model = make_model(dtype)
    ids, mask = prompts()
    result = TorchRolloutEngine(model, Tokenizer(), device="cpu").rollout(ids, mask, 1, 3)
    assert model.forward_lengths == [4, 1, 1, 7]
    with torch.no_grad():
        expected = compute_per_token_logps(
            model, result.output_ids, 3, torch.cat([mask, result.completion_mask], 1)
        )
    torch.testing.assert_close(result.per_token_logps, expected, rtol=0, atol=0)


def test_eval_mode_with_configured_dropout_can_reuse_scores():
    model = make_model(dropout=0.1).eval()
    ids, mask = prompts()
    TorchRolloutEngine(model, Tokenizer(), device="cpu").rollout(ids, mask, 1, 3)
    assert model.forward_lengths == [4, 1, 1]
    assert not model.training


def test_other_policy_models_keep_the_existing_scoring_path():
    class OtherPolicy(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def generate(self, **kwargs):
            assert "return_token_logps" not in kwargs
            return self.model.generate(**kwargs)

        def forward(self, *args, **kwargs):
            return self.model(*args, **kwargs)

    model = make_model()
    ids, mask = prompts()
    policy = OtherPolicy(model)
    result = TorchRolloutEngine(policy, Tokenizer(), device="cpu").rollout(ids, mask, 1, 3)
    assert model.forward_lengths == [4, 1, 1, 7]
    assert result.per_token_logps.shape == (2, 3)


def test_compiled_policy_keeps_the_existing_scoring_path():
    model = make_model()
    compiled = torch.compile(model, backend="eager")
    ids, mask = prompts()
    result = TorchRolloutEngine(compiled, Tokenizer(), device="cpu").rollout(ids, mask, 1, 3)
    assert model.forward_lengths == [4, 1, 1, 7]
    assert not result.per_token_logps.is_inference()
    with torch.no_grad():
        expected = compute_per_token_logps(
            compiled, result.output_ids, 3, torch.cat([mask, result.completion_mask], 1)
        )
    torch.testing.assert_close(result.per_token_logps, expected, rtol=0, atol=0)


def full_sequence_logps(model, ids, mask, completion_len):
    logits = model(ids, attention_mask=mask).logits[:, :-1]
    labels = ids[:, 1:]
    return -F.cross_entropy(
        logits.transpose(1, 2), labels, reduction="none"
    )[:, -completion_len:]


def test_downstream_policy_loss_and_parameter_gradients_match_recomputed_scores():
    model = make_model(torch.float64)
    ids, mask = prompts()
    torch.manual_seed(43)
    result = TorchRolloutEngine(model, Tokenizer(), device="cpu").rollout(ids, mask, 1, 5)
    full_mask = torch.cat([mask, result.completion_mask], dim=1)
    with torch.no_grad():
        old_logps = full_sequence_logps(model, result.output_ids, full_mask, 5)
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.001)
    reference_model = copy.deepcopy(model)
    advantages = torch.tensor([[-1.0], [1.0]], dtype=torch.float64)

    def objective(policy, previous):
        current = full_sequence_logps(policy, result.output_ids, full_mask, 5)
        ratio = (current - previous).exp()
        difference = old_logps - current
        kl = difference.exp() - difference - 1
        return (-torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.2) * advantages) + 0.02 * kl).mean()

    loss = objective(model, result.per_token_logps)
    reference_loss = objective(reference_model, old_logps)
    loss.backward()
    reference_loss.backward()
    torch.testing.assert_close(loss, reference_loss, rtol=1e-6, atol=1e-7)
    for actual, expected in zip(model.parameters(), reference_model.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-5, atol=1e-7)
