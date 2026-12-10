import pytest
import torch

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.rollout_engine import TorchRolloutEngine


class TokenizerFixture:
    def __init__(self, pad_token_id=0, eos_token_id=2):
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id

    def batch_decode(self, rows, skip_special_tokens=True):
        special = {self.pad_token_id, self.eos_token_id} if skip_special_tokens else set()
        return [" ".join(str(token) for token in row.tolist() if token not in special) for row in rows]


def make_model(intermediate_token=7):
    config = MiniMindConfig(
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=8,
        vocab_size=64,
        max_position_embeddings=16,
        tie_word_embeddings=False,
        flash_attn=False,
    )
    model = MiniMindForCausalLM(config).eval()
    # A deterministic next-token map exercised by native generate and the real
    # model forward: 5 -> EOS, 6 -> intermediate -> EOS, 8 -> 9 -> 9.
    tokens = [5, 6, intermediate_token, 8, 9, 2]
    targets = [2, intermediate_token, 2, 9, 9, 2]
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.model.norm.weight.fill_(1)
        for dimension, (token, target) in enumerate(zip(tokens, targets)):
            model.model.embed_tokens.weight[token, dimension] = 1
            model.lm_head.weight[target, dimension] = 100
    return model


@pytest.mark.parametrize("mask_dtype", [torch.long, torch.bool])
@pytest.mark.parametrize("pad_token_id", [0, 2])
def test_completion_mask_stops_after_first_eos(pad_token_id, mask_dtype):
    model = make_model()
    tokenizer = TokenizerFixture(pad_token_id=pad_token_id)
    engine = TorchRolloutEngine(model, tokenizer, device="cpu")
    prompt_ids = torch.tensor([[pad_token_id, 5], [pad_token_id, 6], [pad_token_id, 8]])
    attention_mask = torch.tensor([[0, 1], [0, 1], [0, 1]], dtype=mask_dtype)
    score_masks = []

    def record_score_mask(module, inputs, kwargs):
        score_masks.append(kwargs["attention_mask"].clone())

    hook = model.register_forward_pre_hook(record_score_mask, with_kwargs=True)
    try:
        result = engine.rollout(prompt_ids, attention_mask, num_generations=2, max_new_tokens=3)
    finally:
        hook.remove()

    expected_ids = torch.tensor([[2, 2, 2], [7, 2, 2], [9, 9, 9]]).repeat_interleave(2, dim=0)
    expected_mask = torch.tensor([[1, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=mask_dtype).repeat_interleave(2, dim=0)
    torch.testing.assert_close(result.completion_ids, expected_ids)
    torch.testing.assert_close(result.completion_mask, expected_mask)
    torch.testing.assert_close(result.prompt_lens, torch.full((6,), 2, dtype=torch.long))
    assert torch.isfinite(result.per_token_logps).all()
    assert len(score_masks) == 1
    torch.testing.assert_close(
        score_masks[0], torch.cat([attention_mask.repeat_interleave(2, dim=0), expected_mask], dim=1)
    )


def test_generated_pad_token_before_eos_remains_valid():
    model = make_model(intermediate_token=0)
    engine = TorchRolloutEngine(model, TokenizerFixture(), device="cpu")
    result = engine.rollout(
        torch.tensor([[5], [6]]), torch.ones(2, 1, dtype=torch.long),
        num_generations=1, max_new_tokens=3,
    )
    torch.testing.assert_close(result.completion_ids, torch.tensor([[2, 2], [0, 2]]))
    torch.testing.assert_close(result.completion_mask, torch.tensor([[1, 0], [1, 1]]))


def test_no_eos_keeps_every_generated_token_valid():
    model = make_model()
    engine = TorchRolloutEngine(model, TokenizerFixture(eos_token_id=None), device="cpu")
    result = engine.rollout(
        torch.tensor([[5], [6]]), torch.ones(2, 1, dtype=torch.long),
        num_generations=1, max_new_tokens=3,
    )
    assert result.completion_ids.shape == (2, 3)
    torch.testing.assert_close(result.completion_mask, torch.ones(2, 3, dtype=torch.long))


def test_empty_completion_preserves_empty_shapes():
    model = make_model()
    engine = TorchRolloutEngine(model, TokenizerFixture(), device="cpu")
    result = engine.rollout(
        torch.tensor([[5], [6]]), torch.ones(2, 1, dtype=torch.long),
        num_generations=1, max_new_tokens=0,
    )
    assert result.completion_ids.shape == (2, 0)
    assert result.completion_mask.shape == (2, 0)
    assert result.per_token_logps.shape == (2, 0)
