import copy

import pytest
import torch
import torch.nn.functional as F

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM, MOEFeedForward


def make_model(top_k=1, use_moe=True):
    torch.manual_seed(12)
    config = MiniMindConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=32,
        moe_intermediate_size=32,
        vocab_size=32,
        max_position_embeddings=32,
        use_moe=use_moe,
        num_experts=4,
        num_experts_per_tok=top_k,
        router_aux_loss_coef=0.2,
        flash_attn=False,
        dropout=0.0,
    )
    model = MiniMindForCausalLM(config).train()
    if use_moe:
        with torch.no_grad():
            for layer in model.model.layers:
                layer.mlp.gate.weight.mul_(20)
    return model


@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_padding_keeps_valid_logits_and_auxiliary_loss(top_k, padding_side):
    model = make_model(top_k)
    tokens = torch.tensor([[5, 7, 11, 13]])
    padding = (3, 0) if padding_side == "left" else (0, 3)
    padded_tokens = F.pad(tokens, padding)
    attention_mask = F.pad(torch.ones_like(tokens), padding)

    reference = model(tokens)
    padded = model(padded_tokens, attention_mask=attention_mask)
    torch.testing.assert_close(
        padded.logits[attention_mask.bool()], reference.logits[0], atol=1e-6, rtol=1e-5
    )
    torch.testing.assert_close(padded.aux_loss, reference.aux_loss, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("top_k", [1, 2])
def test_padding_keeps_full_model_gradients(top_k):
    reference = make_model(top_k)
    padded = copy.deepcopy(reference)
    tokens = torch.tensor([[5, 7, 11, 13]])
    padded_tokens = F.pad(tokens, (3, 2))
    attention_mask = F.pad(torch.ones_like(tokens), (3, 2))

    reference_output = reference(tokens)
    reference_loss = reference_output.logits.square().mean() + reference_output.aux_loss
    reference_loss.backward()
    padded_output = padded(padded_tokens, attention_mask=attention_mask)
    padded_loss = (
        padded_output.logits[attention_mask.bool()].square().mean() + padded_output.aux_loss
    )
    padded_loss.backward()

    for (name, expected), (_, actual) in zip(reference.named_parameters(), padded.named_parameters()):
        assert expected.grad is not None, name
        assert actual.grad is not None, name
        torch.testing.assert_close(actual.grad, expected.grad, atol=2e-6, rtol=2e-4, msg=name)


def test_cached_forward_uses_only_current_token_mask():
    model = make_model(top_k=2)
    prefix = model(
        torch.tensor([[0, 5, 7]]),
        attention_mask=torch.tensor([[0, 1, 1]]),
        use_cache=True,
    )
    reference = model(
        torch.tensor([[11]]),
        attention_mask=torch.tensor([[0, 1, 1, 1]]),
        past_key_values=prefix.past_key_values,
        use_cache=True,
    )
    padded = model(
        torch.tensor([[11, 0]]),
        attention_mask=torch.tensor([[0, 1, 1, 1, 0]]),
        past_key_values=prefix.past_key_values,
        use_cache=True,
    )
    torch.testing.assert_close(padded.logits[:, :1], reference.logits, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(padded.aux_loss, reference.aux_loss, atol=1e-6, rtol=1e-5)


def test_fully_masked_batch_has_zero_auxiliary_loss_and_gradients():
    model = make_model(top_k=2)
    output = model(torch.zeros(2, 3, dtype=torch.long), attention_mask=torch.zeros(2, 3))
    assert torch.isfinite(output.logits).all()
    assert output.aux_loss.item() == 0
    output.aux_loss.backward()
    for layer in model.model.layers:
        assert layer.mlp.gate.weight.grad is not None
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()
            assert torch.count_nonzero(parameter.grad).item() == 0


def test_half_precision_mask_count_does_not_overflow():
    config = MiniMindConfig(
        hidden_size=2,
        use_moe=True,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=2,
        router_aux_loss_coef=0.2,
    )
    moe = MOEFeedForward(config).half().train()
    with torch.no_grad():
        moe.gate.weight.copy_(torch.tensor([[1.0, 0.0], [-1.0, 0.0]]))
    inputs = torch.ones(1, 65536, 2, dtype=torch.float16)
    attention_mask = torch.ones(1, 65536, dtype=torch.float16)
    reference_scores = F.softmax(moe.gate(inputs[:, :1]), dim=-1).float()
    expected = reference_scores[..., 0].squeeze() * 2 * config.router_aux_loss_coef

    moe(inputs, attention_mask=attention_mask)
    assert torch.isfinite(moe.aux_loss)
    torch.testing.assert_close(moe.aux_loss, expected)
    moe.aux_loss.backward()
    assert torch.isfinite(moe.gate.weight.grad).all()


@pytest.mark.parametrize("top_k", [1, 2])
def test_all_valid_mask_preserves_existing_top_k_loss_scale(top_k):
    moe = make_model(top_k).model.layers[0].mlp
    inputs = torch.randn(2, 3, 16)
    scores = F.softmax(moe.gate(inputs.view(-1, 16)), dim=-1)
    selected = torch.topk(scores, k=top_k, dim=-1, sorted=False).indices
    load = F.one_hot(selected, moe.config.num_experts).float().mean(0)
    expected = (load * scores.mean(0)).sum() * moe.config.num_experts * moe.config.router_aux_loss_coef

    moe(inputs)
    torch.testing.assert_close(moe.aux_loss, expected, atol=0, rtol=0)
    moe(inputs, attention_mask=torch.ones(2, 3, dtype=torch.bool))
    torch.testing.assert_close(moe.aux_loss, expected)


def test_dense_model_keeps_zero_auxiliary_loss():
    model = make_model(use_moe=False)
    output = model(torch.tensor([[0, 5, 7]]), attention_mask=torch.tensor([[0, 1, 1]]))
    assert torch.isfinite(output.logits).all()
    assert output.aux_loss.item() == 0


def test_evaluation_keeps_zero_auxiliary_loss():
    model = make_model().eval()
    output = model(torch.tensor([[0, 5, 7]]), attention_mask=torch.tensor([[0, 1, 1]]))
    assert torch.isfinite(output.logits).all()
    assert output.aux_loss.item() == 0
