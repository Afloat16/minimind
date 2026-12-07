from unittest.mock import patch

import pytest
import torch

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from transformers.modeling_outputs import MoeCausalLMOutputWithPast


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("do_sample", [False, True])
@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize("penalty", [0.75, 1.0, 1.2])
def test_batched_repetition_penalty(dtype, do_sample, use_cache, penalty):
    torch.manual_seed(123)
    model = (
        MiniMindForCausalLM(
            MiniMindConfig(
                hidden_size=32,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                intermediate_size=64,
                vocab_size=32,
                max_position_embeddings=32,
                flash_attn=False,
            )
        )
        .to(dtype=dtype)
        .eval()
    )
    # Include left padding, duplicate tokens and different histories per row.
    input_ids = torch.tensor([[0, 0, 3, 3, 5], [0, 7, 8, 7, 9]])
    attention_mask = input_ids.ne(0).long()
    history = input_ids.repeat(2, 1)
    raw_logits = None
    steps = 0
    forward = model.forward
    multinomial = torch.multinomial
    argmax = torch.argmax

    def capture_logits(*args, **kwargs):
        nonlocal raw_logits
        outputs = forward(*args, **kwargs)
        raw_logits = outputs.logits[:, -1].clone()
        return outputs

    def choose_token(scores, *args, **kwargs):
        nonlocal history, steps
        # Reference: penalize each distinct token once, independently per row.
        expected = raw_logits.clone()
        if penalty != 1.0:
            for row, tokens in enumerate(history.tolist()):
                for token in set(tokens):
                    value = expected[row, token]
                    expected[row, token] = (
                        value / penalty if value > 0 else value * penalty
                    )
        if do_sample:
            expected = expected.softmax(dim=-1)
        torch.testing.assert_close(scores, expected, rtol=0, atol=0)

        select = multinomial if do_sample else argmax
        rng_before = torch.get_rng_state()
        expected_token = select(expected, *args, **kwargs)
        expected_rng = torch.get_rng_state()
        torch.set_rng_state(rng_before)
        next_token = select(scores, *args, **kwargs)
        assert torch.equal(next_token, expected_token)
        assert torch.equal(torch.get_rng_state(), expected_rng)
        history = torch.cat([history, next_token], dim=-1)
        steps += 1
        return next_token

    selector = "torch.multinomial" if do_sample else "torch.argmax"
    with (
        patch.object(model, "forward", side_effect=capture_logits),
        patch(selector, side_effect=choose_token),
        patch("torch.unique", wraps=torch.unique) as unique,
    ):
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=4,
            eos_token_id=None,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=penalty,
            num_return_sequences=2,
            do_sample=do_sample,
            use_cache=use_cache,
        )
    assert steps == 4
    assert torch.equal(generated, history)
    # Repetition penalties should not sort/unique each sequence on every step.
    unique.assert_not_called()


def test_repeated_indices_preserve_signed_scores_in_deterministic_mode():
    model = MiniMindForCausalLM(
        MiniMindConfig(
            hidden_size=16,
            num_hidden_layers=1,
            vocab_size=8,
            max_position_embeddings=16,
        )
    ).eval()
    logits = torch.tensor(
        [
            [4.0, 2.0, -2.0, 1.0, -0.0, 0.0, -1.0, 3.0],
            [2.0, 1.0, -1.0, -2.0, 0.0, -0.0, 4.0, 6.0],
        ]
    )
    expected = torch.tensor(
        [
            [4.0, 1.0, -4.0, 1.0, -0.0, 0.0, -1.0, 3.0],
            [1.0, 1.0, -1.0, -2.0, 0.0, -0.0, 4.0, 3.0],
        ]
    )
    input_ids = torch.tensor([[1, 1, 2, 4], [7, 7, 5, 0]])
    argmax = torch.argmax

    def check_scores(scores, *args, **kwargs):
        torch.testing.assert_close(scores, expected, rtol=0, atol=0)
        assert torch.equal(torch.signbit(scores), torch.signbit(expected))
        return argmax(scores, *args, **kwargs)

    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with (
            patch.object(
                model,
                "forward",
                return_value=MoeCausalLMOutputWithPast(logits=logits[:, None, :]),
            ),
            patch("torch.argmax", side_effect=check_scores),
        ):
            generated = model.generate(
                input_ids, max_new_tokens=1, do_sample=False, repetition_penalty=2.0
            )
        assert torch.equal(generated[:, -1], torch.tensor([0, 6]))
    finally:
        torch.use_deterministic_algorithms(deterministic)
