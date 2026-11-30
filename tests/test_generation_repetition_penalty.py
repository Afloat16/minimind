from unittest.mock import patch

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


class RecordingModel(MiniMindForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        self.raw_logits = []

    def forward(self, *args, **kwargs):
        output = super().forward(*args, **kwargs)
        self.raw_logits.append(output.logits[:, -1].clone())
        return output


def make_model(dtype=torch.float32):
    torch.manual_seed(45)
    model = RecordingModel(MiniMindConfig(
        hidden_size=32, num_hidden_layers=2, vocab_size=40,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
    )).eval().to(dtype)
    with torch.no_grad():
        model.lm_head.weight[0].zero_()
    return model


@pytest.mark.parametrize("dtype,index_dtype,penalty,sample", [
    (torch.float32, torch.int64, 1.1, True),
    (torch.float32, torch.int32, 1.1, True),
    (torch.bfloat16, torch.int64, 2.0, True),
    (torch.bfloat16, torch.int32, 0.7, True),
    (torch.float32, torch.int64, 1.0, True),
    (torch.float32, torch.int64, 1.1, False),
    (torch.bfloat16, torch.int32, 1.1, False),
])
def test_native_generation_applies_each_history_token_once(dtype, index_dtype, penalty, sample):
    model = make_model(dtype)
    inputs = torch.tensor([[0, 4, 4, 7, 7, 4], [3, 3, 8, 0, 3, 8]], dtype=index_dtype)
    choices = []
    operation = torch.multinomial if sample else torch.argmax

    def record(scores, *args, **kwargs):
        choices.append(scores.clone())
        return operation(scores, *args, **kwargs)

    with patch("torch.multinomial" if sample else "torch.argmax", side_effect=record):
        result = model.generate(inputs, max_new_tokens=6, eos_token_id=None, do_sample=sample,
                                temperature=0.85, top_k=0, top_p=1.0, repetition_penalty=penalty)

    for step, (raw, actual) in enumerate(zip(model.raw_logits, choices)):
        expected = raw / 0.85 if sample else raw.clone()
        # A scalar reference deliberately visits distinct token IDs. Repeated
        # occurrences must not multiply the penalty again.
        for row in range(inputs.shape[0]):
            for token in set(result[row, :inputs.shape[1] + step].tolist()):
                score = expected[row, token]
                expected[row, token] = score / penalty if score > 0 else score * penalty
        if sample:
            expected = torch.softmax(expected, dim=-1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(choices) == 6


@pytest.mark.parametrize("use_cache,num_return_sequences", [(False, 1), (True, 3)])
def test_masked_multi_return_matches_independent_sequences(use_cache, num_return_sequences):
    model = make_model()
    inputs = torch.tensor([[0, 0, 5, 5, 9, 5], [3, 4, 4, 8, 3, 8]])
    mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
    options = dict(max_new_tokens=5, eos_token_id=None, do_sample=False,
                   repetition_penalty=1.3, use_cache=use_cache)
    batched = model.generate(inputs, attention_mask=mask,
                             num_return_sequences=num_return_sequences, **options)
    individual = torch.cat([model.generate(inputs[row:row + 1], attention_mask=mask[row:row + 1],
                                           **options) for row in range(inputs.shape[0])])
    torch.testing.assert_close(batched, individual.repeat(num_return_sequences, 1), rtol=0, atol=0)


def test_repetition_penalty_does_not_sort_each_sample_per_token():
    class CountSorts(TorchDispatchMode):
        def __init__(self):
            self.calls = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten._unique2.default:
                self.calls += 1
            return func(*args, **(kwargs or {}))

    model = make_model()
    inputs = torch.arange(24).remainder(12).repeat(8, 1)
    counter = CountSorts()
    with counter:
        result = model.generate(inputs, max_new_tokens=8, do_sample=False,
                                eos_token_id=None, repetition_penalty=1.1)
    assert result.shape == (8, 32)
    assert counter.calls <= 8, "Generation must not sort every sample's full history at every token"
