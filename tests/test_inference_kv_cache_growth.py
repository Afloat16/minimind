import copy
import io
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


def make_model(dtype=torch.float32):
    torch.manual_seed(1729)
    config = MiniMindConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                           num_key_value_heads=2, intermediate_size=64, vocab_size=64,
                           max_position_embeddings=128, flash_attn=False)
    return MiniMindForCausalLM(config).to(dtype=dtype).eval()


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_native_decode_reuses_capacity_and_matches_full_forward(dtype):
    model = make_model(dtype)
    prompt = torch.arange(8).reshape(2, 4) % 64
    caches, logits = [], []
    cache_hook = model.model.layers[0].self_attn.register_forward_hook(lambda module, args, output: caches.append(output[1]))
    logit_hook = model.lm_head.register_forward_hook(lambda module, args, output: logits.append(output.clone()))
    tokens = model.generate(prompt, max_new_tokens=13, do_sample=False, eos_token_id=None)
    cache_hook.remove()
    logit_hook.remove()
    storage = {key.untyped_storage().data_ptr() for key, value in caches}
    with torch.inference_mode():
        for index, end in enumerate(range(4, 17)):
            assert caches[index][0].shape[1] == end
            expected = model(tokens[:, :end]).logits[:, -1]
            torch.testing.assert_close(logits[index][:, -1], expected,
                                       rtol=1e-4 if dtype == torch.float32 else 1e-2,
                                       atol=1e-5 if dtype == torch.float32 else 2e-3)
    assert len(storage) <= 3, f'Copied the full cache into {len(storage)} separate allocations'
    assert caches[0][0].shape[1] == 4
    assert max(key.untyped_storage().nbytes() for key, value in caches) <= caches[-1][0].numel() * caches[-1][0].element_size()


def test_reusing_an_older_prefix_does_not_overwrite_another_continuation():
    model = make_model()
    prefix = torch.tensor([[3, 4, 5, 6]])
    with torch.inference_mode():
        root = model(prefix, use_cache=True).past_key_values
        first = model(torch.tensor([[7]]), past_key_values=root, use_cache=True).past_key_values
        first = model(torch.tensor([[8]]), past_key_values=first, use_cache=True).past_key_values
        snapshots = [(key.clone(), value.clone()) for key, value in first]
        second = model(torch.tensor([[11]]), past_key_values=root, use_cache=True)
        expected = model(torch.cat([prefix, torch.tensor([[11]])], dim=1))
        torch.testing.assert_close(second.logits[:, -1], expected.logits[:, -1], rtol=1e-4, atol=1e-5)
        for actual, saved in zip(first, snapshots):
            torch.testing.assert_close(actual[0], saved[0], rtol=0, atol=0)
            torch.testing.assert_close(actual[1], saved[1], rtol=0, atol=0)
        continued = model(torch.tensor([[9]]), past_key_values=first, use_cache=True)
        expected = model(torch.cat([prefix, torch.tensor([[7, 8, 9]])], dim=1))
        torch.testing.assert_close(continued.logits[:, -1], expected.logits[:, -1], rtol=1e-4, atol=1e-5)


def test_native_generation_matches_uncached_generation():
    model = make_model()
    prompt = torch.tensor([[3, 4, 5], [6, 7, 8]])
    for do_sample in (False, True):
        torch.manual_seed(91)
        cached = model.generate(prompt, max_new_tokens=25, do_sample=do_sample, eos_token_id=None)
        torch.manual_seed(91)
        uncached = model.generate(prompt, max_new_tokens=25, do_sample=do_sample, eos_token_id=None, use_cache=False)
        torch.testing.assert_close(cached, uncached, rtol=0, atol=0)


def test_training_after_inference_keeps_gradients_and_cached_prefix():
    model = make_model()
    reference = copy.deepcopy(model)
    prefix, token = torch.tensor([[3, 4, 5, 6]]), torch.tensor([[7]])
    with torch.inference_mode():
        cache = model(prefix, use_cache=True).past_key_values
    # A plain detached two-tensor cache is the original training API contract.
    plain_cache = [(key.clone(), value.clone()) for key, value in cache]
    snapshots = [(key.clone(), value.clone()) for key, value in cache]
    model(token, past_key_values=cache, use_cache=True).logits.square().sum().backward()
    reference(token, past_key_values=plain_cache, use_cache=True).logits.square().sum().backward()
    for parameter, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, expected.grad, rtol=0, atol=0)
    for actual, saved in zip(cache, snapshots):
        torch.testing.assert_close(actual[0], saved[0], rtol=0, atol=0)
        torch.testing.assert_close(actual[1], saved[1], rtol=0, atol=0)


def test_cache_serialization_preserves_the_two_tensor_format():
    model = make_model()
    cache = model.generate(torch.tensor([[3, 4, 5, 6]]), max_new_tokens=7, do_sample=False,
                           eos_token_id=None, return_kv=True)['past_kv']
    stream = io.BytesIO()
    torch.save(cache, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=True)
    assert all(type(layer) is tuple and len(layer) == 2 for layer in restored)
    for actual, expected in zip(restored, cache):
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)


def test_returned_prefix_is_independent_of_later_generations_and_mutation():
    model = make_model()
    prompt = torch.tensor([[3, 4, 5, 6]])
    first = model.generate(prompt, max_new_tokens=7, do_sample=False, eos_token_id=None, return_kv=True)
    original = [(key.clone(), value.clone()) for key, value in first['past_kv']]
    second = model.generate(first['generated_ids'], past_key_values=first['past_kv'], max_new_tokens=9,
                            do_sample=False, eos_token_id=None, return_kv=True)
    saved_second = [(key.clone(), value.clone()) for key, value in second['past_kv']]
    for actual, expected in zip(first['past_kv'], original):
        for value, snapshot in zip(actual, expected):
            torch.testing.assert_close(value, snapshot, rtol=0, atol=0)
    with torch.inference_mode():
        for layer in first['past_kv']:
            for value in layer:
                value.zero_()
    for actual, expected in zip(second['past_kv'], saved_second):
        for value, snapshot in zip(actual, expected):
            torch.testing.assert_close(value, snapshot, rtol=0, atol=0)


def test_early_eos_returns_compact_cache():
    model = make_model()
    prompt = torch.tensor([[3, 4, 5, 6]])
    torch.manual_seed(91)
    complete = model.generate(prompt, max_new_tokens=25, top_k=0, top_p=1, eos_token_id=None)
    completion = complete[0, prompt.shape[1]:].tolist()
    stop = next(index for index in range(3, 15) if completion[index] not in completion[:index])
    torch.manual_seed(91)
    result = model.generate(prompt, max_new_tokens=25, top_k=0, top_p=1, eos_token_id=completion[stop], return_kv=True)
    torch.testing.assert_close(result['generated_ids'], complete[:, :prompt.shape[1] + stop + 1], rtol=0, atol=0)
    for layer in result['past_kv']:
        for tensor in layer:
            assert tensor.is_contiguous()
            assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()


def test_grad_enabled_forward_keeps_cache_autograd_graph():
    model = make_model().train()
    reference = copy.deepcopy(model)
    tokens = torch.tensor([[3, 4, 5, 6, 7]])
    prefix = model(tokens[:, :4], use_cache=True).past_key_values
    model(tokens[:, 4:], past_key_values=prefix, use_cache=True).logits.square().sum().backward()
    reference(tokens).logits[:, -1:].square().sum().backward()
    assert all(key.requires_grad and value.requires_grad for key, value in prefix)
    for parameter, expected in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, expected.grad, rtol=1e-4, atol=1e-5)
