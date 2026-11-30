import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM, precompute_freqs_cis


def make_model(yarn=False):
    torch.manual_seed(42)
    config = MiniMindConfig(hidden_size=32, num_hidden_layers=2, intermediate_size=64,
                           num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
                           max_position_embeddings=4096 if yarn else 128,
                           inference_rope_scaling=yarn)
    return MiniMindForCausalLM(config).eval()


@pytest.mark.parametrize('yarn', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_checkpoint_roundtrip_initializes_nonpersistent_rope(tmp_path, yarn, dtype):
    original = make_model(yarn)
    original.save_pretrained(tmp_path)
    loaded = MiniMindForCausalLM.from_pretrained(tmp_path, dtype=dtype, local_files_only=True).eval()
    cosine, sine = precompute_freqs_cis(dim=loaded.config.head_dim,
                                      end=loaded.config.max_position_embeddings,
                                      rope_base=loaded.config.rope_theta,
                                      rope_scaling=loaded.config.rope_scaling)
    torch.testing.assert_close(loaded.model.freqs_cos, cosine.to(loaded.model.freqs_cos), rtol=0, atol=0)
    torch.testing.assert_close(loaded.model.freqs_sin, sine.to(loaded.model.freqs_sin), rtol=0, atol=0)
    assert not any('freqs_' in key for key in loaded.state_dict())

    reference = original.to(dtype=dtype)
    # Non-persistent buffers follow the loading library's buffer dtype policy.
    reference.model.freqs_cos = cosine.to(loaded.model.freqs_cos)
    reference.model.freqs_sin = sine.to(loaded.model.freqs_sin)
    tokens = torch.arange(24).reshape(2, 12)
    with torch.inference_mode():
        expected = reference(tokens).logits
        actual = loaded(tokens).logits
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize('with_labels', [False, True])
def test_dense_forward_can_be_compiled_as_one_full_graph(with_labels):
    model = make_model()
    reference = copy.deepcopy(model)
    tokens = torch.arange(24).reshape(2, 12)
    labels = tokens if with_labels else None
    compiled = torch.compile(model, backend='eager', fullgraph=True)
    expected = reference(tokens, labels=labels)
    actual = compiled(tokens, labels=labels)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
    if with_labels:
        torch.testing.assert_close(actual.loss, expected.loss, rtol=0, atol=0)
        actual.loss.backward()
        expected.loss.backward()
        for parameter, expected_parameter in zip(model.parameters(), reference.parameters()):
            torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=0, atol=0)
