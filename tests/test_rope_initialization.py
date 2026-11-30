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


def test_load_state_dict_and_forward_preserve_user_replaced_buffers():
    model = make_model()
    cosine = model.model.freqs_cos.clone() * 0.5
    sine = model.model.freqs_sin.clone() * 0.5
    expected_cosine, expected_sine = cosine.clone(), sine.clone()
    model.model.freqs_cos, model.model.freqs_sin = cosine, sine
    model.load_state_dict(make_model().state_dict())
    model.init_weights()
    tokens = torch.arange(24).reshape(2, 12)
    with torch.inference_mode():
        model(tokens)
    assert model.model.freqs_cos is cosine
    assert model.model.freqs_sin is sine
    torch.testing.assert_close(cosine, expected_cosine, rtol=0, atol=0)
    torch.testing.assert_close(sine, expected_sine, rtol=0, atol=0)


class PersistentCosineMiniMind(MiniMindForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        self.model._non_persistent_buffers_set.discard('freqs_cos')


def test_loading_one_persistent_buffer_preserves_its_checkpoint_value(tmp_path):
    model = PersistentCosineMiniMind(make_model().config).eval()
    model.model.freqs_cos.mul_(0.5)
    model.save_pretrained(tmp_path)
    loaded = PersistentCosineMiniMind.from_pretrained(tmp_path, local_files_only=True).eval()
    torch.testing.assert_close(loaded.model.freqs_cos, model.model.freqs_cos, rtol=0, atol=0)
    torch.testing.assert_close(loaded.model.freqs_sin, model.model.freqs_sin, rtol=0, atol=0)
    tokens = torch.arange(24).reshape(2, 12)
    with torch.inference_mode():
        torch.testing.assert_close(loaded(tokens).logits, model(tokens).logits, rtol=0, atol=0)
