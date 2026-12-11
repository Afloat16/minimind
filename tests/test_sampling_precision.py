import unittest

import torch

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


class SamplingPrecisionTests(unittest.TestCase):
    def test_half_model_can_sample_at_a_low_positive_temperature(self):
        torch.manual_seed(0)
        model = MiniMindForCausalLM(MiniMindConfig(
            hidden_size=64, num_hidden_layers=1, vocab_size=64,
            num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=32,
        )).eval().half()
        prompt = torch.tensor([[1, 4, 8]])

        for use_cache in (False, True):
            with self.subTest(use_cache=use_cache):
                options = dict(max_new_tokens=4, eos_token_id=None, use_cache=use_cache,
                               top_k=0, top_p=1.0)
                expected = model.generate(prompt, do_sample=False, **options)
                actual = model.generate(prompt, temperature=1e-6, **options)
                torch.testing.assert_close(actual, expected)


if __name__ == '__main__':
    unittest.main()
