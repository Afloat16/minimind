import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


class SamplingPrecisionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)
        self.model = MiniMindForCausalLM(MiniMindConfig(
            hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, intermediate_size=64, vocab_size=64,
            max_position_embeddings=64, flash_attn=False,
        )).eval()

    def test_half_model_can_sample_at_low_temperature(self):
        model = self.model.half()
        prompt = torch.tensor([[3, 4, 5]])
        with torch.no_grad():
            self.assertTrue(model(prompt).logits.isfinite().all())
        expected = model.generate(prompt, max_new_tokens=2, do_sample=False,
                                  eos_token_id=None)
        for top_p in (1.0, 0.9):
            with self.subTest(top_p=top_p):
                actual = model.generate(prompt, max_new_tokens=2,
                                        temperature=1e-6, top_k=8,
                                        top_p=top_p, eos_token_id=None)
                torch.testing.assert_close(actual, expected)

    def test_sampling_matches_high_precision_probabilities(self):
        prompt = torch.tensor([[0, 1]])
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                logits = torch.tensor([[[0.25, -0.5, 0.75, 1.0]]], dtype=dtype)
                outputs = SimpleNamespace(logits=logits, past_key_values=None)
                expected = torch.softmax(logits[:, -1].double() / 0.7, dim=-1)
                with patch.object(self.model, 'forward', return_value=outputs), \
                     patch('torch.multinomial', wraps=torch.multinomial) as sample:
                    self.model.generate(prompt, max_new_tokens=1, temperature=0.7,
                                        top_k=0, top_p=1.0, eos_token_id=None)
                actual = sample.call_args.args[0]
                torch.testing.assert_close(actual.double(), expected, rtol=1e-6, atol=1e-8)

    def test_greedy_generation_does_not_sample(self):
        outputs = SimpleNamespace(
            logits=torch.tensor([[[0.0, 40000.0, 60000.0]]], dtype=torch.float16),
            past_key_values=None,
        )
        with patch.object(self.model, 'forward', return_value=outputs), \
             patch('torch.multinomial') as sample:
            result = self.model.generate(torch.tensor([[0]]), max_new_tokens=1,
                                         do_sample=False, temperature=0,
                                         eos_token_id=None)
        self.assertEqual(result.tolist(), [[0, 2]])
        sample.assert_not_called()


if __name__ == '__main__':
    unittest.main()
