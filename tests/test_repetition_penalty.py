import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import RepetitionPenaltyLogitsProcessor

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


class RepetitionPenaltyTests(unittest.TestCase):
    def test_batched_generation_matches_transformers_processor(self):
        torch.manual_seed(42)
        model = MiniMindForCausalLM(MiniMindConfig(
            hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
            num_key_value_heads=2, vocab_size=64, intermediate_size=64,
            max_position_embeddings=64, tie_word_embeddings=False,
        )).eval()
        prompts = torch.tensor([[3, 4, 3, 5], [6, 7, 6, 8], [9, 9, 9, 9]])
        for penalty in (0.7, 1.0, 1.2):
            with torch.inference_mode():
                expected = prompts.clone()
                processor = RepetitionPenaltyLogitsProcessor(penalty)
                for _ in range(4):
                    logits = model(expected).logits[:, -1]
                    token = processor(expected, logits).argmax(dim=-1, keepdim=True)
                    expected = torch.cat((expected, token), dim=-1)
                for use_cache in (False, True):
                    with self.subTest(penalty=penalty, use_cache=use_cache):
                        actual = model.generate(
                            prompts, max_new_tokens=4, do_sample=False,
                            repetition_penalty=penalty, use_cache=use_cache,
                            eos_token_id=None,
                        )
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_penalty_applies_once_per_seen_token_in_each_sequence(self):
        model = MiniMindForCausalLM(MiniMindConfig(
            hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, vocab_size=4, intermediate_size=32,
            max_position_embeddings=16,
        )).eval()
        prompts = torch.tensor([[1, 1, 1], [1, 1, 1], [2, 2, 2]])
        scores = torch.tensor([[-8., -4., -3., -5.], [0., 5., 4., 1.], [0., 1., 8., 3.]])
        output = SimpleNamespace(logits=scores[:, None, :], past_key_values=None)
        with patch.object(model, "forward", return_value=output):
            actual = model.generate(
                prompts, max_new_tokens=1, do_sample=False,
                repetition_penalty=2.0, eos_token_id=None,
            )
        torch.testing.assert_close(actual[:, -1], torch.tensor([2, 2, 2]))


if __name__ == "__main__":
    unittest.main()
