import unittest
from unittest.mock import patch

import torch

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


class GenerationCacheExpansionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(5)
        config = MiniMindConfig(
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=64,
            intermediate_size=32,
            max_position_embeddings=32,
            flash_attn=False,
            dropout=0.0,
        )
        cls.model = MiniMindForCausalLM(config).eval()
        cls.input_ids = torch.tensor([[0, 1, 5, 6, 7], [1, 8, 9, 10, 11]])
        cls.attention_mask = cls.input_ids.ne(0)

    def test_reused_cache_matches_full_prompt_generation(self):
        for use_cache in (False, True):
            for copies in (1, 3):
                with self.subTest(use_cache=use_cache, copies=copies):
                    with torch.inference_mode():
                        cache = self.model(
                            self.input_ids[:, :3],
                            attention_mask=self.attention_mask[:, :3],
                            use_cache=True,
                        ).past_key_values
                    original = [tuple(t.clone() for t in layer) for layer in cache]
                    options = {
                        "attention_mask": self.attention_mask,
                        "num_return_sequences": copies,
                        "max_new_tokens": 3,
                        "do_sample": False,
                        "eos_token_id": None,
                        "use_cache": use_cache,
                        "return_kv": True,
                    }
                    expected = self.model.generate(self.input_ids, **options)
                    with patch.object(
                        self.model, "forward", wraps=self.model.forward
                    ) as forward:
                        actual = self.model.generate(
                            self.input_ids, past_key_values=cache, **options
                        )
                    torch.testing.assert_close(
                        actual["generated_ids"],
                        expected["generated_ids"],
                        rtol=0,
                        atol=0,
                    )
                    self.assertEqual(
                        tuple(forward.call_args_list[0].args[0].shape), (2 * copies, 2)
                    )
                    for layer, saved in zip(cache, original):
                        for tensor, snapshot in zip(layer, saved):
                            torch.testing.assert_close(tensor, snapshot, rtol=0, atol=0)
                    if use_cache:
                        for layer in actual["past_kv"]:
                            self.assertEqual(layer[0].shape[:2], (2 * copies, 7))

    def test_already_expanded_cache(self):
        copies = 3
        with torch.inference_mode():
            cache = self.model(
                self.input_ids[:, :3],
                attention_mask=self.attention_mask[:, :3],
                use_cache=True,
            ).past_key_values
        cache = [tuple(t.repeat(copies, 1, 1, 1) for t in layer) for layer in cache]
        options = {
            "attention_mask": self.attention_mask,
            "num_return_sequences": copies,
            "max_new_tokens": 3,
            "do_sample": False,
            "eos_token_id": None,
        }
        expected = self.model.generate(self.input_ids, **options)
        actual = self.model.generate(self.input_ids, past_key_values=cache, **options)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
