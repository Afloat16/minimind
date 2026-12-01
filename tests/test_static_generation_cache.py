import unittest
from unittest.mock import patch

import torch

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


def make_model(moe=False, dtype=torch.float32):
    torch.manual_seed(12)
    return MiniMindForCausalLM(MiniMindConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, vocab_size=64, max_position_embeddings=64,
        use_moe=moe, num_experts=3, num_experts_per_tok=2,
    )).to(dtype).eval()


class StaticGenerationCacheTests(unittest.TestCase):
    def test_cache_storage_is_reused_across_decoding_steps(self):
        model = make_model()
        forward = model.forward
        seen = []

        def observe(*args, **kwargs):
            result = forward(*args, **kwargs)
            seen.append([(past[0].untyped_storage().data_ptr(),
                          past[1].untyped_storage().data_ptr(), past[0].shape[1])
                         for past in result.past_key_values])
            return result

        with patch.object(model, "forward", side_effect=observe):
            result = model.generate(torch.tensor([[1, 3, 5], [1, 4, 6]]),
                                    do_sample=False, eos_token_id=None, max_new_tokens=6,
                                    cache_implementation="static", return_kv=True)
        self.assertEqual([step[0][2] for step in seen], [3, 4, 5, 6, 7, 8])
        for layer in range(2):
            self.assertEqual(len({step[layer][0] for step in seen}), 1)
            self.assertEqual(len({step[layer][1] for step in seen}), 1)
        # Return the populated legacy cache, without retaining or serializing unused capacity.
        for key, value in result["past_kv"]:
            self.assertEqual(key.shape, (2, 8, 2, 8))
            for tensor in (key, value):
                self.assertEqual(tensor.untyped_storage().nbytes(), tensor.numel() * tensor.element_size())

    def test_greedy_tokens_and_final_cache_match_dynamic(self):
        for moe in (False, True):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for padded in (False, True):
                    with self.subTest(moe=moe, dtype=dtype, padded=padded):
                        model = make_model(moe, dtype)
                        inputs = torch.tensor([[0, 1, 4, 8], [1, 3, 7, 9]])
                        mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]]) if padded else None
                        results = [model.generate(
                            inputs, attention_mask=mask, do_sample=False, max_new_tokens=5,
                            eos_token_id=None, cache_implementation=mode, return_kv=True,
                        ) for mode in ("dynamic", "static")]
                        torch.testing.assert_close(results[0]["generated_ids"], results[1]["generated_ids"], rtol=0, atol=0)
                        for left, right in zip(results[0]["past_kv"], results[1]["past_kv"]):
                            for expected, actual in zip(left, right):
                                torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    def test_legacy_prefix_continuation_does_not_mutate_supplied_cache(self):
        model = make_model()
        prefix = model.generate(torch.tensor([[1, 4, 8], [1, 7, 9]]),
                                do_sample=False, eos_token_id=None, max_new_tokens=3, return_kv=True)
        previous = [[tensor.clone() for tensor in layer] for layer in prefix["past_kv"]]
        outputs = [model.generate(
            prefix["generated_ids"], past_key_values=prefix["past_kv"], max_new_tokens=4,
            do_sample=False, eos_token_id=None, cache_implementation=mode, return_kv=True,
        ) for mode in ("dynamic", "static")]
        torch.testing.assert_close(outputs[0]["generated_ids"], outputs[1]["generated_ids"], rtol=0, atol=0)
        for expected, actual in zip(previous, prefix["past_kv"]):
            for left, right in zip(expected, actual):
                torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_sampled_generation_early_eos_and_disabled_cache(self):
        model = make_model()
        inputs = torch.tensor([[1, 4, 8]])
        outputs = []
        for mode in (None, "dynamic", "static"):
            torch.manual_seed(25)
            outputs.append(model.generate(inputs, max_new_tokens=5, eos_token_id=None,
                                          cache_implementation=mode, top_k=20))
        for output in outputs[1:]:
            torch.testing.assert_close(output, outputs[0], rtol=0, atol=0)
        repeated = [model.generate(
            inputs, do_sample=False, eos_token_id=None, max_new_tokens=3,
            num_return_sequences=2, cache_implementation=mode,
        ) for mode in ("dynamic", "static")]
        torch.testing.assert_close(repeated[0], repeated[1], rtol=0, atol=0)
        first = model.generate(inputs, max_new_tokens=1, do_sample=False, eos_token_id=None)[0, -1].item()
        stopped = model.generate(inputs, max_new_tokens=20, do_sample=False, eos_token_id=first,
                                 cache_implementation="static", return_kv=True)
        self.assertEqual(stopped["generated_ids"].shape[1], 4)
        self.assertEqual(stopped["past_kv"][0][0].shape[1], 3)
        for count in (0, 3):
            dynamic = model.generate(inputs, do_sample=False, max_new_tokens=count, eos_token_id=None, use_cache=False)
            static = model.generate(inputs, do_sample=False, max_new_tokens=count, eos_token_id=None,
                                    use_cache=False, cache_implementation="static")
            torch.testing.assert_close(dynamic, static, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
