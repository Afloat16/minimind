import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

from trainer import train_ppo


class RolloutReached(Exception):
    pass


class CaptureRollout:
    def rollout(self, **kwargs):
        self.inputs = kwargs
        raise RolloutReached


class PromptTailTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(Path(__file__).resolve().parents[1] / "model")

    def capture(self, prompts, limit):
        rollout = CaptureRollout()
        args = SimpleNamespace(device="cpu", max_seq_len=limit, max_gen_len=4)
        with patch.multiple(train_ppo, args=args, tokenizer=self.tokenizer,
                            actor_model=torch.nn.Linear(1, 1), critic_model=torch.nn.Linear(1, 1), create=True):
            with self.assertRaises(RolloutReached):
                train_ppo.ppo_train_epoch(0, [{"prompt": prompts}], 1, rollout, None, None, None, None)
        return rollout.inputs

    def test_long_prompt_retains_latest_question_and_generation_header(self):
        question = "The secret code is 926. What is the code?"
        prompt = self.tokenizer.apply_chat_template([
            {"role": "system", "content": "Previous context. " * 100},
            {"role": "user", "content": question},
        ], tokenize=False, add_generation_prompt=True)
        full = self.tokenizer(prompt, return_tensors="pt")
        self.assertGreater(full.input_ids.size(1), 48)
        captured = self.capture([prompt], 48)
        torch.testing.assert_close(captured["prompt_ids"], full.input_ids[:, -48:])
        self.assertIn(question, self.tokenizer.decode(captured["prompt_ids"][0]))
        self.assertEqual(self.tokenizer.truncation_side, "right")

    def test_mixed_lengths_keep_token_masks_aligned(self):
        prompts = ["A long history. " * 80 + "LATEST QUESTION", "short prompt"]
        full = self.tokenizer(prompts, return_tensors="pt", padding=True, padding_side="left")
        captured = self.capture(prompts, 24)
        torch.testing.assert_close(captured["prompt_ids"], full.input_ids[:, -24:])
        torch.testing.assert_close(captured["attention_mask"], full.attention_mask[:, -24:])
        short_ids = self.tokenizer(prompts[1], return_tensors="pt").input_ids[0]
        torch.testing.assert_close(captured["prompt_ids"][1][captured["attention_mask"][1].bool()], short_ids)


if __name__ == "__main__":
    unittest.main()
