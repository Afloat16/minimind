import copy
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.rollout_engine import TorchRolloutEngine, compute_per_token_logps
from trainer import train_grpo


class OtherPolicy(torch.nn.Module):
    """Use the existing generic-policy path as the full-forward scoring reference."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def generate(self, *args, **kwargs):
        return self.model.generate(*args, **kwargs)


class RolloutTokenLogprobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tokenizer = AutoTokenizer.from_pretrained(
            Path(__file__).resolve().parents[1] / 'model', local_files_only=True,
        )

    def make_model(self, use_moe=False, dropout=0.0):
        torch.manual_seed(31)
        config = MiniMindConfig(
            hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, intermediate_size=64, max_position_embeddings=512,
            vocab_size=len(self.tokenizer), use_moe=use_moe, dropout=dropout,
        )
        return MiniMindForCausalLM(config).eval()

    def prompts(self):
        texts = [
            self.tokenizer.apply_chat_template(
                [{'role': 'user', 'content': question}], tokenize=False,
                add_generation_prompt=True, open_thinking=False,
            )
            for question in ['计算 12 加 23。', '请解释为什么天空呈现蓝色。']
        ]
        return self.tokenizer(texts, return_tensors='pt', padding=True, padding_side='left')

    def test_rollout_reuses_generation_forward_passes(self):
        model = self.make_model()
        prompts = self.prompts()
        calls = []
        original_forward = model.forward

        def record_forward(input_ids, *args, **kwargs):
            calls.append(input_ids.shape[1])
            return original_forward(input_ids, *args, **kwargs)

        with patch.object(model, 'forward', record_forward):
            result = TorchRolloutEngine(model, self.tokenizer, device='cpu').rollout(
                prompts['input_ids'], prompts['attention_mask'], num_generations=2,
                max_new_tokens=6, temperature=0.8,
            )
        generated = result.completion_ids.shape[1]
        self.assertEqual(len(calls), generated)
        self.assertEqual(calls, [prompts['input_ids'].shape[1]] + [1] * (generated - 1))
        self.assertFalse(result.output_ids.is_inference())
        self.assertFalse(result.per_token_logps.is_inference())
        self.assertFalse(result.per_token_logps.requires_grad)

    def test_generate_records_raw_policy_probabilities_without_changing_tokens(self):
        prompts = self.prompts()
        for use_moe in (False, True):
            for use_cache in (False, True):
                for do_sample in (False, True):
                    with self.subTest(use_moe=use_moe, use_cache=use_cache, do_sample=do_sample):
                        model = self.make_model(use_moe=use_moe)
                        kwargs = dict(
                            input_ids=prompts['input_ids'], attention_mask=prompts['attention_mask'],
                            max_new_tokens=5, temperature=0.6, top_k=20, top_p=0.7,
                            repetition_penalty=1.3, eos_token_id=None,
                            use_cache=use_cache, do_sample=do_sample,
                        )
                        torch.manual_seed(72)
                        plain = model.generate(**kwargs)
                        torch.manual_seed(72)
                        collected = model.generate(**kwargs, return_logprobs=True)
                        torch.testing.assert_close(collected['generated_ids'], plain, rtol=0, atol=0)
                        ids = collected['generated_ids'].clone()
                        mask = torch.cat([prompts['attention_mask'], torch.ones(ids.size(0), 5, dtype=torch.long)], dim=1)
                        with torch.no_grad():
                            expected = compute_per_token_logps(model, ids, 5, mask)
                        torch.testing.assert_close(collected['per_token_logps'], expected, rtol=1e-5, atol=2e-6)

    def test_eos_and_zero_generation_keep_token_alignment(self):
        model = self.make_model()
        prompts = self.prompts()
        greedy = model.generate(input_ids=prompts['input_ids'], attention_mask=prompts['attention_mask'],
                                max_new_tokens=1, do_sample=False, eos_token_id=None)
        eos = greedy[0, -1].item()
        result = model.generate(input_ids=prompts['input_ids'], attention_mask=prompts['attention_mask'],
                                max_new_tokens=4, do_sample=False, eos_token_id=eos,
                                return_logprobs=True, return_kv=True)
        self.assertEqual(result['generated_ids'][0, prompts['input_ids'].size(1):].tolist(),
                         [eos] * result['per_token_logps'].size(1))
        ids = result['generated_ids'].clone()
        new_length = result['per_token_logps'].size(1)
        mask = torch.cat([prompts['attention_mask'], torch.ones(ids.size(0), new_length, dtype=torch.long)], dim=1)
        with torch.no_grad():
            expected = compute_per_token_logps(model, ids, new_length, mask)
        torch.testing.assert_close(result['per_token_logps'], expected, rtol=1e-5, atol=2e-6)
        self.assertEqual(result['past_kv'][0][0].shape[1], ids.shape[1] - 1)
        empty = model.generate(input_ids=prompts['input_ids'], max_new_tokens=0, return_logprobs=True)
        self.assertEqual(empty['per_token_logps'].shape, (2, 0))
        torch.testing.assert_close(empty['generated_ids'], prompts['input_ids'])

    def test_rollout_bfloat16_logprobs_match_full_pass(self):
        model = self.make_model()
        prompts = self.prompts()
        engine = TorchRolloutEngine(model, self.tokenizer, device='cpu',
                                    autocast_ctx=torch.autocast('cpu', dtype=torch.bfloat16))
        result = engine.rollout(prompts['input_ids'], prompts['attention_mask'], 2, 6)
        mask = torch.cat([prompts['attention_mask'].repeat_interleave(2, dim=0),
                          torch.ones(4, result.completion_ids.size(1), dtype=torch.long)], dim=1)
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16):
            expected = compute_per_token_logps(model, result.output_ids, result.completion_ids.size(1), mask)
        # One bfloat16 ULP near the policy log probabilities (about -8).
        torch.testing.assert_close(result.per_token_logps, expected, rtol=0, atol=0.0625)

    def test_training_dropout_keeps_the_existing_scoring_pass(self):
        model = self.make_model(dropout=0.2).train()
        prompts = self.prompts()
        results = []
        for policy in (model, OtherPolicy(model)):
            torch.manual_seed(72)
            with patch.object(model, 'forward', wraps=model.forward) as forward:
                result = TorchRolloutEngine(policy, self.tokenizer, device='cpu').rollout(
                    prompts['input_ids'], prompts['attention_mask'], 2, 6,
                )
            self.assertEqual(forward.call_count, result.completion_ids.size(1) + 1)
            results.append(result)
        torch.testing.assert_close(results[0].output_ids, results[1].output_ids, rtol=0, atol=0)
        torch.testing.assert_close(results[0].per_token_logps, results[1].per_token_logps, rtol=0, atol=0)

    def test_native_grpo_losses_gradients_and_updates_match_full_scoring(self):
        prompts = self.prompts()
        texts = self.tokenizer.batch_decode(prompts['input_ids'], skip_special_tokens=False)
        reward_model = SimpleNamespace(get_score=lambda messages, answer: sum(map(ord, answer)) % 23 / 23)
        for use_moe in (False, True):
            for loss_type in ('grpo', 'cispo'):
                with self.subTest(use_moe=use_moe, loss_type=loss_type):
                    initial = self.make_model(use_moe=use_moe).train()
                    states, gradients, metrics = [], [], []
                    for use_full_scoring in (True, False):
                        model = copy.deepcopy(initial)
                        reference = copy.deepcopy(initial).eval()
                        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
                        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
                        args = SimpleNamespace(
                            device='cpu', epochs=1, num_generations=2, max_seq_len=128,
                            max_gen_len=6, debug_mode=False, loss_type=loss_type,
                            epsilon=0.2, epsilon_high=5.0, beta=0.1, accumulation_steps=1,
                            grad_clip=1.0, log_interval=1, save_interval=100,
                        )
                        captured = {}
                        def capture_gradients(*_):
                            captured.update({name: p.grad.clone() for name, p in model.named_parameters()
                                             if p.grad is not None})
                        handle = optimizer.register_step_pre_hook(capture_gradients)
                        policy = OtherPolicy(model) if use_full_scoring else model
                        engine = TorchRolloutEngine(policy, self.tokenizer, device='cpu')
                        logs = []
                        torch.manual_seed(72)
                        with patch.multiple(
                            train_grpo, create=True, model=model, tokenizer=self.tokenizer,
                            optimizer=optimizer, scheduler=scheduler, args=args, lm_config=model.config,
                            autocast_ctx=nullcontext(), Logger=lambda _: None, is_main_process=lambda: True,
                        ):
                            train_grpo.grpo_train_epoch(0, [{'prompt': texts}], 2, engine, reference,
                                                       reward_model, wandb=SimpleNamespace(log=logs.append))
                        handle.remove()
                        states.append({name: p.detach().clone() for name, p in model.named_parameters()})
                        gradients.append(captured)
                        metrics.append(logs)
                    self.assertTrue(gradients[0])
                    self.assertGreater(metrics[0][0]['advantages_std'], 0)
                    self.assertAlmostEqual(metrics[1][0]['policy_loss'], metrics[0][0]['policy_loss'], places=5)
                    self.assertTrue(any(not torch.equal(states[1][name], p) for name, p in initial.named_parameters()))
                    for name in states[0]:
                        torch.testing.assert_close(states[1][name], states[0][name], rtol=1e-4, atol=1e-7)
                        torch.testing.assert_close(gradients[1][name], gradients[0][name], rtol=2e-4, atol=2e-7)


if __name__ == '__main__':
    unittest.main()

