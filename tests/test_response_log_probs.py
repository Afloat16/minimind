import copy
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.rollout_engine import TorchRolloutEngine, gather_response_logps


def full_sequence_logps(logits, input_ids, positions):
    return logits[:, :-1].log_softmax(-1).gather(
        2, input_ids[:, 1:].unsqueeze(-1)
    ).squeeze(-1).gather(1, positions)


class TestResponseLogProbabilities(unittest.TestCase):
    def test_values_and_gradients_for_ragged_positions(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for contiguous in (False, True):
                with self.subTest(dtype=dtype, contiguous=contiguous):
                    torch.manual_seed(42)
                    scores = torch.randn(3, 11, 17, dtype=dtype)
                    if not contiguous:
                        scores = scores.transpose(0, 1).contiguous().transpose(0, 1)
                    scores.requires_grad_()
                    ids = torch.randint(17, (3, 11))
                    positions = torch.tensor([[2, 3, 4, 5], [5, 6, 7, 8], [0, 1, 2, 9]])
                    expected = full_sequence_logps(scores, ids, positions)
                    actual = gather_response_logps(scores, ids, positions)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    direction = torch.randn_like(actual)
                    expected_grad = torch.autograd.grad(expected, scores, direction)[0]
                    actual_grad = torch.autograd.grad(actual, scores, direction)[0]
                    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)

    def test_matches_direct_normalized_probability_formula(self):
        torch.manual_seed(19)
        scores = (torch.randn(2, 7, 13, dtype=torch.float64) + 1000).requires_grad_()
        ids = torch.randint(13, (2, 7))
        positions = torch.tensor([[1, 2, 3], [3, 3, 5]])
        expected = torch.stack([
            torch.stack([
                scores[row, position, ids[row, position + 1]] - torch.logsumexp(scores[row, position], 0)
                for position in positions[row]
            ])
            for row in range(2)
        ])
        actual = gather_response_logps(scores, ids, positions)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        actual_grad = torch.autograd.grad(actual.sum(), scores)[0]
        expected_grad = torch.autograd.grad(expected.sum(), scores)[0]
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-12, atol=1e-12)

    def test_empty_response_and_batch(self):
        for batch, count in ((2, 0), (0, 3)):
            with self.subTest(batch=batch, count=count):
                scores = torch.randn(batch, 5, 7, requires_grad=True)
                ids = torch.zeros(batch, 5, dtype=torch.long)
                positions = torch.zeros(batch, count, dtype=torch.long)
                result = gather_response_logps(scores, ids, positions)
                self.assertEqual(result.shape, (batch, count))
                result.sum().backward()
                self.assertEqual(torch.count_nonzero(scores.grad), 0)

    def test_response_length_boundary_and_full_response(self):
        for count in (4, 5, 8):
            for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                with self.subTest(count=count, dtype=dtype):
                    torch.manual_seed(8)
                    scores = torch.randn(2, 9, 13, dtype=dtype, requires_grad=True)
                    ids = torch.randint(13, (2, 9))
                    positions = torch.arange(count).expand(2, -1)
                    expected = full_sequence_logps(scores, ids, positions)
                    actual = gather_response_logps(scores, ids, positions)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    direction = torch.randn_like(actual)
                    torch.testing.assert_close(
                        torch.autograd.grad(actual, scores, direction)[0],
                        torch.autograd.grad(expected, scores, direction)[0],
                        rtol=0, atol=0,
                    )

    def test_native_model_and_cpu_autocast(self):
        for autocast, count in ((False, 2), (True, 2), (False, 3), (True, 3)):
            with self.subTest(autocast=autocast, count=count):
                torch.manual_seed(91)
                model = MiniMindForCausalLM(tiny_config())
                reference_model = copy.deepcopy(model)
                ids = torch.tensor([[1, 3, 7, 2, 9, 4], [1, 8, 2, 5, 4, 6]])
                mask = torch.tensor([[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
                positions = torch.tensor([[2, 3, 4], [1, 2, 3]])[:, :count]
                with torch.autocast('cpu', dtype=torch.bfloat16, enabled=autocast):
                    expected = full_sequence_logps(reference_model(ids, attention_mask=mask).logits, ids, positions)
                    actual = gather_response_logps(model(ids, attention_mask=mask).logits, ids, positions)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    expected_loss = expected.square().mean()
                    actual_loss = actual.square().mean()
                expected_loss.backward()
                actual_loss.backward()
                for name, parameter in model.named_parameters():
                    torch.testing.assert_close(parameter.grad, reference_model.get_parameter(name).grad)


def tiny_config():
    return MiniMindConfig(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=64, vocab_size=6400, max_position_embeddings=128,
    )


class TestNativeRLSteps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(Path(__file__).resolve().parents[1] / 'model')

    def run_step(self, mode, implementation, initial_model, initial_critic):
        from trainer import train_grpo, train_ppo

        module = train_grpo if mode == 'grpo' else train_ppo
        model = copy.deepcopy(initial_model)
        critic = copy.deepcopy(initial_critic)
        reference = copy.deepcopy(initial_model).eval().requires_grad_(False)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
        critic_optimizer = torch.optim.SGD(critic.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1)
        critic_scheduler = torch.optim.lr_scheduler.LambdaLR(critic_optimizer, lambda _: 1)
        args = SimpleNamespace(
            device='cpu', max_seq_len=64, max_gen_len=4, num_generations=2,
            debug_mode=False, debug_log_ratio=False, loss_type='grpo', epsilon=0.2,
            epsilon_high=0.28, beta=0.02, accumulation_steps=1, grad_clip=1.0,
            log_interval=100, save_interval=100, epochs=1, mini_batch_size=1,
            ppo_update_iters=1, gamma=0.99, lam=0.95, early_stop_kl=1e6,
            clip_epsilon=0.2, kl_coef=0.02, cliprange_value=0.2, vf_coef=0.5,
        )
        replacements = dict(
            args=args, tokenizer=self.tokenizer, lm_config=model.config,
            autocast_ctx=nullcontext(), is_main_process=lambda: False,
            Logger=lambda _: None,
            calculate_rewards=lambda prompts, responses, reward_model: torch.arange(len(responses), dtype=torch.float32),
            gather_response_logps=implementation,
        )
        if mode == 'grpo':
            replacements.update(model=model, optimizer=optimizer, scheduler=scheduler)
        else:
            replacements.update(actor_model=model, critic_model=critic,
                                actor_optimizer=optimizer, critic_optimizer=critic_optimizer)
        rollout = TorchRolloutEngine(model, self.tokenizer, device='cpu')
        loader = [{'prompt': ['Hello', 'What is two plus two?']}]
        with patch.dict(module.__dict__, replacements):
            torch.manual_seed(823)
            if mode == 'grpo':
                module.grpo_train_epoch(0, loader, 1, rollout, reference, None)
            else:
                module.ppo_train_epoch(0, loader, 1, rollout, reference, scheduler, critic_scheduler, None)
        return model, critic

    def test_actual_ppo_and_grpo_optimizer_steps_match(self):
        from trainer.train_ppo import CriticModel

        torch.manual_seed(59)
        initial_model = MiniMindForCausalLM(tiny_config())
        initial_critic = CriticModel(tiny_config())
        for mode in ('grpo', 'ppo'):
            with self.subTest(mode=mode):
                expected = self.run_step(mode, full_sequence_logps, initial_model, initial_critic)
                actual = self.run_step(mode, gather_response_logps, initial_model, initial_critic)
                for actual_model, expected_model in zip(actual, expected):
                    for name, parameter in actual_model.named_parameters():
                        torch.testing.assert_close(parameter, expected_model.get_parameter(name), rtol=0, atol=0)
                self.assertTrue(any(
                    not torch.equal(parameter, initial_model.get_parameter(name))
                    for name, parameter in actual[0].named_parameters()
                ))


if __name__ == '__main__':
    unittest.main()
