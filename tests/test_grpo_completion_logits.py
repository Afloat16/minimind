import copy
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from transformers import BatchEncoding

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer import train_grpo as trainer
from trainer.rollout_engine import RolloutResult


def make_model(use_moe=False):
    return MiniMindForCausalLM(MiniMindConfig(
        hidden_size=32, num_hidden_layers=1, vocab_size=32,
        num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=48, max_position_embeddings=32,
        use_moe=use_moe, num_experts=2, num_experts_per_tok=2,
    ))


def make_rollout(prompts, completions):
    width = max(map(len, prompts)) + max(1, max(map(len, completions)))
    completion_width = max(1, max(map(len, completions)))
    pad = lambda rows, size: torch.tensor([row + [0] * (size - len(row)) for row in rows])
    return RolloutResult(
        output_ids=pad([p + c for p, c in zip(prompts, completions)], width),
        completion_ids=pad(completions, completion_width),
        per_token_logps=torch.full((len(prompts), completion_width), -3.5),
        completions=['response'] * len(prompts),
        prompt_lens=torch.tensor(list(map(len, prompts))),
        completion_mask=pad([[1] * len(c) for c in completions], completion_width),
    )


def full_sequence_loss(policy, reference, rollout, rewards, loss_type):
    """Independent full-projection reference, using each row's completion positions."""
    ids = rollout.output_ids
    positions = rollout.prompt_lens[:, None] + torch.arange(rollout.completion_ids.size(1))[None, :]
    attention = ids.ne(0).long()
    attention.scatter_(1, positions, rollout.completion_mask)
    policy_output = policy(ids, attention_mask=attention)
    rows = torch.arange(ids.size(0))[:, None]
    targets = ids[rows, positions]
    logps = policy_output.logits.log_softmax(-1)[rows, positions - 1, targets]
    with torch.no_grad():
        ref_logps = reference(ids, attention_mask=attention).logits.log_softmax(-1)[rows, positions - 1, targets]
    groups = rewards.reshape(-1, 2)
    advantages = ((groups - groups.mean(1, keepdim=True)) / (groups.std(1, keepdim=True, unbiased=False) + 1e-4)).flatten()
    delta = ref_logps - logps
    kl = delta.exp() - delta - 1
    ratio = (logps - rollout.per_token_logps).exp()
    if loss_type == 'cispo':
        gain = ratio.clamp(max=1.1).detach() * advantages[:, None] * logps
    else:
        gain = torch.minimum(ratio * advantages[:, None], ratio.clamp(0.8, 1.2) * advantages[:, None])
    valid = rollout.completion_mask.bool().clone()
    for row in range(valid.size(0)):
        endings = ((rollout.completion_ids[row] == 2) & valid[row]).nonzero().flatten()
        if endings.numel():
            valid[row, endings[0] + 1:] = False
    loss = (((-gain + 0.1 * kl) * valid).sum(1) / valid.sum(1).clamp_min(1)).mean()
    return loss + policy_output.aux_loss


class CompletionLogitsTests(unittest.TestCase):
    def check_update(self, rollout, loss_type, use_moe):
        torch.manual_seed(17)
        policy = make_model(use_moe).train()
        expected = copy.deepcopy(policy)
        reference = make_model().eval().requires_grad_(False)
        rewards = torch.tensor([1.0, 3.0, -1.0, 0.5])
        expected_loss = full_sequence_loss(expected, reference, rollout, rewards, loss_type)
        expected_loss.backward()

        projected = []
        def observe_head(module, inputs):
            projected.append(inputs[0].shape[1])
        policy.lm_head.register_forward_pre_hook(observe_head)
        reference.lm_head.register_forward_pre_hook(observe_head)
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
        gradients = {}
        def capture_gradients(opt, args, kwargs):
            gradients.update({name: p.grad.detach().clone() for name, p in policy.named_parameters() if p.grad is not None})
        optimizer.register_step_pre_hook(capture_gradients)
        settings = SimpleNamespace(
            device='cpu', max_seq_len=0, max_gen_len=3, num_generations=2,
            debug_mode=False, loss_type=loss_type, epsilon=0.2, epsilon_high=1.1,
            beta=0.1, accumulation_steps=1, grad_clip=0, log_interval=1,
            save_interval=100, epochs=1,
        )
        tokenizer = Mock(pad_token_id=0, eos_token_id=2)
        tokenizer.return_value = BatchEncoding({'input_ids': torch.tensor([[4, 5], [6, 7]]),
                                                'attention_mask': torch.ones(2, 2, dtype=torch.long)})
        metrics = Mock()
        engine = Mock()
        engine.rollout.return_value = rollout
        with patch.multiple(trainer, create=True, args=settings, model=policy, lm_config=policy.config,
                            tokenizer=tokenizer, optimizer=optimizer, scheduler=Mock(),
                            autocast_ctx=nullcontext(), calculate_rewards=Mock(return_value=rewards),
                            Logger=Mock(), is_main_process=lambda: True):
            # A non-final step avoids filesystem checkpoints while exercising the real update loop.
            trainer.grpo_train_epoch(0, [{'prompt': ['first', 'second']}], 2,
                                     engine, reference, None, wandb=metrics)
        self.assertAlmostEqual(metrics.log.call_args.args[0]['policy_loss'], expected_loss.item(), places=6)
        for name, param in expected.named_parameters():
            if param.grad is not None:
                self.assertIn(name, gradients)
                torch.testing.assert_close(gradients[name], param.grad, rtol=2e-5, atol=2e-6,
                                           msg=lambda message: name + '\n' + message)
                torch.testing.assert_close(dict(policy.named_parameters())[name], param.detach() - 0.01 * param.grad,
                                           rtol=2e-5, atol=2e-6)
        self.assertTrue(all(p.grad is None for p in reference.parameters()))
        expected_width = rollout.output_ids.size(1) - int(rollout.prompt_lens.min()) + 1
        self.assertEqual(projected, [expected_width, expected_width])

    def test_native_and_variable_prompt_updates(self):
        layouts = {
            'native_left_padding': make_rollout(
                [[0, 0, 4, 5], [0, 0, 4, 5], [3, 6, 7, 8], [3, 6, 7, 8]],
                [[7, 2, 0], [8, 9, 2], [10, 11, 12], [2, 0, 0]]),
            'sglang_right_padding': make_rollout(
                [[4, 5], [4, 5], [3, 6, 7, 8, 9], [3, 6, 7, 8, 9]],
                [[7, 2], [], [10, 11, 12], [8]]),
            'one_token_prompt': make_rollout([[4], [4], [6, 7, 8], [6, 7, 8]],
                                            [[9, 2], [7], [], [2]]),
            'empty_completions': make_rollout([[4, 5], [4, 5], [6, 7, 8], [6, 7, 8]],
                                             [[], [], [], []]),
        }
        for layout, rollout in layouts.items():
            for loss_type in ('grpo', 'cispo'):
                for use_moe in (False, True):
                    with self.subTest(layout=layout, loss_type=loss_type, use_moe=use_moe):
                        self.check_update(rollout, loss_type, use_moe)


if __name__ == '__main__':
    unittest.main()
