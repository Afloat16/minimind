import copy
import unittest

import torch

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


def make_model(use_moe=False, dropout=0.0):
    torch.manual_seed(23)
    return MiniMindForCausalLM(MiniMindConfig(
        hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, intermediate_size=64, vocab_size=64,
        max_position_embeddings=64, flash_attn=False, dropout=dropout,
        use_moe=use_moe, num_experts=3, num_experts_per_tok=2,
        moe_intermediate_size=48, router_aux_loss_coef=0.05,
    ))


class GradientCheckpointingTest(unittest.TestCase):
    def test_dense_and_moe_losses_and_gradients_match(self):
        for use_moe in (False, True):
            for reentrant in (False, True):
                with self.subTest(moe=use_moe, reentrant=reentrant):
                    plain = make_model(use_moe=use_moe, dropout=0.1).train()
                    checked = copy.deepcopy(plain)
                    checked.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={'use_reentrant': reentrant})
                    ids = torch.tensor([[3, 4, 5, 6], [7, 8, 9, 10]])
                    losses = []
                    for model in (plain, checked):
                        torch.manual_seed(91)
                        outputs = model(ids, labels=ids)
                        loss = outputs.loss + outputs.aux_loss
                        loss.backward()
                        losses.append(loss.detach())
                    torch.testing.assert_close(losses[0], losses[1])
                    for (name, expected), (_, actual) in zip(plain.named_parameters(), checked.named_parameters()):
                        self.assertIsNotNone(expected.grad, name)
                        self.assertIsNotNone(actual.grad, name)
                        torch.testing.assert_close(actual.grad, expected.grad, msg=lambda text: f'{name}: {text}')

    def test_nonreentrant_checkpointing_with_frozen_embeddings(self):
        model = make_model().train()
        model.model.embed_tokens.weight.requires_grad_(False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        ids = torch.tensor([[3, 4, 5, 6]])
        outputs = model(ids, labels=ids, use_cache=True)
        self.assertTrue(all(past is None for past in outputs.past_key_values))
        outputs.loss.backward()
        self.assertTrue(model.model.layers[0].self_attn.q_proj.weight.grad.isfinite().all())
        self.assertGreater(model.model.layers[0].self_attn.q_proj.weight.grad.abs().sum().item(), 0)
        model.eval()
        self.assertTrue(all(past is not None for past in model(ids, use_cache=True).past_key_values))
        model.gradient_checkpointing_disable()
        self.assertFalse(model.is_gradient_checkpointing)

    def test_checkpointing_preserves_cached_prefix_gradients(self):
        for reentrant in (False, True):
            with self.subTest(reentrant=reentrant):
                plain = make_model().train()
                checked = copy.deepcopy(plain)
                for model in (plain, checked):
                    prefix = model(torch.tensor([[3, 4]]), use_cache=True).past_key_values
                    if model is checked:
                        model.gradient_checkpointing_enable(
                            gradient_checkpointing_kwargs={'use_reentrant': reentrant})
                    ids = torch.tensor([[5, 6, 7]])
                    model(ids, labels=ids, past_key_values=prefix).loss.backward()
                for (name, expected), (_, actual) in zip(plain.named_parameters(), checked.named_parameters()):
                    torch.testing.assert_close(actual.grad, expected.grad, msg=lambda text: f'{name}: {text}')

    def test_checkpointing_reduces_retained_activation_storage(self):
        plain = make_model().train()
        checked = copy.deepcopy(plain)
        checked.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        ids = torch.randint(0, 64, (2, 48))
        retained = []
        for model in (plain, checked):
            parameter_storage = {p.untyped_storage().data_ptr() for p in model.parameters()}
            saved_storage = {}

            def pack(tensor):
                storage = tensor.untyped_storage()
                if storage.data_ptr() not in parameter_storage:
                    saved_storage[storage.data_ptr()] = storage.nbytes()
                return tensor

            with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
                outputs = model(ids, labels=ids)
            retained.append(sum(saved_storage.values()))
            outputs.loss.backward()
        self.assertLess(retained[1], retained[0] / 2)


if __name__ == '__main__':
    unittest.main()
