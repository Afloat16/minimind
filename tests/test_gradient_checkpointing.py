import copy
import unittest

import torch

from model.model_lora import apply_lora
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


class GradientCheckpointingTests(unittest.TestCase):
    def make_model(self, **kwargs):
        return MiniMindForCausalLM(MiniMindConfig(
            hidden_size=32, num_hidden_layers=3, vocab_size=64,
            num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=128, **kwargs
        ))

    def assert_same_training_step(self, normal, checkpointed, ids, mask=None):
        checkpointed.gradient_checkpointing_enable()
        outputs = []
        for model in (normal, checkpointed):
            model.train()
            with torch.random.fork_rng():
                torch.manual_seed(17)
                output = model(ids, attention_mask=mask, labels=ids)
                (output.loss + output.aux_loss).backward()
            outputs.append(output)
        torch.testing.assert_close(outputs[0].logits, outputs[1].logits)
        torch.testing.assert_close(outputs[0].loss, outputs[1].loss)
        torch.testing.assert_close(outputs[0].aux_loss, outputs[1].aux_loss)
        for (name, expected), (_, actual) in zip(normal.named_parameters(), checkpointed.named_parameters()):
            with self.subTest(parameter=name):
                self.assertEqual(expected.grad is None, actual.grad is None)
                if expected.grad is not None:
                    torch.testing.assert_close(actual.grad, expected.grad)

    def test_dense_and_moe_gradients_with_dropout_and_padding(self):
        with torch.random.fork_rng():
            torch.manual_seed(11)
            ids = torch.randint(0, 64, (2, 24))
            mask = torch.ones_like(ids)
            mask[0, :3] = 0
            for moe in (False, True):
                with self.subTest(moe=moe):
                    model = self.make_model(use_moe=moe, num_experts_per_tok=2, dropout=0.1)
                    self.assert_same_training_step(model, copy.deepcopy(model), ids, mask)

    def test_lora_with_frozen_base_weights(self):
        with torch.random.fork_rng():
            torch.manual_seed(23)
            normal = self.make_model()
            checkpointed = copy.deepcopy(normal)
            # Install adapters independently; their forward closures are model-local.
            for model in (normal, checkpointed):
                model.requires_grad_(False)
                apply_lora(model, rank=4)
            checkpointed.load_state_dict(normal.state_dict())
            ids = torch.randint(0, 64, (2, 24))
            self.assert_same_training_step(normal, checkpointed, ids)
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                for name, p in checkpointed.named_parameters() if '.lora.' in name))

    def test_eval_cache_and_disable(self):
        with torch.random.fork_rng():
            torch.manual_seed(31)
            model = self.make_model().eval()
            ids = torch.randint(0, 64, (2, 8))
            expected = model(ids, use_cache=True)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            actual = model(ids, use_cache=True)
            torch.testing.assert_close(actual.logits, expected.logits)
            self.assertEqual(actual.past_key_values[0][0].shape[1], ids.shape[1])
            model.train()
            self.assertTrue(all(cache is None for cache in model(ids, use_cache=True).past_key_values))
            model.gradient_checkpointing_disable()
            self.assertFalse(model.model.gradient_checkpointing)
            self.assertIsNotNone(model(ids, use_cache=True).past_key_values[0])

    def test_rejects_reentrant_checkpointing(self):
        model = self.make_model(use_moe=True)
        with self.assertRaisesRegex(ValueError, "use_reentrant=False"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        self.assertFalse(model.model.gradient_checkpointing)

    def test_retains_fewer_activation_bytes(self):
        with torch.random.fork_rng():
            torch.manual_seed(47)
            model = self.make_model().train()
            ids = torch.randint(0, 64, (2, 64))
            parameter_storages = {p.untyped_storage().data_ptr() for p in model.parameters()}

            def retained_bytes():
                storages = {}

                def pack(tensor):
                    storage = tensor.untyped_storage()
                    pointer = storage.data_ptr()
                    if pointer not in parameter_storages:
                        storages[pointer] = storage
                    return tensor

                with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
                    output = model(ids, labels=ids)
                total = sum(storage.nbytes() for storage in storages.values())
                (output.loss + output.aux_loss).backward()
                model.zero_grad(set_to_none=True)
                return total

            normal_bytes = retained_bytes()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            checkpointed_bytes = retained_bytes()
            self.assertLess(checkpointed_bytes, normal_bytes // 2)


if __name__ == "__main__":
    unittest.main()
