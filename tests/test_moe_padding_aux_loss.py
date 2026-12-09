import unittest

import torch
import torch.nn.functional as F

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


class MoEPaddingAuxLossTest(unittest.TestCase):
    def make_model(self, top_k=2):
        torch.manual_seed(42)
        config = MiniMindConfig(
            hidden_size=32, num_hidden_layers=2, use_moe=True, vocab_size=64,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            intermediate_size=48, moe_intermediate_size=48, num_experts=4,
            num_experts_per_tok=top_k, max_position_embeddings=64,
            router_aux_loss_coef=0.1, flash_attn=False,
        )
        return MiniMindForCausalLM(config).train()

    def run_backward(self, model, ids, mask=None, labels=None, past_key_values=None):
        model.zero_grad(set_to_none=True)
        output = model(ids, attention_mask=mask, labels=labels, past_key_values=past_key_values)
        loss = output.aux_loss if labels is None else output.loss + output.aux_loss
        loss.backward()
        gradients = [layer.mlp.gate.weight.grad.clone() for layer in model.model.layers]
        return output, gradients

    def assert_router_gradients_close(self, expected, actual):
        for left, right in zip(expected, actual):
            torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)

    def test_public_training_loss_and_gradients_ignore_right_padding(self):
        ids = torch.tensor([[3, 4, 5, 6], [7, 8, 9, 10]])
        mask = torch.ones_like(ids)
        for top_k in (1, 2):
            with self.subTest(top_k=top_k):
                model = self.make_model(top_k)
                original, gradients = self.run_backward(model, ids, mask, labels=ids)
                padded_ids = F.pad(ids, (0, 8))
                padded_mask = F.pad(mask, (0, 8))
                padded_labels = padded_ids.masked_fill(padded_mask == 0, -100)
                padded, padded_gradients = self.run_backward(model, padded_ids, padded_mask, padded_labels)
                torch.testing.assert_close(padded.logits[:, :ids.size(1)], original.logits)
                torch.testing.assert_close(padded.loss, original.loss)
                torch.testing.assert_close(padded.aux_loss, original.aux_loss)
                self.assert_router_gradients_close(gradients, padded_gradients)

    def test_public_forward_auxiliary_loss_ignores_left_padding(self):
        ids = torch.tensor([[3, 4, 5, 6], [7, 8, 9, 10]])
        mask = torch.ones_like(ids)
        for top_k in (1, 2):
            with self.subTest(top_k=top_k):
                model = self.make_model(top_k)
                original, gradients = self.run_backward(model, ids, mask)
                padded, padded_gradients = self.run_backward(model, F.pad(ids, (5, 0)), F.pad(mask, (5, 0)))
                torch.testing.assert_close(padded.logits[:, 5:], original.logits)
                torch.testing.assert_close(padded.aux_loss, original.aux_loss)
                self.assert_router_gradients_close(gradients, padded_gradients)

    def test_masked_router_loss_matches_valid_token_reference(self):
        ids = torch.tensor([[3, 4, 0, 0], [7, 8, 9, 10]])
        mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
        for top_k in (1, 2):
            with self.subTest(top_k=top_k):
                model = self.make_model(top_k)
                captured = [[] for _ in model.model.layers]
                hooks = [
                    layer.mlp.gate.register_forward_hook(
                        lambda module, inputs, output, bucket=bucket: bucket.append(output.detach().double())
                    )
                    for layer, bucket in zip(model.model.layers, captured)
                ]
                try:
                    output = model(ids, attention_mask=mask)
                finally:
                    for hook in hooks:
                        hook.remove()
                expected = torch.tensor(0.0, dtype=torch.float64)
                for bucket in captured:
                    # The top-1 straight-through branch calls the gate again; the first call
                    # supplies the probabilities used by the auxiliary objective.
                    probabilities = bucket[0].softmax(dim=-1)[mask.reshape(-1).bool()]
                    selected = probabilities.topk(top_k, dim=-1).indices
                    counts = torch.zeros(model.config.num_experts, dtype=torch.float64)
                    for row in selected:
                        for expert in row:
                            counts[expert] += 1
                    load = counts / len(probabilities)
                    expected += (load * probabilities.mean(dim=0)).sum() * model.config.num_experts * model.config.router_aux_loss_coef
                torch.testing.assert_close(output.aux_loss.double(), expected)

    def test_fully_masked_rows_do_not_change_other_rows(self):
        ids = torch.tensor([[3, 4, 5, 6]])
        mask = torch.ones_like(ids)
        model = self.make_model()
        original, gradients = self.run_backward(model, ids, mask)
        batched, batched_gradients = self.run_backward(
            model, torch.cat([ids, torch.zeros_like(ids)]), torch.cat([mask, torch.zeros_like(mask)])
        )
        torch.testing.assert_close(batched.aux_loss, original.aux_loss)
        self.assert_router_gradients_close(gradients, batched_gradients)

    def test_fully_masked_batch_has_zero_loss_and_router_gradient(self):
        for top_k in (1, 2):
            with self.subTest(top_k=top_k):
                model = self.make_model(top_k)
                output, gradients = self.run_backward(model, torch.zeros((2, 4), dtype=torch.long), torch.zeros((2, 4)))
                self.assertTrue(torch.isfinite(output.aux_loss))
                self.assertEqual(output.aux_loss.item(), 0.0)
                for gradient in gradients:
                    self.assertTrue(torch.isfinite(gradient).all())
                    self.assertEqual(torch.count_nonzero(gradient).item(), 0)

    def test_cached_forward_uses_mask_for_current_tokens(self):
        model = self.make_model()
        prefix = torch.tensor([[3, 4, 5]])
        with torch.no_grad():
            cache = model(prefix, use_cache=True).past_key_values
        suffix = torch.tensor([[6, 7]])
        mask = torch.ones((1, prefix.size(1) + suffix.size(1)), dtype=torch.long)
        original, gradients = self.run_backward(model, suffix, mask, past_key_values=cache)
        padded, padded_gradients = self.run_backward(
            model, F.pad(suffix, (0, 3)), F.pad(mask, (0, 3)), past_key_values=cache
        )
        torch.testing.assert_close(padded.logits[:, :suffix.size(1)], original.logits)
        torch.testing.assert_close(padded.aux_loss, original.aux_loss)
        self.assert_router_gradients_close(gradients, padded_gradients)

    def test_all_ones_mask_preserves_unmasked_objective(self):
        ids = torch.tensor([[3, 4, 5, 6], [7, 8, 9, 10]])
        for top_k in (1, 2):
            with self.subTest(top_k=top_k):
                model = self.make_model(top_k)
                original, gradients = self.run_backward(model, ids)
                masked, masked_gradients = self.run_backward(model, ids, torch.ones_like(ids))
                torch.testing.assert_close(masked.logits, original.logits)
                torch.testing.assert_close(masked.aux_loss, original.aux_loss)
                self.assert_router_gradients_close(gradients, masked_gradients)

    def test_evaluation_keeps_zero_auxiliary_loss(self):
        model = self.make_model().eval()
        ids = torch.tensor([[3, 4, 5, 6]])
        with torch.no_grad():
            original = model(ids)
            padded = model(F.pad(ids, (0, 4)), attention_mask=F.pad(torch.ones_like(ids), (0, 4)))
        self.assertEqual(original.aux_loss.item(), 0.0)
        self.assertEqual(padded.aux_loss.item(), 0.0)
        torch.testing.assert_close(padded.logits[:, :ids.size(1)], original.logits)

    def test_cpu_bfloat16_training_preserves_masked_loss_and_gradients(self):
        ids = torch.tensor([[3, 4, 5, 6], [7, 8, 9, 10]])
        for top_k in (1, 2):
            with self.subTest(top_k=top_k):
                model = self.make_model(top_k)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    original, gradients = self.run_backward(model, ids, labels=ids)
                    masked, masked_gradients = self.run_backward(model, ids, torch.ones_like(ids), labels=ids)
                    padded_ids = F.pad(ids, (0, 8))
                    padded_mask = F.pad(torch.ones_like(ids), (0, 8))
                    padded, padded_gradients = self.run_backward(
                        model, padded_ids, padded_mask, padded_ids.masked_fill(padded_mask == 0, -100)
                    )
                # The unmasked branch rounds its mean probabilities to bfloat16.
                torch.testing.assert_close(masked.aux_loss, original.aux_loss, atol=0, rtol=0.005)
                torch.testing.assert_close(padded.aux_loss, masked.aux_loss)
                torch.testing.assert_close(padded.loss, original.loss)
                for group in (gradients, masked_gradients, padded_gradients):
                    for gradient in group:
                        self.assertTrue(torch.isfinite(gradient).all())
                self.assert_router_gradients_close(gradients, masked_gradients)
                self.assert_router_gradients_close(masked_gradients, padded_gradients)


if __name__ == "__main__":
    unittest.main()
