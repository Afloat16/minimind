import unittest
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoTokenizer

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM, MOEFeedForward
from trainer.rollout_engine import TorchRolloutEngine


class MoEInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tokenizer = AutoTokenizer.from_pretrained(Path(__file__).resolve().parents[1] / 'model')

    def make_model(self, **kwargs):
        torch.manual_seed(37)
        return MiniMindForCausalLM(MiniMindConfig(
            hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            vocab_size=6400, max_position_embeddings=128, use_moe=True, **kwargs,
        ))

    def test_native_rollout_evaluates_each_router_once_per_forward(self):
        model = self.make_model().train()
        counts = [0] * len(model.model.layers)
        handles = []
        for index, layer in enumerate(model.model.layers):
            def count(_module, _inputs, _output, index=index):
                counts[index] += 1
            handles.append(layer.mlp.gate.register_forward_hook(count))
        inputs = self.tokenizer(['请简短介绍一下北京。'], return_tensors='pt')
        engine = TorchRolloutEngine(model, self.tokenizer, device='cpu')
        torch.manual_seed(102)
        result = engine.rollout(inputs.input_ids, inputs.attention_mask, 2, 6)
        for handle in handles:
            handle.remove()
        # The native engine scores once after the cached generation forwards.
        self.assertEqual(counts, [result.completion_ids.size(1) + 1] * len(counts))
        self.assertTrue(torch.isfinite(result.per_token_logps).all())
        self.assertTrue(model.training)

    def test_inference_matches_grad_enabled_outputs_and_aux_loss(self):
        inputs = self.tokenizer(['请简短介绍一下北京。'], return_tensors='pt')
        for training in (False, True):
            for top_k, normalize in ((1, True), (2, True), (1, False)):
                for dtype in (torch.float32, torch.bfloat16):
                    with self.subTest(training=training, top_k=top_k, normalize=normalize, dtype=dtype):
                        model = self.make_model(num_experts_per_tok=top_k, norm_topk_prob=normalize).train(training)
                        context = torch.autocast('cpu', dtype=dtype) if dtype == torch.bfloat16 else nullcontext()
                        with context:
                            reference = model(inputs.input_ids, use_cache=True)
                            with torch.no_grad():
                                actual = model(inputs.input_ids, use_cache=True)
                        torch.testing.assert_close(actual.logits, reference.logits, rtol=0, atol=0)
                        torch.testing.assert_close(actual.aux_loss, reference.aux_loss, rtol=0, atol=0)
                        for actual_layer, reference_layer in zip(actual.past_key_values, reference.past_key_values):
                            for actual_value, reference_value in zip(actual_layer, reference_layer):
                                torch.testing.assert_close(actual_value, reference_value, rtol=0, atol=0)

    def test_training_keeps_top_one_router_and_inactive_expert_gradients(self):
        model = self.make_model(router_aux_loss_coef=0).train()
        # One decode position activates one expert, leaving the others unused.
        token = self.tokenizer('北京', add_special_tokens=False, return_tensors='pt').input_ids[:, :1]
        calls = []
        handle = model.model.layers[0].mlp.gate.register_forward_hook(lambda *_: calls.append(1))
        model(token).logits.square().mean().backward()
        handle.remove()
        self.assertEqual(len(calls), 2)
        for layer in model.model.layers:
            self.assertIsInstance(layer.mlp, MOEFeedForward)
            self.assertGreater(layer.mlp.gate.weight.grad.abs().max().item(), 0)
            zero_experts = 0
            for expert in layer.mlp.experts:
                gradients = [parameter.grad for parameter in expert.parameters()]
                self.assertTrue(all(gradient is not None for gradient in gradients))
                if all(gradient.count_nonzero() == 0 for gradient in gradients):
                    zero_experts += 1
            self.assertEqual(zero_experts, model.config.num_experts - 1)


if __name__ == '__main__':
    unittest.main()
