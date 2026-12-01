import json
import pickle
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader, default_collate
from transformers import AutoTokenizer

from dataset.lm_dataset import DynamicPaddingCollator, PretrainDataset, SFTDataset
from model.model_lora import apply_lora
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


class DynamicPaddingTests(unittest.TestCase):
    def test_context_and_supervised_pad_tokens_are_retained(self):
        batch = [
            (torch.tensor([1, 5, 0, 7, 0, 0]), torch.tensor([-100, -100, -100, -100, -100, -100])),
            (torch.tensor([1, 8, 0, 0, 0, 0]), torch.tensor([-100, 8, 0, -100, -100, -100])),
        ]
        inputs, labels = DynamicPaddingCollator(0)(batch)
        self.assertEqual(inputs.tolist(), [[1, 5, 0, 7], [1, 8, 0, 0]])
        self.assertEqual(labels.tolist(), [[-100] * 4, [-100, 8, 0, -100]])
        self.assertTrue(inputs.is_contiguous())
        self.assertTrue(labels.is_contiguous())

    def test_full_length_and_ignored_batches(self):
        batch = [(torch.tensor([1, 2, 3]), torch.tensor([-100, 2, 3]))]
        actual = DynamicPaddingCollator(0)(batch)
        for value, expected in zip(actual, default_collate(batch)):
            torch.testing.assert_close(value, expected)
        ignored = [(torch.zeros(8, dtype=torch.long), torch.full((8,), -100))]
        self.assertEqual(DynamicPaddingCollator(0)(ignored)[0].shape, (1, 2))

    def test_collator_can_be_serialized_for_workers(self):
        collator = pickle.loads(pickle.dumps(DynamicPaddingCollator(9)))
        samples = [(torch.tensor([1, 2, 9, 9]), torch.tensor([-100, 2, -100, -100]))] * 3
        loader = DataLoader(samples, batch_size=2, collate_fn=collator)
        self.assertEqual([tuple(x.shape) for x, _ in loader], [(2, 2), (1, 2)])

    def test_real_datasets_preserve_dense_and_lora_gradients(self):
        tokenizer = AutoTokenizer.from_pretrained(Path(__file__).resolve().parents[1] / "model")
        with tempfile.TemporaryDirectory() as directory:
            for dataset_type in (PretrainDataset, SFTDataset):
                with self.subTest(dataset=dataset_type.__name__):
                    texts = ["Short example.", "A longer training example with several words. " * 3]
                    records = [{"text": text} for text in texts]
                    if dataset_type is SFTDataset:
                        records = [{"conversations": [
                            {"role": "user", "content": "Write an example."},
                            {"role": "assistant", "content": text},
                        ]} for text in texts]
                    path = Path(directory) / f"{dataset_type.__name__}.jsonl"
                    path.write_text("\n".join(json.dumps(x) for x in records), encoding="utf-8")
                    dataset = dataset_type(str(path), tokenizer, max_length=192)
                    samples = [dataset[i] for i in range(len(dataset))]
                    full = default_collate(samples)
                    trimmed = DynamicPaddingCollator(tokenizer.pad_token_id)(samples)
                    self.assertLess(trimmed[0].shape[1], full[0].shape[1])
                    self.assertEqual((trimmed[1] != -100).sum(), (full[1] != -100).sum())
                    for lora in (False, True):
                        with self.subTest(lora=lora):
                            models = []
                            for _ in range(2):
                                torch.manual_seed(42)
                                model = MiniMindForCausalLM(MiniMindConfig(
                                    hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                    num_key_value_heads=2, max_position_embeddings=192, dropout=0.0,
                                ))
                                if lora:
                                    apply_lora(model, rank=4)
                                    for name, parameter in model.named_parameters():
                                        parameter.requires_grad_(".lora." in name)
                                models.append(model)
                            losses = []
                            for model, (inputs, labels) in zip(models, (full, trimmed)):
                                loss = model(inputs, labels=labels).loss
                                self.assertTrue(torch.isfinite(loss))
                                loss.backward()
                                losses.append(loss.detach())
                            torch.testing.assert_close(losses[0], losses[1], rtol=1e-6, atol=1e-6)
                            for (name, left), (_, right) in zip(
                                models[0].named_parameters(), models[1].named_parameters()
                            ):
                                if left.requires_grad:
                                    self.assertIsNotNone(left.grad, name)
                                    torch.testing.assert_close(left.grad, right.grad, rtol=2e-5, atol=2e-6)


if __name__ == "__main__":
    unittest.main()
