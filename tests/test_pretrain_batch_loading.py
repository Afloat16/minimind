import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from dataset.lm_dataset import PretrainDataset
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


class ScalarOnlyTokenizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    def __call__(self, text, **kwargs):
        if not isinstance(text, str):
            raise TypeError('This tokenizer accepts individual texts')
        return self.tokenizer(text, **kwargs)


class ScalarFastTokenizer(PreTrainedTokenizerFast):
    def __call__(self, text, **kwargs):
        if not isinstance(text, str):
            raise TypeError('Custom scalar tokenizer')
        return super().__call__(text, **kwargs)


class CustomPretrainDataset(PretrainDataset):
    def __getitem__(self, index):
        inputs, labels = super().__getitem__(index)
        return inputs.flip(0), labels.flip(0)


class ScalarPretrainDataset(PretrainDataset):
    # Exercise DataLoader's ordinary per-item reference path.
    __getitems__ = None


def batch_size_dependent_transform(batch):
    return {'text': [f"{len(batch['text'])} {text}" for text in batch['text']]}


class PretrainBatchLoadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tokenizer = AutoTokenizer.from_pretrained(
            Path(__file__).resolve().parents[1] / 'model', local_files_only=True,
        )

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'pretrain.jsonl'
        texts = [
            'MiniMind trains a small language model.',
            '自然语言预训练需要保留样本顺序和终止标记。',
            'Bonjour le monde! Привет мир! مرحبا بالعالم!',
            '',
            'A long training document. ' * 80,
            'Literal special token: <|endoftext|> followed by text.',
            None,
        ]
        self.path.write_text(''.join(json.dumps({'text': text}, ensure_ascii=False) + '\n'
                                     for text in texts), encoding='utf-8')

    def make_dataset(self, cls=PretrainDataset, tokenizer=None, max_length=32):
        return cls(str(self.path), tokenizer or self.tokenizer, max_length=max_length)

    def assert_batches_match_scalar(self, dataset, indices, num_workers=0):
        expected = [dataset[index] for batch in indices for index in batch]
        actual = []
        for inputs, labels in DataLoader(dataset, batch_sampler=indices, num_workers=num_workers,
                                        timeout=10 if num_workers else 0):
            actual.extend(zip(inputs, labels))
        self.assertEqual(len(actual), len(expected))
        for (inputs, labels), (wanted_inputs, wanted_labels) in zip(actual, expected):
            torch.testing.assert_close(inputs, wanted_inputs, rtol=0, atol=0)
            torch.testing.assert_close(labels, wanted_labels, rtol=0, atol=0)

    def test_dataloader_encodes_each_batch_once(self):
        dataset = self.make_dataset()
        batches = [[3, 1, 3, -1], [0], [2, 4, 5]]
        original = self.tokenizer._batch_encode_plus
        with patch.object(self.tokenizer, '_batch_encode_plus', wraps=original) as encode:
            actual = list(DataLoader(dataset, batch_sampler=batches))
        self.assertEqual(len(actual), len(batches))
        self.assertEqual(encode.call_count, len(batches))
        self.assert_batches_match_scalar(dataset, batches)

    def test_batch_preserves_truncation_and_padding(self):
        for side in ['left', 'right']:
            tokenizer = copy.deepcopy(self.tokenizer)
            tokenizer.truncation_side = side
            for max_length in [2, 3, 16, 64]:
                with self.subTest(side=side, max_length=max_length):
                    dataset = self.make_dataset(tokenizer=tokenizer, max_length=max_length)
                    self.assert_batches_match_scalar(dataset, [[4, 5, 6, 0], [3, 2, 1]])

    def test_empty_batch_does_not_read_or_tokenize(self):
        dataset = self.make_dataset()
        fetch = getattr(dataset, '__getitems__', lambda indices: [dataset[i] for i in indices])
        with patch.object(self.tokenizer, '_batch_encode_plus', side_effect=AssertionError('unexpected encoding')):
            self.assertEqual(fetch([]), [])

    def test_iterable_batch_samplers(self):
        batches = [[3, 1, 3, -1], [0], [2, 4, 5]]
        expected = list(DataLoader(self.make_dataset(cls=ScalarPretrainDataset), batch_sampler=batches))
        for factory in [np.array, torch.tensor, iter]:
            with self.subTest(batch_type=factory.__name__):
                actual = list(DataLoader(self.make_dataset(), batch_sampler=[factory(batch) for batch in batches]))
                self.assertEqual(len(actual), len(expected))
                for (inputs, labels), (wanted_inputs, wanted_labels) in zip(actual, expected):
                    torch.testing.assert_close(inputs, wanted_inputs, rtol=0, atol=0)
                    torch.testing.assert_close(labels, wanted_labels, rtol=0, atol=0)
        dataset = self.make_dataset()
        fetch = getattr(dataset, '__getitems__', lambda indices: [dataset[i] for i in indices])
        for empty in [np.array([], dtype=np.int64), torch.tensor([], dtype=torch.long), iter([])]:
            self.assertEqual(fetch(empty), [])

    def test_custom_scalar_paths_are_preserved(self):
        custom_fast = ScalarFastTokenizer(
            tokenizer_object=copy.deepcopy(self.tokenizer.backend_tokenizer),
            **self.tokenizer.special_tokens_map,
        )
        for dataset in [
            self.make_dataset(cls=CustomPretrainDataset),
            self.make_dataset(tokenizer=ScalarOnlyTokenizer(self.tokenizer)),
            self.make_dataset(tokenizer=custom_fast),
        ]:
            with self.subTest(dataset=type(dataset).__name__, tokenizer=type(dataset.tokenizer).__name__):
                self.assert_batches_match_scalar(dataset, [[0, 3, 1], [4, 6, 2]])
        dataset = self.make_dataset()
        dataset.samples = dataset.samples.with_transform(batch_size_dependent_transform)
        self.assert_batches_match_scalar(dataset, [[0, 2, 3], [4, 1]])

    def test_worker_processes_preserve_order_and_final_batch(self):
        self.assert_batches_match_scalar(self.make_dataset(), [[2, 1, 2], [0, 6, 4], [3]], num_workers=2)

    def test_pretraining_update_is_identical(self):
        scalar = self.make_dataset(cls=ScalarPretrainDataset)
        batched = self.make_dataset()
        torch.manual_seed(41)
        config = MiniMindConfig(
            hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, intermediate_size=64,
            max_position_embeddings=64, vocab_size=len(self.tokenizer),
        )
        reference = MiniMindForCausalLM(config).train()
        candidate = copy.deepcopy(reference)
        losses = []
        for model, dataset in [(reference, scalar), (candidate, batched)]:
            optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
            for inputs, labels in DataLoader(dataset, batch_size=3, shuffle=False):
                optimizer.zero_grad()
                output = model(inputs, labels=labels)
                output.loss.backward()
                optimizer.step()
                losses.append(output.loss.detach())
        midpoint = len(losses) // 2
        torch.testing.assert_close(torch.stack(losses[:midpoint]), torch.stack(losses[midpoint:]), rtol=0, atol=0)
        for name, tensor in reference.state_dict().items():
            torch.testing.assert_close(tensor, candidate.state_dict()[name], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
