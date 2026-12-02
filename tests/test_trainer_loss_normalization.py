import copy
import json
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

from dataset.lm_dataset import SFTDataset
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


class TrainerLossNormalizationTest(unittest.TestCase):
    def test_gradient_accumulation_matches_full_sft_batch(self):
        set_seed(42)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        model = MiniMindForCausalLM(MiniMindConfig(
            hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
            num_key_value_heads=2, intermediate_size=64,
            max_position_embeddings=128, flash_attn=False,
        ))
        tokenizer = AutoTokenizer.from_pretrained(Path(__file__).resolve().parents[1] / 'model')

        with tempfile.TemporaryDirectory() as tmp:
            data_path = Path(tmp) / 'sft.jsonl'
            records = [
                {'conversations': [
                    {'role': 'system', 'content': 'Answer the question.'},
                    {'role': 'user', 'content': 'What is two plus two?'},
                    {'role': 'assistant', 'content': answer},
                ]}
                for answer in ['Four.', 'Two plus two is four. Four is an even number.']
            ]
            data_path.write_text('\n'.join(json.dumps(record) for record in records))
            sft = SFTDataset(str(data_path), tokenizer, max_length=128)
            dataset = [{'input_ids': ids, 'labels': labels} for ids, labels in sft]
            counts = [item['labels'][1:].ne(-100).sum().item() for item in dataset]
            self.assertNotEqual(counts[0], counts[1])

            reference = copy.deepcopy(model)
            ids = torch.stack([item['input_ids'] for item in dataset])
            labels = torch.stack([item['labels'] for item in dataset])
            output = reference(ids, labels=labels)
            expected_loss = torch.nn.functional.cross_entropy(
                output.logits[:, :-1].reshape(-1, model.config.vocab_size),
                labels[:, 1:].reshape(-1), ignore_index=-100,
            )
            torch.testing.assert_close(output.loss, expected_loss)
            expected_loss.backward()
            torch.optim.SGD(reference.parameters(), lr=0.1).step()

            def train(batch_size, accumulation):
                candidate = copy.deepcopy(model)
                args = TrainingArguments(
                    output_dir=tmp, per_device_train_batch_size=batch_size,
                    gradient_accumulation_steps=accumulation, max_steps=1,
                    max_grad_norm=0, save_strategy='no', logging_strategy='no',
                    report_to='none', use_cpu=True, disable_tqdm=True,
                    dataloader_pin_memory=False, lr_scheduler_type='constant',
                )
                trainer = Trainer(
                    model=candidate, args=args, train_dataset=dataset,
                    optimizers=(torch.optim.SGD(candidate.parameters(), lr=0.1), None),
                )
                trainer.train()
                return candidate

            full_batch = train(2, 1)
            accumulated = train(1, 2)
            for trained in (full_batch, accumulated):
                for actual, expected in zip(trained.parameters(), reference.parameters()):
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)


if __name__ == '__main__':
    unittest.main()
