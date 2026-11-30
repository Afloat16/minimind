import json
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.rollout_engine import TorchRolloutEngine

class ExistingPolicy(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def generate(self, *args, **kwargs):
        return self.model.generate(*args, **kwargs)
    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

os.sched_setaffinity(0, {int(os.environ.get('BENCHMARK_CPU', '7'))})
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(41)
tokenizer = AutoTokenizer.from_pretrained(ROOT / 'model', local_files_only=True)
model = MiniMindForCausalLM(MiniMindConfig(
    hidden_size=512, num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=2,
    vocab_size=len(tokenizer), max_position_embeddings=2048,
)).eval()
messages = [[{'role': 'user', 'content': '请根据下面的材料总结关键事实，并解释这些事实之间的关系。' +
             ('大气中的微小粒子会散射光，不同波长的光受到的散射影响不同。' * repeat)}]
            for repeat in (2, 3)]
prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True, open_thinking=False)
           for m in messages]
inputs = tokenizer(prompts, return_tensors='pt', padding=True, padding_side='left')
engines = {'before': TorchRolloutEngine(ExistingPolicy(model), tokenizer, device='cpu'),
           'after': TorchRolloutEngine(model, tokenizer, device='cpu')}
original_forward = model.forward
original_logsoftmax = torch.Tensor.log_softmax
counts = {}
def forward(*args, **kwargs):
    t = time.process_time()
    result = original_forward(*args, **kwargs)
    width = args[0].shape[1]
    key = ('cached_generation_forward' if width == 1 else
           'prefill_forward' if width == inputs['input_ids'].shape[1] else 'second_scoring_forward')
    counts[key] = counts.get(key, 0) + time.process_time() - t
    return result
def logsoftmax(self, *args, **kwargs):
    t = time.process_time()
    result = original_logsoftmax(self, *args, **kwargs)
    counts['log_softmax'] = counts.get('log_softmax', 0) + time.process_time() - t
    return result
model.forward = forward
torch.Tensor.log_softmax = logsoftmax
reports = []
for _ in range(2):
    for name in engines:
        torch.manual_seed(71)
        del_result = engines[name].rollout(inputs['input_ids'], inputs['attention_mask'], 2, 256)
        del del_result
        print('warmup', name, flush=True)
expected_ids = None
for name in ('before', 'after', 'after', 'before') * 2:
    counts = {}
    torch.manual_seed(71)
    t = time.process_time()
    wall_start = time.perf_counter()
    result = engines[name].rollout(inputs['input_ids'], inputs['attention_mask'], 2, 256)
    wall = time.perf_counter() - wall_start
    counts['total'] = time.process_time() - t
    counts['other'] = counts['total'] - sum(v for k, v in counts.items() if k != 'total')
    if expected_ids is None:
        expected_ids = result.output_ids.clone()
    torch.testing.assert_close(result.output_ids, expected_ids, rtol=0, atol=0)
    reports.append({'mode': name, 'cpu_seconds': counts, 'wall_seconds': wall, 'ids_bitwise_equal': True})
    report = {'torch': torch.__version__, 'cpu_affinity': sorted(os.sched_getaffinity(0)),
              'threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
              'warmups_per_engine': 2, 'order': 'ABBAABBA', 'prompt_width': inputs['input_ids'].shape[1],
              'completion_length': 256, 'parameters': sum(p.numel() for p in model.parameters()),
              'runs': reports}
    Path(__file__).with_name('rollout-diagnose-controlled-results.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(reports[-1]), flush=True)
    del result
