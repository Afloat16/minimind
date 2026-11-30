import gc
import argparse
import os
import json
import statistics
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

torch.set_num_threads(1)
parser = argparse.ArgumentParser()
parser.add_argument('--completion-heavy', action='store_true')
parser.add_argument('--native-config', action='store_true')
parser.add_argument('--repetitions', type=int, default=8)
parser.add_argument('--skip-memory-profile', action='store_true')
options = parser.parse_args()
os.sched_setaffinity(0, {int(os.environ.get('BENCHMARK_CPU', '7'))})
torch.manual_seed(41)
tokenizer = AutoTokenizer.from_pretrained(ROOT / 'model', local_files_only=True)
model = MiniMindForCausalLM(MiniMindConfig(
    hidden_size=512 if options.native_config else 128,
    num_hidden_layers=8 if options.native_config else 4,
    num_attention_heads=8 if options.native_config else 4,
    num_key_value_heads=2, vocab_size=len(tokenizer), max_position_embeddings=2048,
)).eval()
messages = [
    [{'role': 'user', 'content': '请根据下面的材料总结关键事实，并解释这些事实之间的关系。' +
      ('大气中的微小粒子会散射光，不同波长的光受到的散射影响不同。' * repeat)}]
    for repeat in ((2, 3) if options.completion_heavy else (14, 16))
]
prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                         open_thinking=False) for m in messages]
inputs = tokenizer(prompts, return_tensors='pt', padding=True, padding_side='left')
engines = {'before': TorchRolloutEngine(ExistingPolicy(model), tokenizer, device='cpu'),
           'after': TorchRolloutEngine(model, tokenizer, device='cpu')}

def run(name):
    torch.manual_seed(71)
    return engines[name].rollout(inputs['input_ids'], inputs['attention_mask'], 2, 256 if options.completion_heavy else 64)

for name in engines:
    result = run(name)
    del result
    print('warmup', name, flush=True)
samples = {name: [] for name in engines}
cpu_samples = {name: [] for name in engines}
for repetition in range(options.repetitions):
    for name in (('before', 'after') if repetition % 2 == 0 else ('after', 'before')):
        start = time.perf_counter()
        cpu_start = time.process_time()
        result = run(name)
        samples[name].append(time.perf_counter() - start)
        cpu_samples[name].append(time.process_time() - cpu_start)
        del result
        print('run', repetition, name, samples[name][-1], cpu_samples[name][-1], flush=True)
outputs = {name: run(name) for name in engines}
torch.testing.assert_close(outputs['before'].output_ids, outputs['after'].output_ids, rtol=0, atol=0)
error = (outputs['before'].per_token_logps - outputs['after'].per_token_logps).abs().max().item()
max_ratio_error = ((outputs['after'].per_token_logps - outputs['before'].per_token_logps).exp() - 1).abs().max().item()
del outputs
gc.collect()
peaks = {}
for name in (() if options.skip_memory_profile else engines):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
        result = run(name)
    trace = Path(__file__).with_name('rollout-memory-' + name + '.json')
    prof.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text())['traceEvents']
    allocations = [event['args']['Total Allocated'] for event in events
                   if event.get('name') == '[memory]' and 'Total Allocated' in event.get('args', {})]
    peaks[name] = max(allocations) if allocations else None
    del result, prof, events
    trace.unlink()
    gc.collect()
report = {'torch': torch.__version__, 'threads': 1, 'cpu_affinity': sorted(os.sched_getaffinity(0)),
          'model': {'hidden_size': model.config.hidden_size, 'layers': model.config.num_hidden_layers, 'parameters': sum(p.numel() for p in model.parameters())},
          'batch': {'prompts': 2, 'num_generations': 2, 'prompt_width': inputs['input_ids'].size(1), 'new_tokens': 256 if options.completion_heavy else 64},
          'times_seconds': samples, 'median_seconds': {k: statistics.median(v) for k,v in samples.items()},
          'cpu_times_seconds': cpu_samples, 'median_cpu_seconds': {k: statistics.median(v) for k,v in cpu_samples.items()},
          'torch_cpu_peak_allocated_bytes': peaks, 'ids_bitwise_equal': True,
          'max_logprob_abs_error': error, 'max_probability_ratio_error': max_ratio_error}
Path(__file__).with_name('rollout-benchmark' + ('-native' if options.native_config else '-pinned') + ('-completion-heavy' if options.completion_heavy else '') + '-results.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))

