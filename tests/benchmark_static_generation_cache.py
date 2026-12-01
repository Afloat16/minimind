"""Compare cache append traffic and CPU generation time in separate runs.

Run from the repository root with --mode dynamic, then --mode static.
Timing excludes the separate instrumentation run and uses one CPU thread.
"""

import argparse
import json
import resource
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.overrides import TorchFunctionMode

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
parser = argparse.ArgumentParser()
parser.add_argument('--mode', choices=['dynamic', 'static'], required=True)
parser.add_argument('--prompt', type=int, default=2048)
parser.add_argument('--steps', type=int, default=128)
args = parser.parse_args()
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

torch.set_num_threads(1)
torch.manual_seed(21)
model = MiniMindForCausalLM(MiniMindConfig(hidden_size=128, num_hidden_layers=4,
    num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
    max_position_embeddings=args.prompt + args.steps, dropout=0)).eval()
inputs = torch.randint(3, 256, (2, args.prompt))
kwargs = {'do_sample': False, 'eos_token_id': None, 'max_new_tokens': args.steps,
          'cache_implementation': args.mode}
durations = []
for i in range(9):
    start = time.perf_counter()
    result = model.generate(inputs, **kwargs)
    elapsed = (time.perf_counter() - start) * 1000
    if i >= 2:
        durations.append(elapsed)

class CacheWrites(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.concatenated_bytes = self.appended_bytes = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        if func is torch.cat and kwargs.get('dim', 0) == 1:
            if all(x.ndim == 4 and x.shape[2] == 2 for x in args[0]):
                self.concatenated_bytes += out.numel() * out.element_size()
        elif getattr(func, '__name__', '') == 'copy_':
            if len(args) >= 2 and args[0].ndim == 4 and args[0].shape[2] == 2:
                self.appended_bytes += args[1].numel() * args[1].element_size()
        return out

with CacheWrites() as writes:
    observed = model.generate(inputs, **kwargs)
torch.testing.assert_close(observed, result, rtol=0, atol=0)
report = {'mode': args.mode, 'prompt': args.prompt, 'new_tokens': args.steps,
          'batch': 2, 'hidden': 128, 'layers': 4, 'kv_heads': 2, 'query_heads': 4,
          'median_ms': statistics.median(durations), 'durations_ms': durations,
          'cache_concat_bytes_written': writes.concatenated_bytes,
          'cache_append_bytes_written': writes.appended_bytes,
          'peak_process_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
          'torch': torch.__version__}
print(json.dumps(report))
