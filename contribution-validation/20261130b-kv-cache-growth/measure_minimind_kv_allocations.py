"""Count actual cache allocation volume through complete native generation."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpu', type=int, default=3)
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    sys.path.insert(0, str(args.root.resolve()))
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from model import model_minimind as changed
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('baseline_minimind_allocation', args.baseline.resolve())
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)

    class CountCacheAllocations(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.cats = []
            self.capacity = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            output = func(*args, **(kwargs or {}))
            if func == torch.ops.aten.cat.default and len(args) > 1 and args[1] == 1 and output.ndim == 4:
                self.cats.append({'shape': list(output.shape), 'bytes': output.numel() * output.element_size()})
            if func == torch.ops.aten.new_empty.default and output.ndim == 4:
                self.capacity.append({'shape': list(output.shape), 'bytes': output.numel() * output.element_size()})
            return output

    config = dict(hidden_size=128, num_hidden_layers=2, vocab_size=6400, max_position_embeddings=641)
    torch.manual_seed(731)
    initial = changed.MiniMindForCausalLM(changed.MiniMindConfig(**config)).eval()
    prompt = torch.randint(3, 6400, (4, 128))
    report = {'batch': 4, 'prompt_tokens': 128, 'completion_tokens': 512, 'layers': 2, 'hidden': 128,
              'note': 'Instrumentation counts real dispatched operations; timings are deliberately not reported.', 'variants': {}}
    results = []
    for name, implementation in [('before', original), ('after', changed)]:
        model = implementation.MiniMindForCausalLM(implementation.MiniMindConfig(**config)).eval()
        model.load_state_dict(initial.state_dict())
        counts = CountCacheAllocations()
        torch.manual_seed(1919)
        with counts:
            results.append(model.generate(prompt, max_new_tokens=512, eos_token_id=None, return_kv=True))
        report['variants'][name] = {'cache_cat_operations': len(counts.cats),
                                    'cache_cat_allocated_bytes': sum(x['bytes'] for x in counts.cats),
                                    'capacity_allocations': len(counts.capacity),
                                    'capacity_allocated_bytes': sum(x['bytes'] for x in counts.capacity),
                                    'capacity_allocation_shapes': [x['shape'] for x in counts.capacity]}
    torch.testing.assert_close(results[0]['generated_ids'], results[1]['generated_ids'], rtol=0, atol=0)
    for old, new in zip(results[0]['past_kv'], results[1]['past_kv']):
        for before, after in zip(old, new):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
    report['outputs_and_cache_bitwise_equal'] = True
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
