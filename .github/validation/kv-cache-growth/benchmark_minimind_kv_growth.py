"""Compare complete native generation using exact original and growing KV caches."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import types


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=['short', 'long', 'context', 'batch'], required=True)
    parser.add_argument('--cpu', type=int, default=7)
    parser.add_argument('--rounds', type=int, default=2)
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    sys.path.insert(0, str(args.root.resolve()))
    global torch
    import torch
    from model.model_minimind import Attention, MiniMindBlock, MiniMindModel, MiniMindConfig, MiniMindForCausalLM

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = importlib.util.spec_from_file_location('exact_original_model', args.baseline.resolve())
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    settings = {'short': (512, 8, 1, 128, 128), 'long': (512, 8, 1, 128, 512),
                'context': (256, 4, 1, 1024, 1024), 'batch': (128, 2, 4, 128, 512)}
    hidden, layers, batch, prompt_length, completion = settings[args.case]
    torch.manual_seed(731)
    config = MiniMindConfig(hidden_size=hidden, num_hidden_layers=layers, vocab_size=6400,
                           max_position_embeddings=prompt_length + completion + 1)
    model = MiniMindForCausalLM(config).eval()
    tokens = torch.randint(3, config.vocab_size, (batch, prompt_length))
    functions = {
        'before': (original.Attention.forward, original.MiniMindBlock.forward, original.MiniMindModel.forward,
                   original.MiniMindForCausalLM.forward, original.MiniMindForCausalLM.generate),
        'after': (Attention.forward, MiniMindBlock.forward, MiniMindModel.forward,
                  MiniMindForCausalLM.forward, MiniMindForCausalLM.generate),
    }
    report = {'case': args.case, 'hidden': hidden, 'layers': layers, 'batch': batch,
              'prompt_tokens': prompt_length, 'completion_tokens': completion,
              'parameters': sum(p.numel() for p in model.parameters()),
              'cpu_affinity': sorted(os.sched_getaffinity(0)), 'threads': torch.get_num_threads(),
              'interop_threads': torch.get_num_interop_threads(), 'torch': torch.__version__,
              'platform': platform.platform(), 'python': platform.python_version(),
              'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=args.root, text=True).strip(),
              'model_source_sha256': hashlib.sha256((args.root/'model/model_minimind.py').read_bytes()).hexdigest(),
              'baseline_sha256': hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
              'order': ['before', 'after', 'after', 'before'] * args.rounds,
              'samples': [], 'warmups': []}
    reference = None
    for warmup, order in [(True, ['before', 'after']), (False, report['order'])]:
        for variant in order:
            attention_forward, block_forward, model_forward, causal_forward, generate = functions[variant]
            for layer in model.model.layers:
                layer.self_attn.forward = types.MethodType(attention_forward, layer.self_attn)
                layer.forward = types.MethodType(block_forward, layer)
            model.model.forward = types.MethodType(model_forward, model.model)
            model.forward = types.MethodType(causal_forward, model)
            model.generate = types.MethodType(generate, model)
            torch.manual_seed(1919)
            wall, cpu = time.perf_counter(), time.process_time()
            result = model.generate(tokens, attention_mask=torch.ones_like(tokens), max_new_tokens=completion,
                                    do_sample=True, eos_token_id=None, return_kv=True)
            elapsed_cpu, elapsed_wall = time.process_time() - cpu, time.perf_counter() - wall
            output = result['generated_ids']
            cache = result['past_kv']
            result_hash = digest(output)
            cache_hash = hashlib.sha256(''.join(digest(tensor) for layer in cache for tensor in layer).encode()).hexdigest()
            hashes = (result_hash, cache_hash)
            if reference is None:
                reference = hashes
            assert hashes == reference, (variant, hashes, reference)
            row = {'variant': variant, 'cpu_s': elapsed_cpu, 'wall_s': elapsed_wall,
                   'output_sha256': result_hash, 'cache_sha256': cache_hash,
                   'cache_live_tensor_bytes': sum(t.numel()*t.element_size() for layer in cache for t in layer),
                   'cache_storage_bytes': sum(t.untyped_storage().nbytes() for layer in cache for t in layer)}
            report['warmups' if warmup else 'samples'].append(row)
            args.output.write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps({'warmup': warmup, **row}), flush=True)
            del result, output, cache
    report['medians'] = {variant: {metric: statistics.median(x[metric] for x in report['samples'] if x['variant'] == variant)
                                   for metric in ['cpu_s', 'wall_s', 'cache_live_tensor_bytes', 'cache_storage_bytes']}
                         for variant in functions}
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
