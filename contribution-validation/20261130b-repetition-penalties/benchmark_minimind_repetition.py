"""Measure complete native generation with original and batched repetition penalties."""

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=['single', 'batch', 'context', 'small_batch'], required=True)
    parser.add_argument('--penalty', type=float, default=1.1)
    parser.add_argument('--cpu', type=int, default=7)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--warmups', type=int, default=1)
    parser.add_argument('--alternate-blocks', action='store_true')
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    sys.path.insert(0, str(args.root.resolve()))
    import torch
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = importlib.util.spec_from_file_location('original_minimind', args.baseline.resolve())
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    settings = {'single': (512, 8, 1, 128, 128), 'batch': (512, 8, 4, 256, 128),
                'context': (256, 4, 4, 1024, 256), 'small_batch': (128, 2, 16, 256, 256)}
    hidden, layers, batch, prompt_length, completion = settings[args.case]
    torch.manual_seed(731)
    config = MiniMindConfig(hidden_size=hidden, num_hidden_layers=layers, vocab_size=6400,
                           max_position_embeddings=prompt_length + completion + 1)
    model = MiniMindForCausalLM(config).eval()
    tokens = torch.randint(3, config.vocab_size, (batch, prompt_length))
    functions = {'before': original.MiniMindForCausalLM.generate, 'after': MiniMindForCausalLM.generate}
    report = {'case': args.case, 'hidden': hidden, 'layers': layers, 'batch': batch,
              'prompt_tokens': prompt_length, 'completion_tokens': completion,
              'repetition_penalty': args.penalty,
              'parameters': sum(p.numel() for p in model.parameters()),
              'cpu_affinity': sorted(os.sched_getaffinity(0)), 'threads': torch.get_num_threads(),
              'interop_threads': torch.get_num_interop_threads(), 'torch': torch.__version__,
              'platform': platform.platform(), 'python': platform.python_version(),
              'head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=args.root, text=True).strip(),
              'model_source_sha256': hashlib.sha256((args.root/'model/model_minimind.py').read_bytes()).hexdigest(),
              'baseline_sha256': hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
              'order': [v for index in range(args.rounds)
                        for v in (['after', 'before', 'before', 'after'] if args.alternate_blocks and index % 2
                                  else ['before', 'after', 'after', 'before'])],
              'samples': [], 'warmups': []}
    reference = None

    def digest(tensor):
        return hashlib.sha256(tensor.contiguous().view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()

    for warmup, order in [(True, ['before', 'after'] * args.warmups), (False, report['order'])]:
        for variant in order:
            model.generate = types.MethodType(functions[variant], model)
            torch.manual_seed(1919)
            wall, cpu, thread = time.perf_counter(), time.process_time(), time.thread_time()
            result = model.generate(tokens, attention_mask=torch.ones_like(tokens), max_new_tokens=completion,
                                    do_sample=True, eos_token_id=None, return_kv=True,
                                    repetition_penalty=args.penalty)
            elapsed_thread, elapsed_cpu, elapsed_wall = time.thread_time() - thread, time.process_time() - cpu, time.perf_counter() - wall
            output = result['generated_ids']
            cache = result['past_kv']
            result_hash = digest(output)
            cache_hash = hashlib.sha256(''.join(digest(tensor) for layer in cache for tensor in layer).encode()).hexdigest()
            hashes = (result_hash, cache_hash)
            if reference is None:
                reference = hashes
            assert hashes == reference, (variant, hashes, reference)
            row = {'variant': variant, 'cpu_s': elapsed_cpu, 'thread_s': elapsed_thread, 'wall_s': elapsed_wall,
                   'output_sha256': result_hash, 'cache_sha256': cache_hash}
            report['warmups' if warmup else 'samples'].append(row)
            args.output.write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps({'warmup': warmup, **row}), flush=True)
            del result, output, cache
    report['medians'] = {variant: {metric: statistics.median(x[metric] for x in report['samples'] if x['variant'] == variant)
                                   for metric in ['cpu_s', 'thread_s', 'wall_s']} for variant in functions}
    report['symmetric_blocks'] = []
    for start in range(0, len(report['samples']), 4):
        block = report['samples'][start:start + 4]
        means = {variant: {metric: statistics.mean(x[metric] for x in block if x['variant'] == variant)
                           for metric in ['cpu_s', 'thread_s', 'wall_s']} for variant in functions}
        report['symmetric_blocks'].append({'means': means,
            'reduction': {metric: 1 - means['after'][metric] / means['before'][metric]
                          for metric in ['cpu_s', 'thread_s', 'wall_s']}})
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
