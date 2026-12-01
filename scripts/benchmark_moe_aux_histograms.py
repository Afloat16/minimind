"""CPU benchmark for auxiliary routing counts and actual MoE updates.

python scripts/benchmark_moe_aux_histograms.py --reference-ref <upstream-base>
The memory probe runs each implementation in a fresh Linux process. GPU speed,
peak GPU memory and model quality are outside this benchmark's scope.
"""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import types

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.model_minimind import MiniMindConfig, MOEFeedForward, _moe_expert_load


def old_load(indices, experts):
    return F.one_hot(indices, experts).float().mean(0)


def assignments(tokens, top_k, experts):
    return (torch.arange(tokens)[:, None] + torch.arange(top_k)[None, :]) % experts


def measure(before, after, warmup, repetitions):
    samples = {'before': [], 'after': []}
    functions = [('before', before), ('after', after)]
    for iteration in range(warmup + repetitions):
        for name, function in functions[::(-1 if iteration % 2 else 1)]:
            started = time.perf_counter_ns()
            function()
            elapsed = (time.perf_counter_ns() - started) / 1e6
            if iteration >= warmup:
                samples[name].append(elapsed)
    return {name: {'median_ms': statistics.median(values), 'samples_ms': values}
            for name, values in samples.items()}


def memory_probe(mode):
    indices = assignments(32768, 8, 64)
    function = old_load if mode == 'before' else _moe_expert_load
    function(assignments(7, 2, 4), 4)
    def memory_status():
        return {line.split()[0].rstrip(':'): int(line.split()[1])
                for line in Path('/proc/self/status').read_text().splitlines()
                if line.startswith(('VmRSS:', 'VmHWM:'))}

    before = memory_status()
    result = function(indices, 64)
    after = memory_status()
    # VmHWM belongs to this address space. getrusage(RUSAGE_SELF).ru_maxrss can
    # retain a parent's earlier peak across the subprocess fork/exec boundary.
    return {'baseline_rss_kib': before['VmRSS'], 'baseline_peak_rss_kib': before['VmHWM'],
            'address_space_peak_rss_kib': after['VmHWM'],
            'sum_of_slot_loads': result.sum().item()}


def reference_module(ref):
    source = subprocess.check_output(['git', 'show', ref + ':model/model_minimind.py'], cwd=ROOT).decode()
    if 'load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)' not in source:
        raise ValueError('Reference no longer uses the one-hot implementation under comparison')
    module = types.ModuleType('minimind_histogram_reference')
    exec(compile(source, '<upstream-reference>', 'exec'), module.__dict__)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-ref')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repetitions', type=int, default=20)
    parser.add_argument('--memory-probe', choices=['before', 'after'])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.memory_probe:
        print(json.dumps(memory_probe(args.memory_probe)))
        return
    if not args.reference_ref:
        parser.error('--reference-ref is required')
    reference = reference_module(args.reference_ref)
    results = {'torch': torch.__version__, 'threads': 1, 'device': 'cpu',
               'reference_ref': args.reference_ref, 'warmup': args.warmup,
               'repetitions': args.repetitions, 'counts_only': [], 'full_layer': []}
    for tokens, top_k, experts in ((1, 1, 4), (16384, 1, 4), (16384, 2, 8),
                                  (32768, 4, 16), (32768, 8, 64)):
        indices = assignments(tokens, top_k, experts)
        torch.testing.assert_close(old_load(indices, experts), _moe_expert_load(indices, experts),
                                   rtol=0, atol=0)
        timing = measure(lambda: old_load(indices, experts),
                         lambda: _moe_expert_load(indices, experts), args.warmup, args.repetitions)
        results['counts_only'].append({'tokens': tokens, 'top_k': top_k, 'experts': experts,
                                       'exact_values': True, **timing})
    for tokens, top_k, experts, width in ((2048, 1, 4, 64), (8192, 4, 16, 64),
                                         (2048, 8, 64, 32)):
        torch.manual_seed(123)
        config = MiniMindConfig(hidden_size=width, use_moe=True, num_experts=experts,
                               num_experts_per_tok=top_k, moe_intermediate_size=2 * width)
        before = reference.MOEFeedForward(config).train()
        after = MOEFeedForward(config).train()
        after.load_state_dict(before.state_dict())
        x_before = torch.randn(1, tokens, width).requires_grad_()
        x_after = x_before.detach().clone().requires_grad_()

        def step(module, x):
            module.zero_grad(set_to_none=True)
            x.grad = None
            output = module(x)
            (output.square().mean() + module.aux_loss).backward()
            return output

        expected, actual = step(before, x_before), step(after, x_after)
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        torch.testing.assert_close(before.aux_loss, after.aux_loss, rtol=0, atol=0)
        torch.testing.assert_close(x_before.grad, x_after.grad, rtol=0, atol=0)
        for a, b in zip(before.parameters(), after.parameters()):
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
        del expected, actual
        timing = measure(lambda: step(before, x_before), lambda: step(after, x_after),
                         args.warmup, args.repetitions)
        results['full_layer'].append({'tokens': tokens, 'top_k': top_k, 'experts': experts,
                                      'hidden_size': width, 'intermediate_size': 2 * width,
                                      'exact_values_and_gradients': True, **timing})
    results['fresh_process_memory'] = {
        mode: json.loads(subprocess.check_output([sys.executable, __file__, '--memory-probe', mode],
                                                cwd=ROOT))
        for mode in ('before', 'after')
    }
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
