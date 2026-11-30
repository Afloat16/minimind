"""Compare exact upstream and patched MoE forwards inside native rollout APIs."""

import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from types import MethodType


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--baseline-model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=['agent64', 'agent256', 'grpo64'], required=True)
    parser.add_argument('--cpu', type=int, default=int(os.environ.get('BENCHMARK_CPU', '7')))
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    import torch
    from transformers import AutoTokenizer
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM, MOEFeedForward
    from trainer.rollout_engine import TorchRolloutEngine
    from trainer.train_agent import rollout_single

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = importlib.util.spec_from_file_location('baseline_minimind_model', args.baseline_model.resolve())
    baseline = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = baseline
    spec.loader.exec_module(baseline)
    functions = {'before': baseline.MOEFeedForward.forward, 'after': MOEFeedForward.forward}
    torch.manual_seed(24)
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=512, num_hidden_layers=8, use_moe=True)).train()
    tokenizer = AutoTokenizer.from_pretrained(root / 'model')
    engine = TorchRolloutEngine(model, tokenizer, device='cpu')
    max_tokens = 256 if args.case == 'agent256' else 64
    prompts = ['请简短介绍一下北京，并说明适合参观的季节。', '请计算一家商店卖出四件单价十八元商品的总价。']
    encoded = tokenizer(prompts, padding=True, padding_side='left', return_tensors='pt')
    messages = [{'role': 'user', 'content': prompts[0]}]
    report = {
        'case': args.case,
        'source_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
        'baseline_file_sha256': hashlib.sha256(args.baseline_model.read_bytes()).hexdigest(),
        'patched_file_sha256': hashlib.sha256((root / 'model/model_minimind.py').read_bytes()).hexdigest(),
        'torch': torch.__version__,
        'cpu_affinity': sorted(os.sched_getaffinity(0)),
        'intraop_threads': torch.get_num_threads(),
        'interop_threads': torch.get_num_interop_threads(),
        'parameters': sum(parameter.numel() for parameter in model.parameters()),
        'configuration': model.config.to_dict(),
        'model_training': model.training,
        'max_new_tokens': max_tokens,
        'public_api': 'trainer.train_agent.rollout_single' if args.case.startswith('agent') else 'trainer.rollout_engine.TorchRolloutEngine.rollout',
        'comparison': 'same model weights; bind the complete upstream or patched MOEFeedForward.forward between complete rollout calls',
        'warmups_per_variant': 2,
        'order': ['before', 'after', 'after', 'before'] * 2,
        'samples': [],
    }

    def save():
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')

    def run(variant):
        for layer in model.model.layers:
            layer.mlp.forward = MethodType(functions[variant], layer.mlp)
        torch.manual_seed(961)
        random.seed(961)
        wall, cpu = time.perf_counter(), time.process_time()
        if args.case.startswith('agent'):
            result = rollout_single(engine, tokenizer, copy.deepcopy(messages), [], max_turns=3,
                                    max_new_tokens=max_tokens, thinking_ratio=0, device='cpu')
            elapsed = {'cpu_s': time.process_time() - cpu, 'wall_s': time.perf_counter() - wall}
            fingerprint = hashlib.sha256(json.dumps(result, ensure_ascii=False).encode()).hexdigest()
            detail = {'prompt_tokens': len(result[2]), 'completion_tokens': len(result[3]), 'output_sha256': fingerprint}
        else:
            result = engine.rollout(encoded.input_ids, encoded.attention_mask, 6, max_tokens)
            elapsed = {'cpu_s': time.process_time() - cpu, 'wall_s': time.perf_counter() - wall}
            digest = hashlib.sha256()
            for tensor in (result.output_ids, result.per_token_logps, result.completion_mask):
                digest.update(tensor.contiguous().numpy().tobytes())
            detail = {'prompt_tokens': int(encoded.input_ids.size(1)), 'completion_shape': list(result.completion_ids.shape), 'output_sha256': digest.hexdigest()}
        return elapsed, detail

    save()
    fingerprints = set()
    for variant in ('before', 'after'):
        for _ in range(report['warmups_per_variant']):
            elapsed, detail = run(variant)
            fingerprints.add(detail['output_sha256'])
            report.setdefault('warmups', []).append({'variant': variant, **elapsed, **detail})
            save()
    for variant in report['order']:
        elapsed, detail = run(variant)
        fingerprints.add(detail['output_sha256'])
        report['samples'].append({'variant': variant, **elapsed, **detail})
        save()
        print(json.dumps({'variant': variant, **elapsed}), flush=True)
    report['all_outputs_and_logprobs_bitwise_equal'] = len(fingerprints) == 1
    assert len(fingerprints) == 1, 'A/B rollout outputs or log probabilities differ'
    report['median_cpu_s'] = {variant: statistics.median(sample['cpu_s'] for sample in report['samples'] if sample['variant'] == variant) for variant in ('before', 'after')}
    report['median_wall_s'] = {variant: statistics.median(sample['wall_s'] for sample in report['samples'] if sample['variant'] == variant) for variant in ('before', 'after')}
    save()
    print(json.dumps({'medians': report['median_cpu_s'], 'wall': report['median_wall_s'], 'parameters': report['parameters'], 'all_equal': True}), flush=True)


if __name__ == '__main__':
    main()
