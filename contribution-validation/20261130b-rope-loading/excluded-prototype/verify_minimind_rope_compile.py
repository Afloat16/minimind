"""Validate dense MiniMind forward/backward with the real CPU Inductor backend."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time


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
    import transformers
    from model import model_minimind as changed
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = importlib.util.spec_from_file_location('baseline_rope_compile', args.baseline.resolve())
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    config = dict(hidden_size=32, num_hidden_layers=2, intermediate_size=64,
                  num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
                  max_position_embeddings=128)
    tokens = torch.arange(24).reshape(2, 12)
    report = {'torch': torch.__version__, 'transformers': transformers.__version__,
              'backend': 'inductor', 'fullgraph': True, 'cpu_affinity': sorted(os.sched_getaffinity(0)),
              'source_sha256': hashlib.sha256((args.root / 'model/model_minimind.py').read_bytes()).hexdigest(),
              'variants': {}}
    for variant, implementation in [('before', original), ('after', changed)]:
        torch.manual_seed(42)
        model = implementation.MiniMindForCausalLM(implementation.MiniMindConfig(**config)).train()
        reference = copy.deepcopy(model)
        explanation = torch._dynamo.explain(model)(tokens, labels=tokens)
        row = {'graph_count': explanation.graph_count, 'graph_break_count': explanation.graph_break_count,
               'break_reasons': [str(reason) for reason in explanation.break_reasons]}
        report['variants'][variant] = row
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        torch._dynamo.reset()
        start = time.perf_counter()
        compiled = torch.compile(model, backend='inductor', fullgraph=True)
        try:
            result = compiled(tokens, labels=tokens)
            result.loss.backward()
        except torch._dynamo.exc.Unsupported as error:
            row['fullgraph_error'] = str(error)
            row['fullgraph_succeeded'] = False
            assert variant == 'before', str(error)
        else:
            row['fullgraph_succeeded'] = True
            expected = reference(tokens, labels=tokens)
            expected.loss.backward()
            torch.testing.assert_close(result.logits, expected.logits, rtol=5e-4, atol=5e-5)
            torch.testing.assert_close(result.loss, expected.loss, rtol=5e-4, atol=5e-5)
            maximum = 0.0
            for parameter, expected_parameter in zip(model.parameters(), reference.parameters()):
                assert parameter.grad is not None and expected_parameter.grad is not None
                torch.testing.assert_close(parameter.grad, expected_parameter.grad, rtol=5e-4, atol=5e-5)
                maximum = max(maximum, (parameter.grad - expected_parameter.grad).abs().max().item())
            row.update({'logits_max_difference': (result.logits - expected.logits).abs().max().item(),
                        'loss_difference': (result.loss - expected.loss).abs().item(),
                        'gradient_max_difference': maximum,
                        'parameter_gradients_checked': len(list(model.parameters()))})
        row['compile_and_first_backward_wall_s'] = time.perf_counter() - start
        row['max_process_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps({'variant': variant, **row}), flush=True)
    assert not report['variants']['before']['fullgraph_succeeded']
    assert report['variants']['after']['fullgraph_succeeded']
    assert report['variants']['after']['graph_break_count'] == 0


if __name__ == '__main__':
    main()
