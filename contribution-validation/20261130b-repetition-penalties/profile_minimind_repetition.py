"""Separate native generation CPU time into model forward and repetition filtering.

AST instrumentation only adds thread-CPU timestamps around the two original
blocks. These samples diagnose costs; uninstrumented generation is benchmarked
separately.
"""
import ast
import importlib.util
import inspect
import json
import os
from pathlib import Path
import statistics
import sys
import textwrap
import time
import types

root = Path(__file__).resolve().parent
os.sched_setaffinity(0, {7})
sys.path.insert(0, str(root / 'minimind-repetition'))
import torch
from model import model_minimind as changed

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
spec = importlib.util.spec_from_file_location('original_model', root / 'minimind-rope-baseline/model/model_minimind.py')
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


def instrument(module, timers):
    tree = ast.parse(textwrap.dedent(inspect.getsource(module.MiniMindForCausalLM.generate)))
    class ClockBlocks(ast.NodeTransformer):
        def visit_If(self, node):
            self.generic_visit(node)
            if isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name) and node.test.left.id == 'repetition_penalty':
                node.body = ast.parse('_penalty_start = _clock()').body + node.body + ast.parse("_timers['penalty_ns'] += _clock() - _penalty_start").body
            return node

        def visit_Assign(self, node):
            if any(isinstance(target, ast.Name) and target.id == 'outputs' for target in node.targets):
                return ast.parse('_forward_start = _clock()').body + [node] + ast.parse("_timers['forward_ns'] += _clock() - _forward_start").body
            return node

    tree = ast.fix_missing_locations(ClockBlocks().visit(tree))
    namespace = dict(module.__dict__, _timers=timers, _clock=time.thread_time_ns)
    exec(compile(tree, '<timed-native-generate>', 'exec'), namespace)
    return namespace['generate']


report = {'instrumentation': 'thread_time_ns around unchanged native forward and repetition blocks',
          'cpu': 7, 'threads': 1, 'cases': {}}
for label, batch, prompt, completion in [('batch16', 16, 256, 128), ('batch64', 64, 256, 128), ('context4', 4, 1024, 128)]:
    hidden, layers = (256, 4) if label == 'context4' else (128, 2)
    torch.manual_seed(731)
    model = changed.MiniMindForCausalLM(changed.MiniMindConfig(hidden_size=hidden, num_hidden_layers=layers,
                                     max_position_embeddings=prompt + completion + 1)).eval()
    inputs = torch.randint(3, 6400, (batch, prompt))
    timers = {'penalty_ns': 0, 'forward_ns': 0}
    methods = {name: instrument(module, timers) for name, module in [('before', original), ('after', changed)]}
    samples = []
    reference = None
    for index, variant in enumerate(['before', 'after'] + ['before', 'after', 'after', 'before'] * 2):
        timers.update(penalty_ns=0, forward_ns=0)
        model.generate = types.MethodType(methods[variant], model)
        torch.manual_seed(1919)
        start = time.thread_time_ns()
        result = model.generate(inputs, max_new_tokens=completion, eos_token_id=None, repetition_penalty=1.1)
        total = time.thread_time_ns() - start
        if reference is None:
            reference = result
        torch.testing.assert_close(result, reference, rtol=0, atol=0)
        row = {'variant': variant, 'warmup': index < 2, 'total_s': total / 1e9,
               'forward_s': timers['forward_ns'] / 1e9, 'penalty_s': timers['penalty_ns'] / 1e9,
               'other_s': (total - sum(timers.values())) / 1e9}
        samples.append(row)
        print(label, json.dumps(row), flush=True)
    report['cases'][label] = {'hidden': hidden, 'layers': layers, 'batch': batch, 'prompt': prompt,
                             'completion': completion, 'samples': samples,
                             'medians': {v: {k: statistics.median(x[k] for x in samples if not x['warmup'] and x['variant'] == v)
                                             for k in ['total_s', 'forward_s', 'penalty_s', 'other_s']}
                                         for v in methods}}
    (root / 'mini-repetition-stage-times.json').write_text(json.dumps(report, indent=2) + '\n')
