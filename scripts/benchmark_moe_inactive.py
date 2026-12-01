"""Compare inactive-expert training work with an explicitly selected Git reference."""
import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.model_minimind import MiniMindConfig, MOEFeedForward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-ref", required=True)
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = subprocess.check_output(
        ["git", "show", f"{args.reference_ref}:model/model_minimind.py"], cwd=ROOT, text=True,
    )
    results = []
    with tempfile.TemporaryDirectory(prefix="minimind-moe-benchmark-") as directory:
        path = Path(directory) / "reference_model.py"
        path.write_text(source)
        spec = importlib.util.spec_from_file_location("minimind_reference", path)
        reference_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference_module)
        for experts, tokens, active in ((4, 8, 1), (8, 8, 1), (4, 512, 4)):
            kwargs = dict(hidden_size=768, use_moe=True, num_experts=experts, moe_intermediate_size=2432)
            torch.manual_seed(41)
            reference = reference_module.MOEFeedForward(reference_module.MiniMindConfig(**kwargs)).train()
            with torch.no_grad():
                reference.gate.weight.zero_()
                for expert in range(experts):
                    reference.gate.weight[expert, expert] = 1
            current = MOEFeedForward(MiniMindConfig(**kwargs)).train()
            current.load_state_dict(reference.state_dict())
            inputs = torch.zeros(1, tokens, 768)
            inputs[0, torch.arange(tokens), torch.arange(tokens) % active] = 4
            record = dict(experts=experts, tokens=tokens, active_experts=active, hidden=768, intermediate=2432)
            for backward in (False, True):
                samples = {"reference": [], "current": []}
                for iteration in range(args.reps + 5):
                    order = (("reference", reference), ("current", current))
                    if iteration % 2:
                        order = order[::-1]
                    outputs = []
                    for name, model in order:
                        model.zero_grad(set_to_none=True)
                        started = time.perf_counter()
                        output = model(inputs)
                        auxiliary = model.aux_loss
                        if backward:
                            (output.square().mean() + auxiliary).backward()
                        elapsed = (time.perf_counter() - started) * 1000
                        if iteration >= 5:
                            samples[name].append(elapsed)
                        outputs.append((output.detach().clone(), auxiliary.detach().clone()))
                        del output, auxiliary
                    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
                    if backward:
                        for before, after in zip(reference.parameters(), current.parameters()):
                            torch.testing.assert_close(before.grad, after.grad, rtol=0, atol=0)
                record["forward_backward" if backward else "forward"] = {
                    name: {"median_ms": statistics.median(times), "min_ms": min(times), "max_ms": max(times)}
                    for name, times in samples.items()
                }
            results.append(record)
            del reference, current, inputs
    print(json.dumps(dict(torch=torch.__version__, device="cpu", threads=1, repetitions=args.reps,
                         reference_ref=args.reference_ref, results=results), indent=2))


if __name__ == "__main__":
    main()
