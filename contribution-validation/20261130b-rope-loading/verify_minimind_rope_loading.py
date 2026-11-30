"""Exercise ordinary checkpoint roundtrips without modifying allocator contents."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile


def scalar(value):
    number = float(value)
    return number if math.isfinite(number) else str(number)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpu', type=int, default=3)
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    sys.path.insert(0, str(args.root.resolve()))
    import torch
    import transformers
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    torch.set_num_threads(1)
    torch.manual_seed(42)
    config = MiniMindConfig(hidden_size=32, num_hidden_layers=2, intermediate_size=64,
                           num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
                           max_position_embeddings=128)
    model = MiniMindForCausalLM(config).eval()
    tokens = torch.arange(24).reshape(2, 12)
    with torch.inference_mode():
        expected = model(tokens).logits.clone()
    report = {'torch': torch.__version__, 'transformers': transformers.__version__,
              'source_sha256': hashlib.sha256((args.root / 'model/model_minimind.py').read_bytes()).hexdigest(),
              'loads': []}
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        model.save_pretrained(directory)
        for iteration in range(8):
            loaded = MiniMindForCausalLM.from_pretrained(directory, local_files_only=True).eval()
            before_cos = loaded.model.freqs_cos.clone()
            before_sin = loaded.model.freqs_sin.clone()
            with torch.inference_mode():
                result = loaded(tokens).logits.clone()
            row = {'iteration': iteration, 'first_cos_before_forward': scalar(before_cos[0, 0]),
                   'cos_before_correct': torch.equal(before_cos, model.model.freqs_cos),
                   'sin_before_correct': torch.equal(before_sin, model.model.freqs_sin),
                   'cos_after_correct': torch.equal(loaded.model.freqs_cos, model.model.freqs_cos),
                   'sin_after_correct': torch.equal(loaded.model.freqs_sin, model.model.freqs_sin),
                   'logits_bitwise_equal': torch.equal(result, expected),
                   'logits_max_difference': scalar((result - expected).abs().max()),
                   'logits_finite': bool(torch.isfinite(result).all())}
            report['loads'].append(row)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            print(json.dumps(row, allow_nan=False), flush=True)
            del loaded, result, before_cos, before_sin


if __name__ == '__main__':
    main()
