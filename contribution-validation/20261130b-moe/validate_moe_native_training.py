"""Compare original and patched MoE behavior through native GRPO/CISPO updates."""

import argparse
import copy
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--baseline-model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    import torch
    from transformers import AutoTokenizer
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM, MOEFeedForward
    from trainer.rollout_engine import TorchRolloutEngine
    from trainer import train_grpo

    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('baseline_minimind_training', args.baseline_model.resolve())
    baseline = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = baseline
    spec.loader.exec_module(baseline)
    functions = {'before': baseline.MOEFeedForward.forward, 'after': MOEFeedForward.forward}
    tokenizer = AutoTokenizer.from_pretrained(root / 'model')
    prompts = [tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                           add_generation_prompt=True, open_thinking=False)
               for prompt in ['计算 12 加 23。', '请解释为什么天空呈现蓝色。']]
    reward_model = SimpleNamespace(get_score=lambda messages, answer: sum(map(ord, answer)) % 23 / 23)
    cases = []
    for dtype in (torch.float32, torch.bfloat16):
        for loss_type in ('grpo', 'cispo'):
            torch.manual_seed(31)
            initial = MiniMindForCausalLM(MiniMindConfig(
                hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, intermediate_size=64, max_position_embeddings=256,
                vocab_size=len(tokenizer), use_moe=True,
            )).train()
            runs = {}
            for variant in ('before', 'after'):
                model = copy.deepcopy(initial)
                reference = copy.deepcopy(initial).eval().requires_grad_(False)
                for candidate in (model, reference):
                    for layer in candidate.model.layers:
                        layer.mlp.forward = MethodType(functions[variant], layer.mlp)
                optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
                training_args = SimpleNamespace(
                    device='cpu', epochs=1, num_generations=2, max_seq_len=128,
                    max_gen_len=6, debug_mode=False, loss_type=loss_type,
                    epsilon=0.2, epsilon_high=5.0, beta=0.1, accumulation_steps=1,
                    grad_clip=1.0, log_interval=1, save_interval=100,
                )
                captured = {}
                handle = optimizer.register_step_pre_hook(lambda *_: captured.update(
                    {name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.grad is not None}
                ))
                autocast = torch.autocast('cpu', dtype=dtype) if dtype == torch.bfloat16 else nullcontext()
                engine = TorchRolloutEngine(model, tokenizer, device='cpu', autocast_ctx=autocast)
                logs = []
                torch.manual_seed(72)
                with patch.multiple(
                    train_grpo, create=True, model=model, tokenizer=tokenizer,
                    optimizer=optimizer, scheduler=scheduler, args=training_args, lm_config=model.config,
                    autocast_ctx=autocast, Logger=lambda _: None, is_main_process=lambda: True,
                ):
                    train_grpo.grpo_train_epoch(0, [{'prompt': prompts}], 2, engine, reference,
                                               reward_model, wandb=SimpleNamespace(log=logs.append))
                handle.remove()
                assert captured and all(parameter.grad is None for parameter in reference.parameters())
                assert logs[0]['advantages_std'] > 0
                runs[variant] = {'state': {name: parameter.detach().clone() for name, parameter in model.named_parameters()},
                                 'gradients': captured, 'metrics': logs[0]}
            before, after = runs['before'], runs['after']
            assert before['metrics'] == after['metrics'], (before['metrics'], after['metrics'])
            assert before['gradients'].keys() == after['gradients'].keys()
            for name in before['state']:
                torch.testing.assert_close(after['state'][name], before['state'][name], rtol=0, atol=0)
                torch.testing.assert_close(after['gradients'][name], before['gradients'][name], rtol=0, atol=0)
            changed = sum(not torch.equal(before['state'][name], parameter) for name, parameter in initial.named_parameters())
            assert changed > 0
            cases.append({'dtype': str(dtype), 'loss_type': loss_type, 'metrics': after['metrics'],
                          'parameter_tensors': len(before['state']), 'updated_parameter_tensors': changed,
                          'losses_gradients_updates_bitwise_equal': True})
            args.output.write_text(json.dumps(cases, indent=2) + '\n')
            print(json.dumps(cases[-1]), flush=True)


if __name__ == '__main__':
    main()
