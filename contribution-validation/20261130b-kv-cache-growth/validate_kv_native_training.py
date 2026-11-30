"""Compare native generation, GRPO and CISPO using exact source implementations."""

import argparse
import copy
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--baseline-model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    import torch
    from transformers import AutoTokenizer
    from model import model_minimind as changed
    from trainer.rollout_engine import TorchRolloutEngine
    from trainer import train_grpo

    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('baseline_minimind_kv', args.baseline_model.resolve())
    baseline = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = baseline
    spec.loader.exec_module(baseline)

    tokenizer = AutoTokenizer.from_pretrained(root / 'model')
    prompts = [tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                           add_generation_prompt=True, open_thinking=False)
               for prompt in ['计算 12 加 23。', '请解释为什么天空呈现蓝色。']]
    reward_model = SimpleNamespace(get_score=lambda messages, answer: sum(map(ord, answer)) % 23 / 23)
    report = {'training': [], 'generation': []}
    for dtype in (torch.float32, torch.bfloat16):
        for loss_type in ('grpo', 'cispo'):
            torch.manual_seed(31)
            config_args = dict(
                hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                num_key_value_heads=2, intermediate_size=64, max_position_embeddings=256,
                vocab_size=len(tokenizer), use_moe=True,
            )
            initial = changed.MiniMindForCausalLM(changed.MiniMindConfig(**config_args)).train()
            runs = {}
            for variant, implementation in [('before', baseline), ('after', changed)]:
                # Keep each source's module classes together: MiniMindModel uses
                # isinstance(MOEFeedForward) when accumulating the router loss.
                model = implementation.MiniMindForCausalLM(implementation.MiniMindConfig(**config_args)).train()
                model.load_state_dict(initial.state_dict())
                reference = copy.deepcopy(model).eval().requires_grad_(False)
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
            updated = sum(not torch.equal(before['state'][name], parameter) for name, parameter in initial.named_parameters())
            assert updated > 0
            report['training'].append({'dtype': str(dtype), 'loss_type': loss_type, 'metrics': after['metrics'],
                                      'parameter_tensors': len(before['state']), 'updated_parameter_tensors': updated,
                                      'losses_gradients_updates_bitwise_equal': True})
            args.output.write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(report['training'][-1]), flush=True)

    for train, dtype, use_cache, repeats in [(False, torch.float32, True, 3), (True, torch.float32, True, 1),
                                             (False, torch.bfloat16, True, 1), (True, torch.float32, False, 1)]:
        torch.manual_seed(99)
        config_args = dict(
            hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            intermediate_size=64, max_position_embeddings=256, vocab_size=64, dropout=0.2,
        )
        initial = changed.MiniMindForCausalLM(changed.MiniMindConfig(**config_args)).train(train)
        prompt = torch.tensor([[0, 0, 3, 4, 5], [6, 7, 8, 9, 10]])
        mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
        outputs = []
        for implementation in [baseline, changed]:
            model = implementation.MiniMindForCausalLM(implementation.MiniMindConfig(**config_args)).train(train)
            model.load_state_dict(initial.state_dict())
            torch.manual_seed(81)
            with torch.autocast('cpu', dtype=dtype) if dtype == torch.bfloat16 else nullcontext():
                outputs.append(model.generate(prompt, attention_mask=mask, max_new_tokens=32, eos_token_id=None,
                                              num_return_sequences=repeats, use_cache=use_cache, return_kv=True))
        torch.testing.assert_close(outputs[0]['generated_ids'], outputs[1]['generated_ids'], rtol=0, atol=0)
        if use_cache:
            for old, new in zip(outputs[0]['past_kv'], outputs[1]['past_kv']):
                for before, after in zip(old, new):
                    torch.testing.assert_close(before, after, rtol=0, atol=0)
                    assert after.untyped_storage().nbytes() == after.numel() * after.element_size()
        else:
            assert outputs[0]['past_kv'] is outputs[1]['past_kv'] is None
        report['generation'].append({'training_mode': train, 'dtype': str(dtype), 'use_cache': use_cache,
                                     'num_return_sequences': repeats, 'padded_mask': True,
                                     'outputs_and_cache_bitwise_equal': True})
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report['generation'][-1]), flush=True)

    outputs = []
    for implementation in [baseline, changed]:
        model = implementation.MiniMindForCausalLM(implementation.MiniMindConfig(**config_args)).eval()
        model.load_state_dict(initial.state_dict())
        with torch.inference_mode():
            prefix = model(prompt[:, :-1], use_cache=True).past_key_values
            saved = [(key.clone(), value.clone()) for key, value in prefix]
        torch.manual_seed(81)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            outputs.append(model.generate(prompt, past_key_values=prefix, max_new_tokens=16,
                                          eos_token_id=None, return_kv=True))
        for actual, expected in zip(prefix, saved):
            for value, original_value in zip(actual, expected):
                torch.testing.assert_close(value, original_value, rtol=0, atol=0)
    torch.testing.assert_close(outputs[0]['generated_ids'], outputs[1]['generated_ids'], rtol=0, atol=0)
    for old, new in zip(outputs[0]['past_kv'], outputs[1]['past_kv']):
        for before, after in zip(old, new):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
            assert after.dtype == torch.float32
    report['generation'].append({'external_fp32_prefix_under_bf16_autocast': True,
                                 'original_prefix_unchanged': True, 'outputs_and_cache_bitwise_equal': True})
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['generation'][-1]), flush=True)


if __name__ == '__main__':
    main()
