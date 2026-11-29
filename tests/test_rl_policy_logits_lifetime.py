import copy
import importlib
import json
import random
import weakref
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.rollout_engine import TorchRolloutEngine


class RecordingSGD(torch.optim.SGD):
    def __init__(self, model):
        super().__init__(model.parameters(), lr=0.01)
        self.named_parameters = list(model.named_parameters())
        self.gradients = {}

    def step(self, closure=None):
        self.gradients = {name: p.grad.detach().clone() for name, p in self.named_parameters if p.grad is not None}
        return super().step(closure)


def run_training_epoch(trainer_name, loss_type, use_moe, dtype=torch.float32, sequence_length=32, profile_path=None):
    """Run one real CPU update; expose measurements for before/after validation."""
    torch.manual_seed(17)
    random.seed(17)
    trainer = importlib.import_module(f"trainer.train_{trainer_name}")
    config = MiniMindConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        vocab_size=6400,
        max_position_embeddings=4096,
        use_moe=use_moe,
    )
    model = MiniMindForCausalLM(config)
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(Path(__file__).resolve().parents[1] / "model", local_files_only=True)
    optimizer = RecordingSGD(model)
    autocast = nullcontext() if dtype == torch.float32 else torch.autocast("cpu", dtype=dtype)
    engine = TorchRolloutEngine(model, tokenizer, device="cpu", autocast_ctx=autocast)
    args = SimpleNamespace(
        device="cpu",
        max_seq_len=sequence_length - 1,
        max_total_len=sequence_length,
        max_gen_len=1,
        num_generations=2,
        thinking_ratio=0.0,
        beta=0.1,
        loss_type=loss_type,
        epsilon=0.2,
        epsilon_high=5.0,
        accumulation_steps=1,
        grad_clip=1.0,
        log_interval=10,
        save_interval=10,
        debug_mode=False,
    )
    trace = {"loss": [], "raw_logits_alive_at_reference": []}
    latest_logits = None

    def record_policy_output(module, inputs, output):
        nonlocal latest_logits
        latest_logits = weakref.ref(output.logits)
        trace["raw_logits_bytes"] = output.logits.numel() * output.logits.element_size()

    def record_reference_input(module, inputs):
        trace["raw_logits_alive_at_reference"].append(latest_logits() is not None)

    native_backward = torch.Tensor.backward

    def record_backward(loss, *backward_args, **backward_kwargs):
        trace["loss"].append(float(loss.detach()))
        return native_backward(loss, *backward_args, **backward_kwargs)

    policy_hook = model.register_forward_hook(record_policy_output)
    reference_hook = reference.register_forward_pre_hook(record_reference_input)
    prompt = "1 " * (sequence_length + 20)
    if trainer_name == "grpo":
        batch = {"prompt": [prompt, prompt + "2"]}
        train_epoch = trainer.grpo_train_epoch
    else:
        batch = {"messages": [[{"role": "user", "content": prompt}]] * 2, "tools": [[], []], "gt": [[], []]}
        train_epoch = trainer.rl_train_epoch
    profiler = (
        torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True, record_shapes=True, with_stack=True
        )
        if profile_path
        else nullcontext()
    )
    try:
        with pytest.MonkeyPatch.context() as patch:
            for name, value in {
                "model": model,
                "lm_config": config,
                "tokenizer": tokenizer,
                "optimizer": optimizer,
                "scheduler": torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0),
                "args": args,
                "autocast_ctx": autocast,
                "calculate_rewards": lambda *a, **kw: torch.tensor([1.0, -1.0, 2.0, 0.0]),
            }.items():
                patch.setattr(trainer, name, value, raising=False)
            patch.setattr(torch.Tensor, "backward", record_backward)
            with profiler:
                # One batch out of a longer epoch avoids the final checkpoint path.
                train_epoch(0, [batch], 2, engine, reference, None)
        if profile_path:
            profiler.export_memory_timeline(str(profile_path), device="cpu")
            _, sizes = json.loads(Path(profile_path).read_text())
            trace["peak_cpu_tensor_bytes"] = max(map(sum, sizes))
    finally:
        policy_hook.remove()
        reference_hook.remove()
    trace["gradients"] = optimizer.gradients
    return trace


@pytest.mark.parametrize("trainer_name", ["grpo", "agent"])
@pytest.mark.parametrize("loss_type", ["grpo", "cispo"])
@pytest.mark.parametrize("use_moe", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_training_releases_raw_logits_before_reference_forward(trainer_name, loss_type, use_moe, dtype):
    trace = run_training_epoch(trainer_name, loss_type, use_moe, dtype)
    assert len(trace["loss"]) == 1
    assert torch.isfinite(torch.tensor(trace["loss"])).all()
    assert trace["gradients"]
    assert all(torch.isfinite(gradient).all() for gradient in trace["gradients"].values())
    assert any(gradient.count_nonzero() for gradient in trace["gradients"].values())
    assert trace["raw_logits_alive_at_reference"] == [False]
