"""Training exports should store tied weights once without changing their values."""
import copy
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer import train_pretrain
from trainer.trainer_utils import lm_checkpoint, to_cpu_state_dict


def make_model(tied=True):
    torch.manual_seed(37)
    return MiniMindForCausalLM(MiniMindConfig(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
        num_key_value_heads=2, intermediate_size=64,
        max_position_embeddings=32, tie_word_embeddings=tied,
    ))


@pytest.mark.parametrize("tied", [True, False])
def test_native_training_export_and_resume_keep_storage_and_values(monkeypatch, tmp_path, tied):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = make_model(tied)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        args = SimpleNamespace(device="cpu", epochs=1, learning_rate=0.001,
                               warmup_ratio=0.0, accumulation_steps=1, grad_clip=1.0,
                               log_interval=100, save_interval=100,
                               save_dir=str(tmp_path / "out"), save_weight="pretrain")
        (tmp_path / "out").mkdir()
        (tmp_path / "trainer").mkdir()
        monkeypatch.chdir(tmp_path / "trainer")
        for name, value in dict(model=model, lm_config=model.config, args=args,
                                optimizer=optimizer, scaler=scaler,
                                autocast_ctx=nullcontext()).items():
            monkeypatch.setattr(train_pretrain, name, value, raising=False)
        input_ids = torch.tensor([[1, 51, 84, 123, 2], [1, 70, 94, 151, 2]])
        gradients = []
        handle = model.lm_head.weight.register_hook(lambda grad: gradients.append(grad.detach().clone()))
        before = model.lm_head.weight.detach().clone()
        try:
            train_pretrain.train_epoch(0, [(input_ids, input_ids.clone())], 1)
        finally:
            handle.remove()
        assert gradients and torch.isfinite(gradients[0]).all() and gradients[0].norm() > 0
        assert not torch.equal(before, model.lm_head.weight)
        assert model.lm_head.weight.dtype == torch.float32

        exported = torch.load(tmp_path / "out/pretrain_32.pth", map_location="cpu", weights_only=True)
        checkpoint = torch.load(tmp_path / "checkpoints/pretrain_32.pth", map_location="cpu", weights_only=True)
        resume = lm_checkpoint(model.config, weight="pretrain", save_dir=str(tmp_path / "checkpoints"))
        for state in (exported, checkpoint, resume["model"]):
            embedding, output = state["model.embed_tokens.weight"], state["lm_head.weight"]
            shares_storage = embedding.untyped_storage().data_ptr() == output.untyped_storage().data_ptr()
            assert shares_storage == tied
            assert all(t.device.type == "cpu" and not t.requires_grad for t in state.values())
        assert all(t.dtype == torch.float16 for t in exported.values())
        assert all(t.dtype == torch.float32 for t in resume["model"].values())
        for name, value in exported.items():
            torch.testing.assert_close(value, model.state_dict()[name].half(), rtol=0, atol=0)
            torch.testing.assert_close(value, checkpoint[name], rtol=0, atol=0)

        quantized = copy.deepcopy(model)
        quantized.load_state_dict({name: value.half() for name, value in model.state_dict().items()})
        reloaded = make_model(tied)
        reloaded.load_state_dict(exported, strict=True)
        expected = quantized(input_ids, labels=input_ids).loss
        actual = reloaded(input_ids, labels=input_ids).loss
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.backward()
        expected.backward()
        for (_, a), (_, b) in zip(reloaded.named_parameters(), quantized.named_parameters()):
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)

        resumed = make_model(tied)
        resumed.load_state_dict(resume["model"], strict=True)
        resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.001)
        resumed_optimizer.load_state_dict(resume["optimizer"])
        for native, opt in ((model, optimizer), (resumed, resumed_optimizer)):
            opt.zero_grad(set_to_none=True)
            native(input_ids, labels=input_ids).loss.backward()
            opt.step()
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, resumed.state_dict()[name], rtol=0, atol=0)
    finally:
        torch.set_num_threads(previous_threads)


def test_equal_untied_weights_are_not_merged(tmp_path):
    model = make_model(tied=False)
    with torch.no_grad():
        model.lm_head.weight.copy_(model.model.embed_tokens.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    lm_checkpoint(model.config, model=model, optimizer=optimizer, save_dir=str(tmp_path))
    state = torch.load(tmp_path / "full_sft_32.pth", map_location="cpu", weights_only=True)
    embedding, output = state["model.embed_tokens.weight"], state["lm_head.weight"]
    torch.testing.assert_close(embedding, output, rtol=0, atol=0)
    assert embedding.untyped_storage().data_ptr() != output.untyped_storage().data_ptr()


@pytest.mark.parametrize("dtype", [None, torch.float16])
def test_conversion_uses_tensor_identity_without_merging_views_or_empty_tensors(dtype):
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(3, 4))
    module.tied_weight = module.weight
    module.equal_weight = torch.nn.Parameter(module.weight.detach().clone())
    module.register_buffer("view", module.weight.detach().t())
    module.register_buffer("empty_a", torch.empty(0))
    module.register_buffer("empty_b", torch.empty(0))
    buffer = torch.arange(4, dtype=torch.float32)
    module.register_buffer("buffer_a", buffer)
    module.register_buffer("buffer_b", buffer)

    original = module.state_dict(keep_vars=True)
    converted = to_cpu_state_dict(original, dtype=dtype)
    assert converted["weight"] is converted["tied_weight"]
    assert converted["buffer_a"] is converted["buffer_b"]
    assert converted["weight"] is not converted["equal_weight"]
    assert converted["weight"] is not converted["view"]
    assert converted["empty_a"] is not converted["empty_b"]
    for name, tensor in converted.items():
        torch.testing.assert_close(tensor, original[name].detach().to(dtype=dtype), rtol=0, atol=0)
        assert tensor.device.type == "cpu" and not tensor.requires_grad
    assert module.weight.dtype == torch.float32 and module.weight.requires_grad
    assert module.weight is module.tied_weight


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_staging_preserves_ties_without_moving_the_model():
    model = make_model().cuda()
    state = to_cpu_state_dict(model.state_dict(keep_vars=True), dtype=torch.float16)
    assert state["model.embed_tokens.weight"] is state["lm_head.weight"]
    assert all(t.device.type == "cpu" and t.dtype == torch.float16 for t in state.values())
    assert model.lm_head.weight.device.type == "cuda" and model.lm_head.weight.dtype == torch.float32
    for name, tensor in state.items():
        torch.testing.assert_close(tensor, model.state_dict()[name].half().cpu(), rtol=0, atol=0)
