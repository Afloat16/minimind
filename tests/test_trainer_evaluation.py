"""The native model's default Trainer predictions should contain vocabulary logits."""
import numpy as np
import pytest
import torch
from transformers import Trainer, TrainingArguments

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


def make_model(use_moe):
    torch.manual_seed(37)
    return MiniMindForCausalLM(MiniMindConfig(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
        num_key_value_heads=2, intermediate_size=64, vocab_size=64,
        max_position_embeddings=32, use_moe=use_moe,
        num_experts=3, num_experts_per_tok=2,
    ))


def data():
    rows = torch.tensor([
        [1, 8, 17, 2], [1, 9, 21, 2], [1, 13, 11, 2],
        [1, 5, 29, 2], [1, 7, 10, 2],
    ])
    return [dict(input_ids=row, labels=row.clone()) for row in rows]


def token_accuracy(prediction):
    predicted = prediction.predictions.argmax(axis=-1)[:, :-1]
    expected = prediction.label_ids[:, 1:]
    return {"token_accuracy": float((predicted == expected).mean())}


@pytest.mark.parametrize("use_moe", [False, True])
def test_trainer_training_with_metrics_and_prediction(tmp_path, use_moe):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = make_model(use_moe)
        dataset = data()
        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=str(tmp_path), use_cpu=True,
                per_device_train_batch_size=2, per_device_eval_batch_size=2,
                max_steps=1, learning_rate=0.001,
                eval_strategy="steps", eval_steps=1,
                save_strategy="no", report_to=[], disable_tqdm=True,
                optim="adamw_torch", dataloader_pin_memory=False,
            ),
            train_dataset=dataset, eval_dataset=dataset,
            compute_metrics=token_accuracy,
        )
        gradients = []
        handle = model.lm_head.weight.register_hook(lambda grad: gradients.append(grad.detach().clone()))
        before = model.lm_head.weight.detach().clone()
        try:
            result = trainer.train()
        finally:
            handle.remove()
        assert result.global_step == 1
        assert gradients and torch.isfinite(gradients[0]).all() and gradients[0].norm() > 0
        assert not torch.equal(before, model.lm_head.weight)
        assert any("eval_token_accuracy" in log for log in trainer.state.log_history)

        predictions = trainer.predict(dataset)
        assert isinstance(predictions.predictions, np.ndarray)
        assert predictions.predictions.shape == (5, 4, model.config.vocab_size)
        with torch.no_grad():
            direct = model(torch.stack([row["input_ids"] for row in dataset]))
        np.testing.assert_allclose(predictions.predictions, direct.logits.numpy(), rtol=1e-5, atol=1e-6)
        expected = (direct.logits.argmax(-1).numpy()[:, :-1]
                    == predictions.label_ids[:, 1:]).mean()
        assert predictions.metrics["test_token_accuracy"] == expected
        # The ignore list affects Trainer's default extraction, not native outputs.
        assert torch.is_tensor(direct.aux_loss)
        assert direct.hidden_states.shape == (5, 4, model.config.hidden_size)
    finally:
        torch.set_num_threads(previous_threads)


def test_explicit_prediction_ignore_keys_can_include_diagnostics(tmp_path):
    model = make_model(False)
    trainer = Trainer(model=model, args=TrainingArguments(
        output_dir=str(tmp_path), use_cpu=True, per_device_eval_batch_size=8,
        report_to=[], disable_tqdm=True, dataloader_pin_memory=False,
    ))
    output = trainer.predict(data(), ignore_keys=["past_key_values"])
    assert isinstance(output.predictions, tuple) and len(output.predictions) == 3
    assert output.predictions[1].shape == (5, 4, 64)
    assert output.predictions[2].shape == (5, 4, 32)


def test_prediction_defaults_survive_config_round_trip(tmp_path):
    config = MiniMindConfig()
    config.save_pretrained(tmp_path)
    restored = MiniMindConfig.from_pretrained(tmp_path)
    assert set(restored.keys_to_ignore_at_inference) == {"past_key_values", "aux_loss", "hidden_states"}
    customized = MiniMindConfig(keys_to_ignore_at_inference=["past_key_values"])
    assert customized.keys_to_ignore_at_inference == ["past_key_values"]
