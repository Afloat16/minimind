import json
from datetime import timedelta
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

from dataset.lm_dataset import DPODataset
from trainer.train_dpo import dpo_loss


@pytest.mark.parametrize("empty_rows", [(1,), (3,), (1, 3)])
def test_incomplete_pairs_do_not_change_valid_pair_loss_or_gradients(empty_rows):
    mask = torch.ones(4, 3, dtype=torch.long)
    mask[list(empty_rows)] = 0
    reference = torch.zeros(4, 3)
    policy = torch.tensor([[-0.2] * 3, [-0.4] * 3, [-1.2] * 3, [-1.4] * 3], requires_grad=True)

    loss = dpo_loss(reference, policy, mask, beta=0.15)
    expected = dpo_loss(reference[[0, 2]], policy[[0, 2]], mask[[0, 2]], beta=0.15)
    gradient = torch.autograd.grad(loss, policy, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(expected, policy)[0]

    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(gradient, expected_gradient)
    assert torch.count_nonzero(gradient[[1, 3]]) == 0


def test_all_truncated_pairs_have_zero_finite_loss_and_gradients():
    policy = torch.full((4, 3), -2.0, requires_grad=True)
    loss = dpo_loss(torch.full_like(policy, -1.0), policy, torch.zeros_like(policy), beta=0.15)
    loss.backward()

    assert loss.item() == 0.0
    assert torch.isfinite(policy.grad).all()
    assert torch.count_nonzero(policy.grad) == 0


def test_valid_pairs_still_use_the_original_mean():
    reference = torch.tensor([[-0.1, -0.2], [-0.3, -0.4], [-0.5, -0.6], [-0.7, -0.8]])
    policy = reference - torch.tensor([[0.1], [0.2], [0.3], [0.4]])
    mask = torch.tensor([[1, 1], [0, 1], [1, 0], [1, 1]])
    individual_losses = [
        dpo_loss(reference[[i, i + 2]], policy[[i, i + 2]], mask[[i, i + 2]], beta=0.15)
        for i in range(2)
    ]
    torch.testing.assert_close(dpo_loss(reference, policy, mask, beta=0.15), torch.stack(individual_losses).mean())


def test_truncated_dataset_pair_does_not_dilute_a_trainable_pair(tmp_path, monkeypatch):
    tokenizer = AutoTokenizer.from_pretrained(Path(__file__).resolve().parents[1] / "model", local_files_only=True)
    samples = []
    for prompt in ("What is one plus one?", "This is a long prompt. " * 256):
        samples.append({
            "chosen": [{"role": "user", "content": prompt}, {"role": "assistant", "content": "Two."}],
            "rejected": [{"role": "user", "content": prompt}, {"role": "assistant", "content": "Three."}],
        })
    path = tmp_path / "preferences.jsonl"
    path.write_text("\n".join(json.dumps(sample) for sample in samples), encoding="utf-8")
    monkeypatch.setattr("dataset.lm_dataset.random.random", lambda: 1.0)
    dataset = DPODataset(str(path), tokenizer, max_length=64)
    valid, truncated = dataset[0], dataset[1]
    mask = torch.stack([valid["mask_chosen"], truncated["mask_chosen"], valid["mask_rejected"], truncated["mask_rejected"]])
    assert mask[[0, 2]].any(dim=1).all()
    assert not mask[[1, 3]].any()
    reference = torch.zeros(mask.shape)
    policy = torch.zeros(mask.shape)
    policy[0] = -0.2
    policy[2] = -1.2
    policy.requires_grad_()

    loss = dpo_loss(reference, policy, mask, beta=0.15)
    expected = dpo_loss(reference[[0, 2]], policy[[0, 2]], mask[[0, 2]], beta=0.15)
    gradient = torch.autograd.grad(loss, policy, retain_graph=True)[0]
    expected_gradient = torch.autograd.grad(expected, policy)[0]

    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(gradient, expected_gradient)


def _distributed_dpo_gradient(rank, init_path, output_dir, valid_counts):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    dist.init_process_group("gloo", init_method=f"file://{init_path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        with torch.no_grad():
            model.weight.fill_(0.5)
        model = DistributedDataParallel(model)
        inputs = torch.tensor([[-0.2], [-0.4], [-1.2], [-1.8]], dtype=torch.float64) * (rank + 1)
        policy = model(inputs)
        valid = [int(i < valid_counts[rank]) for i in range(2)]
        mask = torch.tensor(valid + valid).unsqueeze(1)
        loss = dpo_loss(torch.zeros_like(policy), policy, mask, beta=0.15)
        loss.backward()
        torch.save(model.module.weight.grad, Path(output_dir) / f"rank-{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("valid_counts", [(2, 1), (0, 1), (0, 0), (2, 2)])
def test_ddp_gradient_matches_global_valid_pair_mean(tmp_path, valid_counts):
    import torch.multiprocessing as mp

    mp.spawn(_distributed_dpo_gradient, args=(str(tmp_path / "init"), str(tmp_path), valid_counts),
             nprocs=2, join=True)
    weight = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    margins = [margin * (rank + 1) for rank in range(2) for margin in (1.0, 1.4)[:valid_counts[rank]]]
    if margins:
        expected = -torch.nn.functional.logsigmoid(0.15 * weight * torch.tensor(margins, dtype=weight.dtype)).mean()
    else:
        expected = weight * 0.0
    expected.backward()
    for rank in range(2):
        gradient = torch.load(tmp_path / f"rank-{rank}.pt", weights_only=True)
        torch.testing.assert_close(gradient, weight.grad.reshape(1, 1))
