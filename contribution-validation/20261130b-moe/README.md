# MoE inference gradient bookkeeping verification

Source: `9f37d09a7373d5bb8a3ca4284959f11f85f1879c`.
Upstream base: `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`.
Exact-source CI: https://github.com/Afloat16/minimind/actions/runs/46343711052 (success).

## Production path and change

`trainer.train_agent.rollout_single` calls the native rollout engine with one generation at a time. The policy remains in training mode, while generation and scoring run without autograd. Previously, every inactive MoE expert still reduced all its parameter matrices to attach a zero-valued gradient connection; normalized top-one routing also ran a second gate/softmax/top-k solely to build the straight-through gradient.

The patch skips these two forms of gradient bookkeeping only when autograd is disabled. It retains the training branch, model mode, auxiliary-loss values, routes, and expert calculations.

## Regressions and native training

- Original source fails the public rollout regression: each layer invokes the gate 14 times instead of 7 for six generation forwards and one scoring forward.
- All three regression tests pass on the source commit. The parameterized cases cover FP32/BF16, train/eval, top-one/top-two routing, normalized/unnormalized routing, logits, auxiliary loss, KV cache, and inactive-expert gradient connectivity.
- `validate_moe_native_training.py` imports the original MoE forward from the exact base and the patched forward from the source checkout. Four native `grpo_train_epoch` comparisons (GRPO/CISPO x FP32/BF16) produce bitwise-equal metrics, all gradients, and all 44 updated parameter tensors. Rewards use a small deterministic fixture; model forward, generation, policy loss, backward, and optimizer update are native.

## Complete rollout measurements

Linux CPU 7 affinity, PyTorch 2.6.0+cpu, intra-op/inter-op threads both 1, OMP/MKL/OpenBLAS thread counts all 1. Each case has two complete warmups per variant, followed by ABBAABBA (eight timed complete calls). Raw warmups and every measured sample are included. Reported CPU time is process CPU time; wall time is also retained.

The real MiniMind MoE model has 91,383,296 parameters, hidden size 512, eight layers, four experts and one active expert per token. Weights are randomly initialized. Both variants use the same model weights; the complete original or patched MoE forward is bound between calls. The rest of the public rollout pipeline is identical. No GPU or trained-model quality claim is made.

| Public workload | Before CPU median (s) | After CPU median (s) | CPU reduction | Before/after wall medians (s) |
| --- | ---: | ---: | ---: | ---: |
| Agent rollout, prompt 32 / completion 64 | 4.983866 | 2.431666 | 51.21% | 5.066524 / 2.433068 |
| Agent rollout, prompt 32 / completion 256 | 16.510818 | 7.764471 | 52.97% | 16.540356 / 7.830959 |
| GRPO rollout, 2 prompts x 6 generations, completion 64 | 7.306447 | 6.529568 | 10.63% | 7.306446 / 6.534289 |

All complete outputs and selected-token log probabilities are bitwise identical across every warmup and measured call within each workload. Timings include public PyTorch dispatch, generation, the existing post-generation scoring forward, allocation and decoding; the agent cases also include chat construction and native agent result assembly.

## Reproduce

From the source checkout, using the dependency versions in the CI workflow:

```bash
git show 96de8920ad12d888fb5c1c8ab4a42065f4c2ed98:model/model_minimind.py > /tmp/original_minimind_model.py
python -m unittest discover -s tests -p test_moe_inference_grad_work.py -v
python contribution-validation/20261130b-moe/validate_moe_native_training.py --baseline-model /tmp/original_minimind_model.py --output /tmp/moe-training.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python contribution-validation/20261130b-moe/benchmark_moe_rollout_grad_work.py --baseline-model /tmp/original_minimind_model.py --case agent64 --output /tmp/moe-agent64.json --cpu 7
```

Use `--case agent256` and `--case grpo64` for the other workloads. Select an available isolated CPU with `--cpu` or `BENCHMARK_CPU`.

## Novelty check

The complete upstream history (457 commits) and all 63 fork branches existing before this source item were fetched and inspected. Search terms included MoE inference, is_grad_enabled, zero expert, and routing performance. The nearest existing items are #859 (restore top-one router gradients), #929 (FP32 routing probabilities), and #837 (sorted dispatch). Their actual patches retain the two gradient-only computations addressed here. This change preserves their training semantics and does not implement the sorted-dispatch proposal.
