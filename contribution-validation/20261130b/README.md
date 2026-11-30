# Rollout log-probability reuse: validation evidence

Source: c4e209b0461b2375debff92c5762b889257f80a9, independently based on upstream 96de8920ad12d888fb5c1c8ab4a42065f4c2ed98.

Exact-source CI: https://github.com/Afloat16/minimind/actions/runs/46338370993

## Correctness

The unmodified rollout performs 7 model forward calls for 6 generated tokens. The fixed rollout performs 6. CI checks this failure on the original production code before restoring the exact source commit and running all six regression tests.

The tests exercise the repository tokenizer and real MiniMind models, including dense/MoE, greedy/sampled generation, cached/uncached generation, sampling warpers, EOS handling, the unchanged default return type, active-dropout fallback, bfloat16 autocast, and real GRPO/CISPO training steps. Training checks compare loss, nonzero gradients, and updated parameters against the full-forward scoring reference.

## Controlled CPU workload

The final comparison is rollout-diagnose-controlled-results.json. It runs the complete rollout on the same randomly initialized 28,976,640-parameter MiniMind configuration, two real tokenized prompts, two generations each, prompt width 104 and 256 new tokens.

Environment: Linux CPU 7 affinity; Torch 2.6.0+cpu; one intra-op and one inter-op thread; OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1. Each engine is warmed twice. Timed order is ABBAABBA, with A the original scoring path and B the reused-logprob path. Every run checks identical generated token IDs. Times include generation, scoring and decoding.

Median process CPU time: 10.463343972 s before, 9.597475198 s after (8.28% lower). The removed second scoring forward costs 1.008–1.127 s per rollout. Per-step log-softmax costs 0.014–0.020 s total; the original batched log-softmax costs 0.006–0.007 s.

Run after checking out this evidence branch:
```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BENCHMARK_CPU=7 python contribution-validation/20261130b/diagnose_rollout.py
```
Set BENCHMARK_CPU to a CPU permitted by your host. Timing results depend on hardware and workload. These are CPU measurements, not GPU benchmarks or trained-model quality claims.

## Exploratory measurements retained

The other rollout-benchmark*.json files preserve earlier tiny-model and native-model measurements. Some were noisy and one completion-heavy timing run showed a regression before all thread pools and warmup/order were controlled. They are retained to make the evidence complete; they are not the basis for the reported controlled comparison.

The native prompt-heavy run also records CPU tensor allocation peaks. A subsequent native completion-heavy profiler run finished six timing rounds but was killed with exit 137 during the post-timing stage, so it produced no usable memory result. Its observed timing stdout is saved separately. No memory result is claimed for that interrupted trial.
