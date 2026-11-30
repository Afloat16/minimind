# Native generation KV cache growth

Source commit: `26af01174bd73dda0bc7f46bd5fcc1bd97bbe97c`.
Independent upstream parent: `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`.

## Problem and implementation

Every decoded token currently concatenates each layer's complete key and value
prefix. This repeatedly allocates and copies the same history during native
generation. The change uses private per-generation storage with geometric
capacity growth, capped at the requested final cache length. Only newly produced
keys and values are appended between growth points.

The private storage is scoped to one `generate` call. Ordinary public `forward`
calls retain their original cache and autograd behavior. An externally supplied
cache is copied before extension, so later generations and in-place mutations of
an older returned cache remain independent. Returned caches remain ordinary
two-tensor tuples; an early EOS compacts any unused backing capacity. No custom
cache class or tensor metadata escapes through the public cache result.

The existing native generation API receives input IDs containing the cached
prefix and slices off `past_len` itself. The validation of an external cache uses
that existing calling convention.

## Actual allocation volume

A Torch dispatch counter runs the complete native generator with a real two-layer
H128 model, batch 4, prompt 128, completion 512 and vocabulary 6,400. It delegates
every operation to PyTorch and counts the real four-dimensional cache allocation
operations. It does not report instrumented timing as performance evidence.

| Cache allocation operation | Original | Changed |
| --- | ---: | ---: |
| Full-prefix concatenations | 2,044 | 0 |
| Capacity-buffer allocations | 0 | 12 |
| Cumulative allocation volume | 803,733,504 bytes | 5,763,072 bytes |

This is cumulative KV allocation volume, not peak process memory. Both generated
tokens and all final KV tensors match bitwise. The actual final backing storage is
the same size as the visible tensors in all four complete-generation workloads.

## Complete native generation timings

PyTorch 2.6.0+cpu, Python 3.12, fixed CPU 7, one intra-op and inter-op thread,
one full warmup per variant, ABBAABBA measured order. Both implementations use
identical weights, seeds, prompts, attention masks and sampling settings. Each
call includes prefill, sampling, every decode step, and the `return_kv` result.
The script switches the complete original or changed forward/generate methods
on the same dense model; these benchmarks do not use MoE class dispatch.

| Hidden/layers | Batch | Prompt/completion | Original CPU median | Changed CPU median | Observed reduction |
| --- | ---: | --- | ---: | ---: | ---: |
| 512/8 | 1 | 128/128 | 1.9836 s | 1.9133 s | 3.54% |
| 512/8 | 1 | 128/512 | 9.1826 s | 9.0247 s | 1.72% |
| 256/4 | 1 | 1024/1024 | 7.6138 s | 6.9764 s | 8.37% |
| 128/2 | 4 | 128/512 | 2.6449 s | 2.5488 s | 3.63% |

All generated-token and final-KV hashes agree bitwise across every timed sample.
Each raw record retains CPU and wall times, warmups, source hashes, final logical
bytes, actual storage bytes and every sample. The smaller differences are less
conclusive on a shared host; the allocation reduction is the direct mechanism.
These are CPU results, with no GPU speedup claim.

During a call, geometric growth can reserve up to roughly twice the currently
used cache length, always capped by the requested final length. Growth and
early-stop compaction can temporarily retain old and new buffers together.
This tradeoff avoids repeated prefix copies; it is not a claim of lower peak
memory for every early-stop workload. Returned caches are compacted.

## Correctness and native training

- Nine regression tests pass. The exact original has two failures and seven
  passes: the two FP32/BF16 native-generation allocation tests observe 13 cache
  allocations instead of the changed implementation's three. These are direct
  allocation assertions, not assertions that the original numerical output is
  wrong.
- Tests cover full-forward agreement, greedy and seeded sampling, prefix forks,
  independent subsequent generations, direct mutation of an old returned cache,
  `torch.save`/`torch.load(weights_only=True)`, early EOS compaction, training after
  inference, and a gradient-enabled cache retaining its autograd graph.
- Four complete native GRPO/CISPO training updates (FP32/BF16) compare both source
  implementations instantiated as separate full model trees with identical
  weights. Loss metrics, all 44 parameter gradients and all 44 updated parameter
  tensors match bitwise. The real rollout engine and trainer are called; a
  deterministic local reward function supplies varied rewards.
- Five additional native generation comparisons cover padded masks, train mode
  with dropout, three return sequences, BF16 autocast, disabled caching and an
  externally supplied FP32 prefix under BF16 autocast. Outputs and cache tensors
  agree bitwise; the external prefix remains unchanged.
- Syntax compilation and `git diff --check` pass.

Exact-source CI repeats the original allocation failure, all nine tests, native
training/mode comparisons, dispatched allocations and complete context generation:
https://github.com/Afloat16/minimind/actions/runs/46353218737

An initial validation harness incorrectly rebound the baseline model forward
onto a changed-source MoE module tree. Its class-identity check omitted the
baseline auxiliary loss. The corrected harness instantiates each full source's
own classes and loads identical state; the initial diagnostic is retained under
`experiments/` and is not reported as a production defect.

## Novelty and capacity

The audit includes all 40 author PRs in all states, 66 existing fork branches,
19 distinct fork model files, all 457 upstream commits, and upstream PR searches
for cache/KV/generation/preallocation. The 2024 commit
`02297df3c15871a1678fd5dc2eb5f0f87a35673e` introduced efficient single-token
cached decoding but still concatenated the complete prefix; its actual patch is
retained. Existing last-token projection and single-token SDPA changes are
different mechanisms. No prior geometric KV storage implementation was found.

At final audit the author has zero open MiniMind PRs. Four older prepared source
items and the three new items in this round reserve seven of the user's maximum
20 slots; no lower repository-specific cap was found.

## Reproduction

```sh
git show 96de8920ad12d888fb5c1c8ab4a42065f4c2ed98:model/model_minimind.py > original-model.py
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_inference_kv_cache_growth.py
python validate_kv_native_training.py --root /path/to/source --baseline-model original-model.py --output training.json
python measure_minimind_kv_allocations.py --root /path/to/source --baseline original-model.py --output allocation.json --cpu 0
python benchmark_minimind_kv_growth.py --root /path/to/source --baseline original-model.py --output context.json --case context --cpu 0
```

Use an available CPU. Repeat the benchmark with `--case short`, `--case long` and
`--case batch` for the other retained workloads.

The rejected early prototype attached growing storage to public cache tensors.
It was replaced to preserve external cache isolation and ordinary tuple-only
serialization. Its preliminary context measurement and exact prototype source
are kept under `experiments/`; those timings are not attributed to the final
source.
