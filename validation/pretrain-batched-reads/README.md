# Batched native pretraining reads

Source: `5265667c94788c2e88c0f25ae5a99d93319f6ab4` in
[`Afloat16/minimind`](https://github.com/Afloat16/minimind/commit/5265667c94788c2e88c0f25ae5a99d93319f6ab4).
Base: `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`.

The change adds the PyTorch batch-fetch hook to `PretrainDataset`. The default
Arrow dataset and fast tokenizer fetch and encode a batch together. Scalar
token preparation remains shared, preserving BOS/EOS, truncation, padding,
label masking, duplicates and ordering. Custom scalar dataset overrides,
non-fast tokenizers, custom tokenizer calls, and formatted/transformed Arrow
datasets retain scalar processing. The default batch path materializes its index
iterable once, accepting array, Tensor and generator batch samplers without an
ambiguous truth-value check; custom scalar fallbacks retain their original
iteration semantics.

## Production DataLoader measurement

`revised-benchmark.json` contains all 32 measured runs, their CPU time, sampled RSS,
output hashes, source hashes and runtime versions. Each run consumes all 1,367
records from the pinned first MiB of MiniMind's public `pretrain_t2t_mini.jsonl`
through the native `torch.utils.data.DataLoader` with default tensor collation.
The corpus is obtained without downloading the full 1.24 GB file.

The runs alternate baseline/candidate in ABBAABBA order after correctness and
warm-up passes. They use one Linux CPU (CPU 2), one PyTorch CPU thread,
`TOKENIZERS_PARALLELISM=false`, and `num_workers=0`. The timed work includes
complete DataLoader iteration. Dataset construction and model computation are
outside the timing. OS, Arrow and tokenizer caches are warm.

| Maximum length | Batch size | Baseline median | Candidate median | Elapsed reduction |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 32 | 0.806756 s | 0.450182 s | 44.20% |
| 128 | 64 | 0.808917 s | 0.461885 s | 42.90% |
| 512 | 32 | 0.890650 s | 0.489091 s | 45.09% |
| 512 | 64 | 0.915065 s | 0.446139 s | 51.25% |

Every baseline/candidate pair has identical complete `input_ids` and `labels`
SHA-256. CPU time follows the same direction. Sampled process RSS is about
464–467 MiB in both lanes; memory reduction is not established. The loaders in
these timing runs start no worker processes. End-to-end model training, GPU
throughput, and multiworker throughput were not measured.

Measurements were made with the final revision patch in the working tree before
that revision was committed locally. Therefore the raw candidate `git rev-parse
HEAD` value identifies the earlier local source commit `96c3b1d`, while the
baseline remains at the base revision. The separately recorded candidate source hash
`d1547ee6ba497b8ec2cf8717596ba2d29d1c5c7c957b29fb3f1e08c2fa5858ec`
matches `dataset/lm_dataset.py` in the published source commit exactly. The
baseline source hash is
`7e6eb82f760d2e7db3cfbc60a74bed9a179b7d8667fd8b49e4a3c010391707ab`.

## Regression and native-worker validation

[GitHub Actions run 46364436959](https://github.com/Afloat16/minimind/actions/runs/46364436959)
checks out the exact source commit above using Python 3.12, PyTorch 2.6.0 CPU,
Transformers 4.57.6, Datasets 3.6.0, NumPy 1.26.4 and PyArrow 19.0.1. It passes
all seven tests, including native default two-worker tensor collation and three
SGD steps through a real MiniMind model. All losses and updated weights are
bitwise equal to the scalar DataLoader reference. The full job log and step
summary are `github-actions-revised-dataloader.log` and
`github-actions-revised-result.json`.

The same seven tests against the baseline dataset source yield five passing
methods, one repeated-work failure, and one iterable-sampler method containing
two error subtests. The performance regression observes eight tokenizer calls
for three batches; the candidate makes three calls. The two errors are existing
Hugging Face scalar-index limitations for NumPy scalar and zero-dimensional
Tensor indices, not regressions in a previously supported path. The generator
case and the other functional checks pass. The pre-revision candidate instead
raised ambiguous-truth exceptions for array and Tensor batches; the exact
baseline/candidate observations are in `array-sampler-before-revision.json`.

Local revised scalar checks pass all six applicable tests; baseline yields
four passing methods, one failure and two errors inside the iterable-sampler
method. A separate local native-worker attempt could not create the
Unix socket required by PyTorch tensor IPC (`PermissionError: [Errno 1]
Operation not permitted`) and was interrupted with exit 130. That attempt is
retained under `diagnostics/`; native-worker success is established by the
GitHub runner, not by that local attempt. The earlier six-test CI run and
pre-revision benchmark remain here as historical evidence; the revised source,
revised CI run and revised benchmark supply the current claims.

The initial benchmark harness expected an unavailable optional `psutil`
package; the final harness reads RSS through `/proc/self/statm` using the
standard library. A later harness attempt completed all four timing cases but
failed while resolving `/proc/self/task/<namespace-pid>/children`; that log is
also retained. The final completed run uses `multiprocessing.active_children()`
to check remaining DataLoader workers and records an empty list. Only the final
completed run supplies the table above.

## Reproduction

Use the source checkout and a separate worktree at the base revision, with the
dependency versions above. Download the small pinned corpus prefix:

```sh
python download_corpus.py /absolute/path/pretrain-prefix.jsonl
```

Then run `benchmark.py` with an available Linux CPU (the recorded run used 2):

```sh
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python benchmark.py --baseline /absolute/path/base-checkout \
  --candidate /absolute/path/source-checkout \
  --corpus /absolute/path/pretrain-prefix.jsonl \
  --output /absolute/path/benchmark.json --cpu 2
```

Run regressions from the source checkout with:

```sh
python -m unittest discover -s tests -p test_pretrain_batch_loading.py -v
```

`corpus-origin.json` identifies the public dataset revision, range and digest.
The corpus text is not included in this branch. `novelty.json` and
`fork-audit.json` record the all-state author PR review and 72 fork branches
examined before publishing this source. This is one source improvement; the
validation and evidence branches are supporting material, not additional
contributions. No upstream PR or merge is claimed.
