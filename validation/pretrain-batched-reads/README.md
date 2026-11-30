# Batched native pretraining reads

Source: `b9ea5fef91e1bf140c4b490942956d43bcd1ae20` in
[`Afloat16/minimind`](https://github.com/Afloat16/minimind/commit/b9ea5fef91e1bf140c4b490942956d43bcd1ae20).
Base: `96de8920ad12d888fb5c1c8ab4a42065f4c2ed98`.

The change adds the PyTorch batch-fetch hook to `PretrainDataset`. The default
Arrow dataset and fast tokenizer fetch and encode a batch together. Scalar
token preparation remains shared, preserving BOS/EOS, truncation, padding,
label masking, duplicates and ordering. Custom scalar dataset overrides,
non-fast tokenizers, custom tokenizer calls, and formatted/transformed Arrow
datasets retain scalar processing.

## Production DataLoader measurement

`benchmark.json` contains all 32 measured runs, their CPU time, sampled RSS,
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
| 128 | 32 | 0.805016 s | 0.467836 s | 41.88% |
| 128 | 64 | 0.817732 s | 0.513069 s | 37.26% |
| 512 | 32 | 0.976944 s | 0.611372 s | 37.42% |
| 512 | 64 | 0.809094 s | 0.461504 s | 42.96% |

Every baseline/candidate pair has identical complete `input_ids` and `labels`
SHA-256. CPU time follows the same direction. Sampled process RSS is about
464–467 MiB in both lanes; memory reduction is not established. The loaders in
these timing runs start no worker processes. End-to-end model training, GPU
throughput, and multiworker throughput were not measured.

Measurements were made with the final source patch in the working tree before
the source commit was created. Therefore the raw `git rev-parse HEAD` value in
both lanes is the base revision. The separately recorded candidate source hash
`8484fa394d52b2816ee0145a8dd012098d9361daeb1930dc3490be2f71955990`
matches `dataset/lm_dataset.py` in the published source commit exactly. The
baseline source hash is
`7e6eb82f760d2e7db3cfbc60a74bed9a179b7d8667fd8b49e4a3c010391707ab`.

## Regression and native-worker validation

[GitHub Actions run 46362613239](https://github.com/Afloat16/minimind/actions/runs/46362613239)
checks out the exact source commit above using Python 3.12, PyTorch 2.6.0 CPU,
Transformers 4.57.6, Datasets 3.6.0, NumPy 1.26.4 and PyArrow 19.0.1. It passes
all six tests, including native default two-worker tensor collation and three
SGD steps through a real MiniMind model. All losses and updated weights are
bitwise equal to the scalar DataLoader reference. The full job log and step
summary are included here.

The same six tests against the baseline dataset source yield one failure and
five passes. The performance regression observes eight tokenizer calls for
three batches; the candidate makes three calls. The baseline's functional
checks pass, confirming that the patch changes work sharing rather than model
semantics.

Local scalar checks pass all five applicable tests; baseline yields one failure
and four passes. A separate local native-worker attempt could not create the
Unix socket required by PyTorch tensor IPC (`PermissionError: [Errno 1]
Operation not permitted`) and was interrupted with exit 130. That attempt is
retained under `diagnostics/`; native-worker success is established by the
GitHub runner, not by that local attempt.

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
