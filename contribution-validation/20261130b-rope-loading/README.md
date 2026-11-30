# Automatic RoPE initialization after meta checkpoint loading

Source: https://github.com/Afloat16/minimind/commit/0520868f8649cd8f31c046788b0559c9c3bb5238
Independent parent: 96de8920ad12d888fb5c1c8ab4a42065f4c2ed98
Exact-source CI: https://github.com/Afloat16/minimind/actions/runs/46356331153
Validation branch: validation/20261130b-rope-loading (519b1879ffad0bec69d52b8c48e15305fafc8ae6)

## Observed failure and change

Transformers 5.22.2 materializes each non-persistent buffer after meta construction with empty_like storage before its missing-weight initialization pass. The storage has the correct shape but uninitialized values. MiniMind does not initialize its precomputed cosine/sine tables in that pass. Its existing first-forward check only recognizes a first cosine value of zero; nonzero garbage and NaN bypass it.

Eight ordinary save_pretrained/from_pretrained roundtrips in mini-rope-roundtrip-before.json, with no allocator modification, all loaded incorrect tables and produced NaN logits on the captured baseline run. Allocation contents are nondeterministic; this observation is not a promise that every original load fails. The separate regression tests check both complete tables before the first forward, independently of the fallback.

The source adds the model-specific _init_weights hook, calls the superclass hook, recomputes both configured RoPE tables, and copies each table only when that buffer has not already been marked initialized. It uses existing buffer objects/device/dtype and leaves non-persistent registration intact. The original forward check is retained exactly.

The final eight-load repetition restored both tables before the first forward and produced finite, bitwise-equal logits in every iteration. The recorded source SHA-256 matches this exact source.

## Loading lifecycle and preservation

Transformers 5.22.2 modeling_utils.py: _move_missing_keys_from_meta_to_device (the non-persistent-buffer loop), _initialize_missing_keys, _initialize_weights and initialize_weights explain the behavior. The non-persistent loop uses empty_like, then missing-weight initialization dispatches the model hook. Already loaded parameters and persistent buffers carry _is_hf_initialized. Module initialization flags avoid repeating initialization of completed modules. The per-buffer flag in this source additionally protects a loaded persistent cosine while a missing non-persistent sine still causes its parent to be initialized.

Transformers 4.57.6 uses its older initialization lifecycle and already loads the original tables correctly in this environment. All six regressions pass before and after on this version. The hook remains compatible with its module/per-buffer initialization markers.

Tests cover actual checkpoint saves/loads for ordinary RoPE and YaRN, FP32 and BF16; full logits equal those of the saved model with the loader's buffer dtype policy. A user-replaced cosine/sine pair retains object identity and exact values through load_state_dict, init_weights and forward. A subclass that persists only cosine retains its modified checkpoint cosine while restoring the missing sine; logits still match. Neither case simulates an allocator.

CPU-only verification; no CUDA, quantized loader, sharded distributed loader or throughput claim.

## Novelty and prior work

All 40 Afloat16 PRs in every state, all 69 current fork branches (20 distinct model sources), and 457 upstream commits were examined. No fork model contains a prior _init_weights/warmup_rope initialization hook. Upstream master remains the independent source parent above. Open Afloat16 PRs: 0; reserve 4 older source items and 4 new MiniMind items including this one, within the user's ceiling of 20. No lower repository quota was found.

Related closed PR #803 has a different proposed manual warmup:
- Its warmup_rope method is only invoked manually and tests freqs_cos.numel() == 0.
- The real loader's empty_like tables keep shape (128, 8) or (4096, 8): numel is 1024 or 32768, never zero. The manual guard cannot identify the observed normal-shaped uninitialized storage.
- #803 also removes the forward guard to avoid a graph break. That change is deliberately absent here.
- This source uses automatic checkpoint initialization and per-buffer flags to preserve already loaded values; #803 has neither.
The full relevant model diff is retained in mini-rope-pr803-model.patch.

PR #452 has identical head/base 3f1a7cc25b19a861cd1bd6ed313be526b9ecdaf8 and zero changed files; its body discusses longer context. #844/#965 modify MPS trainer paths, #855 addresses DDP buffer broadcast, and #863 addresses float16 attention-mask overflow. None implements this loading lifecycle fix. Upstream commit 1718e9a44dad4f17ac12adc1afddfa31d9c61bb5 introduced the existing first-element-zero fallback; it is preserved.

## Results and reproduction

Final regression file: tests/test_rope_initialization.py.
- Torch 2.15.0+cpu / Transformers 5.22.2: original 5 failed, 1 passed; final 6 passed.
- Torch 2.6.0+cpu / Transformers 4.57.6: original 6 passed; final 6 passed.
- Both exact-source CI matrix jobs independently repeat those gates plus eight actual loads. All pass.
- git diff --check and syntax compilation pass.

Run python -m pytest -q tests/test_rope_initialization.py after installing one pinned dependency pair. Run verify_minimind_rope_loading.py --root <checkout> --output <json> --cpu <allowed CPU> for the unmodified-allocator repetition.

Raw local and CI logs, strict JSON measurements, exact source patch, full fork audit and related PR patches are included. The earlier initial-loading log is retained as exploratory evidence; strict final JSON uses strings for nonfinite scalar values.

## Excluded prototype

An initial local prototype also removed the forward guard and tested fullgraph compilation. After reviewing #803's actual source, this direction was excluded as prior submitted work. The prototype model/tests and its logs/JSON are retained under excluded-prototype for provenance, not as claims about this final source. Final tests replace the two prototype compile checks with the two real buffer-preservation cases; no existing upstream test was removed. This source intentionally makes no graph-break or performance claim.
