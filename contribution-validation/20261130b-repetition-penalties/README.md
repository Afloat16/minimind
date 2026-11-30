# Native repetition penalty validation

Source: 977d9194262ffc6f14b0dc33ec9ab0dec4a03368
Independent parent: 96de8920ad12d888fb5c1c8ab4a42065f4c2ed98
Source branch: perf/batch-native-repetition-penalties-20261130b
Source model SHA-256: 9273d85df4c96a24a60c8cd16679487cf9354f68635e878cac2f9cef722a6070
CI: https://github.com/Afloat16/minimind/actions/runs/46366523251
Validation branch/head: validation/20261130b-repetition-penalties / 736f46053fa936e2619439d3cb35cdbba2f56fa0

## Scope and behavior

Native generate applies a repetition penalty by sorting every sample's full history with torch.unique at every generated token. The replacement gathers all batched history scores before any writes, applies the same sign-aware scaling, then scatters the scores back. Every occurrence of a repeated token gathers the same original value, so duplicate writes are identical and the token is penalized exactly once. Conversion to long preserves the previously accepted int32 token-input path.

The change affects calls with repetition_penalty different from 1.0. It does not change padding semantics, generation defaults, model weights or training forward/backward. It is separate from the existing padding-mask proposal 2ec9246, which retains the per-row sort.

## Functional and cost regressions

Ten tests execute actual MiniMind generation: FP32/BF16 models, int32/int64 input IDs, repeated token IDs, positive/negative/zero logits, penalties above/below/equal to one, greedy/sampled decoding, attention masks, multiple return sequences and caching disabled. Captured production sampling distributions/greedy scores match an independent scalar, distinct-token reference exactly.

The cost regression runs a real B8/R8 generation under PyTorch dispatch instrumentation. Original: 64 full-history unique operations. Changed source: zero. This guard is a cost regression, not a claim of changed token correctness. Original: 1 failed / 9 passed; changed source: 10 passed on both Transformers 4.57.6/Torch 2.6.0 CPU and Transformers 5.22.2/Torch 2.15.0 CPU. HF5 emits its existing rope_scaling deprecation warnings.

The exact-source CI repeats the before/after gate in both environments and compares whole B16/P256/R256 generation and final KV tensors using the same initialized model, seeds and original source. No downloaded model or service is required. Both matrix jobs completed successfully: 141673399189 and 141673399424. Both reproduce 1 failed / 9 passed on the original, pass all 10 on the exact source, and complete the B16/P256/R256 original/candidate token and final-KV comparison. Complete decoded CI logs are included.

## Complete-generation performance

Every sample measures actual generate from the prompt prefill through all requested completion tokens, including sampling, all model forwards and cache updates. The model has vocabulary 6400; weights are initialized once with fixed seeds, then reused across original/candidate methods. One PyTorch intra-op and inter-op thread is used. Every sample's full output IDs and final key/value tensors are hashed and match bitwise. CPU and wall times are retained; the confirmation also records thread CPU time.

### Initial CPU 7 series, retained in full

One warmup per variant, ABBAABBA. No rows are omitted because of their direction.

| Case | Hidden/layers | Batch | Prompt/completion | Penalty | Before CPU s | After CPU s | Apparent reduction |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| single | 512/8 | 1 | 128/128 | 1.1 | 1.836162 | 1.770055 | 3.60% |
| batch | 512/8 | 4 | 256/128 | 1.1 | 7.325789 | 6.916674 | 5.58% |
| context | 256/4 | 4 | 1024/256 | 1.1 | 7.635608 | 7.966131 | -4.33% |
| small_batch | 128/2 | 16 | 256/256 | 1.1 | 4.552681 | 4.683784 | -2.88% |
| small_batch-disabled | 128/2 | 16 | 256/256 | 1.0 | 3.971382 | 3.932754 | 0.97% |

These results vary across scenarios and the negative rows prompted a confirmation. The initial smaller-model screen is also retained separately. The apparent improvements for H512/L8 are not presented as reliable default-model gains.

### CPU 0 confirmation

Two warmups per variant, four symmetric blocks alternating ABBA and BAAB; 16 timed complete generations per case. CPU 0 avoids the separately reserved benchmark cores. The small batch case is H128/L2, 1,262,272 parameters, B16/P256/R256; the long-context case is H256/L4, 4,983,296 parameters, B4/P1024/R256. The disabled control uses the small batch configuration with repetition_penalty=1.0, where the changed branch does not run.

| Case | Before CPU s | After CPU s | Median-time reduction | Symmetric-block reductions |
| --- | ---: | ---: | ---: | --- |
| small_batch | 3.957151 | 3.611065 | 8.75% | 8.72%, 7.70%, 9.83%, 6.78% |
| context | 7.228291 | 7.208343 | 0.28% | -2.15%, 1.35%, -1.32%, 2.97% |
| small_batch-disabled | 5.173075 | 5.034282 | 2.68% | 2.47%, -1.64%, 8.69%, -8.97% |

Only the small-model batch improvement is treated as a measurable end-to-end gain: 3.9572 to 3.6111 CPU seconds, with all four symmetric blocks 6.78–9.83% faster (median block reduction 8.21%). The long-context result is within noise. The disabled control has a median block reduction of 0.42% and individual block variation close to plus/minus 9%, demonstrating shared-host timing variability. There is no default-model, default-UI or GPU speedup claim.

## Diagnostic decomposition

The separate profile script inserts only thread-CPU timestamps around the original forward and penalty blocks in actual generation. Completed B16 and B64 records show the sorting/indexing block's removal, while forward times explain most of the run-to-run variation. This instrumented series is diagnostic and not the headline performance measurement. Its final context case was interrupted when CPU7 was reassigned to another benchmark; the partial log is retained and excluded from quantitative conclusions. Potentially overlapping diagnostic timings are not used for the end-to-end gain claim. No profiler result is substituted for the uninstrumented whole-generation samples.

## Memory and limits

Gathered history scores occupy B x current-history-length elements, compared with processing one unique history at a time. The new path trades this temporary batched tensor for eliminating per-sample sorting and Python dispatch. All benchmark source hashes match the final source byte-for-byte. No quality improvement, GPU timing or actual PR/merge is claimed.

## Novelty and capacity

Forty author PRs in all states (all closed), seventy-five earlier fork branches, twenty-one distinct model source variants and 457 reachable upstream commits were reviewed. Every fork variant retained the per-row torch.unique penalty. The prior padding mask fix changes which tokens receive penalties; this proposal preserves that existing behavior and changes batch processing. Upstream #832 concerns text n-gram reward penalties, #912 greedy temperature, and #815 tutorials. No duplicate implementation was found.

Current author open PRs: zero. Four old source proposals plus six new MiniMind proposals including this one reserve ten positions, within the user's cap of twenty. No lower repository concurrent-open limit was found. Authorized PR creation is blocked by the integration's 403 response; a complete prefilled link accompanies the source record.
