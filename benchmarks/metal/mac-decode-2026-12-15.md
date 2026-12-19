# CPU and Metal decode on Apple M2 Max

These comparisons used the same 32 GiB Mac, Go 1.27.5, FP32 KV and
local GGUFs. Runs used eight threads unless indicated otherwise.
Other builds were active on the Mac. Compare
the two columns within a row. The absolute rates varied with host load.

## Follow-up on Ministral Q4_K_M and Q8_0

The control here includes the earlier full-row kernels and Metal scheduling
changes described below. Each pair used the same loaded model, input ID and
KV position. The rates are reciprocals of median decode-step times. The
paired change is the median of the individual ratios of old to new time,
so it can differ from the ratio of the two rates. Setup and prefill are
excluded. Small differences, particularly on Metal, varied with system load.

The 3B Q8_0 workload is a temporary **throughput proxy**. The local
Ministral 3B Q4_K_M checkpoint was requantized with
`gopherllm quantize "$source" "$temporary" Q8_0 --uniform --threads 4`.
The original Qwen3 4B Q8_0 checkpoint provides a second workload. Compare
only runs of the same file. These measurements do not assess quantization
quality.

As an independent CLI check, the two builds generated identical text
for 32 greedy tokens after a 28-token prompt on Ministral 3B Q4_K_M
and its Q8_0 proxy, comparing each backend with its own control. The
command below uses the same prompt. Set `limit=32` and `--bench-runs 1`.

### CPU with eight threads

The ARM64 Q4_K and Q6_K kernels load activation sums in pairs, start the
offset reduction earlier and clear the SDOT accumulators with immediate
zeros. For FP32 KV on Apple Silicon, the 32-query / 8-KV layout with
128-channel heads dispatches groups of four queries from 96 visible rows.
That schedule also benefits Q8_0. The Q8_0 row kernel stayed unchanged
after a two-row variant produced no consistent full-model gain.

| Model | Prefix | Before → after, steps/s | Paired change | Faster positions |
|---|---:|---:|---:|---:|
| Ministral 3B Instruct Q4_K_M | 160 | 34.12 → 36.50 | +6.52% | 38/40 |
| Ministral 3B Instruct Q4_K_M | 512 | 24.12 → 27.08 | +9.98% | 28/32 |
| Ministral 14B Reasoning Q4_K_M | 128 | 10.62 → 11.03 | +5.62% | 20/24 |
| Ministral 3B Q8_0 proxy | 512 | 21.84 → 22.19 | +1.10% | 22/32 |
| Qwen3 4B Thinking 2507 Q8_0 | 512 | 18.26 → 18.68 | +2.96% | 24/32 |

A local Go build overlay selected the old or new row kernels and attention
schedule. Each position alternated ABBA and BAAB order. Every materialized
logit matched bitwise. Run the kernel and attention checks with

```sh
CGO_ENABLED=0 go test ./internal/engine -cpu 8 -count=1 \
  -run '^Test(Q4KDecode.*|Q6KDecode.*|Q8_0Decode.*|MinistralF32AttentionSchedule)$' \
  -bench '^Benchmark(Q4KRowDecode|Q6KDecodeRow|MinistralF32AttentionSchedule)$'
```

### Metal with FP32 KV

The Q4_K_M graphs use two SIMD groups per threadgroup by default when
the specialized Ministral projection and Q6_K vocabulary are active.
Environment and calibration overrides still take precedence. The grouped
residual RMSNorm now covers 5,120 channels. Single-tile attention uses
the existing eight-row loop for spans up to 32. Q8_0 matvec and fused
gate/up unroll two iterations per lane.

| Model | Prefix | Before → after, steps/s | Paired change | Faster positions |
|---|---:|---:|---:|---:|
| Ministral 3B Instruct Q4_K_M | 8 | 100.09 → 100.81 | +1.35% | 18/24 |
| Ministral 3B Instruct Q4_K_M | 64 | 103.65 → 104.15 | +0.66% | 27/32 |
| Ministral 3B Instruct Q4_K_M | 160 | 99.71 → 100.47 | +0.25% | 18/32 |
| Ministral 14B Reasoning Q4_K_M | 64 | 29.46 → 29.41 | +0.87% | 21/32 |
| Ministral 14B Reasoning Q4_K_M | 160 | 29.81 → 30.21 | +1.29% | 23/32 |
| Ministral 3B Q8_0 proxy | 8 | 80.38 → 81.24 | +1.18% | 19/24 |
| Ministral 3B Q8_0 proxy | 64 | 80.36 → 82.25 | +1.73% | 27/32 |
| Ministral 3B Q8_0 proxy | 160 | 75.10 → 76.25 | +1.72% | 27/32 |
| Qwen3 4B Thinking 2507 Q8_0 | 64 | 66.98 → 67.60 | +1.17% | 24/32 |
| Qwen3 4B Thinking 2507 Q8_0 | 160 | 66.33 → 67.38 | +1.20% | 22/32 |

A local variant of `TestMetalConfiguredAttentionBenchmark` switched
between pipelines in ABBA order. Greedy tokens and checked residual,
normalized hidden and KV states matched bitwise at each position. The
first and last positions also matched on full logits. For Q8_0, both
the single projection and the fused gate/up paths switched together.
An earlier experiment that switched only gate/up was excluded.

Use the following tests for the shipped defaults, unpaired tail, fused
gate parity and calibration. Set `GOPHERLLM_METAL_DENSE_ROWS_PER_GROUP=4`
to isolate the previous group count on a Ministral Q4_K_M checkpoint.

```sh
go test -tags metal ./internal/engine -count=1 \
  -run '^Test(MetalDenseScheduleExact|MetalDenseQ8GateExact|MetalMinistralDecode|ChooseMetalDenseRows|MetalDenseRowsPerGroupParity)$'
```

## Initial CLI generation

The CLI generated identical text before and after the change on each
checkpoint. Four processes ran in ABBA order, each with three requests.
The table gives the median of the four warm `generated_tokens_per_second`
values per build, excluding the first request of each process. The ranges
overlap, particularly on Metal.

| Backend and checkpoint | Generated tokens per request | Before, tokens/s (range) | After, tokens/s (range) |
|---|---:|---:|---:|
| CPU, Stable Code Instruct 3B Q4_0 | 11 | 2.73 (2.64–3.37) | 4.54 (2.81–6.15) |
| Metal, Qwen3 4B Thinking 2507 Q8_0 | 64 | 60.22 (56.96–62.62) | 61.42 (59.36–64.76) |

Use the same model, build flags and backend on both revisions. The CPU
build used `CGO_ENABLED=0`. Set `limit=24` for Stable Code or `limit=64`
for Qwen3 and add `--metal` for the Metal build.

```sh
GOPHERLLM_KV_F16=0 "$binary" "$model" --threads 8 --mmproj '' \
  --prompt 'List the integers from 1 to 100, separated by commas.' \
  --temp 0 --top-k 1 --max-tokens "$limit" --bench --bench-json --bench-runs 3
```

## Initial fixed-input comparisons

Each measurement below timed one complete decode step, including the vocabulary
projection. Loading, prompt prefill and the output comparisons ran outside
the timed region. The tables report the reciprocal of the median step time
and the median of the per-position speed ratios. These two statistics can
differ when timings vary.

### Metal

The dense decoder can submit the first layer while the CPU encodes the
remaining layers. Compact Qwen3 retains its three-layer first submission.
Short FP32 attention processes full groups of eight positions in order
through 256 visible positions. At widths 1,024, 2,560, 3,072 and 4,096,
the fused residual RMSNorm keeps each thread's values across the reduction.
The generic pipelines remain available for other shapes and as fallbacks.

Each of 32 fixed token positions ran in ABBA order with a repeat penalty
of 1.1. The control used the earlier schedule, including early submission
on Ministral with a Q6_K head. Greedy choices matched and the residuals,
normalized hidden states and new KV rows matched bit for bit.

| Model | Prefix | Before → after, steps/s | Median paired gain | Faster positions |
|---|---:|---:|---:|---:|
| Ministral 3B Instruct Q4_K_M | 64 | 94.30 → 96.77 | 2.62% | 20/32 |
| Ministral 3B Instruct Q4_K_M | 160 | 80.89 → 85.49 | 7.45% | 24/32 |
| Qwen3 4B Thinking 2507 Q8_0 | 64 | 55.31 → 57.84 | 3.16% | 24/32 |
| Hermes 3 Llama 3.2 3B Q4_K_M | 64 | 78.50 → 86.48 | 9.97% | 29/32 |
| LittleBit Qwen3 8B | 64 | 45.69 → 47.99 | 4.26% | 32/32 |

Set `model` to the GGUF path and run the paired comparison with

```sh
GOPHERLLM_DENSE_SCHEDULE_AB=1 GOPHERLLM_NO_METAL_WARMUP=1 \
  GOPHERLLM_ATTENTION_MODEL="$model" GOPHERLLM_ATTENTION_DEPTH=64 \
  GOPHERLLM_KV_F16=0 go test -tags metal ./internal/engine \
  -run '^TestMetalConfiguredAttentionBenchmark$' -count=1 -v
```

For a CLI comparison, set both `GOPHERLLM_METAL_DENSE_OVERLAP=0` and
`GOPHERLLM_METAL_DENSE_UNROLL=0` for the control. Leave both unset for
the new defaults.

### ARM64 CPU

The single-token SDOT kernels for Q4_0 and Q4_1 now reduce complete rows
in registers. Fused Q4_0 projections with FP32 activations keep the four
scalar accumulators in NEON lanes. Q6_K uses bit insertion for its upper
two bits, and Q6_K and Q8_0 widen binary16 scales directly.

A local comparison linked the row kernels from `2d88991` alongside the
new ones using a Go build overlay. The test used the same model mapping,
16 prefix tokens and fixed input IDs, alternating ABBA and BAAB at
successive positions. All materialized logits matched bitwise.

| Model | Before → after, steps/s | Median paired change | Faster positions |
|---|---:|---:|---:|
| Stable Code Instruct 3B Q4_0 | 9.36 → 15.90 | +73.47% | 16/16 |
| Stable Code Instruct 3B Q4_0, higher host load | 3.13 → 5.74 | +80.61% | 31/32 |
| Ministral 3B Instruct Q4_K_M | 33.07 → 32.43 | −0.68% | 18/48 |
| Qwen3 4B Thinking 2507 Q8_0 | 20.17 → 19.75 | +0.37% | 27/48 |

The last two models showed no consistent full-step gain at eight threads.
At two threads Qwen3 improved at 13 of 16 positions (9.70 → 9.91 steps/s,
median paired gain 4.47%). Ministral improved at 7 of 16 positions
(10.07 → 10.35 steps/s, median paired change −4.54%) as host load rose.
For 3,072 columns the isolated Q6_K and Q8_0 row medians fell from
155.82 to 149.44 ns and 71.08 to 65.59 ns, respectively.

The Gemma logit softcap now uses the same worker-pool implementation
as Inkling for vocabularies of at least 32,768 entries. It runs after
the output projection on either backend. The scalar fallback remains
active for smaller vectors and single-thread runs.

Run the numerical tests and isolated benchmarks on ARM64 with

```sh
CGO_ENABLED=0 go test ./internal/engine -cpu 8 -count=3 \
  -run '^Test(LegacyQ4Decode.*|Q4_0FP32BitExact|Q6KDecode.*|Q8_0Decode.*|GemmaLogitSoftcapAfterProjection)$' \
  -bench '^Benchmark(LegacyQ4DecodeRow|Q4_0FP32Row|Q6KDecodeRow|Q8_0DecodeRow|GemmaLogitSoftcap)$' -benchmem
```
