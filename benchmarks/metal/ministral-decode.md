# Ministral Metal performance

## Decode at 8,192 visible positions

The Metal decoder uses 256-position attention blocks once at least 8,192
positions are visible for the dense Ministral 3B geometry (3,072 hidden
channels, 32 query heads, eight KV heads). The paired query heads still
share each K/V read. With an 8,192-token prefix, the first decode step
sees 8,193 positions and writes 33 partial records per head, down from
257. The default shared KV cache and all softmax accumulators use FP32.
[Flash-Decoding](https://pytorch.org/blog/flash-decoding/) ·
[MLX Metal GQA](https://github.com/ml-explore/mlx/pull/4077)

The final A/B runs used Ministral 3B Q4_K_M on an M2 Max. Each of 32
fixed decode positions used ABBA order in one loaded process. These
are the reciprocals of median step times, excluding prefill and loading.

| Prefix | Visible positions at first step | 32-position → 256-position blocks (decode tokens/s) |
| ---: | ---: | ---: |
| 8,191 | 8,192 | 55.6 → 60.8 |
| 8,192 | 8,193 | 54.9 → 60.4 |

A separate run at an 8,192-token prefix measured 54.6 → 60.1 tokens/s.
All runs selected identical greedy tokens at each timed position and
in a separate 32-token autoregressive continuation. Changing the block
width changes the FP32 summation order. The worst relative L2 error in
the checked logits and live state was 1.61e-6. A synthetic test covers
exact block sizes, partial tails, and shifted sliding windows.
[Other tested block sizes and merge strategies](optimization-experiments.md#gqa-scheduling-and-split-width-at-an-8k-prefix)

```sh
GOPHERLLM_ATTENTION_WIDE_AB=1 GOPHERLLM_NO_METAL_WARMUP=1 \
  GOPHERLLM_ATTENTION_MODEL=/path/to/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf \
  GOPHERLLM_ATTENTION_DEPTH=8192 go test -tags metal ./internal/engine \
    -run '^TestMetalConfiguredAttentionBenchmark$' -count=1 -v
```

Set `GOPHERLLM_METAL_DENSE_WIDE_ATTENTION=0` to disable the 256-position
schedule. At 8,192 visible positions the original tiles contain 32 positions.

### Command-buffer timing at 8,192 positions

The M2 Max ran 192 consecutive greedy Metal steps with an 8,192-token
prefix, FP32 KV and eight CPU threads. The median time from CPU encoding
through command completion was 17.19 ms. Encoding took 0.72 ms and the
GPU command window took 15.71 ms at the median. GPU command windows
covered 92.6% of the interval from the first GPU start to the last GPU
end. The median gap between GPU commands was 1.63 ms.

Instruments' Metal System Trace stalled while saving. The figures come
from `GPUStartTime` and `GPUEndTime` read after each command buffer
completed, with host timestamps around encoding and completion. GPU
command windows include the dispatches and barriers inside each submission.
This run provides the host/GPU timing split. It did not capture
per-kernel utilisation or memory-controller bandwidth.

### Shared FP16 KV cache

`GOPHERLLM_KV_F16=1` selects FP16 cache rows. Eligible dense Metal models
borrow the pinned Go cache directly for prefill, decode and speculative
verification. Queries, projected activations and softmax accumulation stay
in FP32. Cache publication after a prefill chunk retains its cancellation
boundary. On Apple Silicon, `--auto` selects FP16 for the measured
Ministral 3B and 14B geometries with 4,096–16,384 reserved KV positions.
`GOPHERLLM_KV_F16=auto` makes the same choice without a calibration run.

Two serial runs used the mapped Ministral 3B Instruct Q4_K_M checkpoint
on the M2 Max with eight CPU threads. Each run prefilled 8,192 tokens in
independent caches, warmed both routes and timed 64 matched decode steps
with alternating order. Decode rates are the reciprocals of median
step times and include the greedy head with a repeat penalty of 1.1.
macOS reported no recorded thermal warnings before or after the runs.

| Run | FP32 → FP16 decode tokens/s | FP32 → FP16 p95 decode step | FP32 → FP16 prefill wall time |
| ---: | ---: | ---: | ---: |
| 1 | 60.57 → 67.10 | 16.67 → 15.04 ms | 25.90 → 22.88 s |
| 2 | 60.30 → 66.79 | 16.74 → 15.10 ms | 25.92 → 22.87 s |

Using the normal runner allocation path with `GOPHERLLM_KV_F16=0`
versus `auto` gave 60.30 → 66.89 tokens/s and 16.72 → 15.11 ms at p95
with the same 8,192-token prefix and 64 decode steps. The test confirmed
that the two requests actually used FP32 and FP16 respectively and
produced the same 64-token continuation.

A follow-up at 4,096 prefilled positions using the updated 64-position
FP16 tiles measured 69.89 → 76.93 decode steps/s. The KV payload for
4,160 reserved positions fell from 845 to 422.5 MiB. All 64 fixed-input
predictions and all 64 autoregressive tokens matched. The maximum
relative L2 difference in the decode logits was `5.77e-4`. A separate
run through the normal workspace policy selected FP16 under `auto`,
measured 69.62 → 76.35 steps/s and reproduced the same token parity.
The automatic policy starts at 4,096 reserved positions.

The KV payload for 8,256 allocated positions fell from 1,677 to 838.5 MiB.
This measures cache storage and excludes weights, padding and scratch
buffers. Prefill timings reflect the fixed initialisation order in the
test. Decode is the interleaved comparison.

Both formats chose the same top token at all 64 fixed-prefix positions
and in a separate 64-token autoregressive continuation in each run.
The maximum relative L2 distance of the decode logits was `1.34e-3`.
The synthetic test also compares FP16 Metal with FP16 CPU and covers
sliding windows, prefix replacement, cancellation and CPU fallback.

Two control runs with a 1,024-token prefix measured 84.50 → 86.28 and
84.85 → 87.09 tokens/s with forced FP16. Both 64-token continuations
matched. The relative logit L2 distance of `3.03e-3` exceeded the
`2e-3` test threshold. The automatic policy keeps FP32 at this length.

Set `GOPHERLLM_METAL_DENSE_F16_KV=0` to compare with the fallback while
retaining FP16 cache storage.

```sh
GOPHERLLM_NO_METAL_WARMUP=1 GOPHERLLM_MINISTRAL_F16_KV_STEPS=64 \
  GOPHERLLM_MINISTRAL_F16_KV_POLICY_AB=1 \
  GOPHERLLM_MINISTRAL_F16_KV_MODEL=/path/to/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf \
  go test -tags metal ./internal/engine -run '^TestMetalMinistralF16KV$' -count=2 -v
```

### HTTP comparison at four prompt lengths

On 2026-12-04, two loopback Metal servers on an M2 Max with 32 GiB ran
the same Ministral 3B Instruct Q4_K_M weights and eight threads. They used
`GOPHERLLM_KV_I8=0` and `GOPHERLLM_KV_F16=0` or `1`. The harness cleared
the model's prompt cache before each request. The API reported zero reused
prompt tokens for all 24 measured requests.

The [paired evaluator](../../cmd/gopherllm-eval/README.md) warmed each setup
once at each length, then ran three measured pairs with alternating request
order. Each request generated 64 tokens at temperature zero. The figures
below are medians. HTTP decoding uses the interval between the first and
last content chunks. TTFT measures the interval from request to first content.

| Prompt tokens | HTTP decode, FP32 → FP16 (tokens/s) | Change | TTFT, FP32 → FP16 (s) | Sampled peak RSS, FP32 → FP16 (GiB) |
| ---: | ---: | ---: | ---: | ---: |
| 520 | 68.19 → 74.58 | +9.4% | 1.13 → 0.98 | 1.78 → 0.97 |
| 2,056 | 65.79 → 68.72 | +4.5% | 4.23 → 4.24 | 2.09 → 1.12 |
| 4,104 | 57.15 → 66.08 | +15.6% | 11.09 → 10.20 | 2.45 → 0.52 |
| 8,200 | 48.39 → 54.53 | +12.7% | 36.35 → 28.47 | 2.51 → 1.34 |

All 12 pairs returned identical text and included both `CEDAR-47` and
`north gate`. Each prompt asked for a visitor bulletin using an opening
harbor field note placed before unrelated archive entries. At 8,200 tokens
the server log independently measured 49.15 → 55.38 decode tokens/s.

System-wide swap usage rose from 13.69 to 23.67 GiB during the run, including
manifest hashing, and individual request times varied. RSS reflects the
resident pages attributed to each process at 100 ms intervals. Paging and
shared mappings affect these values.

A separate run of `TestMetalMinistralF16KV` used the normal workspace policy
at 4,096 prompt tokens with 32 paired decode steps. The test confirmed the
cache formats directly. For 4,128 reserved positions, the KV payload fell
from 838.5 to 419.25 MiB. The reciprocal of the median step time improved
from 45.48 to 47.73 steps/s, while p95 step time rose from 30.37 to 35.15 ms.
All 32 greedy continuation tokens matched and the maximum relative L2 error
in the sampled decode logits was `5.54e-4`.

### Offline LoRA export and inference

On 2026-12-04, `gopherllm merge-lora` applied a synthetic rank-one adapter to
`blk.0.attn_output.weight` (Q4_K) and `blk.25.ffn_down.weight` (Q6_K) in the
LM Studio Community Ministral 3B Instruct 2512 Q4_K_M checkpoint. For each
target the adapter used alpha 1, with A coefficients `((17*j)%19 - 9)/256`
for column `j` and B coefficients `((11*i)%23 - 11)/64` for row `i`. All 234
untouched tensor payloads matched byte for byte. The exporter preserved the
source metadata and wrote the default GGUF alignment explicitly. The source
had already been opened in a smoke run, and the OS page cache was left in place.

On the M2 Max with 32 GiB, the merge took 24.81 s. Darwin `time -l` reported
2.05 GiB peak RSS, 37.3 MiB peak physical footprint, 131,103 process page
faults and zero process swaps. RSS includes resident pages of the mapped
source. During the merge, system-wide `vm_stat` counted 146,032 page-ins,
6 page-outs, 120 swap-ins and zero swap-outs. System swap usage was about
21.73 GiB at both snapshots.

`gopherllm-eval` compared the base and exported Q4_K_M files over loopback
with Metal and eight CPU threads. It ran one warm-up and three measured pairs
per fixture, clearing prefix reuse before every request. All 24 measured
requests passed the four fixture predicates. Six of twelve pairs had identical
text. The summary and long-context answers changed while still passing, so
the result establishes fixture correctness for this synthetic adapter.

Process peak RSS through the end of inference was 587.4 MiB for the base and
582.9 MiB for the merged model. The servers recorded 46 and 63 Mach page-ins
during the evaluation window including warm-ups. Inside the measured requests,
they recorded zero and one respectively. The system-wide window included
28,394 swap-ins and zero swap-outs. FP16 and BF16 reference tests verify the weight
arithmetic on synthetic matrices. The real-model run uses direct Q4_K_M
merge and requantizes only changed blocks.

## Shared FP32 KV setup

The dense decoder binds page-aligned Go K/V buffers before setting up
each Metal layer. The layer allocates staging buffers only when the
shared binding is unavailable. At 8,192 reserved positions, this avoids
52 temporary 32 MiB buffer allocations for the Ministral 3B geometry.
The host cache still holds 1,664 MiB of KV payload.

On the M2 Max, each A/B run alternated 12 warmed constructors per variant
using the same mapped Ministral 3B Instruct Q4_K_M weights, aligned FP32
cache and eight CPU threads. Only decoder construction is timed.

| Reserved KV positions | Bind after layer setup → bind before, run 1 | Run 2 |
| ---: | ---: | ---: |
| 128 | 1.326 → 1.071 ms | 1.358 → 1.088 ms |
| 8,192 | 1.650 → 1.079 ms | 1.631 → 1.090 ms |

Both variants borrowed the cache in all 26 layers. The median change in
physical footprint immediately after construction was about 1.09 MiB
in both variants. That reading describes the completed constructor.
The regression test also checks prefill, decode and readback with a mix
of shared and staged layers and with all layers explicitly staged.

Run the constructor test below on the current revision. For a comparison
with `4d8b9f5`, run the same test file there in a separate checkout.

```sh
GOPHERLLM_NO_METAL_WARMUP=1 GOPHERLLM_MINISTRAL_KV_BIND_CONTEXT=8192 \
  GOPHERLLM_MINISTRAL_KV_BIND_MODEL=/path/to/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf \
  go test -tags metal ./internal/engine -run '^TestMetalMinistralKVBindSetup$' -count=2 -v
```

## Mistral and Ministral Metal decode with Q4_K and Q6_K

The dense decoder selects specialized projections for the 26-layer 3B and
40-layer 14B and 24B shapes with 32 query heads and eight KV heads.
Their respective FFN widths are 9,216, 16,384 and 32,768. The Q4_K
matrix-vector and fused gate/up kernels alternate between two pairs of FP32
accumulators. They mask the high nibble in place and multiply its scale by
1/16. For Q6_K, sixteen SIMD lanes share each 256-weight block. Each half
goes to eight lanes. For a full step with a Q6_K vocabulary, Metal starts
the first layer while the CPU encodes the remaining layers on the same queue.

The M2 Max comparison used the LM Studio Community Q4_K_M checkpoints,
eight CPU threads, 64 or 512 prompt tokens and 32 fixed decode positions. Each
position ran in ABBA order on the same mapped model with greedy selection
and a repeat penalty of 1.1. Rates are the reciprocals of median step
times. The paired gain is the median of the per-position speed ratios.
Background load varied, so compare the two paths within each row.

| Model | Prefix | KV | Previous → optimized steps/s | Paired gain | Faster positions |
| --- | ---: | --- | ---: | ---: | ---: |
| Ministral 3B Instruct | 64 | FP32 | 73.96 → 81.40 | +8.52% | 29/32 |
| Ministral 3B Instruct | 64 | FP16 | 81.32 → 91.79 | +9.72% | 28/32 |
| Ministral 3B Instruct | 512 | FP32 | 81.89 → 91.42 | +12.17% | 32/32 |
| Ministral 14B Reasoning | 64 | FP32 | 25.87 → 29.35 | +11.40% | 32/32 |
| Ministral 14B Reasoning | 64 | FP16 | 19.17 → 22.93 | +12.51% | 25/32 |
| Ministral 14B Reasoning | 512 | FP32 | 25.82 → 28.24 | +9.47% | 30/32 |

All fixed-input greedy choices and all six 32-token autoregressive
continuations matched. Reordering the FP32 additions changes rounding.
Maximum measured relative L2 error across checked states and logits was
`1.24e-6` with FP32 KV and `4.91e-5` with FP16 KV. A second check with the
CLI generated identical 65-token counting sequences for both checkpoints.

Mistral Small 24B (2501) uses the `llama` architecture in the Ollama
Q4_K_M file. At 64 prompt tokens and FP32 KV, the same comparison on
that checkpoint measured **15.77 → 17.87 steps/s**. The median paired
gain was 11.84%. The specialized projections won at all 32 positions.
All fixed-input choices and the 32-token continuation matched, with a
maximum relative L2 difference of `6.49e-7`.

To repeat the paired comparison, set `model` to the GGUF file and use
`GOPHERLLM_KV_F16=0` or `1`.

```sh
GOPHERLLM_MINISTRAL_DECODE_AB=1 GOPHERLLM_NO_METAL_WARMUP=1 \
  GOPHERLLM_ATTENTION_MODEL="$model" GOPHERLLM_ATTENTION_DEPTH=64 \
  GOPHERLLM_KV_F16=0 go test -tags metal ./internal/engine \
  -run '^TestMetalConfiguredAttentionBenchmark$' -count=1 -v
```

In normal use the optimized route is automatic. Set
`GOPHERLLM_METAL_MINISTRAL_DECODE=0` to restore the previous path. Disabling
the dense vector kernels, split sums or word header also selects the
previous path. Unaligned Q4_K views use the original byte loader.

## Q4_K header loads and attention merge

The Q4_K decode projections load an aligned block header as one vector
and unpack its scales and minima in integer registers. The original
loader covers unaligned offsets or an unavailable specialized pipeline.
For long attention, SIMD lanes find the maximum over the partial tiles
in parallel. The weighted sum keeps its existing FP32 accumulation order.
The parallel maximum starts at 32 attention tiles.

The M2 Max comparison used the two mapped Q4_K_M checkpoints with eight
CPU threads, F32 KV, 32-position attention blocks, 32 fixed decode
positions and a repeat penalty of 1.1. At each position it measured
the modes in ABBA order after warmup.
The rates are the reciprocals of the median step times, including the
greedy vocabulary head. Values exclude model loading and prefill.

| Checkpoint | Prefix tokens | Original → optimized header and merge (decode tokens/s) |
| --- | ---: | ---: |
| Ministral 3B Instruct | 128 | 88.5 → 89.7 |
| Ministral 3B Instruct | 1,024 | 80.9 → 83.4 |
| Ministral 3B Instruct | 8,192 | 50.4 → 55.1 |
| Ministral 14B Reasoning | 128 | 26.7 → 27.5 |
| Ministral 14B Reasoning | 4,096 | 22.7 → 23.9 |

Every greedy choice and every checked residual, normalized state and
new KV row matched bitwise. The synthetic tests also compare
materialized logits across short spans and a shifted sliding window.

```sh
GOPHERLLM_DECODE_KERNEL_AB=1 GOPHERLLM_NO_METAL_WARMUP=1 \
  GOPHERLLM_ATTENTION_MODEL=/path/to/model.gguf GOPHERLLM_ATTENTION_DEPTH=8192 \
  go test -tags metal ./internal/engine \
    -run '^TestMetalConfiguredAttentionBenchmark$' -count=1 -v
```

Set `GOPHERLLM_METAL_DENSE_Q4_WORD_HEADER=0` or
`GOPHERLLM_METAL_DENSE_PARALLEL_MAX=0` to select the corresponding
previous kernel in a normal run.

## Prefill and greedy decode throughput

The 2026-12-01 M2 Max runs used local Q4_K_M checkpoints, eight CPU
threads, F32 KV, 64 fixed decode steps and a repeat penalty of 1.1.
Prefill includes the final vocabulary projection. Load time and warmup
are outside the timing.

On the 32-query-head and 8-KV-head geometry, the concurrent Metal
encoder now overlaps independent projections in generation blocks that
use matrix kernels. The 16-token tile also handles a full 16-token block.
At 27 prompt tokens the process order was serial, concurrent, concurrent,
serial, with three warm samples per process.

| Checkpoint | Prompt tokens | Prefill, serial → concurrent (tokens/s) | Decode with concurrent prefill (tokens/s) |
| --- | ---: | ---: | ---: |
| Ministral 3B Instruct | 27 | 397.0 → 466.3 | 85.5 |
| Ministral 14B Reasoning | 27 | 120.8 → 136.4 | 26.3 |

Both schedules produced bitwise identical logits, residual state and KV
after decode, and the same 64 greedy selections in every repetition.
With a 128-token cached prefix and 27 new tokens, the isolated prefill
body reached 398.8 → 466.9 tokens/s on 3B and 123.4 → 138.5 on 14B.

With 128 prompt tokens, the final 3B build measured 833.2 prefill and
85.4 decode tokens/s. The 14B medians varied by measurement window.
The first baseline reached 214.7 prefill and 26.1 decode tokens/s, and
the first final-build run reached 200.8 and 24.6. A separate ABBA build
comparison gave 184.8 → 187.5 prefill and 21.6 → 21.3 decode tokens/s.
The sample ranges overlapped and outputs matched bitwise, so the 128-token
measurements show no consistent build effect.

```sh
GOPHERLLM_NO_METAL_WARMUP=1 GOPHERLLM_MINISTRAL_MODEL=/path/to/model.gguf \
  GOPHERLLM_MINISTRAL_DECODE_CONTEXT=128 GOPHERLLM_MINISTRAL_DECODE_STEPS=64 \
  GOPHERLLM_MINISTRAL_DECODE_REPS=5 go test -tags metal ./internal/engine \
    -run '^TestMinistralConfiguredDecode$/^greedy$' -count=1 -v
```

For the 27-token comparison, use
`GOPHERLLM_MINISTRAL_DECODE_CONTEXT=27` and
`GOPHERLLM_MINISTRAL_DECODE_REPS=3`. Alternate the default with
`GOPHERLLM_METAL_CONCURRENT_PREFILL=0`.

## Vocabulary selection in cached chat requests

This comparison ran on an M2 Max with 32 GiB RAM, macOS 27.2, and Go
1.25.3 on 2026-10-24. It used `Ministral-3-3B-Instruct-2512-Q4_K_M.gguf`
and the vocabulary selection from `afa18b1` as its baseline. Both modes
ran in the same loaded Runner with the same projection kernels.

Each repetition warms one request, then alternates the original and parallel
vocabulary reductions in ABBA order for four cycles. Settings: eight threads,
Metal, four SIMD groups per projection threadgroup, F32 KV, Q8 CPU activations,
core prefault, no prepared weights, temperature zero, repeat penalty 1.1 and
seed 41. The prompt is:

> Erkläre in fünf Sätzen, wie ein Computerprogramm ausgeführt wird.

Its 27 prompt tokens are fully reused after warmup. Every request emits 64
tokens. The rates below are 64 divided by the median decode time of eight
requests per mode, excluding loading and prefill. As in `GenerationStats`,
the first token can use the logits already retained at the prompt boundary.

| Run | Original selection | Parallel selection | Throughput gain |
| --- | ---: | ---: | ---: |
| 1 | 74.86 tokens/s | 75.84 tokens/s | 1.31% |
| 2 | 74.72 tokens/s | 75.13 tokens/s | 0.55% |
| 3 | 57.14 tokens/s | 58.96 tokens/s | 3.20% |

Host load increased in the third run. Immediately after it, the ANE compiler
used about 92% of one CPU core, simulator/rendering processes were active and
14.6 GB of swap was occupied. Both selection modes slowed down. The load
observations alone leave the cause uncertain.

[All 48 request measurements](m2-max-ministral3b-generation-2026-10-24.csv)
include token and state digests. Generated text, token IDs, residual vectors
and resident KV values were bit-identical across both modes. The decoder still
borrows 470605824 bytes of additional mapped projections and copies zero weight
bytes, preserving the earlier 448.8 MiB saving. The new partial-winner buffer
contains 256 bytes for this vocabulary; driver allocation overhead is separate.

### Vocabulary selection on fixed decode inputs

After the requests, each of the 64 generated tokens is replayed at its own
position in ABBA order. All four calls overwrite the same cache row and must
select the same next token. Each sample averages two calls per mode; timings
include the complete decoder, output projection and token selection. This
limits drift between the two modes without relying on a cached final token.
These are fixed-input measurements, separate from the chat rates above.

| Run | Original median | Parallel median | Median paired saving |
| --- | ---: | ---: | ---: |
| 1 | 13.622 ms | 13.471 ms | 133 µs |
| 2 | 14.451 ms | 14.320 ms | 139 µs |
| 3 | 14.784 ms | 14.528 ms | 219 µs |

[All 192 paired measurements](m2-max-ministral3b-decode-pairs-2026-10-24.csv)
are retained. The paired saving is the median of each input's time difference,
so it need not equal the difference between the two medians.

### Reproducing the vocabulary selection runs

```sh
GOPHERLLM_MINISTRAL_MODEL=/path/to/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf \
  CGO_ENABLED=1 go test -tags metal ./internal/engine \
    -run '^TestMinistralConfiguredGeneration$' -count=3 -v
```

`MINISTRAL_GENERATION_JSON` records the request samples and
`MINISTRAL_DECODE_PAIRS_JSON` records the fixed-input pairs. Set
`GOPHERLLM_METAL_DENSE_PARALLEL_ARGMAX=0` outside this test to select the
previous reduction. Small vocabularies retain it automatically.

The test uses a cached short prompt. Longer contexts, cold loading, paging,
sampling and competing GPU work can change throughput. Exploratory request
comparisons fluctuated under background load.

## Short prompt blocks on Metal

Ministral now keeps generation prefill blocks of 1–15 tokens in one Metal
submission. In 9–15-token blocks, the projection kernels reuse packed weights
across tiles of up to eight tokens. This also covers short chat appends and
small remainders after the last full prompt chunk.

The measurements on 2026-12-01 give warm medians in milliseconds on an M2
Max for each checkpoint's Q4_K_M GGUF. The two routes alternated in one loaded process
with four measured samples per route and eight CPU threads. Each run used
the same 128-token prefix and produced the final hidden state. Loading,
initial prefix calculation, and the vocabulary head were outside the
timed window.

| Appended tokens | Ministral 3B Instruct, mixed → resident | Ministral 14B Reasoning, mixed → resident |
| ---: | ---: | ---: |
| 1 | 30.6 → 16.6 | 91.4 → 59.8 |
| 2 | 46.3 → 17.5 | 120.4 → 70.5 |
| 4 | 74.1 → 33.9 | 213.2 → 142.8 |
| 8 | 116.0 → 62.6 | 368.7 → 269.0 |
| 15 | 226.9 → 106.3 | 820.6 → 430.4 |

With FP32 activations, the two routes chose the same greedy token in all
20 cases across both models, including the zero-prefix cases. The largest
relative logit L2 difference was 2.34e-5. Default Q8 activations on the old
mixed CPU/GPU route changed the greedy choice in five of the ten fixed-ID
zero-prefix cases. The resident route matched the FP32 choice in those
cases. Both defaults chose the same token in every measured append case.

The initial resident implementation still streamed the weight matrix
separately for each token at batch sizes 9–15. For a 15-token append its
median was 178 ms on 3B and 715 ms on 14B. These were measured in an earlier
window with higher host load. The first 14B timing attempt was discarded
after an unrelated Xcode/Simulator build saturated the host.

```sh
GOPHERLLM_NO_METAL_WARMUP=1 GOPHERLLM_MINISTRAL_MODEL=/path/to/model.gguf \
  go test -tags metal ./internal/engine \
    -run '^TestMetalMinistralShortPrefillModel$' -count=1 -v
```

### One-token projection kernels

Single-token generation prefill reuses the resident decode matvec and fused
SwiGLU kernels. It still stages K/V updates for the existing cancellation
boundary. The measurements compare two resident Metal paths using the same
checkpoints and the same timing boundaries as above.

| Workload | Ministral 3B Instruct, previous → single-vector | Ministral 14B Reasoning, previous → single-vector |
| --- | ---: | ---: |
| One token, empty prefix | 16.3 → 10.2 ms | 59.2 → 35.8 ms |
| One token after a 128-token prefix | 16.5 → 10.8 ms | 59.5 → 36.2 ms |

Repeating the 128-token prefix case on the final build gave 16.1 → 10.5 ms
on 3B and 58.2 → 35.4 ms on 14B.

The greedy choices agreed and the largest relative logit L2 difference in
the four one-token cases was 1.50e-6. Applying the same kernels only in the
last layer of multi-token blocks gave no consistent gain, so the change
applies to single-token blocks.

Set `GOPHERLLM_PREFILL_SINGLE_AB=1` for the one-token A/B comparison and use
`-run '^TestMetalMinistralShortPrefillModel$/(prefix0|prefix128)/N1$'`.

### Single-token prompt suffixes

The three shapes above reuse their Q4_K and Q6_K decode projections
for a single input token. The prefill graph still stages KV writes.
Speculative verification keeps its existing kernels.

The M2 Max ran the Q4_K_M checkpoints with eight threads. These medians
cover four timed prefill calls per mode after a warm-up, excluding
vocabulary selection. All greedy comparisons matched. The largest
relative logit L2 difference was `1.75e-5`.

| Model | KV | No prefix, generic → specialized | After 128 tokens, generic → specialized |
| --- | --- | ---: | ---: |
| Ministral 3B Instruct | FP32 | 9.85 → 8.86 ms | 10.20 → 9.16 ms |
| Ministral 3B Instruct | FP16 | 9.78 → 8.74 ms | 10.57 → 9.58 ms |
| Ministral 14B Reasoning | FP32 | 34.88 → 30.65 ms | 35.83 → 31.86 ms |
| Ministral 14B Reasoning | FP16 | 35.43 → 31.35 ms | 36.14 → 32.08 ms |
| Mistral Small 24B | FP32 | 60.94 → 53.37 ms | 63.04 → 55.10 ms |

Set `GOPHERLLM_KV_F16=1` for the FP16 comparison.

```sh
GOPHERLLM_MINISTRAL_MODEL="$model" GOPHERLLM_PREFILL_SHORT_AB=mistral \
  GOPHERLLM_KV_F16=0 GOPHERLLM_NO_METAL_WARMUP=1 \
  go test -tags metal ./internal/engine -run '^TestMetalMinistralShortPrefillModel$' -count=1 -v
```

### Short prompts on Mistral Small 24B

For this `llama` shape, generation batches of 1–15 tokens now stay on
Metal. With FP32 KV, the resident route matched the FP32 activation
reference at 1, 2, 4, 8, 9, 12 and 15 tokens, both with an empty cache
and after 128 tokens. Maximum relative logit L2 was `1.25e-5`. The
previous mixed route used Q8 CPU activations by default and chose a
different greedy token in five of the 14 cases. Set
`GOPHERLLM_METAL_WHOLE_PREFILL=0` to compare with the mixed route.

### Matrix tiles for 8–16 tokens

The resident generation graph now uses 32 weight rows by 16 token positions
per tile for short blocks of 8–16 tokens. Each of the four SIMD groups
computes distinct output rows in FP32. Weights stay packed in memory and
are unpacked one tile at a time. The graph publishes the staged KV rows
after cancellation checks.

On the M2 Max, medians of four warm samples per route in an interleaved
comparison gave the following prefill-body times after a 128-token prefix.
Both checkpoints were Q4_K_M. The comparison used the serial encoder to
isolate the tile layout.

| Appended tokens | Ministral 3B Instruct, vector → matrix | Ministral 14B Reasoning, vector → matrix |
| ---: | ---: | ---: |
| 8 | 63.4 → 53.8 ms | 277.1 → 160.5 ms |
| 9 | 83.3 → 54.3 ms | 322.2 → 162.1 ms |
| 12 | 92.2 → 54.9 ms | 358.3 → 162.8 ms |
| 15 | 109.3 → 55.6 ms | 429.9 → 164.6 ms |

Greedy choices matched in all 20 model/prefix/block cases, including the
four-token control cases. The maximum relative FP32 logit L2 difference
between vectors and the new tile was 3.20e-5. The 16-token and 32-token tiles
produced identical FP32 logits in the separate tile comparison.

Set `GOPHERLLM_METAL_SHORT_PREFILL_MATRIX=0` to use the previous vectors.

```sh
GOPHERLLM_NO_METAL_WARMUP=1 GOPHERLLM_MINISTRAL_MODEL=/path/to/model.gguf \
  GOPHERLLM_PREFILL_SHORT_AB=matrix go test -tags metal ./internal/engine \
    -run '^TestMetalMinistralShortPrefillModel$' \
    -count=1 -v
```

### Compact matrix crossover for 3B and 14B

For generation with Q4_K projections and FP32 KV, the compact tile starts
at seven tokens on Ministral 3B and five on Ministral 14B. With FP16 KV,
the 3B trial reached a relative logit L2 difference of `1.15e-4` against
the vector route, above the test's `1e-4` tolerance. FP16 KV and speculative
verification keep their existing crossovers.

Medians below are warm prefill-body times after a 128-token prefix on the
M2 Max, using Q4_K_M weights, F32 KV and eight CPU workers. Each route ran
four measured samples in alternating order. All tested greedy decisions
matched. The largest relative FP32 logit L2 difference across both models
and both prefix lengths was `5.21e-5`.

| Appended tokens | Ministral 3B | Ministral 14B |
| ---: | ---: | ---: |
| 5 | Vector path | 203.6 → 157.0 ms |
| 6 | Vector path | 226.8 → 157.9 ms |
| 7 | 58.3 → 53.0 ms | 250.6 → 158.5 ms |

Set `GOPHERLLM_PREFILL_SHORT_AB=compact` for the targeted comparison.

Separate generation replays reused 97 prompt tokens and streamed 12 greedy
tokens per request. With four measured repetitions per route, the streamed
text matched for each checkpoint.

| Checkpoint | New prompt tokens | Time to first token | Full request |
| --- | ---: | ---: | ---: |
| Ministral 3B Instruct | 7 | 64.5 → 57.6 ms | 186.0 → 179.5 ms |
| Ministral 14B Reasoning | 5 | 211.4 → 164.5 ms | 611.5 → 562.4 ms |

The Metal decoder and prefill each reuse their compiled shader library to
create the FP16 and FP32 KV pipelines. The warm timings do not include
shader compilation.

## Single-tile decode attention

With at most 32 visible positions, the Ministral 3B and 14B geometries
use one Metal SIMD group per query head. The tile writes its normalized
result directly from the online softmax state. This removes the
threadgroup barrier and the reduction over tile summaries.

Two runs per Q4_K_M checkpoint on an M2 Max used eight CPU threads,
FP32 KV and eight prompt tokens. Each run warmed both schedules and
measured 24 complete greedy steps in ABBA order. The rates are
reciprocals of each run's median step time. Paired gains are medians
of the throughput ratios at the same decode position.

| Checkpoint | Control → single tile, steps/s | Median paired gain | Faster pairs |
| --- | ---: | ---: | ---: |
| Ministral 3B Instruct | 93.84 → 94.23 | 0.33% | 21/24 |
| Ministral 3B Instruct | 91.24 → 91.51 | 0.43% | 21/24 |
| Ministral 14B Reasoning | 27.60 → 27.86 | 1.14% | 21/24 |
| Ministral 14B Reasoning | 27.06 → 27.57 | 1.59% | 23/24 |

The greedy choices, residuals, normalized state and newly stored KV
rows were bitwise identical. Both schedules borrowed mapped weights
with zero copied projection bytes. A synthetic test also checks FP32
and FP16 KV against the original schedule in a sliding window.

```sh
GOPHERLLM_NO_METAL_WARMUP=1 GOPHERLLM_KV_F16=0 \
  GOPHERLLM_ATTENTION_MODEL=/path/to/model.gguf GOPHERLLM_ATTENTION_SINGLE_AB=1 \
  go test -tags metal ./internal/engine \
    -run '^TestMetalConfiguredAttentionBenchmark$' -count=2 -v
```

Set `GOPHERLLM_METAL_DENSE_SINGLE_ATTENTION_TILE=0` to select the original
schedule for short attention in a normal run.

## Paired query heads with 32-position attention blocks

For a 32-query-head, 8-KV-head geometry, a SIMD group loads a key/value tile
once for two query heads. Each head keeps its own online softmax and writes
its partial results for the merge. This experiment used 32-position blocks
in both modes to isolate the effect of pairing. The runtime also selects
wider paired tiles at measured spans. [Tile width comparisons](optimization-experiments.md#64-position-tiles-for-intermediate-decode-contexts)

The M2 Max comparison warmed both routes and ran 32 fixed-token decode steps
with the two modes alternating in ABBA order at each position. The table
reports the reciprocal of each median step time, including the greedy head.
The selected token, residual, normalized state, and new KV row matched
bitwise throughout.

| Checkpoint, Q4_K_M | Prefix tokens | Separate → paired, decode tokens/s |
| --- | ---: | ---: |
| Ministral 3B Instruct | 4,096 | 62.9 → 63.9 |
| Ministral 3B Instruct | 8,192 | 47.8 → 50.2 |
| Ministral 14B Reasoning | 4,096 | 22.8 → 23.0 |

These figures describe warm long-context steps.
Set `GOPHERLLM_METAL_DENSE_PAIRED_ATTENTION=0` to use the former schedule.

```sh
GOPHERLLM_NO_METAL_WARMUP=1 GOPHERLLM_KV_F16=0 \
  GOPHERLLM_ATTENTION_MODEL=/path/to/model.gguf \
  GOPHERLLM_ATTENTION_PAIRED_AB=1 GOPHERLLM_ATTENTION_DEPTH=8192 \
  go test -tags metal ./internal/engine \
    -run '^TestMetalConfiguredAttentionBenchmark$' -count=1 -v
```

### 32-position softmax subtiles inside the 256-position split

This trial processed each 256-position paired attention tile as eight
32-position softmax reductions, preserving the existing global merge.
On the M2 Max with Ministral 3B Instruct Q4_K_M, 8,192 prefix tokens and
32 decode steps in ABBA order, the median complete step grew from
16.51 ms to 17.74 ms (60.6 → 56.4 tokens/s). The two routes chose the same
32-token greedy continuation. The maximum relative L2 difference in the
parity check was `1.05e-6`. The trial was removed after the throughput loss.

## Ministral 14B attention with FP32 KV

At 2,560–4,607 visible positions, the 40-layer decoder now shares a
64-position KV tile between two query heads for both cache formats.
With FP32 KV this halves the number of partial results compared with
32-position tiles. The existing FP16 schedule is unchanged.

On the M2 Max, the 14B Reasoning Q4_K_M checkpoint ran four alternating
pairs of eight fixed-input steps per prefix with greedy selection and
eight CPU threads. Each mode had one warm-up. The table shows median
rates and the median of the four paired speed ratios. The token IDs
matched throughout. No timed step incurred a page-in.

| Prefix tokens | Previous → 64-position tiles, steps/s | Paired gain |
| ---: | ---: | ---: |
| 2,560 | 27.69 → 28.91 | 4.11% |
| 3,072 | 26.91 → 27.75 | 3.12% |
| 4,096 | 26.36 → 26.65 | 1.11% |

A separate ABBA comparison at 3,072 tokens measured 26.88 → 27.83
steps/s. The default schedule was faster at all 32 positions. All greedy
choices and a 32-token autoregressive continuation matched. The largest
relative L2 difference across checked states and logits was `1.875e-6`.
Set `GOPHERLLM_METAL_DENSE_MID_ATTENTION=0` to restore the previous
FP32 schedule.

```sh
GOPHERLLM_ATTENTION_MODEL="$model" GOPHERLLM_ATTENTION_MID_AB=1 \
  GOPHERLLM_ATTENTION_DEPTH=3072 GOPHERLLM_KV_F16=0 GOPHERLLM_NO_METAL_WARMUP=1 \
  go test -tags metal ./internal/engine -run '^TestMetalConfiguredAttentionBenchmark$' -count=1 -v
```

## Ministral 14B attention with FP16 KV

With FP16 KV and 32 query heads over eight KV heads, the 40-layer decoder
uses paired 64-position tiles starting at 2,560 visible positions and
128-position tiles starting at 4,608. The 256-position schedule remains
available from 8,192 positions.

A warmed generation comparison on the M2 Max used the Q4_K_M checkpoint
and reused all 3,196 prompt tokens. With eight CPU threads and four
measured requests per route, the 31 actual decode forwards per request
ran at 25.27 → 26.14 steps/s.
All 32 generated token IDs and the streamed text matched. Both routes used
504.53 MiB of KV payload, copied zero projection weight bytes and recorded
zero Mach page-ins and zero major faults during the timed requests.

A separate sweep reused one FP16 history and alternated four pairs of
eight autoregressive decode steps per length. Each continuation matched.
The maximum relative logit L2 difference was `2.88e-5` and the timed
page-in count stayed at zero.

| Visible positions at first step | Before → after, decode steps/s |
| ---: | ---: |
| 2,560 | 26.12 → 26.91 |
| 4,096 | 25.37 → 25.86 |
| 4,608 | 24.96 → 25.67 |
| 7,168 | 23.82 → 25.04 |

Set `GOPHERLLM_METAL_DENSE_MID_ATTENTION=0` to compare against the
previous tile selection while keeping the KV format fixed.

The normal workspace policy was also tested with 6,144 prompt tokens and
32 decode steps. `GOPHERLLM_KV_F16=0` used FP32, while `auto` selected
FP16 and the new 128-position schedule. Median throughput rose from
22.17 to 23.51 steps/s and KV payload fell from 1,930 to 965 MiB.
All 32 fixed-input greedy choices and the full 32-token autoregressive
continuation matched. Maximum relative decode-logit L2 was `6.38e-4`.
An earlier precision-only run at 4,096 tokens, using the previous tiles,
also reproduced all 32 choices and continuation tokens with relative
decode-logit L2 `1.11e-3`.

## ARM64 decode with FP16 KV

The CPU attention path keeps four query heads' weighted-value accumulators in
NEON registers across a block of cached positions. It widens each shared FP16
V tile once and applies the same sequence of FP32 fused multiply-adds as the
per-row kernel.

On an M2 Max with eight CPU threads, each local Q4_K_M model prefilled 256
tokens. Both kernels then evaluated the same 32 decode positions, alternating
ABBA and BAAB order. Rates are the reciprocal of the median complete greedy
step time. The paired gain compares timings at the same decode position.

| Checkpoint | Per-row → tiled, steps/s | Median paired gain | FP16 KV |
|---|---:|---:|---:|
| Ministral 3B Instruct | 24.28 → 25.60 | +2.27% | 29.25 MiB |
| Ministral 14B Reasoning | 9.65 → 9.87 | +1.77% | 45 MiB |

Both kernels produced identical greedy tokens, residuals, normalized hidden
states and new K/V rows. Each retained the same compact cache.

In a separate synthetic test of all 32 query heads, full attention fell
from 141 to 108 µs at 512 positions and from 1.46 to 0.71 ms at 4,096
positions. At 4,096 positions, the isolated weighted-value pass per four
query heads fell from 153 to 61 µs with zero allocations.

```sh
go test ./internal/engine -run '^TestGQA4WeightedValuesF16BitExact$' \
  -bench '^BenchmarkGQA4WeightedValuesF16$/^rows=(1024|4096)$' -count=3
```

### Paired key scoring with FP16 KV

On the M2 Max, the CPU scores two cached keys per group of four
128-channel queries from 512 visible positions. Both keys reuse the
loaded query vectors and retain the original FP32 accumulation order.
`GOPHERLLM_ARM64_BULK_ATTENTION_SCORES=0` selects the per-row scorer.

With eight CPU threads and Q4_K_M weights, 24 decode positions used
fixed input IDs and alternated ABBA and BAAB order after prefill.
All logits, residuals, normalized hidden states, and new FP16 KV rows
matched bitwise. Each pair reused one model mapping and KV allocation.

| Checkpoint | Prefix | Per-row → paired, decode steps/s | Median paired gain | FP16 KV |
| --- | ---: | ---: | ---: | ---: |
| Ministral 3B Instruct | 768 | 32.31 → 33.19 | +2.86% | 80.44 MiB |
| Ministral 14B Reasoning | 512 | 10.94 → 11.07 | +1.60% | 83.75 MiB |

Peak process RSS across each comparison was 2.18 and 7.49 GiB,
respectively. The timed windows recorded zero and 27 major faults
across both modes. The isolated 512-row score pass fell from 13.22 to
6.89 µs with no allocations.

```sh
go test ./internal/engine -run '^TestAttentionScores4x128F16BitExact$' \
  -bench '^BenchmarkAttentionScores4x128F16$' -count=3
```

### Vector exponent during attention

The ARM64 attention path evaluates four shifted scores at once using
the SiLU kernel's existing exponential polynomial. Summing the resulting
weights in score order preserves the scalar denominator and uses the
same workspace. On M2 Max the bulk-score policy enables this path from
128 visible positions.

With the same FP16 KV and fixed inputs, Ministral 3B at a 768-token
prefix improved from 33.10 to 33.48 CPU decode steps/s. The candidate
was faster at 23 of 24 positions, with a median paired gain of 1.16%.
Ministral 14B at a 512-token prefix recorded 9.32 and 9.48 steps/s,
with 12 of 24 positions faster and a median paired change of −0.18%.
Both comparisons produced bitwise identical logits, hidden states and
KV rows. The isolated 512-score pass fell from 1.89 to 0.49 µs
without allocations.

```sh
go test ./internal/engine -run '^TestAttentionExpWeightsNEONBitExact$' \
  -bench '^BenchmarkAttentionExpWeightsNEON$'
```

## ARM64 Q6_K offset accumulation

The Q6_K row kernel reads each activation sum directly from its SIMD
lane in the scalar FMA. This preserves the FP32 accumulation order and
removes 20 lane moves per 256 weights.

On the M2 Max with eight CPU threads, Q8 activations and FP32 KV, each
Q4_K_M model prefilled 128 tokens. The two kernels then processed the
same 32 fixed token IDs at the same positions, alternating their order.
Rates are the reciprocals of the median step times, including the
vocabulary projection. All materialized logits matched bitwise.

| Checkpoint | Before → after, decode steps/s | Median paired gain |
| --- | ---: | ---: |
| Ministral 3B Instruct | 31.13 → 31.60 | +1.77% |
| Ministral 14B Reasoning | 10.60 → 10.80 | +1.32% |

## ARM64 Q4_K and Q6_K row reductions

The Q4_K decoder unpacks the eight scales and minima in parallel and
combines the integer dot products four at a time. Both row kernels now
broadcast the scalar FMA operand into a fresh vector, avoiding a dependency
on the previous temporary. FP32 terms still accumulate in the original order.

On M2 Max, prefill reuses a tile of 16 weight rows across tokens for
3,072- and 5,120-column Q4_K inputs. Other widths keep the four-token
kernel. The NEON dequantizers share the scale and weight unpacking code
with the row kernels. Run `TestKQuantDequantARM64BitExact` to compare
both formats with their scalar implementations.

On a 32 GiB M2 Max, a paired test alternated the old and new row kernels
at each of 64 decode positions after a 16-token prefix. Both used the same
mapped Q4_K_M weights, eight CPU threads, Q8 activations and FP32 KV.
All 131,072 logits matched bitwise at every position on both checkpoints.
The table gives the reciprocals of the median step times and the median
of the 64 per-position speed ratios. Background load affected both runs.

| Model | Host load | Before → after, CPU steps/s | Median paired gain | Faster positions |
| --- | --- | ---: | ---: | ---: |
| Ministral 3B Instruct | Higher | 8.71 → 9.29 | +3.34% | 40/64 |
| Ministral 3B Instruct | Lower | 21.72 → 24.51 | +15.32% | 56/64 |
| Ministral 14B Reasoning | Higher | 2.75 → 2.80 | +3.19% | 38/64 |
| Ministral 14B Reasoning | Lower | 7.38 → 8.68 | +16.57% | 51/64 |

For isolated kernel timings and bitwise checks on ARM64, run

```sh
go test ./internal/engine -run '^Test(Q4KDecodeBitExact|Q4KBatch4MatchesSingleToken|Q6KDecodeMatchesBlock)$' \
  -bench '^Benchmark(Q4KRowDecode|Q6KDecodeRow)$' -benchmem
```
