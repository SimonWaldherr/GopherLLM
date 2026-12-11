# Qwen4-35B-A3B

GopherLLM's native text graph uses GGUF checkpoints declared as `qwen4exp`.
The pinned Unsloth UD-IQ4_XS release has two shards. The first carries the
tokenizer, 40 trunk layers and one NextN block. The second carries the
IQ4_NL Engram table. That table is required even for short text prompts.
The separate `engram/` files published by Unsloth are replacements for
the second shard. Keep both standard shards together and open the first.

- [Official model and tokenizer](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Pinned Unsloth GGUF files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/93903a4ac761af2b3f55e5f42e42a5264031f542/UD-IQ4_XS)
- [Transformers integration](https://github.com/huggingface/transformers/pull/51678)
- [Pinned llama.cpp graph](https://github.com/ggml-org/llama.cpp/blob/74e7f44/src/models/qwen4exp.cpp)

## Download and run

The two shards total about 32.0 GB on disk. Hugging Face's CLI resumes partial
downloads in the same `--local-dir`. If Xet returns HTTP 429 repeatedly, use
`HF_HUB_DISABLE_XET=1` for standard HTTP with its own resumable partial files.
The weights belong in a model cache outside Git.

```sh
weights="$PWD/.cache/qwen4-35b/weights"
revision=93903a4ac761af2b3f55e5f42e42a5264031f542
hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --revision "$revision" --local-dir "$weights" --max-workers 2
model="$weights/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"

go build -o bin/gopherllm ./cmd/gopherllm
bin/gopherllm "$model" --out-of-core --temp 0 --max-tokens 64 \
  --prompt 'Explain why the Moon has phases.'

go build -tags metal -o bin/gopherllm-metal ./cmd/gopherllm
bin/gopherllm-metal "$model" --auto \
  --temp 0 --max-tokens 64 --prompt 'Explain why the Moon has phases.'
```

| Shard | Published SHA-256 |
|---|---|
| 00001 | `513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c` |
| 00002 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

## Architecture and memory

- The trunk has 30 Gated DeltaNet layers and 10 Qwen Sparse Attention (QSA)
  layers. QSA ranks four-token blocks with four index heads and keeps the
  partial tail visible. Full-size K/V is used for attention within the
  selected blocks. DeltaNet has 32 value heads, 16 key groups, and a
  128-dimensional state per head. Text uses the same position on each axis
  of partial interleaved MRope.
- Prefill groups up to 16 positions for the fused DeltaNet inputs,
  beta/alpha and output projections. Engram state and recurrent updates
  advance in token order.
  The projection scratch for this checkpoint is 768 KiB and is charged to
  the model's cache budget.
- Four residual streams each have their own RMS normalization. A rank-256
  mixer feeds attention and FFN. Per-stream sigmoid weights scatter their
  outputs back to the residual. Qwen4 uses a sigmoid gate on the normalized
  DeltaNet output.
- The main MoE uses 256 experts, routes to eight with normalized softmax
  weights and adds a separately gated shared expert. In this GGUF, the
  trunk's routed gate/up banks are IQ4_XS and the routed down banks are
  Q4_K. The CPU path keeps activations in FP32 and reads packed weights,
  with an IQ4_XS NEON dot product on ARM64. `--metal` offloads the
  vocabulary projection. The experimental Metal expert option borrows
  views of the packed mmap banks and fuses selected gate/up, SwiGLU, down
  projection and weighted reduction in one command buffer. It can group up
  to 16 prefill tokens. Unsupported shapes use the CPU path.
- The Engram layer hashes bigrams and trigrams into 16 table rows and uses
  a gated projection and dilated depthwise convolution per stream. The
  table stays mmap-backed. Prompt prefetch considers at most 16 upcoming
  tokens and skips decoded rows already cached.
- The model's experimental NextN block is available with greedy sampling.
  `--mtp-draft-tokens 1` uses serial verification. Values from 2 to 7 can verify
  a short block together. The target evaluates every proposed token and the
  runtime restores the recurrent, Engram and attention boundaries on rejection.
  The block path needs room for a checkpoint in the model's cache budget.
  Repeated poor acceptance triggers a period of serial target decoding. The
  real IQ4_XS draft matched 8 of 9 llama.cpp argmax predictions in the short
  reference replay. Prompt lookup is unavailable for Qwen4.

A short CPU parity check on the real IQ4_XS model produced the same eight
output tokens with NextN off and with one or three draft tokens. The block
path exercised its checkpoint and rejected suffixes. It was slower than
serial NextN on this workload and stays experimental. The batched target
can round differently from a per-token target, especially near a logit tie.

| Control | Effect |
|---|---|
| `GOPHERLLM_QWEN4_CACHE_MIB` | Recurrent, QSA and scratch budget. On Darwin the default is 1/64 of physical RAM, bounded to 128–2048 MiB. On a 32 GiB Mac it is 512 MiB. Other platforms use 512 MiB. |
| `GOPHERLLM_KV_F16=1` | FP16 attention K/V pages. Pooled index keys and accumulators stay FP32. The default `0` or unset uses FP32 K/V. |
| `GOPHERLLM_QWEN4_PLE_CACHE_MIB` | Decoded Engram row cache, 0–128 MiB, disabled by default and charged to the cache budget. |
| `GOPHERLLM_QWEN4_PLE_READ_AT=1` | Read individual rows explicitly from the original shard. The mmap remains available for exact recovery from a short or failed read. Both modes use the OS file cache. |
| `GOPHERLLM_QWEN4_EXPERT_CACHE_MIB` | Optional CPU cache for packed routed experts, 0–256 MiB, disabled by default. Its reserved arenas are charged to the Qwen4 cache budget. |
| `GOPHERLLM_QWEN4_METAL_EXPERTS=1` | Enables Metal expert offload during CPU prefill and fallback. On the 32 GiB M2 Max, whole-model measurements favored leaving this off. |
| `GOPHERLLM_QWEN4_METAL_PREFILL=1` | Experimental batched Metal projections for recurrent layers. Requires a prepared compatible Metal graph and falls back to native CPU projections when unavailable. |
| `GOPHERLLM_QWEN4_RESIDENT` | Unset selects resident decoding for eligible checkpoints within the host budget. `0` disables the resident path. `1` overrides automatic host and memory-pressure checks. Request eligibility and the Metal working-set limit still apply. |
| `GOPHERLLM_QWEN4_GPU_PREFILL=1` | Runs prompt tokens on the resident graph. Requires FP32 KV, a compatible working set and a request without NextN. |

K/V pages grow on demand in 64-token increments. With the published header
and the 512 MiB cache budget, the context cap is 9,984 tokens with FP32 K/V
or 19,456 with FP16 K/V. This budget governs the inference cache.
File-backed model pages and the rest of the process still compete for RAM.
The supported interface is text.

The optional CPU expert cache admits experts selected by consecutive routes in
the same layer. Hits reuse packed copies and misses use the original GGUF
mapping. Both use the same dot products and router order. The cache uses full
expert slots, so a budget smaller than one slot per layer can leave some or all
layers uncached. On the real IQ4_XS layout, 128 MiB allows one slot per trunk
layer and reserves about 65 MiB. The resident GPU decoder uses its own weights.
In a CPU comparison on the M2 Max with 48 prompt tokens and 16 decode steps,
the opt-in cache hit 7.8% of selected experts on the warm passes. All 17
predictions matched. The rates with the cache were 10.01 tok/s prefill and
7.70 tok/s decode, compared with 10.46 and 8.49 tok/s using the mapping directly.
Neither path recorded process-attributed SSD reads during the warm passes.

## Reproduce the comparison

Build [llama.cpp at `74e7f44`](https://github.com/ggml-org/llama.cpp/tree/74e7f44)
with Metal enabled and install it to a local prefix. For a source archive,
configure with `-DLLAMA_BUILD_COMMIT=74e7f44` so the version is recorded
correctly. The comparison harness uses the same model shards, input IDs,
context length, CPU thread count and K/V precision.

```sh
for backend in cpu metal; do
  for shape in 64:12 256:48 1024:128; do
    context=${shape%:*}
    prompt=${shape#*:}
    GOPHERLLM_QWEN4_PLE_CACHE_MIB=8 \
      python3 benchmarks/metal/compare-decoders.py "$model" \
        --backend "$backend" --kv-format f32 --context "$context" \
        --threads 8 --prompt-tokens "$prompt" --decode-tokens 16 \
        --llama-prefix "$llama_prefix" --ggml-prefix "$llama_prefix" \
        --warm-repeats 2 --output ".cache/qwen4-${backend}-${context}"
  done
done
```

Setup, first-pass TTFT, warm TTFT, throughput, process peak RSS, major faults,
input-block operations and OS-attributed disk read bytes are recorded when
available. TTFT begins at the first prefill
call with input IDs ready. The first repetition is cold for the inference
state. The OS file cache can still contain shard pages, especially for the
second engine in a run. A filesystem-cold comparison requires independently
cold runs for each engine. Disk and paging counters are process-level.
Engram row-cache hits and misses refer to the GopherLLM application cache.
The harness also reports the 95th-percentile decode step duration. Optional
expert cache counters cover CPU routes, packed bytes copied and reserved bytes.

Use the capture tool for full FP32 logits and selected intermediate traces.
It evaluates one position at a time and uses the llama.cpp greedy token as
the next input to both engines.

```sh
c++ -std=c++17 -I"$llama_src/include" -I"$llama_src/ggml/include" \
  benchmarks/metal/llama-qwen4-capture.cpp -L"$llama_build/bin" \
  -Wl,-rpath,"$llama_build/bin" -lllama -lggml -lggml-base \
  -o .cache/llama-qwen4-capture
printf '%s' 'The capital of France is' > .cache/qwen4-prompt.txt
.cache/llama-qwen4-capture "$model" .cache/qwen4-prompt.txt .cache/qwen4-logits.bin 4 8
GOPHERLLM_QWEN4_MODEL="$model" \
GOPHERLLM_QWEN4_REFERENCE_PROMPT="$PWD/.cache/qwen4-prompt.txt" \
GOPHERLLM_QWEN4_REFERENCE="$PWD/.cache/qwen4-logits.bin" \
GOPHERLLM_QWEN4_REFERENCE_RMSE=0.4 \
go test ./internal/engine -run '^TestQwen4ReferenceLogits$' -v
```

For NextN logits, append `--draft` to the capture command and set
`GOPHERLLM_QWEN4_REFERENCE_DRAFT=1` for the Go test. Both runs still
consume the target's recorded greedy continuation.

## Validation status

Both published shards passed SHA-256 verification. The official 35-ID chat
example matched exactly with the real tokenizer. The full model generated
`Paris` on CPU and Metal with the prompt `Which city is the capital of
France? Give only the city name.`

A synthetic F32 GGUF covering recurrent, sparse and MoE layers matched all
13 greedy predictions against the pinned llama.cpp build. Maximum
per-position logit RMSE was `3.98e-7` for the trunk and `3.41e-7` for NextN.
A sample of 128 rows from the real gate/up banks matched ggml's IQ4_XS
decoder bit-for-bit across 262,144 coefficients. Separate tests cover Engram
hashing, row lookup and convolution, paged QSA, and synthetic IQ4_XS decode.

With the real Engram weights, independent hashing selected the same 384
table rows over 24 positions. All 49,152 decoded IQ4_NL coefficients matched
ggml bit-for-bit. The mapped and explicit-read paths produced identical
outputs with synthetic hidden vectors. Their maximum absolute difference
from an independent FP64 calculation was `1.43e-6`. The deliberate-repeat
fixture had 62 decoded-row cache hits in 384 lookups with an 8 MiB cache.

These are warm component measurements on a 32 GiB Apple M2 Max. The last MoE
row uses eight original routed experts from block 0, selected by the real
router for `x[i] = sin(0.07*i)`. CPU and Metal used FP32 activations.
Across the 2,048 outputs the maximum absolute difference was `2.09e-7`.

| Component | Baseline | Native path |
|---|---:|---:|
| 2,048-weight IQ4_XS dot product | 880.6 ns, unpack then dot | 214.7 ns, ARM64 NEON |
| Routed MoE, eight 2,048 → 512 → 2,048 experts | 408.3 µs, CPU | 270.8 µs, Metal |
| QSA heads, 2,048 visible keys | 2.466 ms, serial CPU | 0.440 ms, parallel CPU |
| Routed MoE, eight experts from the real IQ4_XS/Q4_K banks | 475.9 µs, CPU | 280.3 µs, Metal |

## First complete comparison on a 32 GiB M2 Max

Both engines used eight threads, the same mapped shards and token IDs, FP32
K/V and 16 decode steps. GopherLLM used an 8 MiB decoded Engram row cache.
Metal offloaded the vocabulary projection in GopherLLM and all supported
layers in llama.cpp. Rates are the median of two warm passes. The context
column is the allocated limit. The prompt column is the number of input
tokens actually used.

| Backend | Context | Prompt | Prefill tok/s Go / llama.cpp | Decode tok/s Go / llama.cpp | Peak RSS GiB Go / llama.cpp | Matching predictions |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 64 | 12 | 5.28 / 49.33 | 5.76 / 22.82 | 6.08 / 18.76 | 16/17 |
| CPU | 256 | 48 | 6.22 / 55.07 | 6.01 / 18.88 | 7.85 / 18.48 | 16/17 |
| CPU | 1024 | 128 | 6.09 / 81.73 | 5.75 / 17.16 | 10.00 / 18.41 | 17/17 |
| Metal | 64 | 12 | 6.38 / 146.40 | 6.00 / 45.61 | 5.63 / 14.93 | 17/17 |
| Metal | 256 | 48 | 6.14 / 281.06 | 5.83 / 46.88 | 7.40 / 17.79 | 16/17 |
| Metal | 1024 | 128 | 5.97 / 510.73 | 5.55 / 47.42 | 9.51 / 18.05 | 17/17 |

The 128-token CPU workload recorded 0.136 s setup in GopherLLM and 17.449 s
in llama.cpp. First-pass TTFT was 21.441 s and 11.712 s, respectively. Warm
TTFT was 21.034 s and 1.688 s. By the end of the warm runs, the process
counters recorded 1.24 GiB of disk reads and 79,550 major faults for
GopherLLM and 15.34 GiB and 1,014,088 for llama.cpp. Those totals include
loading and all three passes. The OS file cache was uncontrolled, and the
engines ran sequentially. The GopherLLM Engram row cache hit rate was 46.1%
on the first pass and 92.8% on warm passes.

The separate CPU logit check used `The capital of France is` and a four-token
reference continuation. The raw prompt IDs and all nine greedy choices
matched. Per-position logit RMSE ranged from 0.106 to 0.304, with a maximum
individual logit difference of 2.085.

For NextN on the same inputs, one draft argmax differed with both default
llama.cpp weight repacking and repacking disabled. The maximum
per-position logit RMSE was 0.339 with repacking and 0.301 without it. The
strict NextN reference test fails on that mismatch. Trunk decoding uses its
own predictions.

## ARM64 decode optimization

The CPU profile identified FP32 dot products for packed Q5_K and Q8_0
weights. The new NEON paths keep FP32 activations. In a before/after/after/
before run with the 64-token context and 12 prompt tokens, the median of
four warm CPU samples per build went from 5.87 to 10.03 prefill tok/s and
from 5.28 to 8.87 decode tok/s. Both peaked at 6.08 GiB RSS and produced
the same 17 predictions. The separate nine-position logit check still
passed. The llama.cpp figures above are the earlier full comparison.

The explicit Engram read path produced the same 17 predictions as mmap on
that workload. Both paths peaked near 6.08 GiB RSS and hit the decoded-row
cache on 96.9% of warm lookups. The input pages were already cached by the
OS, so this run does not measure uncached SSD latency.

With the ARM64 kernels in both builds, batching the fused DeltaNet
projections moved median warm CPU prefill from 9.65 to 10.68 tok/s for a
48-token prompt at context 256. Decode measured 8.64 and 8.76 tok/s,
respectively. Both builds had 7.86 GiB peak RSS and the same 17 predictions
across four warm samples per build.

Batching beta/alpha and the output projection raised median CPU prefill
from 10.40 to 11.57 tok/s on the same 48-token prompt. Both paths ran four
warm samples in ABBA/ABBA order in one process with eight threads. The
greedy choices agreed at the end of prefill and on the first decode step,
with a logit RMSE below `2e-6` at both positions. The additional projections
use the existing activation slabs. On a synthetic 16-token Q8_0 output
projection with the same shape, the median fell from 4.11 to 2.65 ms.

CPU prefill also batches the QSA input and output projections. Pooling, index
selection and attention still advance in token order. On the first sparse
layer of the IQ4_XS checkpoint, a four-token block took 3.93 → 1.74 ms and
an eight-token block took 8.97 → 3.59 ms, with eight warm samples per route
and eight CPU threads. A sixteen-token block uses 576 KiB of the existing
768 KiB projection slab. A 32-token whole-model replay produced the same
greedy choices after prefill and on the next step. The largest relative
logit L2 was approximately `7.5e-7`. Whole-model timings varied with file
and system load.

On ARM64, the fused down/injection and up projections in the
hyper-connection mixers reuse each weight row across an ordinary prompt
chunk. The mixer keeps FP32 activations and uses about 1.02 MiB of
scratch on Qwen4-35B-A3B. NextN verification uses its existing path.

On the 32 GiB M2 Max with Q4_K_M and eight threads, CPU prefill for 48
fixed input IDs rose from 14.73 to 16.63 tok/s over four warm samples
per build. All nine greedy predictions matched, including eight decode
steps after prefill. Median peak process RSS was 7.35 GiB, and both
builds recorded eight warm process page-ins.

At the 48-token workload, the final GopherLLM Metal build measured 10.05
prefill and 9.18 decode tok/s, with 7.47 GiB peak RSS. The original
llama.cpp run measured 281.06 and 46.88 tok/s, with 17.79 GiB peak RSS.
In the final chat smoke test, both GopherLLM backends wrote `Paris` to
stdout and the reasoning text to stderr.

## Metal decode experiments

The performance target is 40 decode tok/s at context 256 on an M2 Max with
32 GiB. That leaves 25 ms per token. On the fixed 48-token prompt,
GopherLLM's selective vocabulary offload measured 9.18 tok/s. Adding a
separate synchronous Metal submission for each fused DeltaNet input
projection measured 8.29 tok/s. The latter was an isolated experiment.

llama.cpp schedules dependent work in graph order, submits groups of
operations and synchronizes when their results are needed. It also fuses
supported operations within a scheduled group. GopherLLM already uses a
similar command-encoder lifecycle for Inkling. The Qwen4 implementation
can reuse that lifecycle and the local packed kernels while keeping Qwen4's
own residual mixers, router, recurrence and sparse attention math.
[llama.cpp Metal scheduler](https://github.com/ggml-org/llama.cpp/blob/74e7f44/ggml/src/ggml-metal/ggml-metal-context.m#L474-L655)

llama.cpp uses Metal residency sets to control when mapped buffers become
device-accessible. With the same IDs and two warm repetitions it measured
48.84 decode tok/s with residency and 48.51 without it. Residency was
measured second, after the first process had read part of the checkpoint.
The difference in accumulated disk reads cannot be assigned to residency
from this run. Keep the Engram table demand-paged and measure paging
independently when sizing the GPU working set.
[llama.cpp residency setup](https://github.com/ggml-org/llama.cpp/blob/74e7f44/ggml/src/ggml-metal/ggml-metal-device.m#L2094-L2157) ·
[Apple's residency-set guidance](https://developer.apple.com/documentation/metal/simplifying-gpu-resource-management-with-residency-sets)

`--auto` selects Metal for Qwen4 on macOS 15 or later with at least 32 GiB
of unified memory and FP32 K/V. `--metal` explicitly selects Metal and
uses the same resident-decode policy. Qwen4 uses its native prefill and
decode schedules; it skips the general startup calibration.

Resident decoding uses a dedicated Metal queue. It needs a compatible
checkpoint, normal memory pressure and a prompt plus output budget within
the 2,048-token limit and the model's QSA window. CPU prefill transfers
its state and prepares the residency set before the first output token.
Metal checks the set against the device's recommended working-set size.
One command buffer per decode step runs the mixer, DeltaNet or attention,
routed and shared FFN, and vocabulary projection. The Engram table stays
on the host. Under memory pressure, and for longer contexts or NextN,
the next request releases any retained Metal state and uses CPU decoding.

An identical text prompt can skip prefill when the previous request left the
CPU recurrence at its prompt boundary, as resident Metal decoding does. The
runner reuses the live CPU state and restores Metal from it before decoding.
It retains no second recurrent checkpoint. NextN requests and partial prompt
matches run prefill normally.

On the 32 GiB M2 Max with the UD-IQ4_XS checkpoint, a 33-token prompt and
16-token greedy continuation ran with eight threads, FP32 KV and forced
resident Metal. The control cleared prompt metadata before each request.
Across three warm measurements per route in one runner, median time to
first token fell from 8.46 to 0.84 s and median request time from 8.84 to
1.19 s. The replay reused all 33 prompt tokens and produced the same token
IDs and streamed text. All 15 decode forwards per request ran on Metal.
The two decode-rate ranges overlapped.

```sh
bin/gopherllm-metal "$model" --auto --threads 8 \
  --temp 0 --max-tokens 64 --prompt 'Which city is the capital of France?'
```

In the first real resident-graph comparison, the three passes decoded at
1.50, 4.24 and 22.32 tok/s. Profiling isolated the startup and per-request
residency costs from GPU execution. With a dedicated queue, reused state and
the faster Q6_K vocabulary kernel, two six-pass runs measured **41.71** and
**41.78 decode tok/s** over five warm passes each. All ten warm passes were
at or above 40.04 tok/s. The residency set accounted for 18.28 GiB. In the
final run, first-pass TTFT was 18.87 s including 8.13 s of residency setup.
Warm median TTFT was 10.72 s. The last four passes made no additional
process-attributed disk reads. The nine-position CPU llama.cpp logit
reference passed on the resident decoder with maximum per-position RMSE
0.304.

A separate CLI generation ran the France-capital prompt five times in one
process. It returned `Paris` each time. The four warm generations had a
median of 42.78 decode tok/s (41.78–44.37 tok/s). This measurement let
GopherLLM choose its own continuation tokens. The fixed comparison above
used the same recorded inputs in both engines.

A four-request CLI run with `--auto` and the same prompt returned `Paris`
each time. The resident path decoded at 39.03 tok/s on the first request
and 41.97 tok/s on a warm request. CPU fallback measured 5.63 and 9.08
tok/s. A separate diagnostic run captured macOS memory-pressure warnings
at the handoff from prefill to resident decode, when automatic mode
releases the set. FP16 KV also returned `Paris` through the CPU path.

With `GOPHERLLM_QWEN4_METAL_PREFILL=1`, the runner can batch the fused QKV and
beta/alpha projections in one Metal command and the DeltaNet output projection
in a second. The commands borrow the existing Metal weights. Recurrence, QSA
and Engram state stay on the CPU during prefill.

On the M2 Max with the same 48+16 fixed workload, all 12 runs matched the 17
greedy predictions. Each enabled run used 90 input and 90 output groups. Over
four warm passes per configuration, median prefill including the residency
handoff was 11.59 s native and 10.71 s with the new projection groups. Paging
and residency varied enough between passes that this does not establish a
repeatable speedup.

## Single-file Q4_K_M

The 33.60 GiB Q4_K_M GGUF has a 13.11 GiB Q5_0 Engram table. Its rows
stay file-backed. The packed Engram projections and residual mixers use
Q4_K, with Q6_K also used for some mixer and expert down projections.
Metal can borrow these tensors and run the complete decode graph.

When the single file exceeds the host memory budget but its tensors apart
from Engram fit, Metal defaults to vocabulary offload. Recurrent, attention
and expert steps use the CPU's mapped weights. Setting
`GOPHERLLM_QWEN4_RESIDENT=1` requests the complete graph, still subject to the
context and device working-set limits.

On the 32 GiB M2 Max, a short request with five prompt tokens and eight
generated tokens took 34.53 s on the first run with the complete graph.
Running that graph without eager residency took 34.39 s and shifted the
page-ins into decode. Both runs read about 22 GiB from disk as attributed
to the process. The selective `--auto` path produced the same eight greedy
tokens in 6.24 s on its first run. Warm selective requests recorded zero
process page-ins and disk reads. The first request of each process ran
with the OS file cache left in its existing state.

A same-binary CPU/`--auto` comparison alternated four fresh processes in
ABBA order, with two warm samples per process. Warm median decode rates
were 8.35 and 9.19 steps/s, respectively, and the sample ranges overlapped.
Both routes recorded zero warm page-ins or process-attributed disk reads.
All eight fixed-input greedy predictions matched. The largest relative
logit L2 difference between CPU and selective Metal was `2.60e-7`.

### Fixed-workload comparison with llama.cpp

The M2 Max used the same Q4_K_M file, 12 prompt IDs, 16 recorded decode
inputs, eight threads, FP32 KV and an effective context of 256 in both
engines. Each process ran once before its timed warm repetitions. The
OS file cache was left in place. GopherLLM used an 8 MiB decoded Engram
cache. The main llama.cpp CPU run used repacked weight buffers.
[llama.cpp 1.1.1, commit 1579b0254](https://github.com/ggml-org/llama.cpp/commit/1579b0254)

| CPU run | Warm samples | Prefill tok/s | Decode tok/s | Peak RSS |
|---|---:|---:|---:|---:|
| GopherLLM before final-layer trimming | 4 | 10.05 | 8.81 | 6.11 GiB |
| GopherLLM with final-layer trimming | 4 | 12.97 | 9.84 | 6.07 GiB |
| llama.cpp with repacking | 2 | 32.58 | 27.14 | 17.43 GiB |
| llama.cpp without repacking | 4 | 17.41 | 7.62 | 9.50 GiB |

Rates are medians. CPU setup took 0.05–0.06 s in the updated GopherLLM
processes and 103.14 s with llama.cpp repacking. Setup excludes page faults
during inference. The GopherLLM warm samples recorded eight page-ins and
zero process-attributed disk reads. The repacked llama.cpp process had
zero warm page-ins and read 64 KiB.

The later llama.cpp control disabled extra weight buffer types. With
concurrent Xcode and simulator activity it took 20.77 s to set up and
read 26.73 GiB through the first repetition. Its warm decode samples
ranged from 2.65 to 14.70 tok/s. That host load limits the comparison
between the two llama.cpp configurations.

Batched Qwen4 prefill computes the final trunk layer's output only for
the last prompt token. It advances every token's KV and pooled keys or
recurrent state, and keeps every output row for NextN. The change follows
the same dependency as the reference graph's final-layer row selection.
[llama.cpp Qwen4 graph](https://github.com/ggml-org/llama.cpp/blob/1579b0254/src/models/qwen4exp.cpp#L535-L555)

Both GopherLLM builds agreed on all 17 greedy predictions. They agreed
with llama.cpp on 13 of 17 with repacking and 14 of 17 with repacking
disabled. In a separate 24-token prefill test, the untrimmed and trimmed
medians were 2.08 s and 2.32 s with overlapping ranges. The final prompt
logits and first decode logits matched exactly.

The selective Metal comparison used `output.weight` on the GPU and kept
the trunk on the CPU in both engines. Repacking was disabled in llama.cpp.
With the same inputs and concurrent background activity, four warm
samples per engine produced these medians.

| Vocabulary projection on Metal | Prefill tok/s | Decode tok/s | Peak RSS |
|---|---:|---:|---:|
| GopherLLM with final-layer trimming | 5.40 | 4.14 | 5.68 GiB |
| llama.cpp | 13.68 | 7.47 | 10.09 GiB |

Warm decode ranged from 3.39 to 5.76 tok/s in GopherLLM and from 1.32
to 12.36 in llama.cpp. The processes recorded 13 and 7,321 warm page-ins,
respectively, and read 0.23 and 115.11 MiB. The two engines agreed on
14 of 17 predictions.

### CPU attention scratch space

QSA grows its score buffer in pages of 64 positions. The serial path
uses one row. When attention switches to parallel execution, each head
gets a separate row with a stride equal to the current context length.
Run `go test ./internal/engine -bench Qwen4QSAScoreBufferGrowth -benchmem -run '^$'`
to measure allocations over 512 positions.

### Grouped CPU projections

The llama.cpp CPU run reported a 19.48 GiB buffer for repacked weights.
Its ARM kernel groups multiple output rows and reuses Q8_K activations.
The benchmark measures the layout and integer kernels together.
[llama.cpp packing and activation preparation](https://github.com/ggml-org/llama.cpp/blob/1579b0254/ggml/src/ggml-cpu/repack.cpp#L4280-L4343)

GopherLLM groups compatible FP32-input projections for the shared
expert's gate and up, QSA's query, key and value, and DeltaNet's
QKV/gate and beta/alpha. Each group uses one worker dispatch on the
original mapped bytes. The existing per-row kernels keep their
activation precision and reduction order.

In a separate A/B on the same workload, median CPU decode increased
from 9.68 to 10.00 tok/s over six warm samples per build. Both builds
peaked at 6.08 GiB RSS and agreed on all 17 greedy predictions. The
median projection times for DeltaNet, QSA and the shared expert's
gate/up fell from 533 to 511 µs, 538 to 431 µs and 135 to 81 µs,
respectively, with exactly matching outputs.

### Shared expert dispatch and ARM64 Q4_K rows

The Q4_K_M checkpoint has eight routed experts per token and one shared
expert. All 40 trunk layers can schedule the shared expert in the same
gate/up and down dispatches as the routed experts. The router's
accumulation order and the final shared-gate scaling and addition are
preserved. The extra slot uses about 14 KiB of scratch with these tensor
dimensions. The worker tasks use the original mapped weight bytes.

With the MoE stage measured on representative layers from the GGUF,
median time fell from 722 to 653 µs with Q4_K down weights and from
753 to 654 µs with Q6_K down weights. The grouped outputs exactly
matched the separately dispatched outputs for both layers.

The ARM64 FP32 kernel loads each activation group once for two mapped
Q4_K rows. Each row accumulates its terms in the same order as the
single-row kernel. Odd ranges finish with the single-row kernel.
In an isolated 256-row test, median time went from 77 to 57 µs at
2,048 input columns and from 317 to 224 µs at 8,192 columns.

The same M2 Max ran the 12+16 workload with baseline, shared dispatch,
and shared dispatch plus the ARM64 kernel, then in reverse order.
The table gives medians over six warm samples per build.

| CPU build | Prefill tok/s | Decode tok/s | Decode range | Peak RSS |
|---|---:|---:|---:|---:|
| Before both changes | 12.83 | 10.03 | 9.82–10.09 | 6.08 GiB |
| Shared expert dispatch | 13.35 | 10.33 | 10.16–10.39 | 6.07 GiB |
| Shared expert dispatch and ARM64 row pairs | 14.59 | 11.77 | 11.55–11.84 | 6.07 GiB |

All builds agreed on all 17 greedy predictions. The baseline recorded
22 warm process page-ins and 0.28 MiB of process-attributed reads,
compared with 15 page-ins and 0.02 MiB for the combined build. The OS
file cache was left in place.

### Resident prefill and decode

The resident graph can process the whole prompt before it starts
generation. Only the last prompt position projects onto the vocabulary.
Earlier positions update the last layer's attention history and skip its
feed-forward block. The CPU DeltaNet cache is allocated if execution
starts or resumes on the CPU.
For four streams and rank 256, the Q4_K and Q6_K up projections apply
the residual gates in the same Metal kernel.
Consecutive eligible GPU requests reset the graph's history and keep
its residency set attached. A device failure can replay the consumed
prompt and decode IDs on the CPU.

On the 32 GiB M2 Max with Q4_K_M, eight CPU threads and FP32 KV, six
warm samples per build used the same 48 prompt IDs and 32 decode inputs.
Across the A/B runs, median prefill rose from 32.61 to 39.19 tok/s and
decode from 31.08 to 36.02 tok/s. All 33 greedy predictions matched.
Each build recorded 115 warm process page-ins and a 19.76 GiB Metal
residency set. The GPU-only path dropped 62.81 MiB of CPU DeltaNet storage.

An earlier CLI check regenerated all 51 prompt tokens in every request
and performed 32 autoregressive decode forwards per run. Over four warm
repetitions, the medians were 33.62 prefill tok/s and 31.24 decode
forwards/s. The four warm decode rates ranged from 30.60 to 32.20.
All runs produced the same text. In the first request, prefill
including residency setup took 13.82 s. The OS file cache was left
in place.

Set `model` to the complete single-file Q4_K_M GGUF.

```sh
GOPHERLLM_QWEN4_RESIDENT=1 GOPHERLLM_QWEN4_GPU_PREFILL=1 \
GOPHERLLM_QWEN4_PLE_CACHE_MIB=8 GOPHERLLM_KV_F16=0 \
  bin/gopherllm-metal "$model" --metal --threads 8 --temp 0 --repeat-penalty 1 \
  --raw-prompt --bench --bench-runs 5 --max-tokens 33 \
  --prompt 'This is a simple counting exercise. Write out the positive integers in ascending order, separated by commas and spaces. Start at one and continue steadily until the list reaches one hundred. The requested sequence begins as follows: 1, 2, 3,'
```

For comparison with the fixed-input test, use 32 decode forwards for
a request that emits 33 tokens. Its first token comes from prefill.

### Single-token Metal projections

The resident graph shares each Q4_K or Q6_K block across eight SIMD
lanes in the residual mixer, attention and shared expert projections.
The dedicated Q6_K vocabulary kernel still handles the 2,048-wide head.
Greedy selection reduces groups of 4,096 logits in parallel, reusing
the attention score buffer for the winners. Ties favor the lowest ID.
The new matrix projections group FP32 additions differently, so individual
logits can differ from the earlier graph.

On the 32 GiB M2 Max with Qwen4-35B-A3B Q4_K_M, the two builds each
ran one warm-up and six timed repetitions. Median warm decode throughput
rose from **31.21 to 36.90 steps/s** (+18.2%). All 49 greedy predictions
matched, including the first prediction from prefill. The median GPU time
for the combined 16 prompt and 48 decode steps fell from 1,652 to 1,334 ms.
Background CPU load varied. The first prefill including residency took
19.0 s and 25.6 s respectively, so this mode is most useful for repeated
requests in the same process.

To reproduce the workload, set `model` to the GGUF path and run

```sh
ids=$(mktemp)
seq 2000 2063 > "$ids"
GOPHERLLM_COMPARE_IDS="$ids" GOPHERLLM_COMPARE_MODEL="$model" \
GOPHERLLM_COMPARE_PROMPT=16 GOPHERLLM_COMPARE_DECODE=48 GOPHERLLM_COMPARE_CONTEXT=64 \
GOPHERLLM_COMPARE_THREADS=8 GOPHERLLM_COMPARE_RUNS=7 GOPHERLLM_COMPARE_KV_FORMAT=f32 \
GOPHERLLM_COMPARE_METAL=1 GOPHERLLM_NO_METAL_WARMUP=1 GOPHERLLM_KV_F16=0 \
GOPHERLLM_QWEN4_RESIDENT=1 GOPHERLLM_QWEN4_GPU_PREFILL=1 GOPHERLLM_QWEN4_PLE_CACHE_MIB=8 \
  go test -tags metal ./internal/engine -run '^TestDecoderComparison$' -count=1 -v
rm -f "$ids"
```

Divide 48 billion by the median `decode_ns` for repetitions 1 through 6.
The `qwen4_resident_decode_tokens` field should be 48 in every sample.
