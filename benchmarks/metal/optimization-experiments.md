# Metal optimization experiments

These measurements are from an Apple M2 Max. Each comparison uses its
own starting build. [Decoder comparison](decoder-comparison.md).

## Prefill on real Ministral and Qwen checkpoints

The whole-prefill benchmark processes fixed input IDs and measures the
transformer body without reading vocabulary logits. Each 256-token value
below is the median of two benchmark averages, with two timed submissions
per average after a warm-up. Lower milliseconds are better.

| Change | Ministral 3 3B Q4_K_M | Qwen3 4B Q8_0 | Decision |
| --- | ---: | ---: | --- |
| Widen the FP32 reduction step from 16 to 32 columns and store in token order | 414 → 468 ms | 409 → 479 ms | The wider step slowed both checkpoints. |
| Write aligned 32-token output tiles straight to device memory | 415 → 415 ms | 414 → 418 ms | There was no consistent gain from the store change alone. |
| Use FP16 operands and FP32 accumulation in the 32-column step | 414 → 416 ms | 409 → 418 ms | The 256-token case slowed and some Q8_0 synthetic cases exceeded their numerical tolerance. |
| Compute dense prefill attention for eight query rows with FP32 SIMD matrices and 32-key partials | 329.4 → 334.7 ms | 358.0 → 365.3 ms | Checkpoint parity passed. Small prompts took longer. |

The first wide-output prototype declared a shader array with a function-constant
size. The pipeline was unavailable and the benchmark ran the fallback. The
prototype was replaced with explicitly sized threadgroup memory and the
pipeline was validated before repeating the timings.

The eight-query attention prototype also slowed Qwen continuations. With
128 appended tokens and an existing 511-token prefix, the transformer body
went from 227.4 to 238.2 ms. With a 1535-token prefix it went from 325.4 to
345.6 ms. These are medians of two warm benchmark averages with two timed
submissions per average in ABBA order.

## Prefill tile microbenchmarks

An isolated M2 Max Metal harness used the packed layer-0 gate and down
matrices from Ministral 3 3B Q4_K_M and Qwen3 4B Q8_0. Activations were
reproducible FP32 vectors at 64, 128 and 256 token positions. Each timing is
the median of seven interleaved GPU command-buffer intervals after warming
all variants. The comparison used the same 32-row × 64-token × 16-reduction
FP32 kernel in each corresponding run. The table shows 256-token cases in
milliseconds. The matrix dimensions are output rows by input columns.

| Experiment | Ministral Q4_K gate 9216 × 3072 | Ministral Q6_K down 3072 × 9216 | Qwen Q8_0 gate 9728 × 2560 | Qwen Q8_0 down 2560 × 9728 |
| --- | ---: | ---: | ---: | ---: |
| 64 rows × 32 tokens × 32 reduction, FP32 operands, 16 weights decoded per lane | 2.692 → 2.873 | 2.840 → 3.673 | 2.052 → 2.282 | 2.351 → 2.599 |
| Same tile with FP16 operands and FP32 accumulation | 2.692 → 2.556 | 2.840 → 3.337 | 2.052 → 2.058 | 2.351 → 2.343 |
| 64 rows × 64 tokens × 16 reduction, FP32 operands | 2.694 → 2.897 | 2.846 → 3.154 | 2.057 → 2.173 | 2.344 → 2.392 |
| 32 rows × 128 tokens × 16 reduction, FP32 operands | 2.694 → 3.315 | 2.846 → 3.763 | 2.057 → 2.636 | 2.344 → 2.907 |
| Double-buffered 32 × 64 × 16 tile with one barrier per iteration, FP32 operands | 2.692 → 2.949 | 2.841 → 3.144 | 2.051 → 2.204 | 2.345 → 2.533 |

FP32 variants matched the existing outputs numerically across all entries.
The FP16 variant's relative L2 difference was approximately 2.7–2.8e−4. The Q4_K
gate improved in isolation, Q6_K down became slower, and the Q8_0 changes
were small. The selected implementation retains FP32 operands. The upstream llama.cpp build that was measured
used its 64 × 32 × 32 kernel with half operands and float accumulation for
all three formats on this Mac. [Pinned llama.cpp matrix kernel](https://github.com/ggml-org/llama.cpp/blob/171527522610996f5f0acf12334e185156ca8f44/ggml/src/ggml-metal/kernels/mul_mm.metal)

### Packed weight loads

Another sweep used the same four real matrices and 32 × 64 × 16 FP32
tile. It compared two-byte-aligned half scale and packed ushort loads,
staging eight consecutive weights with one lane using paired loads, and
combining both changes. Each variant ran in rotation with the baseline
for seven warm GPU command-buffer samples at 64, 128 and 256 tokens.
All tested outputs matched exactly numerically. These are median milliseconds
at 256 tokens.

| Matrix | Current | Aligned loads | Paired staging | Combined |
| --- | ---: | ---: | ---: | ---: |
| Ministral Q4_K gate | 2.537 | 2.537 | 2.982 | 3.007 |
| Ministral Q6_K down | 2.683 | 2.777 | 2.827 | 2.998 |
| Qwen Q8_0 gate | 1.900 | 1.895 | 1.987 | 1.980 |
| Qwen Q8_0 down | 2.174 | 2.169 | 2.272 | 2.270 |

Paired staging slowed every matrix in the table. Aligned loads alone
slowed Q6_K and made little difference on the other matrices. The
matrix path keeps its byte-based loaders.
[Metal Shading Language packed type layout](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)

### Striping packed weights across output rows

A prototype reorganized the packed layer-0 matrices into 32-row by
32-column stripes. In the compact layout, quantized codes and scales
occupy separate contiguous planes and the number of weight bytes stays
the same. CPU unpacking matched the original layout bit for bit, and
the FP32 GPU outputs matched across the measured prompt sizes.

| Matrix, 256 tokens | GGUF layout | Compact stripes |
| --- | ---: | ---: |
| Ministral Q4_K gate | 2.538 ms | 2.339 ms |
| Ministral Q6_K down | 2.684 ms | 2.559 ms |
| Qwen Q8_0 gate | 2.141 ms | 2.101 ms |
| Qwen Q8_0 down | 2.177 ms | 2.201 ms |

The seven interleaved warm GPU samples gave disjoint timing ranges
for both Ministral projections. Qwen's gate ranges overlapped at 256
tokens and the gate slowed from 1.236 to 1.664 ms at 64 tokens. An
expanded-scale variant took 2.218 ms for Q4_K and 2.540 ms for Q6_K
at 256 tokens, with 33% and 22% more weight bytes respectively. These
are projection measurements. Serving both the existing decode layout
and the striped layout requires a second weight representation.

Two temporary whole-prefill builds then tried the compact Ministral
layout on all 78 FFN projections. One retained a second packed copy.
The other repacked each layer on the GPU and reused one private
scratch buffer. Each value is the median of four warm timings per
path in one loaded process at each prompt length. Both builds
produced bit-identical logits for all 131,072 vocabulary entries
in the fixed 64-token validation case.

| Prompt | Retained copy baseline → candidate | GPU scratch baseline → candidate |
| --- | ---: | ---: |
| 64 tokens | 89.301 → 85.032 ms | 89.379 → 107.110 ms |
| 128 tokens | 152.656 → 145.685 ms | 152.935 → 161.415 ms |
| 256 tokens | 305.011 → 290.650 ms | 304.467 → 306.989 ms |

The retained layout added 1,275 MiB of weight copies and took 0.841 s
to prepare on this host. Repacks into a 52.5 MiB scratch buffer made
all three cases slower. The existing packed layout stays in use.

### ARM I8MM for Qwen Q8_0 prefill

The M2 Max exposes I8MM as well as the existing SDOT instructions. Two
prototypes used I8MM to compute two output rows by two tokens together
with the original Q8_0 weight bytes. One reordered the current SDOT
activation layout at load time. The other used a layout prepared for
I8MM. Both matched SDOT bit for bit for every output row in a 12-token
validation using real Qwen layer-0 gate and down weights.

The table gives median milliseconds for activation packing and
projection combined, using eight workers and three measurements
of four iterations for each case. These timings isolate a projection.

| Matrix and prompt | SDOT | I8MM with SDOT layout | I8MM with its own layout |
| --- | ---: | ---: | ---: |
| Qwen Q8_0 gate, 32 | 2.887 | 3.853 | 6.198 |
| Qwen Q8_0 gate, 128 | 13.639 | 14.841 | 14.209 |
| Qwen Q8_0 down, 32 | 2.585 | 3.582 | 3.596 |
| Qwen Q8_0 down, 128 | 14.499 | 14.130 | 14.424 |

The ranges overlapped for down at 128 tokens and both I8MM approaches
were slower in the other cases. The CPU path keeps SDOT.
[Arm I8MM implementation notes](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/optimize-llama-cpp-with-arm-i8mm-instruction)

### SIMD-group staging and fused SwiGLU

Two more matrix sweeps kept the existing FP32 multiplication and output
precision. The first gave each SIMD group private staging for both
operands and replaced the two threadgroup-wide barriers per reduction
step with SIMD-group barriers. It tried six tile sizes and one or four
SIMD groups per threadgroup. The second loaded the packed weights straight
into SIMD matrix fragments and read activations from device memory. It
tried ten tile sizes with two- or four-weight loads and used one
threadgroup barrier to initialize the fragment layout before the reduction.
Every tested output matched the current kernel numerically.

The table shows the baseline and fastest variant from each separate
256-token sweep. Times are median GPU command-buffer milliseconds from
seven interleaved warm samples per variant.

| Matrix | Independent SIMD-group staging | Register operands |
| --- | ---: | ---: |
| Ministral Q4_K gate | 2.541 → 3.238 | 2.540 → 4.014 |
| Ministral Q6_K down | 2.685 → 3.363 | 2.694 → 4.353 |
| Qwen Q8_0 gate | 1.912 → 2.137 | 1.911 → 2.303 |
| Qwen Q8_0 down | 2.177 → 2.357 | 2.180 → 2.623 |

A third sweep used the real layer-0 gate and up weights together. It
combined both projections and SiLU in one dispatch, sharing the staged
activations and keeping projection results in registers or threadgroup
memory. The baseline issued the two existing projections on the concurrent
encoder, then applied SiLU after a buffer barrier. All variants matched the
baseline numerically at 64, 128 and 256 tokens.

| Checkpoint, 256 tokens | Separate → fastest fused |
| --- | ---: |
| Ministral Q4_K gate and up | 5.405 → 5.722 ms |
| Qwen Q8_0 gate and up | 3.797 → 3.930 ms |

The runs started at nominal thermal state. One-minute host load was high
and some samples had wide ranges. The interleaved 256-token medians favor
the existing kernel in every case. The three prototypes stayed out of the
runtime. [Apple SIMD-group synchronization guidance](https://developer.apple.com/documentation/apple-silicon/porting-your-metal-code-to-apple-silicon)

### Metal Performance Shaders with a temporary FP32 matrix

The same four layer-0 matrices were benchmarked with
`MPSMatrixMultiplication`. The timed conversion decodes the packed
weights into a reusable private GPU buffer, followed by the FP32
multiply in the same command buffer. A second measurement reuses the
decoded weights and times only the multiply. The three paths were
interleaved, with seven warm samples for each at 64, 128 and 256
tokens. All results matched numerically.

| Matrix, 256 tokens | Current packed kernel | GPU unpack + MPS | MPS with weights already decoded |
| --- | ---: | ---: | ---: |
| Ministral Q4_K gate | 2.538 ms | 2.428 ms | 1.896 ms |
| Ministral Q6_K down | 2.688 ms | 2.452 ms | 2.095 ms |
| Qwen Q8_0 gate | 1.904 ms | 2.186 ms | 1.788 ms |
| Qwen Q8_0 down | 2.178 ms | 2.384 ms | 2.032 ms |

Unpacking and multiplying improved the isolated Ministral projections
by 4–9%, and slowed both Qwen projections. The full conversion required
a 108 MiB private buffer for one Ministral projection and would require
ending the graph's compute encoder for each MPS operation. The matrix
path stays packed. [Apple MPS matrix multiplication](https://developer.apple.com/documentation/metalperformanceshaders/mpsmatrixmultiplication)

## Dense decode on real checkpoints

The fixed-input comparison uses 64 prompt IDs and 32 decode steps. Where
indicated, it alternates builds in ABBA order and reports six warm samples
per build. Host snapshots are outside the timed sections.

| Change | Checkpoint and workload | Before → After | Decision |
| --- | --- | ---: | --- |
| Factor scale and minimum outside the Q4_K dot product | Ministral, 160 prompt tokens, 64 materialized-logit decode steps | 89.8 → 91.5 tokens/s | The fused and separate gate paths failed the bitwise parity test. |
| Assign each Q4_K block to four SIMD lanes instead of eight | Ministral, fixed IDs, ABBA | 90.10 → 75.46 tokens/s | All 33 predictions matched. Decode slowed by 16.2%. |
| Merge Q/K into one projection dispatch, including V when its format matches | Both dense checkpoints, fixed IDs, ABBA | Ministral 89.33 → 88.39, Qwen 64.70 → 64.61 tokens/s | All 33 predictions matched. The extra kernel produced no gain. |
| Sweep two, four and eight SIMD groups per threadgroup | Ministral, fixed IDs, six warm samples per shape | 90.55 / 89.81 / 88.85 tokens/s | The difference between two and four groups was smaller than the observed variation. Four remains the default. |

A follow-up alternated Ministral builds in ABBA order with one warm-up
and three timed repetitions per process. Rates below are medians in
tokens/s. The 128-thread cap changed the Metal pipeline descriptor and
left the measured grid dimensions fixed. Both the cap and the 16-lane
variant used packed scale/min loads, so each is compared against that
build in its own measurement window.

| Change | Before → After | Decision |
| --- | ---: | --- |
| Load consecutive Q4_K scale/min bytes through aligned 16-bit words | 88.43 → 89.07 | The sample ranges overlapped. |
| Specialize the Q4_K pipelines for at most 128 threads per threadgroup | 89.58 → 81.63 | Decode slowed by 8.9%. |
| Assign 16 SIMD lanes to each Q4_K block | 89.33 → 76.32 | Decode slowed by 14.6%. |

All variants passed the synthetic dense parity tests and reproduced all
33 llama.cpp selections for every fixed-input repetition. The runtime
retains the previous Q4_K loads, eight lanes per block, and the original
pipeline descriptors. [Apple guidance on threadgroup limits and register pressure](https://developer.apple.com/videos/play/tech-talks/10580/)

For the Q4_K lane experiment and the adjacent normalized RoPE comparison, the
Mac reported nominal thermal state at all process boundaries and was powered
by AC. The one-minute load averages were between 4.39 and 5.23. This
observation cannot determine the thermal state during earlier runs that had
no host telemetry. [Apple thermal state reference](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.enum)

## Inkling expert decode

The synthetic tests used mmap-backed expert banks with input dimension 2304,
intermediate dimension 1152, eight routed experts and one token. A layer
timing includes both routed projections and the weighted expert reduction.

| Change | Measurement | Before → After | Decision |
| --- | --- | ---: | --- |
| IQ4_NL byte-pair lookup | Median of four 55-layer samples | 0.616 → 0.646 ms/layer | Reverted. |
| NVFP4 immediate E2M1 lookup and direct scale-bit conversion | Median of four 55-layer samples | 0.606 → 0.903 ms/layer | Reverted. |
| Share an activation load between gate and up in IQ4_NL and NVFP4 | Median of five 55-layer samples per type | IQ4_NL 0.968 → 0.915, NVFP4 1.026 → 0.957 ms/layer | Repeated samples overlapped. The separate loaders remain in use. |
| Raise expert rows per threadgroup from four to 16 | Real IQ4_NL, 64 prompt tokens, 32 resident decode steps, two warm samples | 19.38 → 19.16 tokens/s | Synthetic IQ4_NL fell from 0.987 to 0.595 ms/layer. The checkpoint kept all 33 predictions and ran slightly slower. |

## Inkling Metal prefill and command scheduling

Each experiment interleaved two settings of the same build on the M2 Max,
using the same 64 prompt IDs and 32 forced decode steps. The table shows
medians of three warm runs per setting, in tokens/s. All 64 prompt tokens
used grouped Metal MoE and all 33 greedy selections matched the saved
llama.cpp reference for both checkpoints.

| Experiment | IQ4_NL prefill | UD-Q3_K_XL prefill | IQ4_NL decode | UD-Q3_K_XL decode |
| --- | ---: | ---: | ---: | ---: |
| 32 → 64 prompt positions per command | 40.42 → 41.14 | 40.49 → 40.40 | 20.40 → 20.43 | 18.33 → 18.54 |
| Concurrent encoder with graph barriers → serial encoder | 41.13 → 36.63 | 40.76 → 34.09 | 20.32 → 18.14 | 18.45 → 16.06 |

The 64-position prototype raised the graph's total scratch budget from
16 to 32 MiB for a small prefill gain on one checkpoint. The 32-position
limit and 16 MiB budget remain in use. The serial encoder used implicit
ordering for graph dispatches and retained the shared expert barriers.
It slowed both prefill and decode, so the graph keeps the concurrent
encoder and explicit barriers.
[Apple Metal resource synchronization](https://developer.apple.com/documentation/metal/resource-synchronization)

A separate prototype batched short key/value convolutions across a whole
prompt chunk. Each GPU thread advanced one channel's history ring while
attention continued to write its cache and read it in token order. The
32-position baseline and prototype ran in ABBA order, with one warm-up
and two timed repetitions per process. The F32 and Q8_0/IQ4_NL synthetic
tests passed and all 33 greedy selections matched llama.cpp on both real
checkpoints.

| Checkpoint | Prefill baseline → prototype | Decode baseline → prototype |
| --- | ---: | ---: |
| IQ4_NL | 41.92 → 42.07 | 20.58 → 20.17 |
| UD-Q3_K_XL | 40.79 → 41.14 | 18.23 → 18.15 |

Rates are medians in tokens/s. Prefill gained less than 1% on each file,
and IQ4_NL decode lost 2.0% with the shared convolution kernel. The
prototype was reverted.

With the quantization-specific expert pipelines enabled, a threadgroup
bitonic sort replaced the per-pair ranking loop. It packed the expert
number and original slot into a sortable key and kept both the stable
order and the four-token tiles. On the same workload, four warm samples
per build in ABBA order gave prefill medians of 44.28 → 44.33 tokens/s
for UD-Q3_K_XL and 46.41 → 45.55 tokens/s for IQ4_NL. Both checkpoints
matched all 33 llama.cpp selections in each repetition. The ranking
loop stays in use.

After batching causal attention, a second convolution prototype moved all
K/V positions into one dispatch per projection. Each thread advanced its
channel's history in order. Decode retained a single-position convolution
kernel. Four warm samples per build in ABBA order gave prefill medians of
53.10 → 53.06 tokens/s on UD-Q3_K_XL and 56.32 → 56.25 on IQ4_NL. All
33 llama.cpp selections matched in each repetition. The per-position
convolution remains in use.

### Decode attention threadgroup size

The M2 Max microbenchmark used the production shader, seeded FP32
inputs, 24 query heads, eight KV heads, 128 channels per head and a
16-channel relative projection. The visible window wrapped once in
the ring. Each number is the median of nine interleaved GPU command
buffer samples in microseconds for one attention visit.

| Visible rows | 1 SIMD group | 4 SIMD groups | 8 SIMD groups | 16 SIMD groups | 32 SIMD groups |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 1047.75 | 300.12 | 187.75 | 145.38 | 201.62 |
| 512 | 2357.12 | 555.54 | 292.00 | 173.33 | 196.54 |
| 1024 | 3726.92 | 918.42 | 481.17 | 265.00 | 284.37 |
| 2048 | 5958.00 | 1521.38 | 773.87 | 414.50 | 437.58 |
| 4096 | 11892.50 | 3076.04 | 1576.88 | 838.67 | 871.12 |

Four groups were slower than eight. Thirty-two groups were slower
than sixteen at every tested width. The maximum absolute output
difference across all cases, against the one-group shader, stayed
below `2.6e-7`. [Apple guidance on Metal compute](https://developer.apple.com/videos/play/tech-talks/10580/)

An isolated follow-up satisfied the same attention math with fixed
128-channel heads and 16-channel relative vectors. At 1024 visible
rows and 16 SIMD groups it measured 368.37 → 142.42 µs in nine
interleaved GPU samples. Its output matched the dynamic 16-group
shader numerically. [Full-checkpoint timings](#fixed-attention-dimensions)

The work distribution and synchronization trade-offs follow Apple's compute
guidance. The attention prototype used stable partial-softmax reductions
across key partitions. [Apple GPU compute guidance](https://developer.apple.com/videos/play/wwdc2022/10159/) · [FlashAttention-2](https://arxiv.org/abs/2307.08691)

## Dense prefill GPU stage timing

An instrumented, temporary build measured each stage of the resident
dense prefill with Metal timestamp counters on an M2 Max. It used
three warm submissions per checkpoint and length. Each timed stage
had its own compute encoder, so the shares identify expensive work
in the instrumented build. The table gives each stage's median
timestamp interval as a percentage of the sum of the eight measured
stages. The initial norm and vocabulary projection are outside that sum.

| Checkpoint and prompt length | Gate/up + SiLU | Down | Q/K/V | Attention | Output projection | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ministral, 128 | 44.5% | 23.7% | 16.6% | 3.1% | 10.7% | 1.3% |
| Ministral, 256 | 43.8% | 23.4% | 15.1% | 6.3% | 10.6% | 0.7% |
| Qwen, 128 | 43.9% | 24.9% | 14.9% | 4.1% | 10.4% | 1.7% |
| Qwen, 256 | 42.5% | 24.3% | 13.9% | 8.0% | 10.3% | 1.1% |

[Apple GPU counter sampling](https://developer.apple.com/documentation/metal/gpu-counters-and-counter-sample-buffers)

## Inkling GPU stage timing

A temporary build used Metal timestamp counters to time separate compute
passes for routing and expert projections on the M2 Max. It ran each
checkpoint with 64 fixed prompt IDs and 32 decode steps, with two warm
repetitions after one warm-up. Prefill used two 32-position chunks and
grouped experts. Both models matched all 33 llama.cpp greedy selections
in each repetition.

Each value is the median share of measured GPU timestamp intervals.
The graph column includes attention, dense projections, loop and
residual operations, and the output head. Splitting the encoder changes
the work schedule, so these shares locate costs in the instrumented build.

| Checkpoint and phase | Graph | Routing and grouping | Gate/up | Down | Expert reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| UD-Q3_K_XL, prefill | 55.2% | 1.6% | 29.9% | 13.3% | 0.1% |
| IQ4_NL, prefill | 57.8% | 1.7% | 27.4% | 13.0% | 0.1% |
| UD-Q3_K_XL, decode | 65.2% | 8.5% | 17.4% | 8.3% | 0.6% |
| IQ4_NL, decode | 66.3% | 9.6% | 15.4% | 8.1% | 0.7% |

### Batched Q5_K and BF16 attention projections

The UD-Q3_K_XL checkpoint includes Q5_K attention matrices and small
BF16 sink and convolution projections. A prototype used a packed
matrix kernel for Q5_K and shared each BF16 weight load across up to
four prompt positions. The existing path issues a matrix-vector
dispatch for each position for both formats.

With 64 fixed prompt IDs and 32 decode steps, four warm samples per
setting in ABBA order gave prefill medians of 49.85 → 51.70 tokens/s
with both changes enabled. The warm prefill ranges overlapped
(46.59–52.47 and 48.53–52.70 tokens/s respectively). All 33 llama.cpp
selections matched in each repetition.

A follow-up warmed each mode once and interleaved four samples per
mode within one loaded process. Prefill medians were 47.30 tokens/s
for the existing path, 47.98 for Q5_K batching alone, 48.26 for BF16
batching alone and 48.05 for both. The host's one-minute load average
exceeded 100 at the boundaries of this follow-up. The sample ranges
overlapped again, and all 33 llama.cpp selections matched in each
repetition. The prototypes stayed out of the runtime pending a clearer
model-level result.

## Inkling changes in the runtime

### Layer-wise Metal prefill

The resident graph processes a chunk of prompt positions at each logical
layer visit. F32 and Q8_0 projections share weight loads across positions.
KV and short convolution state still advance in position order at
each visit. The GPU keeps separate residual banks and FFN loop messages
for each position, using up to 16 MiB of extra scratch per loaded graph.

The initial measurement used chunks of at most four. On the M2 Max,
the same test binary ran the 27-token prompt three times
per mode. The table uses the mean of the second and third prefill times.
Both modes processed the entire prompt and all 11 decode steps on Metal
and matched the 12 greedy token IDs from llama.cpp for each checkpoint.

| Checkpoint | Token-major prefill tokens/s | Layer-wise prefill tokens/s | Gain |
| --- | ---: | ---: | ---: |
| IQ4_NL | 27.14 | 29.18 | 7.5% |
| UD-Q3_K_XL | 21.48 | 23.49 | 9.4% |

Build once, set `model` and `reference` to the checkpoint and the matching
llama.cpp logit rows, then run both schedules with the same binary.

```sh
go test -tags metal -c ./internal/engine -o /tmp/inkling-layer-batch.test
for disable in 1 0; do
  GOMAXPROCS=8 GOPHERLLM_NO_METAL_WARMUP=1 GOPHERLLM_PREFILL_CHUNK=4 \
    GOPHERLLM_NO_INKLING_LAYER_BATCH="$disable" GOPHERLLM_NO_INKLING_MOE_BATCH=1 \
    GOPHERLLM_INKLING_TEST_MODEL="$model" GOPHERLLM_INKLING_TEST_LOGITS="$reference" \
    GOPHERLLM_INKLING_TEST_REPEAT=3 GOPHERLLM_INKLING_TEST_METAL=1 \
    GOPHERLLM_INKLING_TEST_RESIDENT=1 GOPHERLLM_INKLING_TEST_RESIDENT_PREFILL=1 \
    /tmp/inkling-layer-batch.test -test.run '^TestInklingRealGGUF$' -test.v
done
```

### Grouped Metal experts during prefill

Metal routes every position in a prompt chunk, then groups positions that
selected the same expert. That expert's gate/up and down projections reuse
packed weight loads across positions. The GPU accumulates each token's
weighted outputs in the original routing order and updates its FFN
convolution state in position order.

The next same-binary A/B kept layer-wise attention enabled in both runs.
Rates use the second and third warm prefills of the 27-token prompt on the
M2 Max. Both modes matched all 12 llama.cpp greedy token IDs on each
checkpoint. Grouping covered all 27 positions.

| Checkpoint | Separate experts per position tokens/s | Grouped experts tokens/s | Gain |
| --- | ---: | ---: | ---: |
| IQ4_NL | 29.74 | 31.50 | 5.9% |
| UD-Q3_K_XL | 28.80 | 30.64 | 6.4% |

To isolate this change, use the same command with
`GOPHERLLM_NO_INKLING_LAYER_BATCH=0` and alternate
`GOPHERLLM_NO_INKLING_MOE_BATCH` between `1` and `0`.

The follow-up swept prompt chunks of four and eight on the same Metal
binary, using the fixed 64-prompt/32-decode workload. Each row combines
six warm samples per setting in ABBA order. Every Inkling token ran on
Metal, and each repetition matched all 33 llama.cpp greedy selections.

| Checkpoint | Chunk 4 prefill tokens/s | Chunk 8 prefill tokens/s | Gain |
| --- | ---: | ---: | ---: |
| IQ4_NL | 28.71 | 31.38 | 9.3% |
| UD-Q3_K_XL | 28.55 | 31.75 | 11.2% |

The four-row vector kernel divides a larger expert group into tiles.
This bounds register use and retains the routing order for reduction.
[MegaBlocks](https://proceedings.mlsys.org/paper_files/paper/2023/hash/5a54f79333768effe7e8927bcccffe40-Abstract-mlsys2023.html) ·
[Apple GPU compute guidance](https://developer.apple.com/videos/play/wwdc2022/10159/)

### Sixteen-position prefill

The 16-position configuration accepts larger chunks within the
existing 16 MiB batch scratch budget. Q8_0 attention projections reuse
the same packed weight vectors across four positions or use the tiled
matrix kernel when a chunk is large enough. Routed Q8_0 experts also reuse
the unpacked vectors across positions in each tile. KV and convolution
updates still advance in token order.

The fixed 64-prompt/32-decode benchmark interleaved the three settings
after a warm-up on the same M2 Max. These are medians of three warm
repetitions per setting. Each repetition processed all 64 prompt
positions with grouped experts and matched all 33 greedy selections
from the earlier llama.cpp reference run. macOS reported nominal thermal
state and AC power at the start and end of each checkpoint run.

| Checkpoint | 8, vector | 16, vector | 16, matrix where available |
| --- | ---: | ---: | ---: |
| IQ4_NL prefill tokens/s | 35.07 | 37.59 | 38.72 |
| UD-Q3_K_XL prefill tokens/s | 33.64 | 36.64 | 37.38 |

On the separate 27-token prompt, the eight-position scalar Q8_0 kernels
measured 33.68 tokens/s for IQ4_NL and 33.57 for UD-Q3_K_XL. The packed
vector kernels measured 37.92 and 35.63 tokens/s at the same chunk size.
These are warm medians from three repetitions per variant. All 12
reference selections matched. Set `GOPHERLLM_PREFILL_CHUNK=8` to use
smaller chunks. [Benchmark driver](decoder-comparison.md)

### Up to 32 prompt positions per command

The resident graph chooses a power-of-two chunk size from the model's
scratch requirements and the Metal sorting pipeline's threadgroup limit.
The maximum is 32 positions and the batch scratch budget remains 16 MiB.
`GOPHERLLM_PREFILL_CHUNK` can lower the limit for a run.

On the M2 Max, the fixed 64-prompt/32-decode test interleaved 16 and 32
positions in one build with three warm repetitions per setting. All 64
prompt tokens used grouped Metal MoE and all 33 greedy selections matched
the saved llama.cpp reference in each repetition.

| Checkpoint | 16 positions, tokens/s | 32 positions, tokens/s |
| --- | ---: | ---: |
| IQ4_NL prefill | 38.72 | 41.22 |
| UD-Q3_K_XL prefill | 37.47 | 40.63 |

[Apple threadgroup sizing](https://developer.apple.com/documentation/metal/calculating-threadgroup-and-grid-sizes)

### Fused RMS normalization and depth mix

The resident graph normalizes the current residual inside the Metal depth
mix dispatch. Attention, MoE input and final readout reuse that result in
the score and output phases. Completed residual blocks and the prior loop
row remain normalized when published because multiple queries read them.

The M2 Max comparison alternated the two builds in ABBA order for each
checkpoint. Each process ran one warm-up and two timed repetitions of the
same 64 prompt IDs and 32 forced decode steps. Rates are medians of four
warm samples per build in tokens/s. All 33 greedy selections matched
llama.cpp in every repetition, and all prompt and decode positions stayed
on the resident Metal graph.

| Checkpoint | Prefill before → after | Decode before → after |
| --- | ---: | ---: |
| IQ4_NL | 42.30 → 43.70 | 20.32 → 20.78 |
| UD-Q3_K_XL | 40.85 → 42.60 | 18.31 → 18.63 |

[Independent Metal depth-mix experiment](https://koosh0610.github.io/llama.cpp-inkling/#7-the-depth-mix)

### Quantization-specific grouped experts

Grouped Metal prefill uses function constants to select an expert bank's
quantization when its gate/up and down pipelines are compiled. The graph
reuses the pipelines across layers, and the generic path handles the other
formats. The bank remains packed and mapped.

On the M2 Max, two warm replays per process in ABBA order used the same
64 prompt IDs and 32 forced decode steps. All 64 prompt positions used
grouped experts, and all 33 greedy selections matched llama.cpp in each
replay. The medians in tokens/s were:

| Checkpoint | Prefill before → after | Decode before → after |
| --- | ---: | ---: |
| IQ4_NL | 43.15 → 46.48 | 20.90 → 20.66 |
| UD-Q3_K_XL | 42.55 → 44.03 | 18.90 → 18.89 |

[Apple guidance on function constants](https://developer.apple.com/videos/play/tech-talks/111373/)

### Batched causal attention

Within a resident prefill chunk, Metal normalizes and writes K/V for the
whole chunk before dispatching the attention queries together. Each query
ends at its own position. Before the cache ring wraps, all of the new K/V
rows occupy distinct slots and earlier rows remain readable. When a chunk
would overwrite the ring, the normalized K/V stay in the projection
buffers. Queries use the ring for earlier rows and the projection buffers
for rows in the current chunk. The graph publishes the newest ringful after
all queries finish. This keeps the same query-conditioned sink, relative
bias and output gate without another K/V allocation.

The initial version of batching used the per-position path for ring wrap.
On the M2 Max, its 64-prompt/32-decode workload gave the following
medians in tokens/s. Builds alternated in ABBA order, with four warm
samples per setting. All 33 llama.cpp selections matched in every
repetition for both checkpoints.

| Checkpoint | Prefill before → after | Decode before → after |
| --- | ---: | ---: |
| IQ4_NL | 46.30 → 56.22 | 20.78 → 20.61 |
| UD-Q3_K_XL | 44.23 → 53.02 | 18.73 → 18.71 |

For the ring-wrap comparison, each M2 Max process loaded the model and
processed 1020 prefix IDs before timing a 64-ID append and 16 forced
decode steps. Inkling's local ring holds 1024 rows. The before and after
builds were alternated in ABBA order, with two timed appends per build
and checkpoint. Context capacity was 1152; both builds used eight CPU
threads and the resident Metal graph for every position. The inputs
repeated the recorded IDs from the 64-prompt/32-decode comparison.
All 17 selections matched llama.cpp for every run.

| Checkpoint | Append before → after, tokens/s | Decode before → after, tokens/s |
| --- | ---: | ---: |
| IQ4_NL | 7.83 → 35.35 | 4.54 → 4.54 |
| UD-Q3_K_XL | 7.93 → 36.70 | 4.41 → 4.44 |

When a prefill chunk starts with at least 128 visible K/V rows, four
SIMD groups per query split the history and merge their softmax partials
in threadgroup memory. Set `GOPHERLLM_NO_INKLING_PREFILL_SPLIT_ATTENTION=1`
before creating the state to run the one-group prefill kernel. With the
same 1020-token prefix and 64-token append, the ABBA
comparison within one build measured 36.07 → 36.71 tokens/s for IQ4_NL
and 36.75 → 37.80 for UD-Q3_K_XL. All 17 greedy selections matched
llama.cpp in each run. At a 256-token prefix, the same 64-token append
measured 42.80 → 43.67 tokens/s for IQ4_NL and 42.85 → 43.36 for
UD-Q3_K_XL. The before and after runs agreed on all 17 selections.

The batched path also writes normalized Q/K/V inputs directly into the
matrix input buffers. This removes one copy per projection input and
position. A separate ABBA comparison at 64 prompt tokens measured
55.77 → 56.37 prefill tokens/s for IQ4_NL and 52.83 → 53.05 for
UD-Q3_K_XL. The sample ranges overlapped. Every replay matched all
33 llama.cpp selections.

[Apple Metal synchronization within a pass](https://developer.apple.com/documentation/metal/synchronizing-stages-within-a-pass)

### Batched loop control during prefill

The resident graph prepares query, key and value inputs in prompt-sized
slabs. It normalizes the controller inputs in one dispatch, then shares
the dense down, gain and forget weights across up to four positions.
Each position keeps its own loop messages and residual history. The
extra GPU scratch is 864 KiB for a 32-token Inkling 2 Mini chunk and
fits within the existing 16 MiB budget. When scratch or the control
pipeline is unavailable, the graph uses its per-position controller.
Set `GOPHERLLM_NO_INKLING_BATCH_CONTROL=1` before creating the graph
state to measure that schedule.

The M2 Max comparison interleaved four warm samples per setting within
one loaded process per checkpoint. Each workload used 64 prompt IDs
and 32 forced decode steps. All 33 greedy selections matched llama.cpp
in every repetition.

| Checkpoint | Prior prefill | Batched control prefill |
| --- | ---: | ---: |
| IQ4_NL | 54.46 tokens/s | 76.28 tokens/s |
| UD-Q3_K_XL | 44.10 tokens/s | 56.57 tokens/s |

Simulator activity produced unusually high host load during this run.
The IQ4_NL sample ranges were 53.88–55.17 and 75.04–76.62 tokens/s.
The UD-Q3_K_XL ranges were 38.20–44.86 and 41.92–67.19 tokens/s.
[Apple Metal resource synchronization](https://developer.apple.com/documentation/metal/resource-synchronization)

### Overlapping single-token Q/K/V controllers

The single-token graph encodes normalization, down projection and
controller update in three stages. Each stage dispatches all three
independent Q/K/V controllers before the buffer barrier. The extra
pair scratch is 36 KiB at width 2304. The per-controller schedule
remains available for aliased outputs, insufficient scratch, or with
`GOPHERLLM_NO_INKLING_PARALLEL_CONTROL=1` before state creation.

The A/B used one loaded M2 Max process per checkpoint, 64 fixed prompt
IDs and 32 decode steps. It warmed each schedule and interleaved four
timed repetitions per schedule. Every run used grouped Metal prefill
for all 64 prompt positions and matched all 33 llama.cpp selections.
Benchmarks ran sequentially on the host.

| Checkpoint | Serial decode | Overlapped decode |
| --- | ---: | ---: |
| UD-Q3_K_XL | 23.20 tokens/s | 24.86 tokens/s |
| IQ4_NL | 26.11 tokens/s | 27.85 tokens/s |

The host's one-minute load average fell from about 30 to 16 across the
two comparisons. The overlapped IQ4_NL samples ranged from 22.47 to
28.04 tokens/s. Prefill medians differed by less than 1% for both files.

### Fused residual convolutions

The attention post-convolution and FFN convolution can write their
results directly to the residual row in the same dispatch. At block
boundaries the old residual is still normalized and stored before
replacement. The temporal ring continues to store the unconvolved
inputs. K/V convolutions retain their dynamic taps and output buffers.
Set `GOPHERLLM_NO_INKLING_RESIDUAL_CONV=1` before creating a graph state
to compare with the separate convolution and vector dispatches.

The M2 Max used 64 fixed prompt IDs and 32 decode steps and
interleaved four warm runs per setting in one process per checkpoint.
All runs used the grouped Metal path and matched all 33 llama.cpp
selections. Numbers are medians in tokens/s.

| Checkpoint | Prefill staged → fused | Decode staged → fused |
| --- | ---: | ---: |
| UD-Q3_K_XL | 71.55 → 72.36 | 25.01 → 25.04 |
| IQ4_NL | 77.54 → 79.17 | 28.46 → 28.80 |

The host load at the process boundaries ranged from 9.23 to 17.49.
The IQ4_NL fused prefill samples ranged from 72.61 to 79.86 tokens/s.

### Batched FFN preparation

The grouped prompt graph prepares the FFN input for all positions in a
chunk before running the experts. Residual block snapshots still precede
their replacements. Causal convolutions advance in position order.
The FFN controller shares weights across prompt positions and briefly
uses the expert-down buffer for its messages. The allocation budget
stays the same. `GOPHERLLM_NO_INKLING_BATCH_FFN_CONTROL=1` selects the
per-position schedule when creating a state.

The M2 Max runs used 64 fixed prompt IDs and two decode steps.
Each loaded process warmed both schedules and interleaved four samples
per schedule. Both schedules enabled fused residual convolutions. All
64 prompt positions used grouped Metal MoE and both decode steps stayed
on Metal. All three selections matched the stored llama.cpp reference.

| Checkpoint | Per-position preparation | Batched preparation |
| --- | ---: | ---: |
| UD-Q3_K_XL | 73.28 tokens/s | 93.55 tokens/s |
| IQ4_NL | 79.32 tokens/s | 103.50 tokens/s |

The ranges were 73.06–73.70 versus 93.43–93.67 tokens/s for UD-Q3_K_XL
and 76.99–79.45 versus 102.65–103.97 for IQ4_NL. All timings ran
sequentially on the host.

### Shared activations in grouped expert gate/up

For IQ4_NL and NVFP4, grouped gate/up uses one activation load for both
projections within each quantization block. Each projection retains its
own scales and FP32 accumulator. The existing dot products cover
single-position groups and other formats. Set
`GOPHERLLM_NO_INKLING_SHARED_GROUP_GATE=1` before creating the graph state
to select the previous schedule.

On the M2 Max, both settings ran in the same loaded process per
checkpoint, with 64 fixed prompt IDs and two forced decode steps.
Each setting contributed four interleaved warm samples. All 64 positions
used grouped Metal MoE, both decode steps remained resident, and all
three selections matched the stored llama.cpp reference.

| Checkpoint | Independent loads | Shared loads |
| --- | ---: | ---: |
| UD-Q3_K_XL | 90.87 tokens/s | 98.24 tokens/s |
| IQ4_NL | 103.75 tokens/s | 115.82 tokens/s |

The sample ranges were 88.86–91.21 and 96.96–98.72 tokens/s for UD-Q3_K_XL,
and 103.28–104.08 and 115.39–116.37 for IQ4_NL. The one-minute host load
averages ranged from 5.29 to 6.12. The runs were sequential.
[Apple guidance on measuring GPU memory bandwidth](https://developer.apple.com/documentation/xcode/measuring-the-gpus-use-of-memory-bandwidth)

### Threadgroup sizes for grouped experts

With shared gate/up activation loads enabled, a temporary build varied the
SIMD-group count for gate/up and down independently. Each setting kept
one output row per SIMD group. Both Inkling checkpoints used 64 fixed
prompt IDs and two forced decode steps with three interleaved warm
repetitions per setting after warming all nine shapes. All prompt
positions used grouped Metal experts, and all three greedy selections
matched llama.cpp in every repetition.

| SIMD groups, gate/up × down | UD-Q3_K_XL prefill | IQ4_NL prefill |
| --- | ---: | ---: |
| 4 × 4 | 98.26 | 114.54 |
| 2 × 4 | 97.40 | 114.70 |
| 8 × 4 | 99.13 | 115.01 |
| 4 × 2 | 98.66 | 114.32 |
| 4 × 8 | 98.78 | 114.86 |
| 2 × 2 | 98.42 | 114.68 |
| 8 × 8 | 99.02 | 115.93 |
| 2 × 8 | 98.86 | 115.51 |
| 8 × 2 | 99.18 | 114.86 |

Rates are medians in tokens/s. The best changes were under 1.3%, with
timing ranges that overlapped the baseline. The existing four-group
dispatches stay in use.
[Apple guidance on threadgroup sizing and occupancy](https://developer.apple.com/videos/play/tech-talks/10580/)

### CPU logit softcap

Both checkpoints apply a nonlinear softcap before token selection.
Large vocabularies now use the existing Go worker pool to apply the
same scalar transform to disjoint ranges. Bitwise tests cover
nonfinite values, range boundaries and the full vocabulary length.

On the M2 Max, three warm measurements per setting on a 200,058-logit
row gave 2.390 → 0.671 ms with four threads and 2.461 → 0.803 ms
with eight threads, with zero allocations per operation. Both timings
include resetting the input from the same source row. This measures
the CPU stage in isolation.

### Split attention for long decode

Once a single query sees at least 128 K/V rows, each head divides the
visible history among 16 Metal SIMD groups when the pipeline and device
can run a 512-thread group with the required threadgroup memory. Eight
groups remain available on devices with a lower limit and via
`GOPHERLLM_INKLING_DECODE_ATTN_PARTS=8`. A group computes its
segment's maximum, softmax mass and weighted value sum. The threadgroup
merges the partials at a common maximum and applies the output gate.
Only the first segment includes the attention sink. The reduction uses
threadgroup memory and needs no device scratch allocation. Set
`GOPHERLLM_NO_INKLING_SPLIT_ATTENTION=1` before creating the state to
compare with the one-group kernel.
[Flash-Decoding by Dao et al.](https://pytorch.org/blog/flash-decoding/)

The initial comparison of one and eight groups on the M2 Max used
a 1020-token prefix, a 64-token append and 16 forced decode steps.
Two processes per setting alternated in ABBA order using the same
build. All 17 selections matched llama.cpp in every run.

| Checkpoint | Decode before → after, tokens/s |
| --- | ---: |
| IQ4_NL | 4.55 → 17.53 |
| UD-Q3_K_XL | 4.44 → 16.09 |

With the same input, a follow-up alternated eight and 16 SIMD groups
per head in one build. Each median uses two timed runs after the
1084 prompt tokens. All 17 selections matched the stored llama.cpp
reference on both checkpoints.

| Checkpoint | 8 groups, decode tokens/s | 16 groups, decode tokens/s |
| --- | ---: | ---: |
| IQ4_NL | 17.46 | 21.95 |
| UD-Q3_K_XL | 16.13 | 19.72 |

### Fixed attention dimensions

For Inkling models with 128 channels per query/key head and a
16-channel relative projection, the Metal compiler receives both
sizes as function constants. The attention calculation and FP32
inputs stay the same. The graph can fall back to the dynamic shader.
`GOPHERLLM_NO_INKLING_FIXED_ATTENTION=1` selects the dynamic version
before creating the state.

With a 1020-token prefix, a 64-token append and 16 forced decode
steps, an ABBA run on the M2 Max produced these medians in tokens/s.
All 17 selections matched llama.cpp on both checkpoints.

| Checkpoint | Append dynamic → fixed | Decode dynamic → fixed |
| --- | ---: | ---: |
| UD-Q3_K_XL | 35.77 → 41.72 | 19.38 → 22.80 |
| IQ4_NL | 27.17 → 32.96 | 14.06 → 20.14 |

The IQ4_NL comparison ran during elevated host load. Its dynamic
decode samples ranged from 11.11 to 17.02 tokens/s and its fixed
samples from 18.14 to 22.14. Those medians describe this run.

A separate 64-prompt/32-decode ABBA comparison matched all 33
llama.cpp selections. Short-context decode medians were
17.82 → 21.97 tokens/s for UD-Q3_K_XL and 18.78 → 23.69 for IQ4_NL.
The Mac reported nominal or fair thermal state between runs, with
one-minute load averages of 23.32–47.89. These short-context speeds
are specific to that measurement window.
[Apple guidance on function constants](https://developer.apple.com/videos/play/tech-talks/111373/)

### Expert decode specialization

Metal builds a pipeline for each frequently used expert quantization and
reuses it for every bank with that format. A generic pipeline covers a
format whose specialized pipeline is unavailable. Q8_0 also shares one
scale across eight weight values per lane.

The fixed-input 64-prompt/32-decode benchmark measured two warm repetitions
on the M2 Max. For IQ4_NL, the Q8_0 expert change raised decode from 18.74
to 19.38 tokens/s. Quantization-specific pipelines raised it to 20.44
tokens/s. For UD-Q3_K_XL, specialization raised decode from 18.06 to 18.62
tokens/s. Every prompt and decode step stayed on Metal and all 33 greedy
selections agreed in each before/after pair.
[Benchmark driver](decoder-comparison.md) ·
[Rejected expert variants](#inkling-expert-decode)
