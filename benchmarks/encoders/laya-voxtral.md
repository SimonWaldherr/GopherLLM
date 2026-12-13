# Laya and Voxtral encoder scheduling

Measured on 2026-10-25, Apple M2 Max, 32 GiB RAM, macOS 27.2, Go 1.25.3.
Both binaries use Darwin Accelerate with CGO enabled, without Metal or Core ML,
and eight Go workers. The reference is `62fc47f` plus the pending Qwen worker
normalization change, which does not participate in these encoder benchmarks.
Both binaries contain the same benchmark code.

## Changes

- Laya distributes LayerNorm rows across the existing worker pool for batches
  of at least 32 tokens and widths of at least 256. Each row retains its serial
  reduction order. The workspace reuses the dispatch task and clears its tensor
  references after the worker barrier.
- Voxtral's Accelerate attention computes independent heads concurrently.
  Workers have disjoint output columns and separate score matrices; the C call
  waits for all workers before returning. Worker count is bounded by the head
  count, configured threads and a 4 MiB combined score budget. A single score
  matrix larger than that budget runs serially. Single-frame and very small
  attention calls also remain serial.
- The Voxtral encoder writes SiLU-times-up into its gate projection buffer,
  removing a separate FFN activation slab. This also applies to portable builds.

## Timings

Each series ran in reference/changed/changed/reference order, in separate
processes with a 500 ms benchmark target. Builds and tests ran outside the timing
windows. The tables show the median of two measurements per implementation;
background load was not controlled. These are component measurements, not
complete classification or transcription throughput.

| Workload | Reference | Changed | Time reduction |
| --- | ---: | ---: | ---: |
| Laya layer, 128 tokens | 2.532 ms | 2.106 ms | 16.8% |
| Laya layer, 512 tokens | 9.355 ms | 7.389 ms | 21.0% |
| Voxtral offline encoder layer, 372 frames | 41.764 ms | 25.282 ms | 39.5% |
| Voxtral checkpoint layer, 1 streaming frame | 2.257 ms | 2.306 ms | -2.2% |
| Voxtral checkpoint layer, 4 streaming frames | 8.357 ms | 7.513 ms | 10.1% |
| Voxtral checkpoint layer, 16 streaming frames | 8.529 ms | 5.867 ms | 31.2% |

Laya uses synthetic weights with ModernBERT geometry: width 768, gated FFN width
1152, 12 heads of 64 dimensions, and a 64-token local attention window. Its
benchmark includes both normalizations, projections, attention, activation and
residual updates in one layer. A full Laya checkpoint was not available locally.
The two 128-token reference samples were 2.217–2.847 ms and changed samples were
2.094–2.117 ms; the spread limits the precision of the percentage. Both versions
report two allocations per layer.

The offline Voxtral case uses synthetic weights at production dimensions and a
fresh workspace per call. The streaming case loads block zero from
`handy-computer/Voxtral-Mini-4B-Realtime-2602-gguf`, file
`Voxtral-Mini-4B-Realtime-2602-Q6_K.gguf`, and expands that block's projections to
F32 through the existing streaming preparation path. Width is 1280, FFN width
5120, with 32 heads of 64 dimensions. A zero-valued 750-frame history is seeded
before warmup; subsequent calls reuse the workspace and maintain that attention
window. Inputs are deterministic synthetic encoder activations, not recorded
audio. Loading and weight conversion are outside timing.

The one-frame checkpoint samples overlap (reference 2.138–2.376 ms, changed
2.149–2.464 ms) and do not establish an improvement. Parallelizing those heads
helped isolated attention but slightly worsened the complete layer in an earlier
comparison, so that scheduling change was not retained for single frames.

The final isolated attention timings at 4, 16 and 372 frames fell by 71–80%.
The smaller complete-layer gains above include the unchanged projections and
other encoder work. Warm streaming and attention report zero allocations per
operation; occasional pool refills account for nonzero amortized bytes/op.

Raw measurements: [synthetic layers and attention](m2-max-laya-voxtral-2026-10-25.csv),
[checkpoint streaming layer](m2-max-voxtral-checkpoint-2026-10-25.csv).

## Memory

Removing the gate activation copy saves `frames * 5120 * 4` bytes plus one row
header per frame. At 372 frames that is 7.27 MiB, but parallel attention adds
3.17 MiB of score storage (seven matrices instead of one). The net live storage
reduction for those buffers is about **4.11 MiB**. At 16 streaming frames the
extra attention scores exceed the removed FFN slab by about **14.75 KiB**; at
one frame the serial attention path saves about 20 KiB from the removed slab.
No additional weight copies are introduced.

These are buffer sizes, not RSS or paging measurements. The existing score pool
can retain a larger previous allocation, and concurrent calls need independent
scratch. The 4 MiB limit bounds a call's parallel score requirement, not total
process memory. Laya's embedded tasks add 624 bytes per workspace on arm64.

## Reproduction and validation

Build reference and changed sources into separate test binaries, including the
same added benchmarks in the reference:

```sh
CGO_ENABLED=1 go test -c -o /tmp/encoders.test ./internal/engine
GOMAXPROCS=8 /tmp/encoders.test -test.run '^$' \
  -test.bench '^(BenchmarkLayaLayer|BenchmarkVoxtralAttention|BenchmarkVoxtralEncoderLayer)$' \
  -test.benchtime=500ms
GOMAXPROCS=8 GOPHERLLM_VOXTRAL_MODEL=/path/to/Voxtral-Mini-4B-Realtime-2602-Q6_K.gguf \
  /tmp/encoders.test -test.run '^TestVoxtralEncoderWorkspaceRealCheckpoint$' \
  -test.bench '^BenchmarkVoxtralEncoderStreamCheckpoint$/rows_reused/' \
  -test.benchtime=500ms
```

Alternate the binaries in the order above. Laya normalization tests compare
every output bit against the original serial row operation. Voxtral tests cover
gate aliasing, guards, different window and head counts, padded KV strides,
concurrent attention calls, workspace reuse and the local checkpoint. The
parallel attention reference uses the same original serial CBLAS/softmax order.

Portable and Metal/Core ML test suites, targeted Laya/Voxtral race tests,
native `go vet` and all six `make cross-build` targets passed.

## Offline Voxtral convolution tiles (2026-10-29)

The offline convolution stem uses Accelerate SGEMM with a 32-frame patch and
output tile on Darwin builds with cgo. It reads causal windows directly from
the source, removing the full padded input copy. Bias and tanh GELU run across
independent output channels when a tile has at least 16,384 elements, using the
existing worker pool without changing per-element arithmetic. One reusable
task serves all tiles in a call.

Float scratch is bounded at 208 KiB for the first stem and 640 KiB for the second,
independently of clip duration. If the complete output fits one tile, SGEMM
writes directly into the caller output and GELU operates in place; only the
patch needs separate float storage. Short calls, projections with fewer than
128 input or 128 output channels, and portable builds retain the SIMD dot path.

On M2 Max (32 GiB, macOS 27.2, Go 1.27.3), seven alternating same-process
reference/changed pairs gave these median complete-convolution times. The
reference preserves the frame-at-a-time implementation from `327810b`:

| Workload | Reference | Changed | Speedup |
| --- | ---: | ---: | ---: |
| First stem, 100 input frames | 1.469 ms | 0.569 ms | 2.58× |
| Second stem, 100 input frames | 3.992 ms | 1.837 ms | 2.17× |
| First stem, 700 input frames | 10.183 ms | 3.200 ms | 3.18× |
| Second stem, 700 input frames | 29.048 ms | 8.084 ms | 3.59× |

The measurements include allocations, packing, projection and tanh GELU at
checkpoint dimensions, using deterministic synthetic inputs and weights.
Allocated bytes per call from a separate seven-iteration report were:

| Workload | Reference | Changed |
| --- | ---: | ---: |
| First stem, 10 input frames | 76,184 B | 73,857 B |
| Second stem, 700 input frames | 5,513,776 B | 2,449,723 B |

Intermediate-length clips can still allocate more because the tile replaces a
smaller padded input. No additional weight copy is introduced. Background host
load was not controlled, while independent repository builds and benchmarks
were kept outside this timing window. These component results do not measure
complete transcription latency, peak RSS or paging.

Narrow custom encoders retain bit-exact SIMD dot outputs. Tests cover the
input/output channel gate, stride 1/2, tile tails, causal padding, input
preservation, missing/partial biases and cancellation. Activation tests compare
every float bit across 1/8 workers, aliased/disjoint outputs, subnormals,
infinities, NaNs and signed zeros. A selective real-weight check loads only
the two convolution weights and biases from the local Voxtral Mini 4B Realtime
Q6_K GGUF; its largest absolute output difference was 2.24e-7. Existing tiny
offline/streaming encoder boundary tests also pass. SGEMM changes matrix
reduction order, so real-weight checks use an explicit floating-point tolerance.

Offline transcription also closes its temporary Metal decoder on success and
error returns, releasing native KV/activation buffers and decoder-owned
projections. Model-owned weights remain reusable. A small Metal fixture checks
closure before/after a step and after an input error, including repeated close
and preservation of borrowed weights. This is lifecycle validation, without
process-memory or complete-checkpoint latency measurements.

```sh
CGO_ENABLED=1 go test -tags 'metal coreml' -c -o /tmp/voxtral.test ./internal/engine
GOMAXPROCS=8 /tmp/voxtral.test -test.run '^$' \
  -test.bench '^BenchmarkVoxtralCausalConvPaired$' -test.benchtime=7x -test.v
GOMAXPROCS=8 /tmp/voxtral.test -test.run '^$' \
  -test.bench '^BenchmarkVoxtralCausalConv$' -test.benchtime=7x -test.benchmem
GOMAXPROCS=8 GOPHERLLM_VOXTRAL_MODEL=/path/to/Voxtral-Mini-4B-Realtime-2602-Q6_K.gguf \
  /tmp/voxtral.test -test.run 'TestVoxtralCausalConv|TestVoxtralConvActivation|TestVoxtralMetalDecoderCloseOwnership|TestVoxtralOfflineCPUFallback' -test.v
```

## Voxtral Metal decoder startup (2026-11-29)

For a supplied prefix token, later steps consume the final layer's K/V row.
The Metal decoder writes that row and skips the final layer's query projection,
attention and FFN. Streaming and offline transcription also omit host readback
of the residual and normalized activations when they only request a token ID.

The M2 Max used macOS 27.3, 32 GiB RAM, Go 1.27.4 and eight workers. Each
Voxtral Mini 4B Realtime Q6_K comparison processes 32 supplied embeddings
after warming both paths in one loaded process. All 64 subsequent token
selections matched on every run. The table covers decoder startup alone.

| 16 alternating pairs per process | Full final layer | Cache update only | Median paired throughput gain | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Initial | 353.67 ms | 340.03 ms | +3.95% | 14/16 |
| Repeat | 347.67 ms | 335.53 ms | +3.25% | 15/16 |

Both variants used 52 MiB of logical KV storage at 256 positions. Additional
decoder handles borrowed 134,184,960 mapped weight bytes and copied zero.
The repeat process peaked at 4.46 GiB RSS with both paths present. Host-wide
swap I/O occurred in both runs. The initial process recorded 9 and 11
page-ins across the measured control and shortcut requests, respectively.
The repeat recorded zero for both.

```sh
CGO_ENABLED=1 go test -tags metal -c -o /tmp/voxtral.test ./internal/engine
cd internal/engine
GOPHERLLM_REAL_MAC_MODEL=/path/to/Voxtral-Mini-4B-Realtime-2602-Q6_K.gguf \
  GOPHERLLM_REAL_MAC_KIND=voxtral-prefix GOPHERLLM_REAL_MAC_PAIRS=16 \
  /tmp/voxtral.test -test.run '^TestRealMacDecodeKernels$' -test.v
```

## Streaming encoder KV cache growth (2026-12-01)

The encoder advances the start of its head-major K/V history as frames expire.
It compacts only when the next block would run past the backing buffer. Small
blocks grow capacity in steps and can reserve up to 32 frames beyond the
attention window. This allows up to 16 MiB of headroom on the measured model.
Larger pushes can still reserve the space needed for the entire block.

Voxtral Mini 4B Realtime Q6_K processed the same 21.57-second synthesized
speech clip in 200 ms blocks on the 32 GiB M2 Max with Metal and eight
workers. Both binaries emitted the same 335-byte transcript. Model loading
and one warm session per benchmark invocation were outside the timed samples.

| Per recording | Previous cache | Offset cache |
| --- | ---: | ---: |
| Cumulative Go heap allocations | 15.75 GB | 1.39 GB |
| Go allocation count | 8,014 | 3,968 |
| Streaming pushes and final flush | 29.70 s | 30.34 s |
| Encoder K/V capacity after flush | 820 frames per head | 820 frames per head |

Two timed reference samples and one candidate sample ran in separate
processes under host memory pressure. The allocation result is a sum of
allocated bytes over a session. The timing samples do not establish a
latency improvement.

```sh
CGO_ENABLED=1 GOPHERLLM_VOXTRAL_MODEL=/path/to/voxtral.gguf \
  GOPHERLLM_VOXTRAL_PCM=/path/to/speech.f32 \
  go test -tags metal ./internal/engine -run '^$' \
  -bench '^BenchmarkVoxtralStreamCheckpoint$' -benchtime=1x -benchmem -v
```

The PCM input is mono 16 kHz, float32 little-endian. The benchmark logs a
transcript hash so the two versions can be compared without printing the text.

## Vector softmax for Voxtral encoder attention (2026-12-01)

The Accelerate backend normalizes visible spans of at least 128 scores with
vDSP and vForce in the existing score buffer. Shorter spans use the scalar
loop. Causal masking and the K/V layout are unchanged. The vector reductions
can change floating-point rounding; tests check both paths against a
float64 causal reference around the cutoff.

On the M2 Max, the synthetic attention benchmark ran reference, candidate,
candidate, reference with eight workers. Each value is the median of two
550 ms runs. One, four and sixteen query rows use a populated 750-frame
window. The 372-row case is a causal batch with no prior history.

| Query rows | Scalar softmax | Vector softmax |
| --- | ---: | ---: |
| 1 | 315 µs | 260 µs |
| 4 | 216 µs | 189 µs |
| 16 | 338 µs | 262 µs |
| 372 | 2.154 ms | 1.322 ms |

Both timings include attention score and value projections. The four- and
sixteen-row timing ranges overlap across the two runs.

With the same Q6_K checkpoint and the same 11 seconds of synthesized speech
in 200 ms blocks, one warmed session per binary took 16.73 s with scalar
softmax and 15.34 s with vector softmax for the pushes and final flush.
The transcripts were byte-identical (173 bytes), and both runs ended with
782 encoder K/V frames per head. These are single end-to-end samples.

## Streaming frontend workspace (2026-12-04)

The streaming frontend reuses the Mel matrix, convolution input and output
matrices, and projector scratch. Each of these retained float buffers is
limited to 1 MiB. Larger matrices use temporary storage. The overlap frames
and returned embeddings have their own storage, so a later push can overwrite
its workspace.

On an M2 Max with eight workers, two samples per build in ABBA order measured
the streaming convolutions on synthetic 200 ms blocks. The medians include
patch packing, the Accelerate projection, and activation.

| Stem | Time per block, before → after | Go allocation per block, before → after |
| --- | ---: | ---: |
| First convolution | 222.07 → 205.94 µs | 141,939 → 1,073 B |
| Second convolution | 788.58 → 732.06 µs | 219,397 → 5,400 B |

The same Mac ran Voxtral Mini 4B Realtime Q6_K over 11 seconds of synthesized
speech in 200 ms pushes, with one warm session per process and the decoder
setting fixed across builds. Both runs per build produced the same 173-byte
transcript and ended with a KV capacity of 782 frames per head.

| Complete streaming session | Before | After |
| --- | ---: | ---: |
| Push and flush, median | 14.08 s | 14.05 s |
| Cumulative Go heap allocations, median | 930.43 MB | 904.42 MB |
| Go allocation count, median | 2,328 | 1,351 |

The timing ranges overlap. The process peak RSS was 5.62 GiB in both reference
samples and 5.62–5.90 GiB with workspace reuse. System-wide swap-in counts
increased by 3,124 during the four processes and swap-out counts stayed flat.

Run the streaming benchmark with a local checkpoint and mono 16 kHz audio as
little-endian float32 PCM. Alternate the reference and candidate binaries.

```sh
GOPHERLLM_VOXTRAL_MODEL=/path/to/model.gguf \
  GOPHERLLM_VOXTRAL_PCM=/path/to/audio.f32 GOMAXPROCS=8 \
  go test -tags metal ./internal/engine -run '^$' \
    -bench '^BenchmarkVoxtralStreamCheckpoint$' -benchtime=1x -benchmem -v
```

```sh
GOMAXPROCS=8 go test -tags metal ./internal/engine -run '^$' \
  -bench '^BenchmarkVoxtralStreamConv$' -benchtime=550ms -benchmem
```

## Tiled causal attention for offline Voxtral

The Accelerate encoder groups queries into tiles of up to 128 frames.
Each tile scores only the keys it can see within the causal sliding window
and reuses one score allocation across all tiles. With the 750-frame
checkpoint window, score scratch fits in 4 MiB across all workers. Small
live pushes use one matrix product per head for each attention stage.

On the M2 Max with eight workers, Voxtral Mini 4B Realtime Q6_K encoded the
same 21.57 seconds of synthesized speech. Two processes per build ran in
baseline, candidate, candidate, baseline order with two timed encodes per
process. Weight loading was outside the timer.

| Offline audio encoder | Before | After |
| --- | ---: | ---: |
| Median time | 2.805 s | 2.042 s |
| Median Go allocation traffic | 181.39 MiB | 180.48 MiB |

A separate end-to-end pair with Metal decoding took 7.815 s and 6.382 s
after model loading. Both runs produced the same 335-byte transcript.
The benchmark covers the offline recording path. The causal attention
tests cover window boundaries and the transition between query tiles.

## Offline transcription with batched Metal prefill

The offline Metal decoder batches the known teacher-forced prefix. It
publishes the new rows to its private K/V cache and releases the temporary
prefill buffers before generation. The audio encoder parallelizes SiLU over
frame rows and reuses the untransposed key and normalization slabs after
their last consumers.

Voxtral Mini 4B Realtime processed the same 21.57-second synthesized clip
with eight CPU workers and Metal decoding on the 32 GiB M2 Max. Each
sample timed one complete offline transcription after opening the model.
The table gives medians of two samples per build and quantization.
Three samples with more than 170,000 process page faults were left out
of these medians. Additional runs supplied the comparison samples.

| GGUF | Transcription before → after | Go allocation traffic before → after | Peak process RSS before → after |
| --- | ---: | ---: | ---: |
| Q4_K_M | 6.367 → 6.115 s | 181 → 176 MiB | 4.57 → 4.56 GiB |
| Q6_K | 7.039 → 6.241 s | 181 → 171 MiB | 4.72 → 4.74 GiB |

Within each quantization, every run produced a byte-identical transcript.
The Metal regression test compares generated tokens and normalized hidden
states after batched and serial prefill, checks cancellation before
publication and verifies temporary prefill buffer release.

### Parallel encoder weight preparation

When opening a recording model with Accelerate, workers expand quantized
rows directly into disjoint regions of each encoder matrix. Each matrix is
published after all rows finish and cancellation is checked.

On the M2 Max with eight workers, a warm filesystem cache and Metal enabled,
one model open per process ran in baseline, candidate, candidate, baseline
order. Closing the model was outside the timer.

| GGUF | Median model open before → after | Peak process RSS before → after |
| --- | ---: | ---: |
| Q4_K_M | 1.174 → 0.453 s | 4.28 → 4.28 GiB |
| Q6_K | 1.369 → 0.388 s | 4.45 → 4.45 GiB |

Both quantizations reproduced their existing 21.57-second offline
transcripts byte for byte. The expansion test also compares every
element of the parallel Q4_K and Q6_K output with serial row extraction.

## Live session warmup with batched Metal prefill

`NewSession` pushes the fixed left silence before accepting live audio.
Metal batches the BOS and padding positions available during this warmup.
The first position that can emit a transcript token still runs as a
regular decoding step. CPU and unsupported Metal configurations retain the
serial path.

The M2 Max (32 GiB, eight workers) opened the local Voxtral Mini 4B Realtime
checkpoint once per process. Four fresh processes per quantization ran in
baseline, batched, batched, baseline order. Each process discarded one
warmup session and timed five calls to `NewSession`, with `Close` and model
opening outside the timer.

| GGUF | Median session startup | Baseline range | Batched range |
| --- | ---: | ---: | ---: |
| Q4_K_M | 601.6 → 357.7 ms | 587.6–625.6 ms | 346.8–379.7 ms |
| Q6_K | 628.8 → 365.9 ms | 619.2–658.4 ms | 340.5–448.6 ms |

The last session in each process received the same 6.9-second [German
FLEURS recording](https://huggingface.co/datasets/FluidInference/fleurs/resolve/main/de_de/de_de_0015.wav)
in 100 ms chunks. Every interim snapshot and the final transcript matched
byte for byte across builds for both quantizations. The startup times do
not measure sustained streaming throughput. Whole-process peak RSS includes
checkpoint opening and the final stream. Its medians were 5.38 → 5.44 GiB
for Q4_K_M and 5.13 → 5.62 GiB for Q6_K, with varying file page residency
between processes.

## Warm starts and short streaming batches

With an open `VoxtralModel`, the first `NewSession` saves the fixed left
silence. Later sessions copy the encoder history and reuse the adapter
output. Metal also copies the decoder K/V rows for BOS and known padding
into the new decoder. The first position that can emit text always runs
in the session. No microphone samples or transcript tokens enter the cache.

The encoder and decoder K/V copies have separate 64 MiB and 16 MiB limits.
If the encoder exceeds its limit, warmup runs normally. If only the decoder
exceeds its limit, the session still reuses the encoder. Closing the model
releases both copies after the active session closes. The single-recording
constructor skips the cache.

On an M2 Max with 32 GiB, Metal and eight workers, these means cover five
session starts on each path after warmup. Model loading, transcription
and session teardown are outside the timer.

| Voxtral Mini 4B Realtime 2602 | Recompute silence | Reuse encoder and decoder |
| --- | ---: | ---: |
| Q4_K_M | 352.5 ms | 7.7 ms |
| Q6_K | 350.4 ms | 5.9 ms |

A 200 ms chunk produces about ten encoder frames. For batches of 2–16
frames with at least 1,024 input and output channels, the Accelerate path
splits output channels across up to eight workers. Each worker writes
directly into its columns of the output matrix.

The streaming comparison used a 5.63 s synthesized English clip in 200 ms
chunks, with one warmup and three timed sessions per checkpoint. The
baseline already reused the encoder history. First text includes session
creation and measures computation with no wait between chunks. Throughput
covers all pushes and the final flush, excluding session startup.

| GGUF | First nonempty text | Audio seconds per second |
| --- | ---: | ---: |
| Q4_K_M | 1.72 → 1.25 s | 0.682 → 0.970 |
| Q6_K | 1.59 → 1.22 s | 0.711 → 0.791 |

All runs returned the same 90-byte transcript. The benchmark also checks
each intermediate result against the warmup session in the same process.
To reproduce, supply mono 16 kHz little-endian float32 PCM without a header.

```sh
export GOPHERLLM_VOXTRAL_MODEL=/path/to/voxtral.gguf
export GOPHERLLM_VOXTRAL_PCM=/path/to/speech.f32
go test -tags metal ./internal/engine -run '^$' \
  -bench '^BenchmarkVoxtralSessionStartup$' -benchtime=5x -benchmem
go test -tags metal ./internal/engine -run '^$' \
  -bench '^BenchmarkVoxtralStreamCheckpoint$' -benchtime=3x -benchmem -v
```
