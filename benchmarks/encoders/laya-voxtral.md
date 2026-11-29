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

Raw pairs, allocation reports, source and binary hashes, commands and limits:
[m2-max-voxtral-conv-2026-10-29.json](m2-max-voxtral-conv-2026-10-29.json).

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
