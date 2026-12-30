# Performance and memory use

Start with the [runtime recommendations](../README.md#performance-notes) and
[benchmark commands](../README.md#benchmarking-and-profiling). This reference
records implementation constraints and measurements from different stages of
development. Each result applies to its stated hardware, model, backend
and workload. Rerun the same workload on the target Mac before choosing
settings for a different chip.

- [Prompt preparation](#prompt-preparation)
- [CPU bandwidth measurements](#cpu-bandwidth-measurements)
- [Runtime choices](#runtime-choices)
- [Metal](#metal)
- [CPU kernels](#cpu-kernels)
- [KV cache and paging](#kv-cache-and-paging)
- [M2 Max, M4 and M4 Pro Macs](#m2-max-m4-and-m4-pro-macs)
- [Environment variables](../README.md#environment-variables)

For test conditions and reproduction commands, see
[the llama.cpp decoder comparison](../benchmarks/metal/decoder-comparison.md),
[Metal optimization experiments](../benchmarks/metal/optimization-experiments.md),
[Ministral/Voxtral KV lifetime and memory on a 32-GiB Mac](../benchmarks/metal/mac-model-memory-2026-10-31.md),
[Ministral Metal decoding](../benchmarks/metal/ministral-decode.md),
[Core ML embeddings](../benchmarks/coreml/README.md), and
[Core ML FFNs](../benchmarks/coreml/ffn.md).

## Prompt preparation

- Tekken passes each split directly to the encoder. Ranked BPE merges borrow
  contiguous ranges of the mapped text. At 256 input bytes and above, a
  128-entry table reuses token ranges for identical pieces within one call.
  The table checks the full piece on each hit and holds no data across calls.
  See the [Tekken measurements](../benchmarks/maintenance/tekken.md#encoding-with-borrowed-ranges)
  for the allocation costs with a Ministral vocabulary.
- Qwen ChatML and hybrid renderers tokenize fixed separators once per render,
  preserving the existing tokenization boundaries. On the M2 Max, preparing a
  hybrid prompt with 32 tool results fell from 358 to 238 microseconds with 44%
  fewer allocations. A Qwen3 history with 65 input messages used 20% fewer
  allocations with approximately unchanged render time. These are prompt-preparation
  measurements, not transformer-prefill speedups.
- Bounded streaming requests reuse their first context preflight, including
  conversation recall. The request owns the rendered token IDs; every message
  and option must match before the single-use plan is consumed. Later tool
  rounds plan again. Library integrations can use `PrepareChatGeneration` and
  `PreparedChat.Wrap` with their existing generator. On the M2 Max, a synthetic
  128-message server benchmark reduced preflight time by 48% without recall
  and 40% with recall; these figures exclude transformer computation.

## CPU bandwidth measurements

- **Weight streaming can limit CPU decode.** Measured on an i7-10850H laptop with dual-channel DDR4-2933 with Ministral-3 3B Q4_K_M, which streams ~2.2 GB of weights per
  generated token:

  | Measurement | Throughput |
  | --- | --- |
  | `MatvecQ6KInto`, 330 MB DRAM-resident, 12 threads | ~22-25 GB/s |
  | Pure read of the same footprint, no weight decode | ~28-33 GB/s |
  | Same int8 row kernel on L2-resident weights, 12 threads | ~52-58 GB/s |

  These measurements suggest a bandwidth bottleneck for this CPU workload.
  Reducing bytes read or sharing weight reads across tokens can help more than
  faster arithmetic alone. They do not establish a roofline for GPU decoding,
  long-context attention, or other machines.
  Thread counts of 6, 8 and 12 measured within noise here; 4 was slower.
  Calibrate thread count on the target system instead of generalizing this result.
- **The older CPU batching path amortized about 1.7× on this DDR4 laptop.**
  With a DRAM-resident weight, that version of `matvecBatchQ8`'s cost per token
  fell from ~18 ms at p=1 to ~11 ms and then flattened. Each extra position still
  cost ~0.6–0.7 of a full pass because the int8 kernel re-decoded the weight row
  per token. A three-position verification batch cost about 2.4 passes, limiting
  the potential gain to roughly 1.2× even with perfect draft acceptance.
  (An n-gram/prompt-lookup drafter
  was built and measured: it produced bit-identical output but ran at 0.81x,
  since real acceptance was ~39% on a 17% drafter hit rate.) These measurements
  describe that CPU kernel and experiment. The current multi-token SIMD kernels,
  short GPU verifier and adaptive drafting need their own end-to-end measurements
  on each target machine; see [Speculative decoding](../README.md#speculative-decoding).

## Runtime choices

- GPT-2 token decoding returns the vocabulary string when byte mapping
  leaves it unchanged. `BenchmarkGPT2DecodeToken` measures six unchanged
  tokens and a separate mixed batch with spaces, accents and split UTF-8.
  On an M2 Max, allocations per batch fell from 6 to 0 and from 10 to 8.
- Constrained JSON decoding checks possible first bytes once per mask and
  skips ordinary ASCII spans inside strings. The parser still handles
  escapes, delimiters and incomplete UTF-8. On the same Mac, the median
  time for `BenchmarkJSONLogitMask8192` fell from 553 to 159 µs over four
  200 ms runs with `GOMAXPROCS=2`. This benchmark uses only ASCII words
  inside a JSON string. Other grammar states have different costs.
- Full-vocabulary sampling with min-p of at least `1e-5` and 256 or more
  logits uses a conservative log cutoff. Candidates near the boundary
  still go through the float32 exponential and threshold comparison.
  `BenchmarkSampleMinPFullVocabWithScratch` measures this path with top-k
  disabled. The default top-k sampler uses a separate selection algorithm.
- `BenchmarkCompleteTokenDelivery` isolates the cost of emitting 16 tokens
  from a tiny model. On an M2 Max with Go 1.27.5, the streaming and buffered
  cases both went from 30 to 14 allocations per request. A streaming call
  passes complete UTF-8 tokens directly to the callback when possible.
  Split characters and potential stop sequences still require buffering.
- Voxtral sessions reuse their convolution and projector tails while their
  dimensions stay constant. `BenchmarkVoxtralStreamConv` measures the two
  convolution layers with 200 ms of input after warmup. Both layers reported
  0 B/op on the M2 Max. The benchmark excludes the rest of the encoder.
- Use `--threads <N>` to set both GopherLLM worker threads and `GOMAXPROCS`.
  Make targets expose the same setting as `THREADS=<N>`; 8 was fastest in the
  measured M2 Max setup, but should be re-benchmarked on each target Mac.
- The short-context attention path avoids constructing an escaping per-layer
  worker closure. On the M2 Max development machine this reduced a tiny-model
  forward pass from 2,502 to 2,339 ns/op, allocations from 11 to 8, and a real
  0.11B F32 GGUF generation benchmark from 39.150 to 38.081 ms/op.
- Use `--prepare-quant` when slower startup is acceptable; it precomputes Q4_K
  scale/min data plus selected Q6_K scale data, then switches supported rows to
  prepared kernels. Untied packed input embeddings use row lookups and need
  neither prepared CPU scale/min arrays nor Metal handles. For Ministral 3 14B
  Q4_K_M this avoids 160 MiB of prepared tables; `--prefault core` also leaves
  its 360 MiB packed input embedding demand-paged. These are tensor/array sizes,
  not measurements of total RSS or paging performance. Tied embeddings, including
  Ministral 3 3B's vocabulary output, retain their output-projection resources.
- Path-based GGUF loads automatically select out-of-core CPU inference when
  the model would exceed the memory budget. The loader counts every shard,
  the supplied vision projector, temporary Metal shard merges and the
  estimated cost of widening F16/BF16 matrices. It reserves part of physical
  RAM or unified memory for decode state and other processes. Linux container
  limits also apply. Set `GOPHERLLM_MODEL_MEMORY_MIB=24576` to plan around
  24 GiB on a shared machine. The setting lowers the detected capacity before
  the reserve is deducted. The threshold controls load-time admission.
  In oversized mode the loader skips eager page warm-up, disables Metal and
  prepared quantization, and keeps F16/F32/BF16 matrices in their mapped
  on-disk form. CPU loads keep GGUF shards mapped individually. If a required
  mapping fails, an oversized load returns an error instead of reading the
  checkpoint into the Go heap.
  Dense CPU paths that support batch prefill read each layer across up to 32
  prompt positions. Decode uses the original weight precision and grows the KV
  cache to the requested length without geometric over-allocation or Metal
  page-alignment padding. Cold expert accesses can still wait on the SSD, and
  dense decoding can reread weights when the active set exceeds memory.
  Eligible Qwen3.5-MoE checkpoints group up to 32 prompt tokens by their
  selected experts on CPU with F32, F16 or Q8_0 KV caches. The gate buffer
  also holds the activated input to the down projection, saving four scratch
  bytes per token, active expert and hidden channel. Set
  `GOPHERLLM_NO_MOE_PREFILL=1` for serial prefill.
  `--out-of-core` and `gopherllm.WithOutOfCore(true)` select CPU mode even
  when the model fits. Use `--prefault none` or
  `WithMmapPrefault(gopherllm.MmapPrefaultNone)` to skip warm-up in that case.
- Use `--temp 0 --top-k 1` for deterministic greedy output.
- Use `--min-p <F>` (e.g. `0.05`) for min-p nucleus sampling; `0` disables it.
- `--bench-json` and `--kernel-bench-json` are intended for repeatable performance
  comparisons.

## MoE prefill on Apple Silicon

The grouped CPU path reuses gate storage for the input to each expert's down
projection. It therefore needs one fewer FP32 activation slab. In a 32-token
chunk with eight active experts and 4,864 hidden channels, the workspace test
fits in 12.03 MiB. A separate hidden slab would take the total to 16.78 MiB.

On ARM64 with SDOT, Q6_K expert groups of two or three tokens also share one
weight unpack across the first two positions. A third position uses the
single-token kernel. Larger groups keep the four-position kernel. These
paths preserve each token's original block accumulation and router order.

An M2 Max with eight CPU threads ran `BenchmarkMoEConfiguredPrefill` on
the first sparse layer of Ornith 1.0 35B Q4_K_M. Each operation processed 32
synthetic token inputs using the real mmap-backed expert banks and Q8
activations. Four serial, interleaved pairs with warm weights measured a
median of **12.88 ms → 12.36 ms** after adding the two-position kernel.
An earlier series for the activation buffer change alone overlapped across
builds. Its verified gain is the smaller workspace. The layer benchmark
compares output bits with independently dispatched experts.

The full model also ran out of core with a Q8_0 KV cache, Q8 activations and
eight CPU threads. Three measured pairs alternated serial and grouped
prefill after one warmup per setting. Every run generated the same 64
tokens from the 45-token prompt. Median timings with warm pages were
`1.609 s → 1.196 s` for prefill and `4.439 s → 4.005 s` for the whole
request. Median decode times were `2.828 s` and `2.808 s`. The grouped
workspace retained 3.60 MiB of expert scratch. The first warmup incurred
686,746 major page faults. Each measured run reported zero major faults.

```sh
GOPHERLLM_MOE_MODEL=/path/to/ornith.gguf GOPHERLLM_MOE_OUT_OF_CORE=1 \
  GOPHERLLM_Q8_ACTIVATIONS=1 CGO_ENABLED=0 GOMAXPROCS=8 \
  go test ./internal/engine -run '^$' \
  -bench '^BenchmarkMoEConfiguredPrefill$/^grouped=true$' -benchmem

GOPHERLLM_MOE_MODEL=/path/to/ornith.gguf GOPHERLLM_MOE_OUT_OF_CORE=1 \
  GOPHERLLM_Q8_ACTIVATIONS=1 GOPHERLLM_KV_I8=1 GOPHERLLM_KV_F16=0 \
  CGO_ENABLED=0 GOMAXPROCS=8 \
  go test ./internal/engine -run '^TestMoEConfiguredPrefillParity$' -count=1 -v
```

## Metal

- Metal requires a build with `CGO_ENABLED=1 -tags metal` (the plain `make
  build`/`run` targets do this automatically on macOS when Xcode
  Command Line Tools are present; `make build-metal` does it explicitly
  regardless of platform detection) and must be enabled with `--metal` at
  runtime (also automatic from the `make` targets; pass it yourself for
  a manually built binary). Supported dense Ministral/Mistral 3 and Qwen 3
  models now use a complete Metal decoder by default: normalization, attention,
  Q4_K/Q6_K/Q8_0 projections, FFN and vocabulary output share one command buffer.
  Independent projections run concurrently, and aligned KV caches share
  pinned memory with Go instead of copying the prefix each token. With
  `GOPHERLLM_KV_F16=1`, eligible quantized models use shared FP16 rows
  for prefill, decode and speculative verification. Attention arithmetic
  uses FP32. On Apple Silicon, `--auto` also selects shared FP16 for
  supported, mmap-backed Ministral 3B and 14B models with 4,096–16,384 reserved
  KV positions. The same choice is available without calibration through
  `GOPHERLLM_KV_F16=auto` and `--metal`. Explicit `0` and `1` settings
  override this choice. An eligible, explicitly enabled Q8_0 KV cache
  takes precedence. [Ministral measurements](../benchmarks/metal/ministral-decode.md#shared-fp16-kv-cache)

  The [Muse and MiniCPM5 Metal paths](../benchmarks/metal/muse-minicpm5-2026-12-19.md)
  also run prompt batches and single-token steps in the complete decoder.
  Muse Glimmer 1.5 INT4 Q4_K uses local RoPE, unrotated global attention,
  a sigmoid gate and post-projection RMS norms. During decode, each SIMD
  group loads an input vector once for two adjacent Q4_K rows in the wide
  Muse projections. This keeps the original FP32 reduction order. The
  256-row key and value projections retain one row per SIMD group.
  See the [paired Muse measurements](../benchmarks/metal/muse-minicpm5-2026-12-19.md#paired-muse-projections).

  MiniCPM5 Q4_K_M keeps
  corrected sigmoid routing, the shared expert, and the selected Q4_K/Q6_K
  expert planes on the GPU. It borrows the expert banks from the GGUF
  mapping and reuses one scratch area for up to 32 tokens at a time.
  Expert cache, prefetch and telemetry modes that need CPU routing keep the
  standard path.

  The complete decoder requires 128-dimensional heads and at
  most 16,384 allocated KV slots. It supports both a uniform window and
  Ministral 8B's interleaved sliding-window and full-attention layers.
  Unsupported configurations retain the selective path. Set
  `GOPHERLLM_METAL_DENSE_DECODE=0` to compare with that fallback.
  The selective path fuses large mixed Q4_K/Q4_K/Q6_K Q/K/V projections into
  one command buffer and offloads large Q4_K projections, Q4_K gate/up + SiLU
  + Q6_K FFN-down in one command buffer, and Q6_K vocabulary-output
  projections. Narrow GQA K/V and 3K-5K-row attention-output projections stay
  on the faster CPU Q8_K/SIMD path; on the measured M2 Max, forcing those
  Ministral 3B/14B shapes through Metal was 35-65% slower per kernel.
  Deterministic decode
  (`--temp 0` or `--top-k 1`) also applies the bounded recent-token repeat
  penalty on-device before reducing the vocabulary output to its argmax. This
  keeps the default repeat penalty from forcing a 131k-logit readback and CPU
  scan on Ministral 3B. GGUF files opened
  through mmap are exposed to Metal as shared no-copy weight buffers;
  the complete decoder also uses no-copy views for projections registered on
  demand, after verifying that their raw bytes belong to the Runner's OS
  mapping. Go-owned matrices, including loader-padded weights, and byte-backed
  models retain owned copies for cgo safety. Prepared ARM64 kernels remain as
  the fallback for small projections and Metal failures. Local Ministral 3
  Q4_K_M checks eliminated 448.8 MiB of duplicate GPU weight buffers for 3B
  and 1150.8 MiB for 14B; mapped weight pages remain under OS control. The
  path remains experimental; use
  `--kernel-bench-json` and `--bench-json` on the target Mac before deployment.
- Metal also supports large Q8_0 FFNs and vocabulary projections, including
  on-device greedy argmax with repeat penalties. This enables selective GPU
  offload for Qwen Q8_0 while its narrow attention projections stay on CPU.
  Q4_K/Q6_K prefill uses four-token kernels with adjacent SIMD lanes reading
  adjacent quantized values; the selective single-token fallback retains its previous kernels.
  Metal uses float activations and can produce different text from the CPU
  int8-activation path.
- Dense Gemma uses fused quantized Gate/Up → tanh-GELU → Down on Metal,
  including the narrower FFNs in Gemma 4 E2B. Native Gemma 4 supports batched
  Metal FFNs during prefill; attention, shared KV and per-layer embeddings keep
  their existing semantics. Q4_K/Q6_K/Q8_0 vocabulary projections use vectorized
  Metal kernels. Set `GOPHERLLM_METAL_GEMMA=0` to compare the previous path.
  GeGLU and Qwen Q8_0 SwiGLU reuse the consumed gate buffer for activation;
  `GOPHERLLM_METAL_FFN_INPLACE=0` restores a separate activation buffer.
  Gemma greedy selection reduces large vocabularies in parallel. On M2 Max,
  real E2B/26B-A4B output projection/selection pairs saved about 0.28 ms;
  whole-model results varied with host load. Repetition penalties combined
  with nonlinear logit softcapping retain the materialized-logit path.
  Set `GOPHERLLM_METAL_GEMMA_PARALLEL_ARGMAX=0` for comparison. See the
  [model priorities and measured changes](../benchmarks/metal/model-priorities-2026-10.md)
  for memory measurements and the rejected Q4 prefill candidate.
- Prefill batches of at least 16 tokens use tiled Q4_K/Q6_K/Q8_0 matrix
  kernels with Metal SIMD-group matrix multiply-accumulate and float32
  operands. Aligned shapes can reuse each decoded weight tile across 64
  tokens and store output directly. Other shapes use the 32-token kernel
  with masked edges. Both use sixteen-wide reduction tiles. The 32- and
  64-token kernels use 4 and 6 KiB of threadgroup memory, respectively.
  Smaller batches and unavailable pipelines retain the previous kernels.
  Contracting Q4_K down projections now also participate in the complete
  GPU-resident FFN. This covers the half of Ministral Q4_K_M layers that
  previously missed FFN fusion because their down projection was not Q6_K.
  Apple's compute guidance describes how the grid, threadgroup occupancy and
  synchronization affect throughput. The upstream ggml Metal matrix kernel
  also stages packed weights for reuse across prompt rows.
  [Apple GPU compute guidance](https://developer.apple.com/videos/play/wwdc2022/10159/) ·
  [ggml quantized Metal matrix kernel](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/kernels/mul_mm.metal)
  On M2 Max, `BenchmarkMetalWholePrefillModel` at 256 tokens measured
  413 → 329 ms for Ministral 3 3B Q4_K_M and 411 → 358 ms for Qwen3 4B
  Q8_0. The figures average three warmed transformer-body submissions
  per build without the output projection. A 64-token checkpoint parity
  test kept the same greedy choice, with relative logit L2 error below
  `6e-6` against the mixed CPU/GPU reference for both models.
  Full wide tiles now omit the input masks that the host has already
  checked. In an isolated build-to-build ABBA at 256 tokens this reduced
  the warmed body time from 335.37 to 325.78 ms on Ministral and from
  365.40 to 342.36 ms on Qwen. The checkpoint tests also exercised
  offset and tail chunks with the masked kernel.
- The dense Q8_0 decoder fuses the gate and up projections with SiLU and
  reuses the FP32 input vectors. On the M2 Max with Qwen3 4B Q8_0, an A/B
  of six warmed 64-step full-logit samples per mode at depth 160 measured
  medians of 65.54 and 66.44 decode tokens/s. All 151,936 logits at the final
  step were bit-identical across both modes. Set
  `GOPHERLLM_METAL_DENSE_FUSED_GATE=0` to use separate projections.
- Dense decode fuses 128-wide Q/K RMS normalization, RoPE and the current
  K/V cache writes when the layer supplies head normalization weights.
  One threadgroup per head keeps the normalized pair in threadgroup memory.
  The Qwen3 4B fixed-input ABBA comparison at 64 prompt and 32 decode
  tokens measured warm medians of 64.60 and 68.22 decode tokens/s.
  The baseline ranged from 57.92 to 66.68 tokens/s. The fused path ranged
  from 66.69 to 68.60. All 33 greedy selections agreed. macOS
  reported nominal thermal state at every process boundary.
- Eligible dense Ministral/Qwen/Llama chunks keep normalization, RoPE,
  attention, residuals and FFN intermediates on the GPU in one command buffer.
  Prefill and verification fuse each residual addition with the following
  RMS normalization, preserving the existing float32 state and reduction order.
  New KV rows are published only after successful completion and a cancellation
  check. Retained scratch, including pending KV, is capped at 256 MiB; attention
  partials are capped at 64 MiB. Unsupported shapes and smaller chunks retain
  the existing path. Set `GOPHERLLM_METAL_WHOLE_PREFILL=0` to compare it.
  With real Ministral 3 3B Q4_K_M weights on the M2 Max (eight threads), warmed
  transformer-body prefill measured 186 → 156 ms for 32 tokens and 454 → 404 ms
  for 128 tokens, with no steady-state allocations. These measurements exclude
  model loading and the vocabulary projection.
  With mapped-weight reuse and residual/normalization fusion, complete CLI
  requests measured 265 → 200 ms for Ministral 3 3B and 723 → 567 ms for 14B
  uncached prefill (27 prompt tokens, Q4_K_M, Metal, eight threads on a 32-GB
  M2 Max). `scripts/benchmark_mistral.py` checked identical greedy text over
  three alternating before/after pairs, generating 64/32 tokens respectively.
  Cached decode medians were 978 → 1009 ms (3B) and 1435 → 1471 ms (14B).
  A follow-up with six cached samples per version measured 929 → 931 ms (3B) and
  1582 → 1589 ms (14B). Background-load variation was present.
- From 32 positions, dense Metal prefill uses a concurrent encoder for
  independent Q/K/V projections and FFN gate/up projections. The resident
  quantized generation path with 32 query heads and 8 KV heads can use the
  concurrent encoder as soon as the matrix kernels are eligible, typically
  at eight tokens. Buffer
  barriers order the dependent phases, including reuse of tiled attention
  partials. Set `GOPHERLLM_METAL_CONCURRENT_PREFILL=0` to use serial
  dispatch. [Apple Metal resource synchronization](https://developer.apple.com/documentation/metal/resource-synchronization)

  On the M2 Max, alternating serial and concurrent dispatch within the
  same build gave the following medians. The 64-token fixed-ID case
  includes the last vocabulary projection and uses six warm samples per
  mode. Body timings exclude the vocabulary projection and use two warm
  benchmark averages per mode, of five submissions at 32 tokens and
  three submissions at 256 tokens.

  | Checkpoint | 32-token body, ms | 64-token prefill, tokens/s | 256-token body, ms |
  | --- | ---: | ---: | ---: |
  | Ministral 3 3B Q4_K_M | 77.21 → 64.33 | 603.90 → 698.34 | 313.39 → 305.27 |
  | Qwen3 4B Q8_0 | 77.14 → 64.90 | 593.85 → 681.75 | 334.14 → 325.93 |

  All 33 fixed-workload selections matched llama.cpp in each run.
  Checkpoint parity tests also exercised appends and prefix rewrites.
  Relative logit L2 versus the mixed CPU/GPU path stayed below `5.6e-6`
  for Ministral and `2.1e-6` for Qwen.
- Dense Metal prefill fuses per-head Q/K normalization, RoPE and pending
  K/V writes. Q/K use threadgroup memory for normalized head values.
  The fused dispatch removes one full key-shaped scratch buffer and saves
  256 KiB for the measured 64-token chunk on both checkpoints.
  All 33 fixed-workload selections matched llama.cpp in each ABBA run.
  Relative logit L2 versus the mixed CPU/GPU path stayed below `5.6e-6`
  for Ministral and `2.2e-6` for Qwen, including append and rewrite cases.

  | Checkpoint | 32-token body, ms | 64-token prefill, tokens/s | 256-token body, ms |
  | --- | ---: | ---: | ---: |
  | Ministral 3 3B Q4_K_M | 64.46 → 64.43 | 697.59 → 699.54 | 305.41 → 305.28 |
  | Qwen3 4B Q8_0 | 64.86 → 64.90 | 679.50 → 681.46 | 325.47 → 324.77 |

  The two builds used the same sample counts and workload as the
  concurrent-encoder sweep. Median throughput changes were under 0.3%,
  with overlapping samples.
- Dense Metal decode reads scheduling overrides once per token, skips shared-KV
  transfer calls and omits the second Q/K barrier when neither head is normalized.
  Auto mode measures two, four and eight SIMD groups per threadgroup for the
  loaded dense graph. Without a calibration or an explicit override, the
  paired Muse Q4_K kernels, the specialized Ministral and MiniCPM5 graphs
  with Q6_K output and the compact Qwen3 Q4_1 graph use two groups.
  The generic default remains four.
  Q8_0 matvec and fused gate/up kernels unroll two iterations per lane.
  The same FP32 addition order applies to the final unpaired block.
  The specialized residual RMSNorm also covers the 5,120-channel width
  of Ministral 14B and Mistral Small 24B.
  Each row keeps its previous lane assignment and floating-point reduction order.
  The mapped-weight savings remain 448.8 MiB (3B) and 1150.8 MiB (14B), with no
  copied weights in the dense decoder. On the same M2 Max, host command encoding
  measured 0.313 → 0.258 ms/token (3B) and 0.497 → 0.388 ms/token (14B).
  Sixteen alternating samples per version in one loaded Runner measured cached
  decode medians of 1.062 → 1.057 s for 64 generated tokens (3B) and
  1.800 → 1.767 s for 32 tokens (14B). GPU time showed no clear improvement and
  background load varied, so these results do not establish higher decoding
  throughput.
  Greedy decode now reduces vocabularies of at least 16384 entries in parallel
  4096-entry blocks, then merges their winners. Repeated penalties, non-finite
  handling and lowest-index ties retain the previous behavior. Partial winners
  use eight bytes per block (256 bytes for 131072 entries), owned by each decoder;
  mapped weights and shared KV are unchanged. Three paired Ministral-3B runs on
  the M2 Max saved a median 133–219 µs per complete decode step, with identical generated
  tokens and residual/KV bits. Complete cached requests gained 0.55–3.20% per
  paired run, reaching 75–76 tokens/s in the faster runs and 59 under heavier
  host load. These used a warmed 27-token chat prompt and 64-token output cap;
  the longer fixed-input benchmark below is a different workload. See
  [all measurements and reproduction commands](../benchmarks/metal/ministral-decode.md).
  For at most 512 visible positions, attention tiles and their ordered merge
  share one threadgroup. The original 128-position path measured a small
  0.24–0.80% decode gain in three cold-prompt Ministral-3B comparisons. Extending
  it to 256 positions reduced median complete decode-step latency by 2.4–7.7%
  in three paired runs at positions 160–191, with identical predictions and
  checked residual/KV bits. Spans of 257–512 positions use a 512-thread kernel
  when supported by the pipeline, with the tiled path as fallback. At positions
  384–415 this reduced median step latency by 0.87–0.93% for 3B and 0.84–1.06%
  for 14B across three paired runs each. KV and mapped-weight storage are
  unchanged. These fixed-input measurements do not establish a full-chat
  throughput gain.
  Qwen's hybrid decoder overlaps its direct Q6_K QKV projection with independent
  CPU projections and reuses the gate slab for SiLU, saving 2.125 MiB of shared
  activation scratch at 32 positions. Its projection latency improved, but
  paging and host-load variation prevented a stable whole-model speedup estimate.
  DeltaNet workers also finish each head's RMSNorm and output gate before
  returning. Two M2 Max kernel series measured 3.0% and 19.2% less time, with
  bit-identical state and no new activation buffers; the larger result had a
  noisy reference. Full-model runs did not establish a throughput gain. See the
  [worker scheduling measurements](../benchmarks/metal/qwen-worker-norm.md).
  See the [32 GiB benchmark report](../benchmarks/metal/decode-paging.md)
  for timings, memory counters, limitations and opt-out switches.
  To check full logits, greedy predictions, residual/KV bits and weight ownership
  against fixed inputs with a local model, run:

  ```sh
  GOPHERLLM_MINISTRAL_MODEL=/path/to/Ministral-Q4_K_M.gguf \
    CGO_ENABLED=1 go test -tags metal -run '^TestMinistralConfiguredDecode$' -count=1 -v ./internal/engine
  ```

  Add `GOPHERLLM_MINISTRAL_AUTOTUNE=1` to exercise quick calibration, including
  the native row-group sweep, without writing a persistent tuning cache.

  This uses eight threads, F32 KV, 160 prompt tokens and 64 decode inputs.
  `GOPHERLLM_MINISTRAL_DECODE_CONTEXT`, `GOPHERLLM_MINISTRAL_DECODE_STEPS` and
  `GOPHERLLM_MINISTRAL_DECODE_REPS` adjust the workload.
  `GOPHERLLM_MINISTRAL_DECODE_SWEEP=1` interleaves 4/2/8/8/2/4 SIMD-group counts
  in one loaded model and requires identical output bits across all schedules.

The Qwen Metal measurements cover the aligned Q4_K FFN header loader at
Qwen3.8-27B geometry and resident prefill for short Qwen3 4B prompt blocks.
[Qwen inference measurements](../benchmarks/metal/qwen-inference.md)

## CPU kernels

- **IQ1_S and IQ1_M** decode each eight-weight code as two four-value
  lookups. The shared 8 KiB table includes both signed offsets. Block scales
  and multipliers are applied at decode time. The packed GGUF layout and
  Metal codebook stay unchanged. The portable path reuses a 256-float
  scratch block. On ARM64 the IQ1_S kernel feeds the scaled weights
  directly into four NEON accumulators. It follows `DotF32`'s reduction
  order within each 256-weight block and sums blocks in row order.

  On an M2 Max with Go 1.27.5, a comparison against `d9c6809` covered all
  78 IQ1_S matrices in `Ministral-3-3B-Instruct-2512-UD-IQ1_S.gguf`.
  Each matrix used the same seeded float32 input for both kernels.
  All 553,984 row results matched bit for bit. Median process CPU time
  across three passes fell from 1,838 to 264 ms for the 2,003,828,736
  IQ1_S weights. This isolates serial row products and excludes all other
  model operations.

  For a full generation check, each revision ran three times in a fresh
  process with two CPU threads, using the prompt and eight greedy output
  tokens from `BenchmarkGenerationConfiguredModel`. Timing started after
  loading the model. Median process CPU time per request fell from 23.21
  to 12.24 seconds. All six responses were byte-identical. Combined prefill
  and decode wall times ranged from 13.1 to 39.7 seconds before and 7.4 to
  43.5 seconds after the change. Host load varied too much to estimate
  the improvement in user-visible latency reliably.

  Gate/up pairs and Q/K/V triples with matching IQ formats now share
  one worker dispatch. For 64 × 3,072 IQ1_S matrices, the single, paired
  and triple benchmarks fell from 3, 8 and 18 allocations per call to
  zero after warmup. Run the synthetic tests and benchmarks without a model
  using the following command.

  ```sh
  GOMAXPROCS=2 go test ./internal/engine -run '^TestIQ' \
    -bench '^Benchmark(IQ1SProjection|IQProjectionDispatch)$' -benchmem -benchtime=250ms -count=3
  ```

  ARM64 prompt processing also uses NEON to expand each IQ1_S row for
  reuse across input tokens. On the same Ministral checkpoint all
  2,003,828,736 expanded float32 values matched the scalar decoder bit
  for bit. On an M2 Max with Go 1.27.5, the median time for a 64 × 3,072
  projection over eight input tokens fell from 120.1 µs at `ec48209` to
  60.2 µs. Reported allocations fell from two to zero per call. This
  measures a single projection, with three runs per build and 5,000
  iterations per run. It excludes other layers, sampling and I/O.

  ```sh
  GOMAXPROCS=2 go test ./internal/engine -run '^TestIQ1S' \
    -bench '^BenchmarkIQ1SPrefill$/^cols=3072$/^tokens=8$' -benchmem -benchtime=5000x -count=3
  ```

- **x86-64 K-quant and Q8_0 row dots no longer mix legacy SSE with AVX2.** The
  Q2_K, Q3_K, Q4_K, Q5_K and Q6_K `*DotQ8KRow` kernels loaded each block's f16
  scale with a legacy-encoded `MOVQ AX, X8`, and the Q8_0 kernel did so for
  every 32-element sub-block, while the upper halves of the YMM registers were
  dirty from the previous iteration. Switching to the VEX-encoded `VMOVD` (and a
  memory-operand `VCVTPH2PS` for Q8_0) changes no arithmetic; the kernel tests
  still pass. The Q4_0/Q4_1 kernels already used the VEX form. Measured on a
  4-vCPU Intel Xeon (AVX-512 capable) VM with `go test -bench` in
  `internal/engine`, single run each:

  | Benchmark | Before | After |
  | --- | --- | --- |
  | `DotQ8_0Q8KRow_4096` | 13,897 ns | 124 ns |
  | `DotQ4KQ8KRow_4096` | 1,989 ns | 257 ns |
  | `DotQ6KQ8KRow_4096` | 1,999 ns | 263 ns |
  | `DotQ5KQ8KRow_4096` | 2,044 ns | 362 ns |
  | `Q3KRowDotAsm` | 2,190 ns | 515 ns |
  | `MatvecQ4K_1024x1024` | 236 µs | 55 µs |
  | `MatvecQ6K_1024x1024` | 258 µs | 102 µs |
  | `MatvecBatchQ4KByPromptSize/P128/q8` (3072×3072) | 145.9 ms | 19.7 ms |

  The size of the penalty depends on the microarchitecture, so re-measure on
  your CPU. With the old kernels the Q8-activation batch path lost to
  `dequant_once` from P=4 onward; it is now ahead at P=4 and P=16 and within
  about 15% of it (ahead at P=96 and P=128, behind at P=64) for P=32–128. Q2_K
  has no dot-row benchmark of its own; its scale load was changed the same way
  but is unmeasured. Only the x86-64 assembly is affected; no ARM64 code was
  touched.
- `layerNormInto` (BERT, Parakeet, Flux and the LayerNorm decoder families)
  accumulated mean and variance in one serial float-add chain. It now uses four
  independent accumulators for the mean, the SIMD dot product for the variance
  and the SIMD scale/multiply/axpy helpers for the affine step (the same
  per-element rounding as `(x-mean)*scale*w + b`). 4096 elements fell from
  7.6 to 2.7 µs on the same x86-64 machine. The variance and mean sums now
  round in a different order, so results can differ from the previous
  implementation in the last float32 bits.
- Parakeet distributes independent Swish rows in wide FFN batches over the
  existing worker pool and returns the already allocated output row views.
  With eight workers on M2 Max, one FFN half-step fell from 2.226 to 1.420 ms
  (36.2%); both FFNs, attention and convolution fell from 9.483 to 7.823 ms
  (17.5%). Outputs remain bit-identical to the prior batched path. This
  component benchmark excludes the block's final LayerNorm and does not
  establish a whole-model speedup. See the
  [measurements and reproduction commands](../benchmarks/encoders/parakeet-ffn-workers.md).
- Voxtral and Parakeet process complete spectral frames per worker and share
  immutable DFT tables for their standard frontend sizes. On an M2 Max, seven
  seconds of audio reached mel features 6.6–7.6× faster; a complete Parakeet
  transcription of one 3.6-second clip took 8.8% less time with identical text,
  tokens and encoder outputs. Voxtral offline causal convolutions also distribute
  output frames, measuring 6.1–6.9× faster separately. These component gains are
  not a whole-model Voxtral speedup. See the
  [speech benchmarks and memory tradeoffs](../benchmarks/encoders/speech-frontend.md).
- Laya parallelizes independent LayerNorm rows in wide token batches. On an
  M2 Max, representative 128/512-token layers took 17–21% less time without
  increasing allocations. Voxtral's Darwin Accelerate attention distributes
  heads across workers with bounded score scratch, and its encoder reuses the
  FFN gate buffer for activations. A real checkpoint's streaming encoder layer
  took 10% less time at four frames and 31% less at sixteen; single-frame calls
  keep serial attention. These are layer measurements, not full-model latency.
  See the [encoder measurements and memory tradeoffs](../benchmarks/encoders/laya-voxtral.md).
- ARM64 Q8_0 prefill processes four tokens together while preserving the
  existing Q8 arithmetic. Native dense Gemma 4 uses layer-wise prompt batches,
  including its token-dependent per-layer projections. On the measured M2 Max,
  these additional changes reduced TTFT by 58–59% for Qwen 4B Q8_0 and 24–26%
  for Gemma 4 E2B Q4_K_M, with identical text in the comparison runs.
- ARM64 activation quantization uses a baseline NEON kernel with the portable
  implementation's rounding and exceptional-value behavior. A startup parity
  check can disable it, and `GOPHERLLM_DISABLE_SIMD=1` selects the portable
  reference. Isolated quantization measured 7.3–8.0× faster on the M2 Max with
  no allocations; complete projection and model gains are smaller.
- Q8_0 Q/K/V and gate/up projection groups share activation quantization and
  dispatch through the existing int8 kernels. Native Gemma also groups compatible
  CPU Q4_K/Q6_K attention and dense FFN projections, preserving its shared-KV
  behavior. On the measured M2 Max, Qwen 4B Q8_0 decode improved by 2.3–2.4×;
  Gemma 4 E2B Q4_K_M decode improved by 5–6% and TTFT fell by 7%. Qwen output
  can change because more projections now use Q8 activation approximation;
  `GOPHERLLM_Q8_ACTIVATIONS=0` retains float fusion.
- On x86-64 (AVX2 + FMA + F16C, auto-detected via CPUID), Q4_K, Q5_K, Q6_K,
  Q8_0, Q4_0, Q4_1, MXFP4, Q2_K, and Q3_K matvecs default to int8-activation full-row kernels: the activation
  vector is quantized once per matvec to int8 with one scale per 256-element
  block (llama.cpp's Q8_K convention, `q8kQuantize`), and each weight row is
  processed by a single assembly call (`q4kDotQ8KRow` / `q5kDotQ8KRow` /
  `q6kDotQ8KRow` / `q8_0DotQ8KRow`) that decodes block scales in-register,
  dots 32 weights per `VPMADDUBSW` (Q8_0's own signed weights use the
  abs/sign-restore identity so the same unsigned-operand instruction applies),
  applies scales via `VPMADDWD`, and reduces horizontally once per row. Versus
  the previous per-block float kernels this is ~2.5x (Q4_K) to ~6x (Q6_K and
  Q8_0) per-row — and >20x for Q5_K, which previously had no SIMD fast path at
  all — and roughly 4x end-to-end decode on a Ministral 3B Q4_K_M. Set
  `GOPHERLLM_Q8_ACTIVATIONS=0` to force the exact float kernels
  (bit-reproducible against the scalar reference; the int8 path stays within
  cosine 0.999 of it — the same accuracy tradeoff llama.cpp makes by default).
  `GOPHERLLM_DISABLE_SIMD=1` disables the x86-64 SIMD dispatch and ARM64
  SDOT/activation-quantization fast paths; baseline ARM64 NEON float and
  attention kernels remain active.
  Q3_K is the newest of these and the one that gains most: its high bit is a
  per-*element* −4 bias rather than the per-sub-block constant the other
  K-quants carry, which is why it had no SIMD path for so long. It factors as
  `Σ(u + 4h)·a − 4·Σa`, keeping `u + 4h ≤ 7` inside `VPMADDUBSW`'s unsigned
  operand and costing one extra multiply-add against a vector of ones. Median
  of five interleaved runs on a 4096-column row: 54.8 µs scalar to 1.47 µs,
  about 37x.
- ARM64 int8-activation kernels require `SDOT` (`FEAT_DotProd`). Feature
  detection uses `/proc/self/auxv` and `HWCAP_ASIMDDP` on Linux/Android,
  `IsProcessorFeaturePresent` on Windows, and a feature sysctl on iOS.
  Apple Silicon Macs enable the path directly. Unsupported or undetected
  CPUs retain portable kernels. The f16 KV-cache and grouped-GQA f16
  attention kernels use baseline ARMv8.0 `FCVTL`/`FCVTN` conversion
  instructions, so they do not require the optional `FEAT_FP16` arithmetic
  extension or SDOT.
- Prompt processing (prefill) is batched. With the int8 path active, each raw
  quantized weight row is streamed from memory exactly once per prompt chunk and
  dotted against all prompt tokens' pre-quantized int8 activations in
  L2-resident row tiles (`matvecBatchQ8`) — no f32 dequantization pass at all.
  With `GOPHERLLM_Q8_ACTIVATIONS=0` the older dequantize-once-per-chunk f32 path
  runs instead. ARM64 reuses per-worker dequantization rows and dispatches one
  coarse batch range per worker to avoid allocation and scheduling overhead.
  The same path now covers StableLM's tensor-selected sequential or
  parallel-residual LayerNorm block, dense Qwen3's per-head QK norm, EXAONE
  4's QK plus post-branch norms, OLMo 2/3's full-projection QK plus post-branch
  norms, and Phi-2's shared biased LayerNorm plus parallel exact-GELU branch.
  This moves all five families' prompt ingestion from per-token weight
  streaming onto the chunked path as well. Q4_0/Q8_0 rows also use the
  dequantize-once path, which is important for Stable Code and other legacy-Q4
  GGUFs on Apple Silicon.
  Set `GOPHERLLM_NO_BATCH_PREFILL=1` to fall back to the per-token path (A/B
  benchmarking / debugging), or `GOPHERLLM_PREFILL_CHUNK=<N>` to tune the chunk
  size on the deployment machine.
- SwiGLU's `x*sigmoid(x)*up` runs through an AVX2 kernel with a Cephes-style
  expf polynomial (~1e-7 relative error) instead of per-element `math.Exp`.
- ARM64 SwiGLU evaluates four elements together using baseline NEON, with the
  scalar path's float64 range reduction, float32 polynomial and saturation
  bounds. Finite results match the scalar path bit for bit; short tails stay
  scalar, unequal slice lengths use their common prefix, and either input may
  be reused as the output. On an M2 Max, repeated single-thread kernel
  benchmarks measured 9,216 elements at 41.1 → 8.4 µs and 16,384 elements at
  72.8 → 14.6 µs (about 5× faster), with zero heap allocations. A three-round
  Ministral 3B CPU comparison retained identical greedy output. These timings
  measure the activation kernel; full-model timings varied too much to assign
  an end-to-end speedup.
- Float32 dot products on x86-64 CPUs without AVX2 use an SSE2 kernel with
  unaligned loads and the portable kernel's four-lane accumulation order.
  `GOPHERLLM_DISABLE_SIMD=1` also disables this fallback. Regression tests cover
  exact finite-result bits, unequal lengths, tails, unaligned slices and local
  stack arrays. The fallback has been exercised under Rosetta; native Intel/AMD
  performance has not been measured.
- ARM64 float32/float16 dot products and their four-head GQA variants reduce
  vectors with pairwise NEON additions while preserving the existing addition
  tree. On an M2 Max, controlled before/after benchmarks at 128 elements showed
  10–15% lower dot-kernel time and single-thread attention benchmarks showed
  1–8% lower time. These are kernel measurements, not end-to-end model gains.
  Audited `noescape` declarations also keep local caller arrays on the stack
  for these float operations on ARM64 and dot products on x86-64.
- ARM64 CPUs with SDOT use full-row Q4_K, Q6_K, Q8_0, Q4_0 and Q4_1 decode kernels.
  Q4_K and Q6_K load activation sums in pairs and start the ordered
  offset reduction before unpacking the weights. This lets independent
  integer dot products run while the floating-point sum is in progress.
  The Q4_0 projections that use FP32 inputs also have a NEON path. It keeps
  the scalar four-lane sum and the order of the fused multiply-adds.
  Prefill shares Q6_K unpacking across four tokens and packs Q8_0 activations
  once per batch for four-token SIMD dot products. Decode workers claim fine
  row partitions through a shared cursor, reducing channel dispatch overhead.
  These paths preserve the existing ARM64 arithmetic and have startup checks
  and fallbacks.
  Q6_K decode and four-token prefill use pairwise integer reductions to pack
  SDOT results without separate lane moves.
- On ARM64, Q4_K and Q6_K matvecs use NEON block kernels, attention heads are
  spread across the worker pool at longer contexts, and single-token matvec work
  is split into eight ranges per worker so performance cores absorb
  efficiency-core stragglers. This increased Ministral 3 14B decode from 6.67
  to 7.70 tok/s (+15%) in the local 48-token benchmark while remaining neutral
  within noise on Ministral 3 3B. The
  dispatch coordinator computes one shard itself instead of parking, and Q8
  activation scratch is returned without a per-projection closure allocation.
  The worker pool remains sized to the configured runtime even when a kernel
  exposes fewer independent shards, avoiding repeated 8/12-worker teardown and
  recreation between GQA and projection kernels. Four-query-head GQA (the
  32-Q/8-KV layout in Ministral 3B) has dedicated shared-row NEON dot and AXPY
  kernels: every K/V row is loaded once for all four queries. The isolated
  attention path measured about 2.1x faster at 4k and 1.9x at 32k context on an
  M2 Max. On macOS ARM64, 32 query heads and 8 KV heads with 128 channels
  each use parallel grouped attention from 96 visible FP32 KV positions.
  This applies to both Q4_K_M and Q8_0. Sliding windows count only visible
  rows. Other FP32 shapes retain the 4,096-position crossover.
  Batched prefill already has token-level
  parallelism and uses grouped GQA directly. Set `GOPHERLLM_NO_GROUPED_GQA=1`
  for an A/B rollback.
  For 128-channel F32 heads, weighted-V accumulation keeps 16 channels from
  all four queries in registers across 256-position tiles, preserving the
  chronological FMA sequence. That component measured 3.9x faster at 4k and
  4.5x at 32k positions on the M2 Max with Ministral's 1024-float V stride;
  these are kernel timings, not complete decoding speedups. Short spans and
  other long-context layouts retain the row kernel.
  Non-ARM64 targets (amd64 included) run the same grouped-GQA decode
  algorithm: the shared-row dot/AXPY step is composed from portable or x86-64
  SIMD `DotF32`/`AxpyF32` kernels instead of a hand-fused NEON kernel,
  but each K/V row is still read from the cache once per query-head group
  rather than once per head, so the same bandwidth saving applies. It reuses
  the 4k decode threshold above rather than a value re-tuned for amd64.
  Grouping is not limited to the 4:1 ratio or to the exact-f32 KV cache: any
  GQA/MQA layout with more than one query head per KV head goes through
  `attendHeadGroup`, which picks the dedicated 4-head kernel when it applies
  and a generic shared-row fallback (`onlineAttentionGroupEither`) for every
  other ratio, and the f16/int8-block KV cache tiers have their own grouped
  kernels (`onlineAttentionGroupF16`/`onlineAttentionGroupI8`) so switching
  `GOPHERLLM_KV_F16`/`GOPHERLLM_KV_I8` no longer silently falls back to the
  ungrouped per-head path. This widens the shared-row win to the many
  non-4:1 GQA/MQA architectures (Falcon, StarCoder2, ChatGLM/GLM4, Command-R,
  and others) and, since f16 is the default KV cache on fast x86-64, to the
  default configuration generally — previously the grouped path only ever
  ran with `GOPHERLLM_KV_F16=0` forcing the exact f32 cache.
  ARM64 also uses NEON FP16 conversion, dot, and accumulation kernels
  for the optional compact KV cache; at 4k context they made the f16 attention
  benchmark about 3.7x faster than the scalar path. Exact f32 remains the
  default there because it was still faster on the measured M2 Max. These were
  Apple-only until the `FCVTL`/`FCVTN` kernels were un-gated from `darwin`;
  they are baseline ARMv8.0, so every arm64 target gets them.
- Set `GOPHERLLM_DISABLE_YARN=1` to skip YaRN RoPE scaling for models that declare
  it.

## KV cache and paging

- Split GGUFs (llama.cpp's `gguf-split` naming convention,
  `<name>-00001-of-00005.gguf`) are detected from any shard's `split.count`
  metadata. CPU inference borrows tensors from the individual mappings. On
  Metal, Llama, Mistral and Ministral can also borrow weights directly from
  their shards, including weights bound later by the dense decoder. Layouts
  that still require a merged copy must fit the load budget with that copy.
- On x86-64 (F16C) the KV cache stores K/V rows as f16 by default: half the
  cache memory (double the context fits the reusable-workspace cap) and half
  the bytes attention streams per generated token, with rows converted
  in-register (`VCVTPH2PS`) inside the attention kernels. Greedy decode on
  the test model is bit-identical to the f32 cache; set `GOPHERLLM_KV_F16=0`
  to force the exact f32 cache. Attention itself is two-pass (independent
  score dots, then max-stabilized softmax weights and the weighted V
  accumulation), which measured ~1.15x over the previous online-softmax loop
  at 4k-16k context and uses the true score maximum for stability.
  On non-amd64 systems the exact f32 cache remains the default; set
  `GOPHERLLM_KV_F16=1` to opt into the compact cache. The Apple Silicon
  auto policy above also selects FP16 for the measured long-context shape.
  Eligible dense Metal
  decoders on macOS read these rows directly. Set
  `GOPHERLLM_METAL_DENSE_F16_KV=0` to compare with the selective offload
  path while keeping the FP16 cache. The CPU path uses NEON FP16 kernels on
  ARM64 and the portable scalar implementation on other non-amd64 targets.
- A third, more aggressive KV cache tier stores K/V rows as Q8_0 blocks
  (`GOPHERLLM_KV_I8=1`, off by default everywhere): one f16 scale plus 32
  signed int8 values per 32 elements, the same row format this project's
  `--compress` tool already writes for weight tensors. This is a
  **memory-capacity feature, not a speed feature** — be clear-eyed about the
  byte math before enabling it:

  | format | bytes/element | vs. f32 | vs. f16 |
  |---|---|---|---|
  | f32 | 4 | 1x | — |
  | f16 | 2 | 2x | 1x |
  | int8 (Q8_0) | 1.0625 | 3.76x | 1.88x |

  f16-over-f32 is a clean 2x, which is why it's the amd64 default; int8's
  *incremental* saving over the already-default f16 cache is much smaller
  (1.88x, not another 2x). At typical short chat context (dozens to a few
  hundred tokens) that difference is a small fraction of a percent of total
  per-token memory traffic — most of decode's cost is the weight matvecs, not
  the KV-cache scan — so expect **no measurable decode-speed change** there.
  The saving only starts displacing real DRAM traffic once resident context
  is large (roughly the same multi-thousand-token regime that already
  justifies this project's grouped-GQA threshold), where it can fit
  meaningfully more context in the same memory budget than f16 alone. Only
  enabled when every relevant dimension (`K`/`V` width and each individual
  head's width) is a multiple of 32 — Q8_0 rows are only addressable at block
  boundaries, so a model whose head dimension isn't 32-aligned automatically
  falls back to the f16 or f32 cache instead of silently corrupting attention.
  Scalar-only for now (no AVX2/NEON kernels yet); not part of `--auto`'s
  search.
- After mmap'ing a single-file GGUF, the CLI warms backbone tensors across
  worker threads before reporting the model loaded (`--prefault core`).
  Packed sparse expert banks, untied packed input embeddings and Gemma 4's
  per-layer token lookup tables remain demand-paged. `--prefault all` touches every page up front, matching the
  library's zero-value load policy.
  A memory-mapped file only pages in on first touch. A dense forward pass
  touches essentially every weight byte — without warm-up, the *first*
  request after startup silently inherited that page-in cost (disk I/O, or on
  Windows, real-time antivirus scanning of each mapped page) inside its own
  TTFT instead of load time. For a one-shot CLI run this doesn't change total
  wall-clock; for a REPL or another long-running inference process it makes
  first-use latency predictable instead of leaving one request to absorb a
  multi-second page-in tax. Set `GOPHERLLM_NO_PREFAULT=1` to restore pure lazy
  paging.

## Apple silicon execution paths

- **GPU and unified memory.** The Metal decoder can bind mapped GGUF
  weights directly and keep intermediate tensors on the GPU. For large
  checkpoints, measure the model, KV cache, scratch and any second weight
  layout together. `MTLDevice.recommendedMaxWorkingSetSize` gives a
  working-set estimate. Process footprint, page-ins and swap show where
  memory pressure is affecting a whole generation run. For Inkling,
  reducing KV storage and on-GPU token selection are candidates to
  test against the existing FP32 cache and logit path.
  [Metal shared storage](https://developer.apple.com/documentation/metal/mtlstoragemode/shared) ·
  [Metal working-set estimate](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize)
- **Neural Engine.** Core ML already has a tested path for RAG embeddings.
  The M2 Max Granite FP16 embedding benchmark measured 5.26 ms on CPU and
  3.18 ms with CPU and ANE allowed. The FFN export tests show one-layer
  gains on some prefill shapes. A whole-model throughput gain remains
  unverified. Use `MLComputePlan` to inspect device placement and time
  the complete workload, including transfers and any CPU work.
  [Embedding results](../benchmarks/coreml/README.md) ·
  [FFN results](../benchmarks/coreml/ffn.md) ·
  [Apple Core ML performance analysis](https://developer.apple.com/documentation/coreml/analyzing-a-core-ml-model-s-performance-in-xcode)
- **ARM CPU.** The M2 Max development machine exposes NEON dot product,
  I8MM and BF16. It reports no SME or SME2. Existing paths use NEON/SDOT
  for quantized weights and Accelerate for suitable dense prefill work.
  An I8MM prototype for Qwen Q8_0 did not consistently improve end-to-end
  projection time. Other packed kernels can be tested against SDOT
  with activation packing included in the timing.
  [I8MM trial](../benchmarks/metal/optimization-experiments.md#arm-i8mm-for-qwen-q8_0-prefill) ·
  [Arm I8MM implementation notes](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/optimize-llama-cpp-with-arm-i8mm-instruction) ·
  [Apple Accelerate](https://developer.apple.com/accelerate/)
- **Newer GPUs.** M5-generation GPUs have matrix accelerators accessible
  through Metal TensorOps. These are part of the GPU, separate from the
  Core ML Neural Engine path. A future kernel can select them by device
  and OS capability and retain the current Metal path on M2 Max.
  [Apple Metal TensorOps](https://developer.apple.com/videos/play/wwdc2026/330/)

## M2 Max, M4 and M4 Pro Macs

The CPU mix and memory interface differ substantially between these chips:

| Mac chip variant | Performance + efficiency cores | GPU cores | Peak memory bandwidth |
|---|---|---|---|
| M2 Max | 8 + 4 | 30 or 38 | 400 GB/s |
| M4, 10-core CPU | 4 + 6 | 10 in Mac mini | 120 GB/s |
| M4 Pro, 12-core CPU | 8 + 4 | 16 | 273 GB/s |
| M4 Pro, 14-core CPU | 10 + 4 | 20 | 273 GB/s |

Sources: [Apple's M2 Max specifications](https://support.apple.com/en-us/111835),
[Mac mini specifications](https://support.apple.com/en-us/121555)
and [M4 Pro announcement](https://www.apple.com/newsroom/2024/10/apple-introduces-m4-pro-and-m4-max/).
The [two-port M4 iMac](https://support.apple.com/en-us/121556) instead has four
performance and four efficiency cores, an eight-core GPU and 120 GB/s bandwidth.

M4 adds SME/SME2 matrix acceleration with 512-bit streaming vectors
([primary research](https://arxiv.org/abs/2409.18779)). GopherLLM sends suitable
F32 prefill matrices to [Accelerate](https://developer.apple.com/documentation/accelerate),
which selects its matrix implementation for the available CPU at runtime.

- Auto mode measures the P-core count and a mixed count halfway toward all
  cores, alongside the existing generic candidates. M4 Pro's 12-core variant
  now includes 8 and 10 threads; the 14-core variant includes 10 and 12.
  These counts do not pin goroutines to particular cores; the tuner selects
  settings only after its timing and final-validation checks.
  Explicit thread counts remain candidates even when they are absent from the
  topology-derived list; tied measurements retain the current setting.
- Dense Metal decode also measures two, four and eight SIMD groups per
  threadgroup using the complete decode probe and final validation. The
  uncalibrated schedule uses four; explicit environment overrides take priority.
  The choice is cached with the model and host identity, allowing M2 Max and
  M4 to select different schedules without a chip-name assumption. Kernel
  arithmetic and mapped-weight ownership are unchanged.
- Auto-tuning and Metal-probe caches include chip name, Mac model, CPU family,
  P/E counts, exposed SME features and the availability of the CGO prefill
  backend. A result for a twelve-core M2 Max is no longer reused for a
  twelve-core M4 Pro. The Mac model also separates different chassis using
  the same chip. Unavailable queries fall back to the remaining platform
  information.
- With CGO, F32 prefill batches of at least 32 tokens use larger GEMMs instead
  of capping every call at 128 rows. Proven contiguous, disjoint input/output
  slabs can bypass activation copies. Other layouts retain input snapshots
  and the previous output-copy order. Quantized weight-expansion tiles keep
  their four-MiB limit; Go-side packed input and output each remain bounded
  by eight MiB. Short batches retain their previous compute tile size.
  The batch graph passes its owning slabs explicitly, so capacity-clipped
  token views also avoid packing. For 128 tokens and a 3,072 × 768 F32
  projection, this additional change measured 449 → 313 microseconds on the
  M2 Max, with zero allocations in both paths.

An isolated [SME int8 tile experiment](../benchmarks/sme/README.md) provides
opt-in hardware parity tests and benchmarks for an SME-capable Mac. It uses
SME1 SMOPA and reports SME2 availability; it does not change model inference.
Compilation and instruction inspection passed on the M2 Max, but its SME
hardware tests skip. M4/M4 Pro numerical and performance validation is still
required before integrating this experiment into prefill.

On the M2 Max validation host, three alternating A/B rounds for a
3,072-row × 768-column F32 projection with 64 tokens measured about **1.5×**
speedup for bounded per-token views and **2.4×** for contiguous slabs, with
zero steady-state heap allocations. These are projection measurements on
M2 Max; M4/M4 Pro timings have not been measured here. To measure the local
Mac and choose model-specific settings:

```sh
make run-auto MODEL="your-model.gguf" AUTO_EFFORT=balanced
CGO_ENABLED=1 go test -run '^$' -bench '^BenchmarkApplePrefillMatrixLayout$' -benchmem -count=5 ./internal/engine
```
