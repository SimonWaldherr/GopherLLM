# Compare llama.cpp and GopherLLM decoders

Run both engines against the same local GGUF and the same input token IDs.
The harness requires Python 3, Go, a C compiler, and a llama.cpp installation
with headers and libraries. It was exercised with llama.cpp build 12774 and
the Homebrew `ggml` package on an Apple M2 Max. [llama.cpp revision](https://github.com/ggml-org/llama.cpp/commit/171527522)

```sh
python3 benchmarks/metal/compare-decoders.py \
  --backend metal --threads 8 --context 256 \
  --prompt-tokens 64 --decode-tokens 32 --warm-repeats 3 --sha256 \
  /path/to/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf \
  /path/to/qwen3-4b-thinking-2507.Q8_0.gguf \
  /path/to/Inkling-2-Mini-UD-Q3_K_XL.gguf
```

The Qwen distillation has GGUF architecture `qwen3`. For Inkling UD-Q3, use
Unsloth's `Mainline_Support` file and rename `.gguf_file` to `.gguf`.
[Ministral GGUF](https://huggingface.co/lmstudio-community/Ministral-3-3B-Instruct-2512-GGUF) ·
[Qwen GGUF](https://huggingface.co/Ma7ee7/Qwen3.8_4B_Distilled_GGUF) ·
[Inkling GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main/Mainline_Support)

`--backend cpu` runs without GPU offload. Use `--llama-prefix` and
`--ggml-prefix` if the headers and libraries are installed outside the
default prefixes. The macOS runner holds a shared lock for the duration of
the comparison. Run it while other heavy workloads are idle. By default,
the driver puts logs, binaries and the report in a temporary directory.
Keep these local. When recording results, specify the chip, RAM, workload,
builds and background load. A comparison on one Mac applies to that setup.

`llama.cpp` tokenizes a fixed prose corpus once per model, then both engines
receive its recorded IDs. After prefill, each decode step consumes the
recorded next ID independently of the measured prediction. Both engines
compute one vocabulary selection per step and once at the end of prefill.
GopherLLM uses the native greedy dispatch when available. `--readout logits`
requests materialized logits in GopherLLM, the mode used by the llama.cpp
driver. You can supply a different `--corpus` or replay `workload.ids` with
`--ids` for one model. For the reverse launch order pass `--go-first`
with `--ids` from the first run. Each process starts once and reads
the same input. For library-only source builds, record the exact revision
with `--llama-source-ref` in addition to the benchmark driver's hash.

With `--autoregressive`, only the prompt IDs are shared. Each decoder
feeds back its own greedy choice for exactly `--decode-tokens` steps,
including any steps after an end token. For example, 27 prompt IDs and
45 steps produce 46 predictions including the one from prefill. The
`--ids` file must contain exactly the prompt in this mode. If a choice
differs, later positions can have different histories. The driver
warns on divergence and records the number of consecutive matching
predictions from the start in `matching_prefix_by_repetition`.

The engines load once per configuration and restart logical model state for
each repetition. The first pass appears separately from the median of the
warm repetitions. Prefill and decode measure inference, the output head and
vocabulary selection. The phases exclude model setup, tokenization, and
conversation-prefix reuse. OS file caches remain in place. The isolated
workload excludes chat formatting, streaming, and speculative decoding.

By default the CPU llama.cpp run enables repacking, uses FP32 KV, and turns Flash
Attention off. The Metal run offloads all eligible layers with llama.cpp's
default KV precision and Flash Attention selection. GopherLLM uses the
selected backend, core-only mmap prefaulting, and its runtime KV format.
Backend-specific strengths such as on-device argmax and Flash Attention
contribute to the reported throughput. The logs record the KV settings and
the actual resident Inkling step counts. CPU KV byte counts describe Go's
host cache.

For models that exceed the Metal working set, `--llama-cpu-moe` keeps
routed expert weights on the CPU. Alternatively, `--llama-gpu-layers N`
requests a positive number of GPU layers. Both require `--backend metal`.
`--llama-no-repack` disables extra weight buffers on either backend.
With a recent llama.cpp build such as b13555, combine `--llama-cpu-moe`
and `--llama-moe-cache-mib 2048` to test a 2 GiB device cache. The
comparison driver only compiles this API when requested.
These options affect only llama.cpp. Check the command in `report.json`
and the actual buffer placement in `llama.log`. See the
[Nano comparison](../../docs/nemochonk.md#comparison-with-llamacpp)
for an example on a 32 GiB Mac.

On macOS, the harness runs each engine under `/usr/bin/time -l` to record
process-lifetime `process_peak_rss_bytes` and `peak_footprint_bytes`. The
Metal benchmarks also sample `MTLDevice.currentAllocatedSize` as
`metal_allocated_bytes` after each repetition, outside the timed interval.
This is a snapshot on the default Apple Silicon GPU. It includes buffers
backed by mapped model weights. Clean mappings may contribute little to the
process footprint, and the same page can appear in both RSS and Metal
allocations. Report the metrics separately. See the [Muse and MiniCPM5
measurements](muse-minicpm5-2026-12-19.md) for an example.

The output directory contains per-engine logs, IDs and `report.json` with
raw phase times, peak process RSS, warm medians, prediction matches, and
provenance. Host snapshots before and after each engine record load averages
and, on macOS, the power source and system thermal state. They are taken
outside the timed work. Thermal state is an operating-system category.
[Apple thermal state reference](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.enum)

By default, matches compare greedy choices along the same forced
sequence. Model quality requires its own evaluation. The optional checkpoint
hash runs after all timed samples.

For an isolated baseline at a given GopherLLM commit, build the benchmark
test in a clean source archive and supply its executable to the driver.
The example omits the two batching counters introduced after `d38dab7`.

```sh
ref=d38dab7ecf21ac626fe2c032e9d08663d576ee4f
snapshot=$(mktemp -d)
git archive "$ref" | tar -x -C "$snapshot"
sed '/decode\.layerBatched()/d; /decode\.moeBatched()/d' \
  internal/engine/decoder_comparison_test.go > "$snapshot/internal/engine/decoder_comparison_test.go"
(cd "$snapshot" && CGO_ENABLED=1 go test -tags metal -c -o "$snapshot/compare.test" ./internal/engine)
python3 benchmarks/metal/compare-decoders.py --backend metal \
  --go-binary "$snapshot/compare.test" --go-source-ref "$ref" \
  /path/to/model.gguf
```

[Optimization experiments and rejected variants](optimization-experiments.md)

## M2 Max measurements

The comparison on macOS 27.3 used eight CPU threads, a 256-token context, 64
prompt tokens, 32 decode steps and three warm repetitions per engine. GopherLLM
used FP32 KV. llama.cpp `171527522` used FP16 KV and Flash Attention on Metal.
For each checkpoint, the two runs shared the same model and workload SHA-256.
Both runs matched all 33 greedy selections across all four repetitions. Each
Inkling repetition completed all 64 prompt tokens and all 32 decode steps on
the resident Metal graph.

Rates are tokens per second. Each prefill and decode value is the median of its
three warm samples. The candidate includes the wider Metal matrix dispatch and
the revised Inkling kernels. The later Q8_0 gate/up fusion was measured
separately with a full-logit Qwen workload at depth 160.

| Checkpoint | Engine and build | Prefill | Decode |
| --- | --- | ---: | ---: |
| Ministral 3 3B Q4_K_M | llama.cpp, baseline pair | 899.69 | 92.12 |
| | GopherLLM `d38dab7`, isolated | 520.29 | 90.27 |
| | llama.cpp, candidate pair | 900.04 | 92.42 |
| | GopherLLM candidate | 573.35 | 84.59 |
| Qwen3 4B Q8_0 | llama.cpp, baseline pair | 847.17 | 65.84 |
| | GopherLLM `d38dab7`, isolated | 527.82 | 64.65 |
| | llama.cpp, candidate pair | 840.59 | 63.54 |
| | GopherLLM candidate | 551.92 | 65.84 |
| Inkling 2 Mini UD-Q3_K_XL | llama.cpp, baseline pair | 151.49 | 26.28 |
| | GopherLLM `d38dab7`, isolated | 18.64 | 15.09 |
| | llama.cpp, candidate pair | 152.25 | 26.36 |
| | GopherLLM candidate | 26.20 | 17.77 |

Ministral candidate decode times ranged from 350 to 410 ms per 32 steps. The
baseline ranged from 352 to 361 ms. Alternating the two GopherLLM builds
with the same IDs and six warm samples per build gave medians of 91.09
and 87.62 decode tokens/s. The candidate samples ranged from 76.37 to
91.16 tokens/s, so the cause remains open. For background on GPU work distribution and attention tiling,
see [Apple's compute guidance](https://developer.apple.com/videos/play/wwdc2022/10159/)
and [FlashAttention-2](https://arxiv.org/abs/2307.08691).

| Checkpoint | Model SHA-256 |
| --- | --- |
| Ministral 3 3B Q4_K_M | `ee46f8f2cc4acf15e89699563e23b4a3919dce2e9ce7c44b53778d6590318e96` |
| Qwen3 4B Q8_0 | `96018bc7b91f05075c0fa1cc757148bf82d1d93c84f34032768a44dce85af82a` |
| Inkling 2 Mini UD-Q3_K_XL | `e2d03e8c92ac21cff0e3309b95f40dfd27d1825184f0d2bc09db249797273639` |

## Integrated run with host telemetry

The follow-up used the same 64-prompt/32-decode workload, context 256,
eight threads and three warm repetitions. It added a second Inkling
quantization. The GopherLLM build includes wide matrix mask elision,
dense normalized RoPE fusion, Inkling grouped expert prefill, and
format-specialized Metal expert decode.

| Checkpoint | GopherLLM prefill | llama.cpp prefill | GopherLLM decode | llama.cpp decode |
| --- | ---: | ---: | ---: | ---: |
| Ministral 3 3B Q4_K_M | 604.69 | 895.28 | 89.68 | 90.27 |
| Qwen3 4B Q8_0 | 597.26 | 834.01 | 66.52 | 62.59 |
| Inkling 2 Mini UD-Q3_K_XL | 28.96 | 152.71 | 18.66 | 27.13 |
| Inkling 2 Mini IQ4_NL | 29.23 | 183.57 | 20.81 | 29.21 |

Rates are tokens per second. All 33 greedy selections matched for each
repetition and checkpoint. All Inkling positions ran on the resident Metal
graph. All 16 host snapshots reported AC power and nominal thermal state.
The sampled one-minute load averages ranged from 6.87 to 11.03.

The follow-up Inkling sweep records resident, layer-batched and
MoE-batched token counts separately. [Sixteen-position prefill](optimization-experiments.md#sixteen-position-prefill)

## Follow-up with 32-position Inkling prefill

The same four checkpoints were replayed on the M2 Max using the same
64-prompt/32-decode workload and three warm repetitions. llama.cpp build
12774 (`171527522`) was used for both comparisons. Each repetition matched
all 33 llama.cpp greedy selections. All 16 host snapshots reported
AC power and nominal thermal state. One-minute load averages ranged from
2.57 to 4.06.

| Checkpoint | GopherLLM prefill | llama.cpp prefill | GopherLLM decode | llama.cpp decode |
| --- | ---: | ---: | ---: | ---: |
| Ministral 3 3B Q4_K_M | 603.63 | 892.96 | 88.25 | 91.11 |
| Qwen3 4B Q8_0 | 596.56 | 839.50 | 66.07 | 65.71 |
| Inkling 2 Mini UD-Q3_K_XL | 40.91 | 152.39 | 18.01 | 25.86 |
| Inkling 2 Mini IQ4_NL | 42.25 | 183.74 | 20.12 | 28.87 |

Rates are tokens per second. The isolated 16-to-32 position comparison
and the 64-position follow-up used interleaved samples within a single
build. [Inkling prefill measurements](optimization-experiments.md#up-to-32-prompt-positions-per-command) ·
[Rejected variants](optimization-experiments.md#inkling-metal-prefill-and-command-scheduling)

An isolated follow-up fused Inkling's residual RMS normalization into depth
mix. Across the two checkpoints, prefill gained 3.3–4.3% and decode gained
1.7–2.3% against the preceding GopherLLM build. [Interleaved measurements](optimization-experiments.md#fused-rms-normalization-and-depth-mix)

## Concurrent dense Metal prefill

This comparison adds concurrent dense prefill and Inkling's fused depth
mix. It uses the previous 64-prompt/32-decode workload with three warm
repetitions per engine. Each repetition matched all 33 reference greedy
selections. All 16 host snapshots reported AC power and nominal thermal
state. One-minute load averages were 4.16–5.02.

| Checkpoint | GopherLLM prefill | llama.cpp prefill | GopherLLM decode | llama.cpp decode |
| --- | ---: | ---: | ---: | ---: |
| Ministral 3 3B Q4_K_M | 698.17 | 891.80 | 87.31 | 92.92 |
| Qwen3 4B Q8_0 | 683.35 | 838.29 | 67.53 | 64.01 |
| Inkling 2 Mini UD-Q3_K_XL | 42.90 | 151.53 | 18.64 | 25.66 |
| Inkling 2 Mini IQ4_NL | 43.37 | 183.80 | 20.73 | 29.29 |

Rates are tokens per second. The separate serial-versus-concurrent A/B
isolates the change on Ministral and Qwen at 32, 64 and 256 prompt tokens.
[Dense prefill measurements](../../docs/performance.md)

An Inkling follow-up specialized the grouped expert pipelines by quant
type. In an isolated ABBA comparison with the prior GopherLLM build,
prefill improved from 43.15 to 46.48 tokens/s on IQ4_NL and from 42.55
to 44.03 on UD-Q3_K_XL. [Grouped expert measurements](optimization-experiments.md#quantization-specific-grouped-experts)

Batching Inkling's causal attention before KV-ring wrap raised prefill
from 46.30 to 56.22 tokens/s for IQ4_NL and from 44.23 to 53.02 for
UD-Q3_K_XL in the next interleaved GopherLLM comparison.
[Batched attention measurements](optimization-experiments.md#batched-causal-attention)

When appending 64 tokens to a 1020-token prefix, batching across the
1024-row local ring raised GopherLLM throughput from 7.83 to 35.35
tokens/s for IQ4_NL and from 7.93 to 36.70 for UD-Q3_K_XL. The timed
append excludes the initial prefix and all 17 predictions matched
llama.cpp. [Ring-wrap measurements](optimization-experiments.md#batched-causal-attention)

Partitioning the visible history within each Metal threadgroup then raised
decode on that workload from 4.55 to 17.53 tokens/s for IQ4_NL and from
4.44 to 16.09 for UD-Q3_K_XL. The stored llama.cpp runs with the same
IDs measured 27.14 and 25.46 decode tokens/s respectively, one sample
per checkpoint. [Split attention measurements](optimization-experiments.md#split-attention-for-long-decode)

The later eight-versus-16-group ABBA comparison raised decode on
the same workload from 17.46 to 21.95 tokens/s for IQ4_NL and from
16.13 to 19.72 for UD-Q3_K_XL. All 17 selections matched the stored
llama.cpp runs. [Decode attention threadgroup measurements](optimization-experiments.md#decode-attention-threadgroup-size)

Passing the head and relative dimensions as Metal function constants
improved long-context decode from 19.38 to 22.80 tokens/s for
UD-Q3_K_XL and from 14.06 to 20.14 for IQ4_NL. The IQ4_NL baseline
varied under elevated host load, so the result does not establish its
speedup under idle conditions. [Fixed attention measurements](optimization-experiments.md#fixed-attention-dimensions)

## Single-token Inkling control overlap

The M2 Max comparison used the same four GGUFs and fixed 64-prompt/32-decode
workload. Each engine ran in sequence, with one warm-up and three timed
repetitions. All 33 greedy selections matched in every repetition.
llama.cpp was build 12774 (`171527522`). All host snapshots reported
nominal thermal state and AC power. One-minute load averages were
9.29–14.79.

| Checkpoint | GopherLLM prefill | llama.cpp prefill | GopherLLM decode | llama.cpp decode |
| --- | ---: | ---: | ---: | ---: |
| Ministral 3 3B Q4_K_M | 698.21 | 895.37 | 90.91 | 90.32 |
| Qwen3 4B Q8_0 | 677.68 | 810.95 | 65.78 | 57.20 |
| Inkling 2 Mini UD-Q3_K_XL | 71.23 | 149.96 | 25.06 | 26.67 |
| Inkling 2 Mini IQ4_NL | 75.95 | 182.02 | 27.95 | 29.08 |

Rates are warm median tokens/s. The separate A/B isolates the Inkling
controller scheduling change within one loaded GopherLLM process per
checkpoint. [Inkling overlap measurements](optimization-experiments.md#overlapping-single-token-qkv-controllers)

## Batched Inkling FFN preparation

The integrated build processed UD-Q3_K_XL at 92.61 prefill and 25.10
decode tokens/s. The same 64-prompt/32-decode workload on llama.cpp
build 12774 reached 151.88 and 26.86 tokens/s. One warm-up and three
timed repetitions per engine matched all 33 greedy selections. The
host reported fair thermal state before the llama.cpp run and
nominal state at the other boundaries.

The isolated FFN A/B on both Inkling files used a shorter decode
suffix. [Batched FFN measurements](optimization-experiments.md#batched-ffn-preparation)

## Shared activations in grouped Inkling experts

The M2 Max ran each engine in sequence on the same GGUFs and fixed
64-prompt/32-decode workloads. Each engine warmed once and contributed
three timed samples. All 33 greedy selections matched in every
repetition. The host reported nominal thermal state at all boundaries.
llama.cpp was build 12774 (`171527522`).

| Checkpoint | GopherLLM prefill | llama.cpp prefill | GopherLLM decode | llama.cpp decode |
| --- | ---: | ---: | ---: | ---: |
| Inkling 2 Mini UD-Q3_K_XL | 98.94 | 152.34 | 24.88 | 26.67 |
| Inkling 2 Mini IQ4_NL | 115.18 | 182.80 | 27.73 | 28.58 |

Rates are median tokens/s. [Isolated A/B](optimization-experiments.md#shared-activations-in-grouped-expert-gateup)

## Dense FFN down with parallel reduction

This serial M2 Max run used the same GGUFs and fixed 64-prompt/32-decode
workloads. Each engine warmed once and contributed three timed samples.
The 33 greedy selections matched in every repetition for all four
checkpoints. The host reported nominal thermal state before and after
each engine. llama.cpp was build 12774 (`171527522`).

| Checkpoint | GopherLLM prefill | llama.cpp prefill | GopherLLM decode | llama.cpp decode |
| --- | ---: | ---: | ---: | ---: |
| Ministral 3 3B Q4_K_M | 725.16 | 897.21 | 89.29 | 92.07 |
| Qwen3 4B Q8_0 | 748.26 | 839.07 | 66.85 | 64.81 |
| Inkling 2 Mini UD-Q3_K_XL | 97.03 | 152.22 | 24.77 | 26.16 |
| Inkling 2 Mini IQ4_NL | 113.34 | 181.96 | 28.24 | 29.16 |

Rates are median tokens/s. The split applies to the dense checkpoints.
[Split reduction A/B](optimization-experiments.md#split-the-ffn-down-reduction-across-threadgroups)

## Paired Inkling expert down rows

The final default ran both Inkling checkpoints sequentially on the M2 Max
against llama.cpp build 12774. Both engines used the recorded 64 prompt
and 32 decode IDs. All 33 greedy decisions matched in every repetition.
All 64 prompt positions and 32 decode positions used resident Metal
execution in GopherLLM, including grouped Metal experts during prefill.

| Checkpoint | GopherLLM prefill | llama.cpp prefill | GopherLLM decode | llama.cpp decode |
| --- | ---: | ---: | ---: | ---: |
| Inkling 2 Mini UD-Q3_K_XL | 102.36 | 151.81 | 24.89 | 25.95 |
| Inkling 2 Mini IQ4_NL | 111.69 | 167.67 | 25.97 | 17.54 |

Rates are median tokens/s from three warm repetitions. The host reported
nominal thermal state at the measurement boundaries, but other workloads
were active and one-minute load fell from 468 to 241 during the run.
The IQ4_NL llama.cpp warm decode rates spanned 13.34–24.90 tokens/s.
A quiet-host run is needed to establish a decode lead.
[Paired rows A/B](optimization-experiments.md#shared-activations-in-grouped-expert-down-projections)

## Vectorized Q5_K decode on Inkling UD-Q3_K_XL

The M2 Max ran llama.cpp build 12774 and the final GopherLLM default
sequentially at 64 prompt and 32 decode tokens. All 33 greedy decisions
matched in every repetition. Three warm samples per engine gave these
median rates in tokens/s.

| Engine | Prefill | Decode |
| --- | ---: | ---: |
| GopherLLM | 102.75 | 25.17 |
| llama.cpp | 151.81 | 26.50 |

Thermal state was nominal at all boundaries. One-minute host load ranged
from 17.19 to 30.43. [Q5_K operator and model A/B](optimization-experiments.md#vector-loads-in-q5_k-decode)

## Dense prefill with requested final outputs

The M2 Max ran the final default and llama.cpp build 12774 sequentially
on the same 64 prompt and 32 decode IDs. Each engine contributed three
timed warm repetitions. All 33 choices matched in every repetition.

| Checkpoint | GopherLLM prefill | llama.cpp prefill | GopherLLM decode | llama.cpp decode |
| --- | ---: | ---: | ---: | ---: |
| Ministral 3 3B Q4_K_M | 741.39 | 898.07 | 89.63 | 92.11 |
| Qwen3 4B Q8_0 | 752.49 | 844.32 | 65.11 | 64.79 |

Rates are median tokens/s. Thermal state was nominal at every boundary
and one-minute host load was 9.47–12.04. In separate 64-token parity
tests the relative logit L2 errors against the mixed CPU/GPU reference
were 5.08e-6 and 1.74e-6, respectively.
[Final-layer A/B](optimization-experiments.md#compute-only-requested-outputs-in-the-final-dense-layer)

## Narrow matrix tiles with shared block metadata

The M2 Max ran the final default and llama.cpp build 12774 sequentially.
Ministral and Qwen replayed 32 prompt and 32 forced decode IDs. Inkling
used the established 64-prompt/32-decode workload. The table reports
median tokens/s over three timed warm samples per engine.

| Checkpoint | Prompt tokens | GopherLLM prefill | llama.cpp prefill | GopherLLM decode | llama.cpp decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ministral 3 3B Q4_K_M | 32 | 565.33 | 708.45 | 90.73 | 90.86 |
| Qwen3 4B Q8_0 | 32 | 529.61 | 607.31 | 66.80 | 65.20 |
| Inkling 2 Mini UD-Q3_K_XL | 64 | 104.64 | 152.77 | 24.61 | 26.04 |
| Inkling 2 Mini IQ4_NL | 64 | 123.22 | 183.34 | 28.62 | 29.40 |

All 33 greedy choices matched in every repetition. All 64 Inkling
prompt positions used grouped Metal experts and every forced decode step
remained resident. Thermal state was nominal at all boundaries.
One-minute host load was 6.15–12.19.
[Metadata reuse A/B](optimization-experiments.md#reuse-quantization-metadata-in-narrow-matrix-tiles)

## Bounded greedy softcap selection in Inkling

The final Inkling default and llama.cpp build 12774 ran sequentially on
the M2 Max. Both used the same 64 prompt IDs and 32 forced decode IDs
with no repeat penalty. GopherLLM now exercises the same deterministic
decode path as generation. All 33 choices matched in every repetition.

| Checkpoint | GopherLLM prefill | llama.cpp prefill | GopherLLM decode | llama.cpp decode |
| --- | ---: | ---: | ---: | ---: |
| Inkling 2 Mini UD-Q3_K_XL | 104.75 | 152.43 | 25.27 | 25.62 |
| Inkling 2 Mini IQ4_NL | 122.53 | 183.11 | 28.70 | 28.15 |

Rates are median tokens/s over three warm samples. All prompt and decode
positions remained Metal-resident in GopherLLM. Thermal state was nominal
at the boundaries and one-minute host load was 4.25–4.75.
[A/B with the standard 1.1 repeat penalty](optimization-experiments.md#exact-greedy-selection-with-bounded-softcap-work)

## Batched Inkling residual convolutions

On the M2 Max, GopherLLM and llama.cpp build 12774 ran sequentially
with the same 64 prompt IDs and 32 forced decode IDs. The table reports
median tokens/s over three warm samples per engine.

| Checkpoint | GopherLLM prefill | llama.cpp prefill | GopherLLM decode | llama.cpp decode |
| --- | ---: | ---: | ---: | ---: |
| Inkling 2 Mini UD-Q3_K_XL | 107.91 | 152.68 | 25.51 | 26.68 |
| Inkling 2 Mini IQ4_NL | 127.28 | 184.17 | 29.07 | 28.53 |

All 33 choices matched in every repetition. All prompt positions used
grouped Metal experts and all decode steps stayed resident. Thermal
state was nominal at the boundaries and one-minute host load was
5.71–10.70.
[Convolution schedules and A/B results](optimization-experiments.md#batched-residual-convolutions)
