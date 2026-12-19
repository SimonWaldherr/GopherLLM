# Meta Muse Glimmer 1.5 and MiniCPM5 on Apple Silicon

Measured 19 December 2026 on one **Apple M2 Max with 32 GiB** running
macOS 27.3 on AC power. GopherLLM was built with Go 1.27.5, cgo and Metal.
The reference was the Homebrew llama.cpp 1.2.0 library, build 13368
(`7b923e60a`), via [the C API](llama-decoder-compare.c). Results apply to
these files, device and workloads. [Individual samples](muse-minicpm5-2026-12-19.csv)
include the warm-up as repetition zero.

- [Meta Muse Glimmer 1.5 30B INT4 Q4_K](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/916bf4e6737f6e99751310a7d4c569f21da516aa/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf)
  has 15,686,273,440 bytes. Verified SHA-256
  `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`.
- [OpenBMB MiniCPM5 15B-A2.5B Q4_K_M](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/blob/b88a7997e986940c7c55bb6f584ff73d2322ae66/MiniCPM5-15B-A2.5B-Q4_K_M.gguf)
  has 9,115,883,936 bytes. Verified SHA-256
  `658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523`.

## Paired Muse projections

A follow-up on the same M2 Max compared GopherLLM at `3954645` with
the paired Q4_K decoder. The new kernel shares input loads between two
adjacent output rows and uses two SIMD groups per threadgroup by default.
The narrow key and value projections still compute one row per SIMD group.

| Prompt + decode | Prefill before → after (tokens/s) | Decode before → after (tokens/s) | Decode gain | Metal, both builds (MiB) | Matches |
|---|---:|---:|---:|---:|---:|
| 64 + 32 | 105.98 → 106.18 | 15.16 → 16.39 | +8.1% | 14,304.8 | 33/33 |
| 512 + 64 | 109.98 → 105.92 | 15.03 → 16.26 | +8.2% | 14,483.8 | 65/65 |

Each workload ran in four fresh processes in the order base, new, new,
base. Both builds used the same GGUF, F16 KV, eight threads, context
sizes and input ID hashes as below. Each process discarded one warm-up
from the timing summary. Rates are medians across six warm runs per
build for the short prompt and four for the longer prompt. Gains use
unrounded rates. All greedy predictions matched the base build on the
fixed input sequences. The longer prefill median fell by 3.7% in this
sample. [Individual timings and allocation snapshots](muse-paired-rows-2026-12-19.csv)
include warm-ups as repetition zero.

The llama.cpp comparison below predates this change.

## Results

The two throughput columns are median tokens per second. Memory is in MiB.
**Metal** is the largest after-run device allocation snapshot among warm
repetitions. **RSS** and **footprint** are process-lifetime peaks from
macOS `time -l`. **Matches** counts greedy predictions equal to llama.cpp
for one repetition, including the final prompt position.

### 64 prompt tokens, 32 decode steps, 256 KV slots

Five warm repetitions per engine. **Selective** uses the same GopherLLM
binary with `GOPHERLLM_METAL_DENSE_DECODE=0`, reproducing the previous
mix of CPU computation and individual Metal offloads. This control
measures the benefit of the complete decoder without changing the model
loader, KV precision or compiler.

| Model | Engine | Prefill | Decode | Metal | RSS | Footprint | Matches |
|---|---|---:|---:|---:|---:|---:|---:|
| Muse | GopherLLM | 106.28 | 15.15 | 14,304.8 | 14,351.8 | 139.6 | 33/33 |
| Muse | llama.cpp | 130.40 | 16.80 | 14,295.0 | 14,976.5 | 193.7 | 33/33 |
| Muse | Selective | 26.94 | 6.12 | 11,882.3 | 14,340.6 | 128.4 | 33/33 |
| MiniCPM5 | GopherLLM | 224.77 | 96.23 | 8,583.1 | 859.6 | 147.3 | 33/33 |
| MiniCPM5 | llama.cpp | 588.44 | 99.35 | 8,586.8 | 8,774.3 | 118.3 | 33/33 |
| MiniCPM5 | Selective | 39.87 | 31.16 | 368.5 | 6,731.8 | 96.1 | 31/33 |

The complete decoder was **2.48× faster** at generating Muse tokens and
**3.09× faster** for MiniCPM5 than selective offload. Prompt throughput
improved by 3.95× and 5.64× respectively. Against llama.cpp the new
decoder achieved 90% of Muse's and 97% of MiniCPM5's generation speed.
The largest remaining gap is MiniCPM5 prompt processing.

Metal allocations differed by less than 10 MiB between the complete
decoders for either short workload. This includes shared, file-backed
buffers. RSS can differ substantially depending on which process or
device touched the mapped pages. In particular MiniCPM5's low GopherLLM
RSS does not imply the model fits in 860 MiB. Footprint omits much of the
clean file-backed data. These counters overlap and cannot be summed.
Selective offload keeps some layers on the CPU, so its smaller Metal
allocation alone says little about total memory use.

### 512 prompt tokens, 64 decode steps, 1,024 KV slots

Three warm repetitions per engine.

| Model | Engine | Prefill | Decode | Metal | RSS | Footprint | Matches |
|---|---|---:|---:|---:|---:|---:|---:|
| Muse | GopherLLM | 109.44 | 14.93 | 14,483.8 | 14,361.0 | 308.5 | 65/65 |
| Muse | llama.cpp | 134.37 | 16.60 | 14,726.7 | 15,100.3 | 256.4 | 65/65 |
| MiniCPM5 | GopherLLM | 208.59 | 91.67 | 8,647.4 | 861.7 | 204.5 | 65/65 |
| MiniCPM5 | llama.cpp | 1196.40 | 94.17 | 8,845.9 | 8,870.6 | 155.8 | 65/65 |

At this length, GopherLLM's Metal allocation was 243 MiB smaller for
Muse and 199 MiB smaller for MiniCPM5. Generation was about 10% and 3%
slower respectively. Prompt throughput was about 81% of llama.cpp's for
Muse and 17% for MiniCPM5. This workload stays inside Muse's sliding
window. The synthetic tests use a four-token window to exercise exclusion
of older attention positions.

As a separate free-running check, GopherLLM and `llama-completion`
returned the same 12 generated tokens for each model after the raw prompt
`The capital of Germany is` with temperature zero and repeat penalty one.
This short check exercises the actual CLI and avoids feeding recorded
continuation IDs.

## Implementation and tuning

- Muse keeps Q/K normalization, windowed rotary attention, unrotated global
  attention and the sigmoid gate on the GPU. Each post-projection RMS
  normalization shares one dispatch with the residual addition and the
  next input normalization, saving 104 dispatches per full step. On a
  separate 64 + 16 probe, packed Q4 headers and independent accumulators
  increased generation from 14.02 to 15.25 tokens/s.
- MiniCPM5 selects 16 of 160 experts with one SIMD group per token. The
  correction affects selection only. Tokens sharing an expert reuse
  unpacked Q4_K and Q6_K tiles, and the routed result is added to the
  always-on expert. All 27 sparse layers share the same 32-row workspace.
  The default prompt chunk remains 128 tokens. In alternating 512-token
  runs, `GOPHERLLM_PREFILL_CHUNK=64` saved about 29 MiB of Metal allocations
  and reached 219 tokens/s versus 225 for 128.
- The fast path requires a compatible quantized model, Metal and at most
  16,384 allocated KV positions. MiniCPM5 also needs mapped expert banks.
  CPU routing remains available for expert telemetry or paging. The
  [synthetic Metal tests](../../internal/engine/metal_gated_darwin_test.go)
  check F16 and F32 caches, non-aligned prompt lengths, appended suffixes,
  logits and greedy selection against the CPU path.

## Measurement and reproduction

[The fixed-workload harness](decoder-comparison.md) tokenizes the same
English prose once per model with llama.cpp. Both engines consume identical
input IDs regardless of predictions. Scores along this forced history do
not measure model quality. Both use a single sequence, F16 keys and values,
eight CPU threads, greedy selection and no repeat penalty. GopherLLM may
select the next token on device. The reference returns logits and finds
the maximum on CPU. Model loading and one warm-up are outside the medians.
The engines run sequentially. The MiniCPM5 tests ran while Muse was
downloading. The CSV includes per-process disk reads and raw times to help
identify paging and run-to-run variation.

```sh
muse=/path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
mini=/path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf
python3 benchmarks/metal/compare-decoders.py --backend metal --kv-format f16 \
  --threads 8 --prompt-tokens 64 --decode-tokens 32 --context 256 \
  --warm-repeats 5 --sha256 "$muse" "$mini"
python3 benchmarks/metal/compare-decoders.py --backend metal --kv-format f16 \
  --threads 8 --prompt-tokens 512 --decode-tokens 64 --context 1024 \
  --warm-repeats 3 "$muse" "$mini"
```

For the selective control, prefix the first command with
`GOPHERLLM_METAL_DENSE_DECODE=0`. The logged GopherLLM field
`metal_dense_resident` should be true for the optimized runs and false
for the control. Use `--ids` with a saved `workload.ids` and one GGUF to
reuse the exact token sequence across tokenizer versions.

| Model | Input IDs | SHA-256 of workload.ids |
|---|---|---|
| Muse | 64 + 32 | `fc7db2beb4335700d410feabb43e67dc69a0d971becd17fa4cd7194b697a3b1b` |
| MiniCPM5 | 64 + 32 | `c302921a1d16be64c061092e06e84e005289e6af5fafc906f840153f9c1445a4` |
| Muse | 512 + 64 | `d7d7a055edf2f3c10e8dedc7bb8d04164b02d1729d63e2070048955f0212014d` |
| MiniCPM5 | 512 + 64 | `56de4f9056d96fca488a44e64eb59494504de5de5311d967cbeb810235978779` |
