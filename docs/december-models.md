# December 2026 open-weight models for local text generation

This selection covers 28 November through 19 December 2026. It uses
[release dates](https://modeltape.com/new) and the model and file listings
below. Sizes are decimal GB for one runnable set of text weights, including
mandatory shards. Optional projectors and draft models are excluded.
Reserve extra memory for activations, the K/V cache and the operating system.
Open weights have individual license and usage terms.

## What to run

| Priority | Release | Checkpoint | Size | Recommendation |
|---|---|---|---:|---|
| 1 | Dec 18 | [Muse Glimmer 1.5 30B](https://research.meta.ai/blog/muse-glimmer-1-5) · [INT4 Q4_K](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) | 15.69 GB | First choice for general chat and coding at a moderate download size. |
| 2 | Dec 3 | [MiniCPM5 15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) · [Q4_K_M](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/tree/main) | 9.12 GB | Smallest download here. Only about 2.5B parameters are active per token. |
| 3 | Dec 4 | [Qwen4 35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [UD-IQ4_XS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) | 32.04 GB | Keep the existing experimental decoder for larger machines. Both shards, including Engram, are required. |
| 4 | Dec 14 | [Matilda Quokka 1 40B](https://maincode.com/research/matilda-quokka) · [Q4_K_M](https://huggingface.co/Maincode/Matilda-Quokka-1-40B-GGUF/tree/main) | 24.33 GB | Dense reasoning model for machines with room for a larger working set. |
| 5 | Dec 17–18 | [Relic Y2K 20B Chat](https://www.gr.inc/releases/relic) · [Q4_K_M](https://huggingface.co/ngxson/Relic-Y2K-20B-Chat-GGUF/tree/main) | 14.98 GB | Research use with a deliberate 1999 knowledge cutoff. Also available in [4-bit MLX](mlx.md) at 11.45 GB. |
| 6 | Dec 17 | [Mistral 5 Nano Preview 95B-A7B](https://mistral.ai/news/mistral-5/) · [DMix-IQ2_XXS](nemochonk.md) | 26.76 GB | On a 32 GiB Mac use this conversion with core-only prefaulting. The [Q3_K_M conversion](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF) takes 47.57 GB. |

These recommendations weigh deployment size, application and implementation
coverage. There is no head-to-head quality benchmark.

## Model developers on GitHub

| Model | Organization |
| --- | --- |
| Muse Glimmer | Meta Research · [@facebookresearch](https://github.com/facebookresearch) |
| [MiniCPM5](https://github.com/OpenBMB/MiniCPM) | OpenBMB · [@OpenBMB](https://github.com/OpenBMB) |
| Qwen4 | Alibaba Qwen · [@QwenLM](https://github.com/QwenLM) |
| Matilda Quokka | Maincode · [@MaincodeHQ](https://github.com/MaincodeHQ) |
| Relic Y2K | General Reasoning · [@GeneralReasoning](https://github.com/GeneralReasoning) |
| Mistral 5 Nano | Mistral AI · [@mistralai](https://github.com/mistralai) and NVIDIA · [@NVIDIA](https://github.com/NVIDIA) |

## Try a checkpoint

Pick one reference. For Muse the full filename avoids selecting the DFlash
draft. For Qwen4 follow the [two-shard instructions](qwen4.md).

```sh
go build -o bin/gopherllm ./cmd/gopherllm
muse=hf:meta-models/Muse-Glimmer-1.5-30B-GGUF:Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf@916bf4e6737f6e99751310a7d4c569f21da516aa
mini=hf:openbmb/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M@b88a7997e986940c7c55bb6f584ff73d2322ae66
quokka=hf:Maincode/Matilda-Quokka-1-40B-GGUF:Q4_K_M@a27738fa65078b80bf9552382112de9618192afa
relic=hf:ngxson/Relic-Y2K-20B-Chat-GGUF:Q4_K_M@9eaee563527f396772bba2c34847c5fe546d2235

bin/gopherllm "$muse" --out-of-core --temp 0 --max-tokens 256 \
  --system-prompt 'Reasoning strength: 8.' \
  --prompt 'Answer in one word. What is the capital of Germany?'
```

### Apple Silicon

Use the Metal build for Muse INT4 Q4_K or MiniCPM5 Q4_K_M when the model
fits in unified memory. To reproduce the F16 cache setting in the
[Metal comparison with llama.cpp](../benchmarks/metal/muse-minicpm5-2026-12-19.md),
run the following after setting the model references above.

```sh
CGO_ENABLED=1 go build -tags metal -o bin/gopherllm ./cmd/gopherllm
GOPHERLLM_KV_F16=1 bin/gopherllm "$mini" --metal --temp 0 --max-tokens 128 \
  --prompt 'How does a solar eclipse happen?'
GOPHERLLM_KV_F16=1 bin/gopherllm "$muse" --metal --temp 0 --max-tokens 128 \
  --system-prompt 'Reasoning strength: 8.' --prompt 'How does a solar eclipse happen?'
```

## Decoder coverage

The five new decoders are experimental and support text only. The CLI
writes the answer to stdout and reasoning to stderr. OpenAI chat streams
use `reasoning_content` and Ollama streams use `thinking`. Muse and
MiniCPM5 use the generic tool fallback. Native tools, vision and draft
decoding are unsupported for these two models.

- [Muse](https://github.com/ggml-org/llama.cpp/blob/master/src/models/muse-glimmer.cpp)
  uses normalized embeddings, local rotary attention, unrotated global
  attention and a sigmoid gate before the output projection. The chat
  parser distinguishes message ends from turn ends.
- [MiniCPM5](https://github.com/ggml-org/llama.cpp/blob/master/src/models/minicpm5-moe.cpp)
  combines gated attention with one dense block and 27 sparse blocks.
  Selection bias affects expert ranking only. The shared expert always runs.
- [Quokka](https://huggingface.co/Maincode/Matilda-Quokka-1-40B-GGUF/blob/main/llama.cpp/0001-quokka-architecture.patch)
  shares the Qwen hybrid decoder. It splits packed recurrent projections
  and applies a learned affine transformation after block 43 (zero-based).
- Relic uses different rotary bases for local and global layers. Both
  `aion` and the [alternate `relic` export](https://huggingface.co/gghfez/Relic-Y2K-20B-Chat-GGUF/tree/main)
  use this schedule. See the [MLX notes](mlx.md) for directory loading.
- [Mistral 5 Nano](nemochonk.md) combines 32 recurrent blocks with eight
  attention blocks. Metal stages the ten selected experts per routed layer
  while the main path computes attention and the shared feed-forward network.

## Verification

On a 32 GiB M2 Max with an F16 KV cache, Muse reached **16.39 tokens/s**
in the [paired Q4_K test](../benchmarks/metal/muse-minicpm5-2026-12-19.md#paired-muse-projections).
This was up from 15.16 with the previous decoder on the same input
(64 prompt tokens and 32 decode steps).

The earlier comparison with llama.cpp measured 15.15 vs 16.80 tokens/s
for Muse and 96.23 vs 99.35 for MiniCPM5. Both models matched all 33
greedy predictions, including the last prompt position, and all 65 in
the 512-token prompt test.

GopherLLM's Metal allocations after the shorter run were about 14.0 GiB
for Muse and 8.4 GiB for MiniCPM5. These allocations can overlap process
RSS. See the [full measurements](../benchmarks/metal/muse-minicpm5-2026-12-19.md)
for prefill speed, memory accounting and reproduction commands.

### CPU checks

The full Muse INT4 Q4_K file matched its published SHA-256
(`ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`).
On an M2 Max, GopherLLM's CPU decoder with both default and FP32 activations
matched llama.cpp on all eight greedy tokens following
`The capital of Germany is` with repeat penalty 1. Both produced
` Berlin. The capital of France is Paris`. This was a short correctness
check. Heavy paging made generation slow on the shared 32 GB test machine.
The CPU example with `--out-of-core` returned `Berlin` in both runs. With
153 prompt and 24 generated tokens, total time was 386 seconds by default
and 415 seconds with `GOPHERLLM_Q8_ACTIVATIONS=0`. These timings reflect
memory pressure during the test. For a smaller working set try MiniCPM5.

The chat suffix test loads each GGUF header and vocabulary. It checks
contractions, repeated spaces and digits against token IDs from
`llama-tokenize`. The Quokka and Relic
references used vocabulary-only exports. The Relic MLX check used the
original metadata, tokenizer and Safetensors headers. Quokka and Relic
have synthetic forward tests only.

To recheck token IDs, set any of the following variables to the corresponding
local GGUF file or its first 32 MiB. The test skips missing variables.

```sh
GOPHERLLM_MUSE_GGUF=/path/to/muse.gguf \
GOPHERLLM_MINICPM5_GGUF=/path/to/minicpm5.gguf \
GOPHERLLM_QUOKKA_GGUF=/path/to/quokka.gguf \
GOPHERLLM_NEMOCHONK_GGUF=/path/to/nano.gguf \
GOPHERLLM_RELIC_GGUF=/path/to/relic.gguf \
go test ./internal/engine -run TestReleasedChatSuffix -count=1 -v
```

For a CPU cross-check, reduced checkpoints kept the original embeddings,
output and first four Muse blocks or first two MiniCPM5 blocks. With
`GOPHERLLM_Q8_ACTIVATIONS=0`, greedy completion of `The capital of Germany is`
matched llama.cpp for eight generated tokens on each. Default ARM64 Q8
activations produced different continuations on these reduced checkpoints.
This tests the graph on real tensors without measuring answer quality.

## Other releases

- [Clef 2](https://huggingface.co/ggml-org/Clef-2-GGUF) and
  [Nemotron Decision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)
  need decision-specific inference and evaluation.
- [MedGemma 2 26B](https://huggingface.co/ggml-org/medgemma-2-26B-A4B-it-GGUF)
  merits separate validation of its specialist use and multimodal inputs.
