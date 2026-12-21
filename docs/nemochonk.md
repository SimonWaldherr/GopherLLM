# Mistral 5 Nano Preview on Apple Silicon

Mistral AI ([@mistralai](https://github.com/mistralai)) and NVIDIA
([@NVIDIA](https://github.com/NVIDIA)) jointly pretrained
[Mistral 5 Nano](https://docs.mistral.ai/models/mistral-5-nano).
Mistral AI handled post-training and published the
[original weights](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).

The experimental `nemochonk` decoder targets the 40-block Nano 95B-A7B
text model. Me-Daniel’s [DMix-IQ2_XXS conversion](https://huggingface.co/Me-Daniel/NemoChonk-Nano-95B-A7B-Preview-GGUF/blob/3e24e1f423bbc5e2b4f043b7f702f5834f3ddfb7/NemoChonk-Nano-95B-A7B-Preview-26.8G-DMix-IQ2_XXS.gguf)
is 26,760,020,512 bytes (24.92 GiB). Its SHA-256 is
`958b3828598e669e1380265e88e91666b82a89e4a5c3e510b7615cdd7506282d`.

## Run locally

Use an existing GGUF path to avoid downloading another copy.

```sh
go build -tags metal -o bin/gopherllm ./cmd/gopherllm
nano="$HOME/.cache/lm-studio/models/Me-Daniel/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-26.8G-DMix-IQ2_XXS.gguf"
GOPHERLLM_KV_F16=1 bin/gopherllm "$nano" --metal --threads 8 --temp 0 \
  --max-tokens 128 --prompt 'What is the capital of Germany?'
```

For a new download, replace the path with
`hf:Me-Daniel/NemoChonk-Nano-95B-A7B-Preview-GGUF:NemoChonk-Nano-95B-A7B-Preview-26.8G-DMix-IQ2_XXS.gguf@3e24e1f423bbc5e2b4f043b7f702f5834f3ddfb7`.
For CPU inference, omit the build tag and replace `--metal` with
`--out-of-core`. Keep the CLI default `--prefault core` on memory-constrained
machines. The model file shares unified memory with macOS and other apps.
Reading previously unused experts from SSD can dominate latency.

## Execution

Nano has 32 recurrent blocks, eight multi-query attention blocks and
three residual streams. Text chat uses Tekken v15 with high reasoning
effort. Vision, Flash and draft layers are outside this decoder's scope.

* Metal processes fresh prompts in chunks of up to 64 tokens. Each of the
  28 routed layers selects ten of 512 experts per token. Tokens in a chunk
  share copies of the selected weights and keep their own mixing weights.
  Two staging buffers alternate in groups of up to 32 distinct experts.
* Recurrent blocks can submit the projections, convolution, state updates
  and feed-forward network together. Go and Metal share the state. Each
  layer writes its update to a spare slot and swaps slots only after the
  GPU succeeds. If a batch fails, the decoder clears the recurrent state
  and replays the prompt one token at a time.
* Attention updates the K/V cache in token order. Beyond 2,048 positions
  a learned index selects 2,048 positions per layer. At 4,096 positions,
  F16 K/V uses 32 MiB and FP32 index keys use 16 MiB. These estimates
  exclude recurrent state and scratch buffers. Long-context selection
  has only been checked on synthetic inputs.

Use `GOPHERLLM_PREFILL_CHUNK=16` to reduce prompt scratch space or
`GOPHERLLM_NO_BATCH_PREFILL=1` for token-by-token prefill. Setting
`GOPHERLLM_METAL_FUSED_FFN=0` before loading the model also disables
batched prefill and the combined Q8_0 expert projections.

## Comparison with llama.cpp

These observations are from **one M2 Max with 32 GiB** on 20 December
2026. Other chips, memory capacities and workloads can change both the
rates and the ranking. The tests used the DMix file above, eight threads,
F16 K/V and a 512-token context. Background builds and SSD paging varied.

With 64 fixed prompt tokens and 32 decode steps, combining the recurrent
block and feed-forward network raised median prefill from 81.38 to 87.09
tokens/s (+7%) across six alternating pairs. Decode was essentially
unchanged (16.66 to 16.52 tokens/s). A repeat under heavy paging stopped
after one complete four-run block, in which prefill was slower with fusion.

In a short chat test, both decoders produced the same 46 greedy tokens.
After one warmup, the two-run median decode rate was 19.94 tokens/s
for GopherLLM and 10.53 for [llama.cpp b13556](https://github.com/ggml-org/llama.cpp/releases/tag/b13556).
Peak RSS was 7.27 and 11.05 GiB respectively, while the macOS memory
footprint was higher for GopherLLM (0.48 vs 0.28 GiB). RSS includes
resident mapped weights. Neither metric measures total system memory use.

llama.cpp used Metal with expert weights in CPU memory and extra repacking
disabled. Full GPU offload was untested on this build. With a 2 GiB
expert cache, each engine led on prefill in one of two fixed-input runs
with the launch order reversed.

## Validation

```sh
GOPHERLLM_NEMOCHONK_GGUF="$nano" go test -tags metal ./internal/engine \
  -run 'NemoChonk|IQ1SBlock|ReleasedChatSuffix/nemochonk'
go test ./internal/tokenizer -run Tekken
```

For the fixed-input comparison, use matching headers and libraries from
a llama.cpp build with `nemochonk` support. The [comparison driver](../benchmarks/metal/decoder-comparison.md)
writes to a temporary directory by default.

```sh
python3 benchmarks/metal/compare-decoders.py \
  --llama-prefix "$llama" --ggml-prefix "$ggml" \
  --backend metal --llama-cpu-moe --llama-no-repack --threads 8 \
  --context 512 --kv-format f16 --readout logits \
  --prompt-tokens 64 --decode-tokens 32 --warm-repeats 3 "$nano"
```
