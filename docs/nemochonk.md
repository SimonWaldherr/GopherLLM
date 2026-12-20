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

* The three residual streams feed 32 recurrent blocks and eight multi-query
  attention blocks. Storing only the 64 active value rows per recurrent head
  halves the state matrix. Each request starts with cleared recurrent state.
* Attention sees all positions through token 2,048. Beyond that point a
  learned index selects 2,048 positions for each attention layer. Requests
  that fit within the threshold need no index keys. At 4,096 positions
  the eight attention layers use 32 MiB for F16 K/V and 16 MiB for FP32
  index keys. The inspector excludes recurrent state and scratch buffers.
* In each of 28 routed layers the router selects ten of 512 experts. A
  correction bias affects selection only. The router reads the residual
  streams before attention, so expert staging and evaluation can overlap
  with attention and the shared feed-forward network (FFN).
* Metal stages only the selected expert weights. One command buffer covers
  Q8_0 compression, both expert projections, weighted reduction, RMSNorm
  and Q8_0 expansion. The kernels read IQ1_S, IQ2_XXS, IQ2_XS and IQ2_S
  weights directly. The dense Q4_K and shared Q5_K FFNs each run the two
  projections and the soft-capped squared ReLU in a single submission.
* Recurrent blocks submit six input projections together. CPU workers
  apply the causal convolution in place, one group of heads per worker.
  Each head processes its three state updates in order.
* Text chat uses Tekken v15 and the checkpoint's default high reasoning
  effort. Vision, Flash and draft layers are outside this decoder's scope.

Set `GOPHERLLM_METAL_FUSED_FFN=0` before loading Nano to disable FFN
fusion and the combined Q8_0 expert path. This saves about 136 MiB of
Metal allocations on the tested checkpoint. Expert staging can still
overlap with attention.

## Metal throughput

On 20 December 2026 the full checkpoint ran on a 32 GiB M2 Max with eight
threads, F16 K/V, a 512-token context and core-only mmap prefaulting.
`TestDecoderComparison` fed eight prompt tokens followed by twelve fixed
tokens. The table shows median throughput across 12 measured runs per
variant. The range gives the lowest and highest decode rates.

| Variant | Prompt (tok/s) | Decode (tok/s) | Decode range (tok/s) |
| --- | ---: | ---: | ---: |
| A · Original sequential decoder | 7.30 | 6.38 | 3.19–9.82 |
| B · Overlap, parallel convolution and fused dense and shared FFNs | 10.24 | 8.73 | 5.17–13.90 |
| C · B plus the combined Q8_0 expert path (default) | 11.08 | 10.35 | 4.39–15.61 |

A temporary Go build overlay switched between the three paths on the
same loaded weights, resetting the request state each time. Each of two
processes ran `ABCCBA` three times followed by `ABC`. The first run of
each variant in each process served as warmup. The [42 samples](../benchmarks/metal/nemochonk-2026-12-20.csv)
include those six warmups. Every run matched the 13 greedy predictions from
[llama.cpp b13445](https://github.com/ggml-org/llama.cpp/tree/b13445)
on CPU with extra weight repacking disabled.

Separate builds measured 2.45 GiB of Metal allocations before the change
and 2.58 GiB with the new default. The optimized build reached 4.51 GiB
peak RSS in a four-pass test. Metal allocations and RSS may overlap.
Neither measures all memory needed to keep the checkpoint resident.

The fixed history reuses expert pages. Concurrent builds and SSD paging
affected timings. In a separate CLI run with an empty system prompt and
temperature zero, the question “What is the capital of Germany? Answer in
one word.” produced “Berlin”. Time to first token was 10.03 s and decode
throughput was 6.49 tok/s across 46 generated tokens, including reasoning.

## Validation

```sh
GOPHERLLM_NEMOCHONK_GGUF="$nano" go test -tags metal ./internal/engine \
  -run 'NemoChonk|IQ1SBlock|ReleasedChatSuffix/nemochonk'
go test ./internal/tokenizer -run Tekken
```

An earlier CPU and Metal check used separate processes before the
optimizations above. Metal ran first. The repeated rate is the median of
three repetitions after the first pass. System load varied between
processes, so use the interleaved runs above for the speed comparison.

| Backend | First pass (tok/s) | Repeated (tok/s) | Peak RSS (GiB) | Metal allocations (GiB) |
| --- | ---: | ---: | ---: | ---: |
| GopherLLM CPU | 1.41 | 2.28 | 7.23 | — |
| GopherLLM Metal | 0.61 | 4.31 | 4.42 | 2.45 |

All four runs on each backend matched the 13 reference predictions.
Requantizing host activations changed one of the Metal predictions, so
Nano keeps those inputs in FP32. Long-context selection was tested on
synthetic inputs only.

To test the current Metal and CPU paths, use these input IDs in order,
one per line in `nano.ids`. The first token is BOS. The expected
predictions are `3339 1327 1050 8513 1044 22756 13225 1398 134890 17806 1032 8302 3974`.

```sh
printf '%s\n' 1 2599 9056 1398 26048 1460 19639 1046 1700 1032 \
  1049 16557 28299 1327 3824 1398 5267 2117 6495 25166 > nano.ids
for metal in 1 0; do
  GOPHERLLM_COMPARE_MODEL="$nano" GOPHERLLM_COMPARE_IDS="$PWD/nano.ids" \
  GOPHERLLM_COMPARE_METAL="$metal" GOPHERLLM_COMPARE_THREADS=8 \
  GOPHERLLM_COMPARE_PROMPT=8 GOPHERLLM_COMPARE_DECODE=12 \
  GOPHERLLM_COMPARE_CONTEXT=512 GOPHERLLM_COMPARE_RUNS=4 \
  GOPHERLLM_COMPARE_KV_FORMAT=f16 GOPHERLLM_NO_METAL_WARMUP=1 \
    go test -tags metal,benchusage ./internal/engine -run '^TestDecoderComparison$' -v -count=1
done
```
