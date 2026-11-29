# Inkling 2 Mini

GopherLLM runs the fixed-loop Inkling 2 Mini text model with a native Go
decoder. The published IQ4_NL GGUF is 17.63 GB (16.42 GiB). Unsloth's
UD-Q3_K_XL is 13.63 GB (12.70 GiB). Both keep their quantized expert banks
in mmap. Once the model is cached, inference runs offline. Thinking
Machines releases the model weights under Apache 2.0.
[Model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) ·
[GGUF weights](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF/blob/0bdc580634ceac4c4d921f452777bf44228de9af/Inkling-2-Mini-IQ4_NL.gguf)

```sh
make build
bin/gopherllm hf:ggml-org/Inkling-2-Mini-GGUF:IQ4_NL@0bdc580634ceac4c4d921f452777bf44228de9af \
  --out-of-core --prompt 'What is the capital of France? Answer in one word.' \
  --max-tokens 64
```

Pass a local `.gguf` path in place of the selector to use a file you already
have. For the web interface, use `--out-of-core --serve 127.0.0.1:8080 --chat`
and open `http://127.0.0.1:8080/chat`. The catalog can also recognize an
already-downloaded GGUF in the local Ollama store. Choose the explicit
`26b-a5b-iq4_NL` tag in Ollama for the same text-model blob. The published
checkpoint exceeds the browser-only loader's addressable memory.
[Ollama GGUF blob](https://ollama.com/library/inkling-2-mini:26b-a5b-iq4_NL/blobs/cbdf3fa9dc50)

For UD-Q3_K_XL, download the `inkling2_loop` file in Unsloth's
`Mainline_Support` directory and rename `.gguf_file` to `.gguf`.
Its expert banks mix NVFP4, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q3_K and IQ4_NL.
The GGUF supplies per-expert multipliers for gate/up and down banks. They
are applied to the corresponding projection before SiTU and the routing
reduction, respectively.
[Unsloth format notes](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/main/Mainline_Support/README.md) ·
[UD-Q3_K_XL GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/07fb508609f0652b3f3b2dca32129fa2b8083260/Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf_file)

On Apple Silicon, build with `make build-metal` and pass `--metal` to
the Metal binary. With supported weights, attention, the KV cache, short
convolutions, loop controls, expert routing and expert projections stay on
the GPU throughout the prompt and decode. GopherLLM submits up to 32
prompt tokens together and submits one Metal command per generated token.
The CPU prepares embeddings, reads the unpadded logits and samples tokens.
Packed weights remain backed by the GGUF mapping.

The resident KV and convolution budget is 768 MiB per request. Larger
requests use the demand-grown CPU cache. If a Metal command fails after
earlier tokens succeeded, the CPU replays those tokens before resuming.
`GOPHERLLM_NO_INKLING_RESIDENT_PREFILL=1` keeps the CPU prompt path and
uploads its cache once for GPU decode. `GOPHERLLM_NO_INKLING_RESIDENT=1`
restores the previous hybrid path. `--out-of-core` selects the CPU path.

```sh
make build-metal
bin/gopherllm-metal --metal --prefault core /path/to/Inkling-2-Mini-UD-Q3_K_XL.gguf \
  --threads 8 --prompt 'What is the capital of France? Answer in one word.' \
  --max-tokens 128
```

## Decoder

The GGUF declares `inkling2_loop`. The model stores 24 physical layers and
applies its middle 12 layers three times per token, for 48 layer visits.
Each visit keeps separate key/value rows and short-convolution history.
Local attention uses a bounded sliding window, and global KV grows as
tokens are processed. Large contexts still require substantial RAM. The
published maximum context of 1,048,576 tokens has not been validated here.
[Architecture overview](https://thinkingmachines.ai/news/inkling-2-mini/) ·
[Transformers reference](https://huggingface.co/docs/transformers/main/model_doc/inkling2_loop)

The renderer uses the released TML chat format and its default reasoning
effort of 0.9. It handles tool declarations and replies. The CLI, OpenAI
streaming, and Ollama streaming separate the model's thinking from its
visible answer. The Go generation result exposes both separately.
[Released chat template](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/chat_template.jinja)

CPU prefill visits each layer for up to 32 prompt tokens at a time. The
expert stage can group routed tokens by expert and applies the FFN
convolution in position order. Metal also batches the FFN controller
across the prompt chunk and can fuse residual updates into the
convolution dispatch. Both backends keep independent attention and
convolution histories for each loop pass. The vision
projector, MLX layout, variable loops, and DSpark decoding remain unsupported.
`GOPHERLLM_NO_BATCH_PREFILL=1` switches to token-by-token prefill. Prefix
reuse is disabled for this model.
[Metal FFN measurements](../benchmarks/metal/optimization-experiments.md#batched-ffn-preparation)

On ARM64 with dot-product instructions, IQ4_NL projections can use int8
activations with one FP32 scale per 32 values. Q8_0 projections
also use that path when their width is a multiple of 32 outside the existing
256-element activation layout. Set
`GOPHERLLM_Q8_ACTIVATIONS=0` to use float activations.

## Local validation

```sh
go test ./internal/engine ./internal/tokenizer ./server -run 'Inkling|IQ4NL'
GOPHERLLM_INKLING_TEST_MODEL=/path/to/Inkling-2-Mini-IQ4_NL.gguf \
  go test ./internal/engine -run '^TestInklingRealGGUF$' -count=1 -v
```

The automated suite covers GGUF geometry and malformed tensors, mmap-backed
loading, IQ4_NL rows, causal convolution, relative attention with query sinks,
and end-to-end generation across repeated loop passes. The synthetic decoder
also matches an independent NumPy reference within `2e-5` on its checked logits.
The checkpoint test checks the released template's prompt IDs and logs greedy
tokens and elapsed time. For a reference comparison, set
`GOPHERLLM_INKLING_TEST_LOGITS` to a file of little-endian float32 logit rows,
one full unpadded vocabulary row per step from the same rendered prompt.

### Published checkpoint

IQ4_NL at revision `0bdc580634ceac4c4d921f452777bf44228de9af` passed native
CPU inference on an Apple M2 Max with eight threads and mmap-backed weights.
The 27-token prefilling took 24.84 s (1.09 tokens/s), and the 11 subsequent
decode steps took 8.65 s (1.27 tokens/s). All 12 greedy token IDs matched
llama.cpp `171527522` with the identical prompt and checkpoint. The mean
absolute logit difference per step was 0.086–0.252. These are measurements
of one short prompt. The Q8_0 release passed metadata and tensor layout
validation.

A separate CLI run with the default system prompt returned `Paris` on
stdout and reported the reasoning on stderr. It processed 36 prompt tokens
in 28.05 s and generated 53 tokens, including reasoning and control tokens,
in 68.91 s (0.77 tokens/s).

Repeating that CLI prompt on the same M2 Max with eight threads produced
53 tokens in both builds. The visible answer and reasoning text matched.

| CPU build | 36-token prefill | Decode time | Decode tokens/s | Total |
| --- | ---: | ---: | ---: | ---: |
| Before IQ4_NL activation quantization and attention fusion | 27.13 s | 51.13 s | 1.04 | 78.27 s |
| With both optimizations | 15.46 s | 22.00 s | 2.41 | 37.46 s |

Each row is one CLI run. The optimized build also matched all 12 greedy
token IDs in the separate llama.cpp comparison.

### CPU and Metal comparison

The short-prompt comparison uses an Apple M2 Max with eight CPU threads,
27 identical TML prompt token IDs and 11 decode steps. Rates exclude model
setup, tokenization, and reference checking. Each backend replays the
prompt three times on its loaded model with the inference state reset.
The reported rate is the median. GopherLLM uses core-only mmap prefaulting
and FP32 KV. llama.cpp build `171527522` uses CPU weight repacking and
FP32 KV in the CPU test, and all supported layers on Metal with FP16 KV
and Flash Attention in the Metal test.

| Checkpoint | Backend | Prefill tokens/s | Decode tokens/s |
| --- | --- | ---: | ---: |
| IQ4_NL | GopherLLM CPU mmap | 8.46 | 6.17 |
| IQ4_NL | GopherLLM previous Metal hybrid | 3.11 | 3.56 |
| IQ4_NL | GopherLLM resident Metal | 23.31 | 20.07 |
| IQ4_NL | llama.cpp CPU with repacking | 13.26 | 4.92 |
| IQ4_NL | llama.cpp Metal | 76.90 | 28.70 |
| UD-Q3_K_XL | GopherLLM CPU mmap | 5.71 | 4.22 |
| UD-Q3_K_XL | GopherLLM previous Metal hybrid | 3.19 | 2.35 |
| UD-Q3_K_XL | GopherLLM resident Metal | 19.76 | 17.25 |
| UD-Q3_K_XL | llama.cpp CPU with repacking | 17.97 | 5.79 |
| UD-Q3_K_XL | llama.cpp Metal | 65.24 | 24.84 |

The resident graph ran all 27 prompt tokens and 11 decode steps on Metal
and matched all 12 greedy token IDs from llama.cpp for both checkpoints.
With Metal warmup disabled, the first prefill took 10.23 s for IQ4_NL
and 11.41 s for UD-Q3_K_XL. The following prefills took 1.13–1.16 s and
1.36–1.37 s respectively. The three decode timings stayed within
0.55 s for IQ4_NL and 0.65 s for UD-Q3_K_XL.

The UD-Q3_K_XL CLI run on CPU also returned `Paris` with the default
system prompt and greedy sampling. It processed 36 prompt tokens in 8.38 s
and generated 79 tokens in 17.21 s (4.59 tokens/s), including thinking
and control tokens.

With the same 36-token CLI prompt and Metal warmup enabled, both models
returned `Paris`. IQ4_NL generated 62 tokens in 5.06 s including prefill,
after 10.42 s of model load and warmup. UD-Q3_K_XL generated 79 tokens in
7.06 s including prefill, after 11.09 s of model load and warmup.

In separate single-token Metal kernel tests, vector loads reduced the
median expert layer time from 0.96 to 0.44 ms for IQ4_NL and from 0.83 to
0.46 ms for NVFP4. These tests used synthetic packed weights at Inkling's
2304 × 1152 expert dimensions with eight active experts.

In a separate single-thread microbenchmark, decoding signs as eight bytes
at once cut the median time for a synthetic 1152 × 2304 expert matvec by
20–26% across IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S. The decoded values match
the GGML codebook fixtures bit for bit.

```sh
GOMAXPROCS=8 GOPHERLLM_INKLING_TEST_MODEL=/path/to/model.gguf \
  GOPHERLLM_INKLING_TEST_REPEAT=3 \
  go test ./internal/engine -run '^TestInklingRealGGUF$' -count=1 -v

GOMAXPROCS=8 GOPHERLLM_INKLING_TEST_MODEL=/path/to/model.gguf \
  GOPHERLLM_INKLING_TEST_REPEAT=3 GOPHERLLM_INKLING_TEST_METAL=1 \
  GOPHERLLM_INKLING_TEST_RESIDENT=1 GOPHERLLM_INKLING_TEST_RESIDENT_PREFILL=1 \
  GOPHERLLM_NO_METAL_WARMUP=1 \
  go test -tags metal ./internal/engine -run '^TestInklingRealGGUF$' -count=1 -v
```

### Metal prefill and decode

Resident prefill runs one layer visit across the prompt chunk and groups
tokens that selected the same expert so they can reuse packed weights.
Each token keeps its own residuals and loop state. Causal attention reads
new K/V rows from the chunk until it is safe to publish them to a wrapped
cache ring.

The graph caps chunks at 32 positions and chooses a smaller power of two
when required by the GPU or by the 16 MiB scratch budget. Set
`GOPHERLLM_PREFILL_CHUNK` to cap the chunk size for a run.

For long histories, attention divides the visible K/V rows among SIMD
groups and merges their softmax partials in threadgroup memory. Decode
can use 16 groups where the GPU supports that threadgroup size. Set
`GOPHERLLM_INKLING_DECODE_ATTN_PARTS=8` to compare with eight groups.

The M2 Max measurements use forced input IDs and compare the resulting
greedy choices against llama.cpp. See the
[decoder comparison](../benchmarks/metal/decoder-comparison.md) for the
harness and full-model results, and the
[Inkling experiments](../benchmarks/metal/optimization-experiments.md#inkling-changes-in-the-runtime)
for the individual changes, including measurements across KV ring wrap.
