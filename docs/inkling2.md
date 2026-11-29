# Inkling 2 Mini

GopherLLM runs the fixed-loop Inkling 2 Mini text model with a native Go CPU
decoder. The published IQ4_NL GGUF is 17.63 GB (16.42 GiB). The decoder reads
the quantized expert banks directly from mmap. Once the model is cached,
inference runs offline. Thinking Machines releases the model weights under
Apache 2.0.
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

The first backend is CPU text inference for fixed-pass GGUFs, including
IQ4_NL and Q8_0 weight layouts. Metal, the vision projector, NVFP4/MLX,
variable loops, and DSpark decoding are unsupported. Prompt prefill is
sequential and prefix reuse is disabled for this model.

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
