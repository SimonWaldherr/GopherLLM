# Import MLX checkpoints

`gopherllm-convert-mlx` imports a local MLX-LM checkpoint into a standard
GGUF file. Both import and inference run with the existing Go toolchain
and GopherLLM. The resulting file works with the CLI, server and Go API.

## Supported checkpoints

- Dense Qwen3 and Llama text decoders with affine 4-bit MLX quantization
  and groups of 32, 64 or 128 weights.
- Ternary Bonsai 2.5 27B's hybrid Qwen text decoder from Prism's schema 2
  MLX export. Keep `hadamard.json` with the checkpoint and tokenizer.
- A single `model.safetensors` or the shards listed in
  `model.safetensors.index.json`. Keep `config.json`, tokenizer files
  and any generation configuration beside the weights.
- Quantized embeddings, tied or separate output weights, and ordinary
  F32, F16 and BF16 tensors. Qwen3 uses its unscaled RoPE configuration.
  Llama supports default, linear and Llama 3 RoPE scaling.

The converter memory-maps the source files and repacks one matrix row at
a time into GGUF `Q4_1`. Every 4-bit code is preserved. Scale and offset
values must be finite and exactly representable in F16. Each MLX group
shares its coefficients across the corresponding 32-weight GGUF blocks.
This can increase file size. Norm vectors are stored as F32, with exact
widening from F16 or BF16.
[MLX affine packing](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html)

The Bonsai importer verifies that each affine group uses `bias = -scale`.
It copies the 2-bit codes into standard `Q2_0` blocks and repeats the FP16
scale for each pair of 64-weight blocks. The GGUF uses the
`prism.hadamard.*` version 1 convention, with signed 32-bit arrays for
the sign widths and values and string arrays for the transformed tensors.
GopherLLM rotates activations in FP32, shares the result across projections
with the same input basis, and applies the inverse to embedding lookups.
The converter puts the DeltaNet output heads in GGUF order while keeping the
input basis of the rotated state output projection. [PrismML export](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit) · [GGUF convention in llama.cpp](https://github.com/ggml-org/llama.cpp/pull/29600)

On Apple Silicon, `-tags metal` and `--metal` enable packed `Q4_1` and
`Q2_0` projections. The GPU reads the mmap-backed weights through shared
memory. Compatible pairs and triples share one input upload and command
buffer in decode and batched prefill. This applies to Bonsai's DeltaNet QKV
and Gate projections, which also share their input Hadamard transform.
Eligible `Q4_1` FFNs also run in a single command buffer.
[MLX unified memory](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html)

For eligible Bonsai FFNs, one Metal command buffer applies the signed
Hadamard transform, computes Gate and Up, applies SwiGLU, rotates the hidden
activation and computes Down. The sign buffers are reused across layers and
only the final activation is copied back to the CPU. This uses the same
principle as MLX's deferred evaluation of dependent operations. The
DeltaNet recurrence, embedding lookup and rotations outside the fused FFN
run on the CPU. The model's vision tower and MTP are outside the current
import scope, as are other MLX quantization modes and arbitrary per-module
overrides. [MLX lazy evaluation](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html)

## Usage

```sh
go run ./cmd/gopherllm-convert-mlx -in /path/to/MLX-checkpoint -out ./model-Q4_1.gguf
go run ./cmd/gopherllm ./model-Q4_1.gguf --prompt 'The capital of France is' --temp 0 --max-tokens 12

go run ./cmd/gopherllm-convert-mlx -in /path/to/Ternary-Bonsai-2.5-27B-mlx-2bit -out ./bonsai-Q2_0.gguf
go run -tags metal ./cmd/gopherllm ./bonsai-Q2_0.gguf --metal --threads 8 \
  --prompt 'What is the capital of France?' --temp 0 --max-tokens 64
```

Use the Hugging Face file selector to get the checkpoint directory or
point `-in` to an existing cached snapshot. The converter reads the local
files and rejects an existing output path. For numerical comparisons with
float activations, run inference with `GOPHERLLM_Q8_ACTIVATIONS=0`.

## Validation

The synthetic tests compare a sharded Qwen3 checkpoint against independently
reconstructed dense weights and exercise generation with tied quantized
embeddings. A Bonsai fixture covers the recurrent and attention layers,
inverse embedding rotation, reference logits and generation after import.
Malformed affine tensors are rejected and incomplete output files are removed.

```sh
go test ./cmd/gopherllm-convert-mlx ./cmd/gopherllm-convert-littlebit ./internal/formats/...
```

Both released 4-bit checkpoints completed an offline forward and decode check.
With FP32 activations, all 16 greedy choices per checkpoint matched the
independently unpacked affine weights. The maximum relative logit L2
error was `4.95e-6` for Qwen3 and `1.98e-6` for Llama.
In a CPU-versus-Metal test with FP32 activations, all 16 choices per model
also matched, with maximum relative L2 errors of `2.62e-6` and `1.51e-6`.

| Released checkpoint | Safetensors bytes | GGUF bytes |
| --- | ---: | ---: |
| [Qwen3-0.6B-4bit](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8) | 335,450,584 | 378,703,456 |
| [Llama-3.2-1B-Instruct-4bit](https://huggingface.co/mlx-community/Llama-3.2-1B-Instruct-4bit/tree/08231374eeacb049a0eade7922910865b8fce912) | 695,283,921 | 780,443,136 |
| [Ternary Bonsai 2.5 27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit/tree/aa432fd0e17612f6684e728d4d3c42b6656bcabb) | 8,595,477,990 | 7,673,194,720 |

For Bonsai, the raw prompt “The capital of France is” produced ` Paris.`.
CPU and Metal matched all eight checked greedy positions, including control
tokens, with a maximum relative logit L2 error of `1.56e-6`. An independent
llama.cpp 1.1.0 (build 12774) run on the same prefixes matched seven IDs
and stopped at the expected end-of-generation position.

### Metal measurements

M2 Max, eight CPU threads, greedy decoding and 64 generated tokens. These
are medians of three interleaved runs of the same GGUF with `--bench-json`.
CPU used the default Q8 activation path. The Metal projections use FP32
activations. The timed Metal run disabled CPU activation quantization for
the remaining CPU projections.

| Checkpoint | Prompt tokens | CPU prefill | Metal prefill | CPU decode | Metal decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 54 | 309.2 | 318.4 | 28.97 | 37.43 |
| Llama 3.2 1B Instruct | 56 | 171.5 | 308.7 | 16.55 | 46.16 |

Rates shown in tokens per second. The prompt was “Write a detailed numbered
list of twenty different ways to use a notebook when learning a new subject.
Give each item a practical example and a short explanation. Begin the list
immediately.”

In an interleaved Metal comparison on Qwen3-0.6B, grouping compatible
decode projections raised the median from 25.90 to 37.43 tokens/s.

Bonsai used a separate fixed-token run on the same M2 Max with eight CPU
threads and FP32 activations. Each of three interleaved CPU/Metal pairs
processed the five-token raw prompt and seven subsequent decode steps.
The median prefill rate was 2.24 tokens/s on CPU and 2.92 on Metal. The
median decode rate was 0.83 tokens/s on CPU and 4.10 on Metal. The timed
decode materialized logits at every step for comparison.

### Metal command-buffer batching

The following A/B comparison measures the packed Metal path before and after
grouping prefill projections and fusing Bonsai's Hadamard FFN and DeltaNet input
projections. Both builds used an M2 Max, eight CPU threads, greedy decoding,
`GOPHERLLM_Q8_ACTIVATIONS=0`, and `--bench-json --bench-runs 1 --max-tokens 24`.
Each value is the median of three interleaved runs. Rates are tokens/s.

| Checkpoint | Prompt tokens | Prefill before | Prefill after | Decode before | Decode after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ternary Bonsai 2.5 27B | 51 | 6.70 | 8.26 | 4.52 | 5.98 |
| Qwen3-0.6B | 47 | 579.4 | 670.0 | 49.76 | 47.84 |

The prompt was “Write a small Go program that reads a text file and counts
the occurrences of each word. Explain how to run it and give an example.”
Qwen3 gained prefill throughput. Its decode samples overlapped at 47–50
tokens/s. In a separate greedy comparison, both builds chose the same 16
tokens on each model. Bonsai's maximum relative logit L2 difference was
`9.68e-7`; Qwen3's logits were bit-identical.
