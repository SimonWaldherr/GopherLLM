# Run MLX checkpoints

Pass a local checkpoint directory to the CLI or `gopherllm.Open`.
GopherLLM maps the Safetensors shards, repacks the weights into resident
memory, then releases the source mappings. Each model load
pays this cost. No intermediate GGUF file or Python runtime is required.
For out-of-core use or repeated starts, export a GGUF once with
`gopherllm-convert-mlx`.

```sh
go run -tags metal ./cmd/gopherllm /path/to/MLX-checkpoint --metal --threads 8 \
  --prompt 'What is the capital of France?' --temp 0 --max-tokens 32
```

## Supported checkpoints

These dense text decoders support affine 4-bit and 8-bit quantization
with a uniform group size of 32, 64 or 128.

- Llama, Qwen2.5 (`qwen2`) and Qwen3, including DeepSeek-R1-Distill
  checkpoints based on these architectures. Qwen2 uses separate Q/K/V
  biases. Qwen3 uses Q/K normalization.
- [Relic Y2K 20B Chat](https://huggingface.co/mlx-community/Relic-Y2K-20B-Chat-4bit)
  declares `qwen3` with `Y2kSwaForCausalLM`. The experimental importer
  preserves the per-layer attention schedule and both rotary frequency
  bases under `aion`. The 4-bit checkpoint has 11.45 GB of source weights
  and needs about 12.72 GB for repacked weights before the K/V cache.
- Dense [Qwen3.5](https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit/blob/main/config.json)
  and [Qwen3.6](https://huggingface.co/mlx-community/Qwen3.6-27B-4bit/blob/main/config.json)
  with gated attention and DeltaNet. Both can declare `qwen3_5`.
  The experimental text path accepts MLX convolution layout and
  group-major value heads. It skips the vision tower and MTP weights.
  MoE variants are unsupported.
- Full-attention Mistral. Tested Mistral
  layouts include Mistral 7B Instruct v0.3 and Devstral Small 2 24B.
  For Devstral, the importer reads the nested `ministral3` text config,
  Tekken vocabulary and YaRN parameters. The GGUF omits the vision tower
  and image projector.

Prism's schema 2 MLX export of Ternary Bonsai 2.5 27B uses a separate
2-bit format. Keep `hadamard.json` with the checkpoint and tokenizer.

## Files and weight layouts

- A single `model.safetensors` or the shards listed in
  `model.safetensors.index.json`. Keep `config.json`, tokenizer files
  and any generation configuration beside the weights.
- Quantized embeddings, tied or separate output weights, and ordinary
  F32, F16 and BF16 tensors. Qwen3 uses its unscaled RoPE configuration.
  Llama supports default, linear and Llama 3 RoPE scaling.

The 4-bit path repacks one matrix row at a time into `Q4_1`. Every 4-bit code is preserved. Scale and offset
values must be finite and exactly representable in F16. In groups
with all codes zero, only the offset affects the decoded weights. The
loader replaces tiny BF16 placeholder scales below the normal F16 range
with zero in those groups. This uses one scratch row for scales. Each MLX
group shares its coefficients across the corresponding 32-weight GGUF blocks.
This can increase file size. Norm vectors are stored as F32, with exact
widening from F16 or BF16.
[MLX affine packing](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html)

The direct 8-bit path keeps unsigned codes packed. Each block contains 32
codes and an F32 scale and bias. GGUF export expands these matrices to F32
because symmetric `Q8_0` would lose the independent offset. Plan for four
bytes per exported weight.

The Bonsai importer verifies that each affine group uses `bias = -scale`.
It copies the 2-bit codes into standard `Q2_0` blocks and repeats the FP16
scale for each pair of 64-weight blocks. The GGUF uses the
`prism.hadamard.*` version 1 convention, with signed 32-bit arrays for
the sign widths and values and string arrays for the transformed tensors.
GopherLLM rotates activations in FP32, shares the result across projections
with the same input basis, and applies the inverse to embedding lookups.
The converter puts the DeltaNet output heads in GGUF order while keeping the
input basis of the rotated state output projection. [PrismML export](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit) · [GGUF convention in llama.cpp](https://github.com/ggml-org/llama.cpp/pull/29600)

On Apple Silicon, `-tags metal` and `--metal` enable packed `Q4_1`, affine 8-bit
and `Q2_0` projections. The GPU reads the mmap-backed weights through shared
memory. Compatible pairs and triples share one input upload and command
buffer in decode and batched prefill. This applies to Bonsai's DeltaNet QKV
and Gate projections, which also share their input Hadamard transform.
Eligible `Q4_1` and affine 8-bit FFNs also run in a single command buffer.
For compatible `Q4_1` Llama, Qwen3, Mistral and Devstral decoders with
128-wide heads, the entire transformer step can stay on Metal, including
attention and greedy vocabulary selection.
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

## Optional GGUF export

```sh
go run ./cmd/gopherllm-convert-mlx -in /path/to/MLX-checkpoint -out ./model-Q4_1.gguf
go run -tags metal ./cmd/gopherllm ./model-Q4_1.gguf --metal --threads 8 \
  --prompt 'What is the capital of France?' --temp 0 --max-tokens 12

go run ./cmd/gopherllm-convert-mlx -in /path/to/Ternary-Bonsai-2.5-27B-mlx-2bit -out ./bonsai-Q2_0.gguf
go run -tags metal ./cmd/gopherllm ./bonsai-Q2_0.gguf --metal --threads 8 \
  --prompt 'What is the capital of France?' --temp 0 --max-tokens 64
```

For CPU inference, omit `-tags metal` and `--metal`.
Use the Hugging Face file selector to get the checkpoint directory or
point `-in` to an existing cached snapshot. The converter reads the local
files and rejects an existing output path. For numerical comparisons with
float activations, run inference with `GOPHERLLM_Q8_ACTIVATIONS=0`.

## Validation

Synthetic tests compare sharded Qwen2 and Qwen3 checkpoints against
independently reconstructed dense weights. Hybrid fixtures exercise
tied and separate output weights and DeltaNet head ordering. A Bonsai fixture covers the recurrent and attention layers,
inverse embedding rotation, reference logits and generation after import.
Malformed affine tensors are rejected and incomplete output files are removed.

```sh
go test ./internal/mlximport ./cmd/gopherllm-convert-littlebit ./internal/formats/...
```

The Qwen3 and Llama 4-bit checkpoints below completed an offline forward and decode check.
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

### Direct Qwen3 decode on Metal

For Qwen3-0.6B, the Q4_1 kernel computes two rows per SIMD group on
the layer projections and four on the vocabulary projection. Combining
Gate, Up and SiLU saves two dispatches per layer. Submitting the first
three layers early lets the GPU start while the CPU encodes the rest.

For a 1,024-wide residual, each Metal thread keeps four updated values
in registers until RMSNorm finishes. With FP32 K/V and up to 256 visible
positions, the short attention kernels process eight positions at a time
in the original softmax order. The tail uses the same loop as the
generic pipeline. The decoder falls back to the generic kernels when a
specialization is unavailable.

The earlier projection and scheduling changes raised median throughput
from 354.85 to 395.23 tokens/s on an M2 Max with 32 GB. The following
runs on the same Mac compare that compact decoder (`a99096d`) with the
new RMSNorm and attention kernels. Each row gives the median of eight
runs per binary, ordered A, B, B, A. All runs used the same 33-token
prompt. Rates exclude loading and prompt processing.

| Run | Generated tokens | Previous tokens/s | New tokens/s |
| --- | ---: | ---: | ---: |
| Initial comparison | 96 | 382.59 | 403.09 |
| Higher system load | 96 | 167.66 | 173.75 |
| Final build after tests | 96 | 394.03 | **410.22** |
| Longer generation | 256 | 273.70 | 207.97 |
| Longer generation, repeat | 256 | 375.12 | 388.64 |

All greedy outputs matched at each length. The new binary ranged from
95.53 to 378.71 tokens/s in the first 256-token run and from 387.84 to
392.73 in the repeat. To reduce the effect of changing load, a separate
diagnostic interleaved the kernels at each position on independent
caches. Over positions 32–287, two trials measured 390 → 408 and
391 → 409 steps/s. Throughput over longer contexts can differ.

The checkpoint test compares all FP32 logits bit for bit through 256
decode steps and verifies the final K/V state. It crosses the attention
kernel boundaries at 128 and 256 positions.

To compare the original resident schedule with the automatic schedule
in the current binary, run

```sh
model=/path/to/Qwen3-0.6B-4bit
for round in 1 2 3 4; do
  for mode in 0 1 1 0; do
    GOPHERLLM_METAL_DENSE_OVERLAP=0 GOPHERLLM_METAL_DENSE_UNROLL=0 \
      GOPHERLLM_METAL_QWEN3_DECODE=$mode bin/gopherllm-metal "$model" \
      --metal --threads 8 --prompt 'List the integers from 1 to 200 in order.' \
      --temp 0 --max-tokens 96
  done
done

GOPHERLLM_QWEN3_AFFINE_MODEL="$model" go test -tags metal ./internal/engine \
  -run '^TestMetalQwen3AffineCheckpoint$' -count=1 -v
```

### Q4_1 import throughput

The converter spreads eight consecutive MLX codes across a 64-bit word,
then merges the low and high nibbles from columns 16 apart. On an M2 Max
with BF16 coefficients and 64 weights per group, median packing throughput
rose from 1.77–1.81 to 2.80–2.84 GB/s across the four projection widths
in the two Mistral checkpoints. Each row used zero heap allocations.
These rates cover the packing loop and exclude disk I/O. Both full GGUF
exports had the same SHA-256 digest as their respective previous exports.

```sh
go test ./internal/formats/mlx -bench BenchmarkPackQ4_1 -benchmem -benchtime=250ms -count=3
```

### Mistral Q4_1 decode

Each SIMD group loads a pair of activation vectors once and computes four
output rows. The single-row kernel handles unaligned weights and matrices
whose row count is not divisible by four. To force the previous vector
path, set `GOPHERLLM_METAL_DENSE_VECTOR=0`.

Both sides of the comparison used the same GGUF and independent KV caches
on an M2 Max with eight workers and FP32 KV. Order alternated at each
position. Rates are reciprocals of median step times over 24 generated
inputs after six prompt tokens. All 30 greedy choices matched in each pair.
These measurements exclude conversion and native MLX.

| Converted MLX checkpoint | GGUF bytes | One row, steps/s | Four rows, steps/s |
| --- | ---: | ---: | ---: |
| Mistral 7B Instruct v0.3 Q4 MLX CBA | 4,531,674,496 | 53.33 | 65.18 |
| Devstral Small 2 24B Instruct 2512 4-bit | 15,664,785,184 | 12.74 | 15.32 |

### Mistral Q4_1 prefill

Starting at six prompt tokens, the resident decoder uses tiled matrix
products with FP32 accumulation. The 16-token tile shares a block's
scale and offset across both halves of the reduction. Full 64-token
tiles can split long FFN down projections into eight partial sums.
The packed kernel remains available with `GOPHERLLM_METAL_MATRIX=0`.

The same checkpoints ran three timed evaluations per mode and prompt
length after one warm-up per mode. Median times include the vocabulary
projection. The next token matched in all eight comparisons. The largest
relative L2 difference in logits was `1.94e-6`.

| Prompt tokens | Mistral 7B, packed → tiled | Devstral 24B, packed → tiled |
| ---: | ---: | ---: |
| 6 | 85.9 → 70.0 ms | 303.4 → 219.6 ms |
| 16 | 224.3 → 71.4 ms | 766.3 → 223.3 ms |
| 32 | 459.2 → 98.4 ms | 1,521.4 → 307.2 ms |
| 64 | 936.3 → 148.7 ms | 2,898.1 → 463.4 ms |

Run both decode and prefill comparisons on a local import with the
following command.

```sh
GOPHERLLM_MISTRAL_AFFINE_MODEL=./model-Q4_1.gguf \
  GOPHERLLM_KV_F16=0 GOPHERLLM_NO_METAL_WARMUP=1 \
  go test -tags metal ./internal/engine -run '^TestMetalQ4_1MistralCheckpoint$' -count=1 -v
```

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
