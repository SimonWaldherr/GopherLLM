# Mistral models

## Mistral Small 4 119B

The `mistral4` GGUF architecture uses native CPU text inference, including
its latent attention, routed experts and always-on shared experts. Pass the
first shard as the model path and keep all sibling shards together. Shards
can stay memory-mapped separately. `--out-of-core` also keeps scalar
weights in their on-disk representations and skips eager expert paging.

```sh
gopherllm ./Mistral-Small-4-119B-2603-UD-Q3_K_XL-00001-of-00003.gguf \
  --out-of-core --prompt 'Explain what a tidal range is.' --max-tokens 64
```

Chat uses the model's default reasoning setting when the GGUF declares its
settings block. Metal and image input are unavailable for this architecture.
On a synthetic checkpoint, all eight greedy choices matched llama.cpp.
The maximum absolute difference across 128 logits was 0.0000951. GopherLLM
also read the headers from all three shards of the published UD-Q3_K_XL
conversion. A full 119B inference run remains unvalidated.
[Mistral model card](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603) ·
[GGUF conversion](https://huggingface.co/unsloth/Mistral-Small-4-119B-2603-GGUF/tree/c7c3ae95f6ac5d6ec7bf6efe1678996fafb1d221/UD-Q3_K_XL)

## Shieldstral 1.0

Shieldstral evaluates a document against a yes/no question. The CLI returns
JSON with the yes score and whether it exceeds the selected threshold.
Use a query phrased so that `yes` has the meaning you want the flag to convey.
The default threshold is 0.5. The checkpoint runs locally.

```sh
gopherllm shieldstral --model ./Shieldstral-1.0-3B-Q4_K_M.gguf \
  --instruction 'Answer the question using the document.' \
  --query 'Does the document describe a bicycle?' \
  --document 'A blue bicycle leans against a fence.'
```

Use `--document-file` for text read from a file, or add `--image` and
`--mmproj` for a document containing an image. An `hf:` model selector can
download the text GGUF. The companion projector is selected explicitly.
In Go, load the checkpoint with `gopherllm.Open` and call
`model.ClassifyShieldstral(ctx, gopherllm.ShieldstralRequest{...})`.
[Official model card](https://huggingface.co/mistralai/Shieldstral-1.0-3B)

On Apple Silicon, the Q4_K_M checkpoint and F16 projector agreed with
llama.cpp on two text decisions and one image decision at threshold 0.5.
The Go implementation scores all recognized single-token answer spellings.
The llama.cpp comparison uses the model card's top-20 log-probability method.

Repeated classifications on one open model reuse the tokenizer's answer IDs
and the fixed system prompt's K/V rows when the bounded inference workspace
can retain them. The policy instruction, query, and document are evaluated
with each request.

| Document | GopherLLM yes score | llama.cpp yes score |
|---|---:|---:|
| Bicycle described in text | 0.96965 | 0.96757 |
| Unrelated text | 0.00021 | 0.00017 |
| Teapot shown in an image | 0.99922 | 0.99947 |

## Codestral infill

`fim` fills the gap between a prefix and suffix with a compatible Codestral
GGUF. It prints only the insertion. File arguments preserve leading and
trailing whitespace.

```sh
gopherllm fim --model ./Codestral-22B-Q4_K_M.gguf \
  --prefix-file before.py --suffix-file after.py --max-tokens 64
```

Use `--prefix` and `--suffix` for inline text. Either can be empty when
passed explicitly. The native renderer uses Mistral's suffix-first infill
protocol. The Go entry point is `GenerateFIM` on a `Runner`.
[Mistral tokenizer reference](https://github.com/mistralai/mistral-common/blob/main/src/mistral_common/tokens/tokenizers/instruct.py)

The Codestral 22B tokenizer matched the upstream token sequence for three
infill inputs. Generation was tested with the full Codestral Mamba 7B
Q2_K checkpoint. A four-token function completion matched llama.cpp
byte-for-byte, including whitespace. A separate 12-token sample agreed on
the initial Python expression and diverged in the continuation after it.
[Tested Mamba GGUF](https://huggingface.co/gabriellarson/Mamba-Codestral-7B-v0.1-GGUF/blob/d9d15af/Mamba-Codestral-7B-v0.1-Q2_K.gguf)

## Local performance checks

These are medians from three paired runs on an M2 Max with
`GOMAXPROCS=8`, compared with `b9343fd`. Each pair alternated which build
ran first. The allocation column reports Go heap bytes allocated per
operation. Models were already open when timed.

| Workload | Time before → after | Go allocations before → after |
|---|---:|---:|
| Mistral OCR, 8 MiB upload to a mock transport | 13.30 → 4.44 ms | 67.0 MiB → 71 KiB |
| Shieldstral Q4_K_M, alternating short text documents on CPU with a warmed prefix | 1.53 → 0.69 s | 1.87 MiB → 211 KiB |
| Timestral 5M, 8,192 history steps with covariates on CPU | 185 → 159 ms | 29.0 → 16.0 MiB |
| Clipstral BF16, four 112px frames on Metal | 50.2 → 49.0 ms | 690 → 176 KiB |

Clipstral's image timings and video timings overlapped across builds. The
video allocation reduction was consistent. The OCR run measures local
request preparation and body streaming through a mock transport, with
16 uploads per sample.

On Apple Silicon, the resident Metal decoder also handles Ministral prompt
blocks shorter than 16 tokens, including appends after a prompt cache hit.
Single-token blocks reuse the decode projections and fused SwiGLU while
retaining staged KV publication and cancellation checks. Blocks of 8–16
tokens use a 16-position SIMD matrix tile on supported Metal devices.
For Ministral's 32-query-head and 8-KV-head geometry, Metal overlaps
independent projections as soon as the generation block uses matrix kernels.

On the same M2 Max, the Ministral 3B Q4_K_M decode benchmark with an
8,192-token prefix measured 54.9 → 60.4 tokens/s when using 256-position
attention blocks in place of 32-position blocks. Both variants produced
the same 32-token greedy continuation. The benchmark notes document
prefill, decode and the parity checks on the real checkpoints.
[Ministral Metal performance](../benchmarks/metal/ministral-decode.md)

### Pixtral image encoder

The Apple Silicon CPU path uses Accelerate for eligible FP16 Pixtral
projections. Weights stay in FP16, and the GEMM expands at
most four MiB of weights per tile. The encoder shares its attention
buffers with the patch merger and reuses the ARM64 vector softmax.

The M2 Max encoded fixed, preprocessed patches with the real Ministral 3B
Instruct F16 projector and eight threads. Each build encoded each grid
twice per process, in A/B/B/A process order. Loading and preprocessing
are outside the timing.

| Patch grid | Encoder time before → after | Go allocations before → after |
|---|---:|---:|
| 12×12 | 1.456 → 0.383 s | 1,492 → 200 |
| 16×28 | 4.407 → 0.679 s | 3,913 → 175 |

Median peak process RSS for the combined run rose from 875 to 928 MiB.
At 12×12, the maximum absolute difference in the projected image
embeddings was `4.86e-6` and the lowest cosine similarity was
`0.999999999941`.

#### Direct FP16 projections and tiled attention

The FP16 path expands each weight tile with NEON and writes Accelerate
results into disjoint activation slabs. Caller-owned batches can exceed
the 8 MiB packing limit while expanded weights still fit in 4 MiB.
From 256 patches, the encoder uses the shared tiled Accelerate attention
with up to 4 MiB of temporary scores. The projection reuses the query
buffer after attention completes.

The same M2 Max and Ministral 3B F16 projector encoded fixed preprocessed
patches with eight workers. Each grid used three timed encodes per process
and two processes per build in baseline, candidate, candidate, baseline
order. Weight loading and patch preprocessing were outside the timer.

| Patch grid | Previous FP16 path | Direct projections and tiled attention |
|---|---:|---:|
| 12×12 | 346 ms | 252 ms |
| 16×28 | 655 ms | 439 ms |
| 24×32 | 2.538 s | 0.769 s |

Across the combined workloads, median peak process RSS dropped from
998 to 910 MiB. The small grid's embeddings were bit-identical.
The maximum absolute embedding difference across all grids was
`5.76e-6`.

#### Small grids and full weight tiles

The direct FP16 path now starts at 32 rows, including the projector
after patch merging. Direct projections fill the existing four-MiB
weight tile, reducing dispatches for narrow matrices.

On the M2 Max with the same Ministral 3B F16 projector and eight workers,
the encoder measured the following medians over two processes per build
with three timed encodes per grid. The process order was baseline,
candidate, candidate, baseline. Patch preprocessing was outside the timer.

| Patch grid | Previous | With smaller crossover and full tiles |
|---|---:|---:|
| 6×8 | 494 ms | 157 ms |
| 12×12 | 276 ms | 216 ms |
| 16×28 | 439 ms | 386 ms |
| 24×32 | 755 ms | 686 ms |

At 6×8, allocations rose from 3.2 to 7.8 MiB per encode as the FP16 path
began using its expansion buffer. Median peak process RSS for the combined
run was 905 and 908 MiB respectively. The maximum absolute embedding
difference across the four grids was `1.20e-6`.

The image resize also writes normalized pixels directly into the patch
buffer. Concrete RGBA, NRGBA and YCbCr color reads avoid per-pixel
interface boxing. For a synthetic 1280×900 NRGBA input, the dynamic
preprocessor fell from 44.56 to 19.93 ms and from 32.41 to 9.40 MB
allocated per image. Two samples per build timed six calls each in
baseline, candidate, candidate, baseline order. Patch values matched
bitwise, including inputs with alpha and nonzero image origins.
