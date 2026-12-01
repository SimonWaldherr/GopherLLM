# Clipstral embeddings

GopherLLM runs the text, image, and video towers of Mistral Multimodal Embed
in Go. The official checkpoint produces 1,024-dimensional, L2-normalized
vectors in one space. Text pools the first EOS position in a causal encoder.
Images use 2D RoPE, channel-first 2×2 patch merging, and global max pooling.
Video runs the per-frame image tower, then attends jointly over the merged
patches with 3D RoPE before pooling. See the [official model card and reference
implementation](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B).

## Run locally

Download `config.json`, `tokenizer.json`, and `model.safetensors` from the
official checkpoint into one directory. The loader maps the weight file and
borrows the original scalar matrix bytes. Small normalization parameters and
biases are decoded to FP32. Inference uses the Go tokenizer and encoder.
PyTorch and OpenCV are only used by the optional reference fixture generator.

```sh
go run ./cmd/clipstral-embed -model ./clipstral -text "iconic windmill"
go run ./cmd/clipstral-embed -model ./clipstral -image windmill.jpg
go run ./cmd/clipstral-embed -model ./clipstral -frame frame-00.png -frame frame-01.png
```

Images use Clipstral's keep-ratio area resize and RGB normalization. The
longest side defaults to 448 pixels for images and 224 for video. Each side
rounds up to the model's patch merge unit. `-size` overrides the longest side.
Video input consists of decoded frames in presentation order. The caller
controls decoding and sampling. Video preprocessing reuses a single
normalized RGB buffer and shares resize weights across consecutive frames
with the same dimensions. The image and video pixel APIs also accept
normalized planar RGB data for custom preprocessing.

The Go API exposes `OpenClipstral`, `EmbedText`, `EmbedBatch`, `EmbedImage`,
and `EmbedVideoFrames`. Pass the model to `rag.Options.Embedder` for text
retrieval, or to `server.HandlerOptions.RAGEmbedder` with a stable
`RAGEmbedderID` for the server knowledge base. Use different IDs for
different checkpoints or activation precision. The text batch API packs
causal sequences without padding. Each sequence starts its own RoPE
positions, attends within its own prefix, and pools its first EOS token.
Shared matrix projections run in chunks of up to 128 token rows. Longer
inputs use a dedicated pass. The final text block on CPU and Metal
computes only the EOS queries and keeps the full prefix keys and values
for each sequence.
Results preserve the caller's order.

To serve multimodal requests, set `server.HandlerOptions.ClipstralModel` on
the existing HTTP handler. POST `/v1/multimodal/embeddings` takes exactly one
of `text`, `texts`, `image`, or `frames` in JSON. Use `texts` for batches
of up to 128 strings. Images and frames are base64-encoded
PNG or JPEG bytes. Use `size` to override the resize for visual inputs.
The handler returns `{"object":"embedding","embedding":[...]}` for one
input. A text batch returns `{"object":"list","data":[...]}` with one indexed
embedding per input. The app owns the model and closes it after the handler
has stopped.

## Persistent Q8_0 and dynamic INT8

```sh
go run ./cmd/clipstral-embed -model ./clipstral -convert-q8 ./clipstral-q8_0.gguf
go run ./cmd/clipstral-embed -model ./clipstral-q8_0.gguf -text "iconic windmill"
go run ./cmd/clipstral-embed -model ./clipstral-q8_0.gguf -int8-activations -image windmill.jpg
```

The converter streams bounded chunks. It writes one standalone GGUF with
`general.architecture = mistral_contrastive` and
`gopherllm.clipstral.version = 1`. Its
`gopherllm.clipstral.config_json` and `gopherllm.clipstral.tokenizer_json`
string values contain the source JSON. Tensor names match Safetensors and
the dimension list uses GGUF order. Two-dimensional weights with columns
divisible by 32 use standard Q8_0 blocks. Norms, biases, and the rank-four
patch convolution retain their original scalar type. Clipstral GGUF loads
from a single mmap and uses `OpenClipstral` with the GGUF filename.

By default, Q8_0 runs with FP32 activations. `-int8-activations` or
`ClipstralOptions{INT8Activations: true}` selects dynamic INT8 quantization
and INT32 dot products for eligible projections. The activation kernel
operates on 256-element groups. Scales are applied when accumulating into
the FP32 output. Other operations keep their floating-point path. The
implementation reuses the existing ARM64 and AMD64 weight and projection
kernels, and the existing Apple Accelerate path for eligible FP32 activation
batches. When AVX2 or F16C is unavailable on AMD64, the Q8_0 batch uses
portable Go INT8 quantization and INT32 dot products.

The AMD64 AVX2 batch computes two inputs per weight load, retaining the
single-input reduction order. Q/K/V and gate/up projections can share
quantization and worker dispatch. Odd batches use the single-input kernel
for their last row. `GOPHERLLM_Q8_VNNI=1` opts into AVX-VNNI or
AVX-512 VNNI with VL when CPUID and the OS vector-state checks permit it.
AVX2 and portable outputs were checked under Rosetta. Native AMD64
performance and VNNI execution still need verification.

## Apple Metal

On macOS with a unified-memory GPU, build with `-tags metal` and choose
`-metal` on the CLI or `ClipstralOptions{Metal: true}` in Go.

```sh
go run -tags metal ./cmd/clipstral-embed -metal -model ./clipstral -image windmill.jpg
go run -tags metal ./cmd/clipstral-embed -metal -model ./clipstral-q8_0.gguf -frame 00.png -frame 01.png
```

The graph borrows the BF16 or Q8_0 weight ranges from the read-only mmap and
keeps intermediate activations on the GPU. Text, vision and temporal blocks
each run in a single command buffer per batch. The vision tower shares its
projection batch across independent frames. Its attention remains within each
frame until the temporal tower runs. The graph reuses the tiled matrix kernel
and keeps activations in FP32. Weights remain in their on-disk representation.

Each tower retains up to 256 MiB of workspace. Video frames are grouped
within that budget. A single sequence that exceeds the GPU workspace runs
on the CPU. Input preparation, the image stem and patch merge, pooling and the
final projection currently use the CPU. Choose either Metal or CPU dynamic
INT8 for a request.
[Apple guidance on unified-memory storage modes](https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus)

## Reference check

Create a temporary Python environment with `torch`, `torchvision`,
`transformers`, `opencv-python-headless`, and `pillow`. Add the upstream
Python model and processor sources to the local checkpoint. Download
`image_00.jpg`, `image_01.jpg`, and `video_02.mp4` from
[Mistral's example assets](https://github.com/mistralai/mistral-multimodal-embed/tree/main/assets).
Then run

```sh
python scripts/clipstral_reference.py ./clipstral ./media /tmp/clipstral-reference
GOPHERLLM_CLIPSTRAL_MODEL=./clipstral \
GOPHERLLM_CLIPSTRAL_REFERENCE=/tmp/clipstral-reference \
  go test ./internal/engine -run '^TestClipstralReference$' -count=1 -v
```

Set `GOPHERLLM_CLIPSTRAL_MODEL` to the GGUF filename for quantized parity.
Set `GOPHERLLM_CLIPSTRAL_INT8=1` to exercise dynamic INT8. Set
`GOPHERLLM_CLIPSTRAL_METAL=1` and add `-tags metal` to test the GPU graph.
The fixture generator also accepts `--image-size 448 --video-size 224 --frames 16`
for the larger model-card workloads.
The fixture uses the upstream FP32 forward pass over the released BF16
weights. It checks token IDs, embedding cosine and absolute error, and
agreement on the top text match for two real images and one real clip.
This fixture covers small retrieval examples. A broader retrieval corpus
is needed to characterize quantization quality.

## M2 Max measurements

A serial run used Go 1.27.4 with `GOMAXPROCS=8` and the official weights.
For each precision, the parity test ran four times in one process. The table
uses the median of the last three runs. Timings cover one embedding request
including tokenization or resize. The image and video files were decoded
before timing. Peak RSS is the process maximum reported by `/usr/bin/time -l`,
including resident mmap pages and all test iterations.

| Weight and activation format | Checkpoint bytes | Peak RSS (GiB) | Short text | Image 00 (224) | Image 01 (224) | Video (4 frames, 112) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 with FP32 activations | 2,483,290,508 | 2.02 | 56.7 ms | 991 ms | 812 ms | 1,307 ms |
| Q8_0 with FP32 activations | 1,337,049,120 | 1.22 | 148.9 ms | 439 ms | 453 ms | 1,125 ms |
| Q8_0 with dynamic INT8 | 1,337,049,120 | 1.18 | 33.7 ms | 376 ms | 456 ms | 552 ms |

All modes agreed with the PyTorch reference on the top text match in all
three retrieval cases. Across the nine texts, two images, and one video,
the minimum cosine similarity to PyTorch was 1.000000 at the precision
reported by the test for BF16, 0.999807 for Q8_0 with FP32 activations,
and 0.997892 for Q8_0 with dynamic INT8. The BF16 maximum absolute
component error was 1.49e-6.

The short-text Q8_0 weight-only path spent longer on the request than BF16.
The vision timings also varied between repetitions. For example, image 01
with dynamic INT8 ranged from 312 to 591 ms in the three measured rounds.
This comparison covers single-request CPU latency, checkpoint size, and
process RSS. Effective memory bandwidth still needs measurement.

## Metal frame batching

An ABBA comparison alternated two Metal builds on the M2 Max with
`GOMAXPROCS=8`. Each checkpoint used four measured calls per setting after
the first validation run in each process. Inputs were four frames at 112
pixels. The full PyTorch parity and retrieval checks passed in every run.

| Checkpoint | Per-frame vision graph | Shared vision batch |
| --- | ---: | ---: |
| BF16 | 154.2 ms | 127.5 ms |
| Q8_0 | 147.6 ms | 109.8 ms |

Rates in this table are median end-to-end video embedding latencies. The
decoder produced the frame images before timing.

## Tiled attention on Metal

On Apple7 and newer GPU families, bidirectional attention uses SIMD matrix
instructions for supported vision and temporal sequence lengths. Eight
queries share up to 32 keys and values per tile. The kernel applies the
softmax maximum and denominator online and keeps partial scores inside the
threadgroup. Vision and temporal sequences use these tiles from 64 rows
when the sequence length is divisible by eight.
[FlashAttention](https://arxiv.org/abs/2205.14135) ·
[Metal GPU family features](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)

A serial ABBA run on the M2 Max used the official checkpoint with each
weight format and `GOMAXPROCS=8`. Each setting contributed four benchmark
rounds of four timed calls on warm models. The still is 448 pixels on the
longest side. The video uses 16 frames at 224 pixels. Latencies are medians,
and peak RSS is the maximum host process value across its two runs.

| Weights | Image, original → tiled | Video, original → tiled | Peak RSS, original → tiled |
| --- | ---: | ---: | ---: |
| BF16 | 133.0 → 108.1 ms | 537.6 → 491.0 ms | 208.8 → 181.9 MiB |
| Q8_0 | 130.8 → 103.8 ms | 530.4 → 495.3 ms | 210.9 → 210.9 MiB |

The smaller Q8_0 fixture used five timed calls per round. Its 224-pixel
still went from 39.3 to 37.5 ms. Samples overlapped for the four-frame
video at 112 pixels and the nine-text batch, with medians of 57.6 → 56.0 ms
and 24.4 → 24.3 ms respectively.

With Metal validation enabled, both formats matched all three upstream
retrieval decisions. The minimum embedding cosine was 0.99999994 for
BF16 and 0.99981779 for Q8_0. The synthetic CPU comparison exercises
independent frame segments and an eight-row key tail.

## Text attention on Metal

The final text block gathers just the EOS inputs for the query projection.
Attention, the output projection, and the FFN then run on those compact
rows. Keys and values still cover the whole input, and each EOS query uses
its original RoPE position and causal prefix. The graph writes the
results back at the original EOS positions.

Single sequences of at least 128 tokens can also use SIMD matrix
attention in the earlier text blocks on Apple7 and newer GPU families.
The kernel skips key tiles past the query tile and masks future keys
within that tile. A per-query kernel handles the final incomplete group
of eight. Packed sequences keep their existing attention dispatch.

Serial ABBA comparisons on the M2 Max used the official model with BF16
or Q8_0 weights and FP32 activations. Each setting was measured in four
rounds after a warm-up. For EOS compaction each round timed eight calls.
The longer text batch used three captions of 33, 41 and 49 tokens.

| Input | BF16, full → compact | Q8_0, full → compact |
| --- | ---: | ---: |
| One short text | 11.40 → 11.00 ms | 17.55 → 15.76 ms |
| Nine short texts | 23.43 → 23.18 ms | 25.32 → 24.28 ms |
| Three longer texts | 29.47 → 27.95 ms | 30.03 → 29.08 ms |

The separate causal tiling comparison used EOS compaction in both
builds and timed four calls per round. Inputs repeated the sentence
`The market opens before sunrise.` 43 or 151 times, with spaces between
sentences. The table reports median latency per embedding.

| Input tokens | BF16, per-query → tiled | Q8_0, per-query → tiled |
| --- | ---: | ---: |
| 303 | 61.22 → 58.85 ms | 62.61 → 59.10 ms |
| 1,059 | 230.88 → 190.84 ms | 233.14 → 194.31 ms |

A separate run near the cutoff gave 31.37 → 30.88 ms for BF16 and
32.49 → 32.04 ms for Q8_0. The sample ranges overlapped on the
224-pixel image and four-frame video controls.

On the 1,059-token input, cosine similarity to the upstream PyTorch
embedding was 1.00000000 for BF16 at the reported precision and
0.99994612 for Q8_0. Both formats agreed on the three retrieval
decisions. The synthetic Metal test covers the mixed-length packed
position map and the partial causal tile, and checks that only EOS
rows are copied back.

## Local comparison with Nomic and Granite

These are median warm request latencies on the M2 Max with eight CPU
threads. Two serial runs in reverse model order contributed five calls
per model, backend, and workload. The short input was the English backup
query from the [multilingual retrieval fixture](../coreml/retrieval_darwin_test.go).
The longer input repeated `The market opens before sunrise.` 32 times.
The batch used the fixture's eight queries. Nomic used its
`search_query:` and `search_document:` prefixes.

| Model and backend | Short query | Longer text | Eight queries |
| --- | ---: | ---: | ---: |
| Clipstral BF16, Metal | 20.1 ms | 48.1 ms | 28.5 ms |
| Clipstral Q8_0, Metal | 23.1 ms | 48.2 ms | 28.9 ms |
| Clipstral Q8_0, CPU dynamic INT8 | 29.8 ms | 468.7 ms | 216.9 ms |
| Nomic Embed Text v1.5 Q4_K_M, CPU | 20.4 ms | 117.8 ms | 216.3 ms |
| Nomic Embed Text v1.5 Q4_K_M, Metal enabled | 22.0 ms | 136.4 ms | 238.3 ms |
| Granite Embedding 278M Multilingual Q4_K_M, CPU | 26.4 ms | 150.1 ms | 255.4 ms |
| Granite Embedding 278M Multilingual Q4_K_M, Metal enabled | 23.2 ms | 160.6 ms | 234.1 ms |

The longer input occupied 226 tokens in Clipstral, 198 in Nomic, and
257 in Granite. Clipstral packs multiple texts into shared GPU
projections. The BERT runner executes each item in sequence under a
shared model lease. Granite's separate Core ML export uses a different
execution path and was measured in a [separate comparison](../benchmarks/coreml/README.md#m2-max-results-2026-10-24).

Against manually assigned relevance labels for the fixture's 12
documents, Granite placed the expected document first for eight of
eight queries, Clipstral for seven, and Nomic for six. The missed
documents also fell outside the top three. The scores describe this
small fixture and the tested checkpoints.

## Warm throughput on the M2 Max

The larger fixture uses 448-pixel stills and 16 video frames at 224 pixels.
The benchmark warms each shape on a loaded model and times repeated
embedding requests. Media decoding happens before timing. The runs are
sequential and use `GOMAXPROCS=8`.

```sh
GOMAXPROCS=8 GOPHERLLM_CLIPSTRAL_METAL=1 \
GOPHERLLM_CLIPSTRAL_MODEL=./clipstral \
GOPHERLLM_CLIPSTRAL_REFERENCE=/tmp/clipstral-reference-large \
  go test -tags metal ./internal/engine -run '^$' \
    -bench '^BenchmarkClipstralCheckpoint$' -benchtime=2x -count=3
```

On BF16 Metal, replacing interface pixel reads with concrete RGBA, NRGBA,
YCbCr and Gray accessors reduced the per-image allocation count from
1,695,761 to 12 and per-video allocations from 23,363,701 to 122.
The video median fell from 701 to 528 ms. The RGB unit test checks identical
channel values, including alpha and subsampled JPEG color. With the larger
fixture, BF16 Metal's maximum embedding component error was 1.49e-6.

| Backend and precision | Short text | Nine texts before packing | Image at 448 px | Video, 16 frames at 224 px | Peak process RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Metal BF16 weights, FP32 activations | 11.3 ms | 76.5 embeddings/s | 132 ms | 528 ms | 173 MiB |
| Metal Q8_0 weights, FP32 activations | 16.8 ms | 60.8 embeddings/s | 132 ms | 552 ms | 200 MiB |
| CPU Q8_0 weights, dynamic INT8 | 18.9 ms | 38.9 embeddings/s | 1,602 ms | 6,331 ms | 1,235 MiB |

Each value uses the median of three benchmark rounds with two timed
requests per round, except Peak RSS, which reports the maximum process RSS
over the benchmark. One video produces one embedding. RSS includes
resident host pages. Device allocations have separate accounting on unified memory.
The larger BF16 and Q8_0 runs passed Metal API validation and agreed with
the upstream reference on all three retrieval decisions. Q8_0 Metal's
lowest embedding cosine similarity across the fixture was 0.999818.

## Packed text batches

Packed text batches share the projections without padding. Each token keeps
its sequence boundary through RoPE and causal attention. The Metal graph
copies back each EOS row for projection and normalization. This follows the
sequence-boundary convention used by [FlashAttention's variable-length interface](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_interface.py).

A serial ABBA run with `GOMAXPROCS=8` compared independent and packed
execution on the M2 Max. Each setting contributed four benchmark rounds
of five timed batch calls on warm models. The short batch used the nine
reference texts. The longer batch used three captions of 33, 41 and 49
tokens. Rates are median embeddings per second.

| Backend | Nine reference texts, independent → packed | Three longer texts, independent → packed |
| --- | ---: | ---: |
| Metal BF16 weights | 75.8 → 379.9 | 56.7 → 102.4 |
| Metal Q8_0 weights | 60.7 → 370.8 | 57.7 → 99.7 |
| CPU Q8_0 with dynamic INT8 | 33.5 → 52.1 | 9.84 → 10.18 |

Short Metal batches benefited most. On the longer CPU batch the sample
ranges overlapped. The reference test compares packed output to individual
embeddings across chunk boundaries, including mixed lengths, empty text,
a literal EOS, and a sequence exceeding the chunk size. The synthetic
Metal test uses three different sequence lengths and verifies the EOS
rows and the untouched host rows. The HTTP test checks batch ordering
and compares its first vector to a single-input request.

## Shared CPU INT8 projections and EOS pooling

The ARM64 Q8_0 path shares activation quantization, packing and worker
dispatch across Q/K/V and SwiGLU gate/up projections. The encoder selects
this path from its own INT8 setting and handles batches of four rows or
more. Decoder prefill keeps its existing 32-row threshold. The packed
EOS optimization skips unused query, attention-output and FFN rows in
the final CPU text block. Each EOS query retains its own RoPE position
and complete causal prefix.

Two serial ABBA runs on the M2 Max used the official Q8_0 checkpoint,
dynamic INT8, `CGO_ENABLED=0` and `GOMAXPROCS=8`. Each setting contributed
four benchmark rounds with five timed calls per round for shared
projections, and six for EOS pruning. The rates below are median request
latencies in milliseconds.

| Input | Separate → shared projections | Shared projections → EOS pruning |
| --- | ---: | ---: |
| Single short text | 20.1 → 17.4 | — |
| Nine short texts | 167.4 → 178.4 | 182.4 → 149.6 |
| Three texts of 33, 41 and 49 tokens | 314.7 → 289.7 | 315.0 → 265.2 |
| Image at 224 px | 352.7 → 359.1 | — |
| Video, 4 frames at 112 px | 469.5 → 437.8 | — |

The columns are independent runs. Shared-projection samples overlapped
for both batches and both visual workloads. EOS pruning improved all
short-batch samples, while the longer batch ranges overlapped. Host peak
RSS for the EOS runs was about 686–687 MiB in both settings. A separate
profile of the longer batch attributed 49% of sampled CPU time to the
packed SDOT row kernel. The Go worker's condition wait and signal
functions accounted for a further 44% of the samples.

The ARM64 kernel regression compares shared and separate output bit for
bit with the global INT8 setting disabled for the explicit encoder call.
The standalone CPU EOS test compares mixed-length packed sequences with
independent forward passes. The real Q8_0 checkpoint passed the upstream
embedding and retrieval checks with both changes.

## Eight-input SDOT kernel

The ARM64 Q8_0 kernel reuses each 32-weight block and its FP16 scale
across two four-input activation panels. INT32 dot products and the FP32
scale accumulation order are identical to the four-input kernel. Batches
use eight-input tiles followed by the existing four-input and scalar
tails. I8MM continues to use its own activation layout.

On the M2 Max, the one-row benchmark computed eight outputs per
iteration. Values are medians of three 500 ms rounds. Both kernels
reported zero allocations per operation.

| Columns | Two four-input calls | Eight-input call |
| --- | ---: | ---: |
| 1,024 | 207.5 ns | 186.9 ns |
| 1,792 | 357.2 ns | 325.1 ns |
| 4,864 | 969.3 ns | 882.6 ns |

With one work range per worker, the serial ABBA model runs used eight
CPU threads and dynamic INT8. Each Clipstral setting contributed four
rounds of four warm calls. The Qwen3 4B distilled Q8_0 prefill used 128
input IDs and four rounds of three warm calls per kernel.

| Workload | Four-input kernel | Eight-input kernel |
| --- | ---: | ---: |
| Clipstral, nine short texts | 161.5 ms | 150.8 ms |
| Clipstral, three longer texts | 262.8 ms | 260.5 ms |
| Clipstral, image at 224 px | 344.0 ms | 328.5 ms |
| Clipstral, four video frames at 112 px | 443.0 ms | 415.8 ms |
| Qwen3 4B, 128-token prefill | 70.9 tokens/s | 76.1 tokens/s |

The Clipstral batch and visual samples overlapped. Peak host RSS
remained about 1,151 MiB in the short fixture. The real Clipstral
checkpoint matched all three reference retrieval decisions.

A synthetic projection of 32 input rows through a 59.5 MiB matrix
measured 8.93 → 9.11 GB/s in effective weight throughput. This counts
the bytes of one logical matrix traversal divided by the full projection
time, including activation quantization and output stores. The four
samples per kernel overlapped and both paths reported zero allocations
per operation. Physical DRAM traffic still needs hardware counters.

```sh
GOMAXPROCS=8 go test ./internal/engine -run '^$' \
  -bench '^BenchmarkQ8_0Packed(8Row|WeightThroughput)$' -benchtime=500ms -count=3
```

## Scheduling packed Q8_0 across CPU cores

On detected asymmetric Apple Silicon CPUs, packed Q8_0 projections use
the existing dynamic worker scheduler when it is enabled. Large matrices
provide up to eight row ranges per worker. The number of worker wakeups
per projection stays the same. The scheduler uses one range per worker
when the matrix has fewer than 128 output rows per worker.

Before enabling eight-input SDOT, a serial palindromic run compared
one, two, four and eight ranges per worker on the M2 Max. Each setting
contributed four rounds of five warm calls, with eight CPU threads.
Values are median request latencies in milliseconds.

| Clipstral input | One | Two | Four | Eight |
| --- | ---: | ---: | ---: | ---: |
| Single short text | 19.0 | 17.5 | 15.3 | 15.6 |
| Nine short texts | 171.6 | 164.2 | 159.9 | 153.3 |
| Three longer texts | 285.1 | 255.4 | 249.4 | 263.2 |
| Image at 224 px | 305.9 | 324.6 | 328.8 | 310.2 |
| Video, 4 frames at 112 px | 458.7 | 433.3 | 398.9 | 411.2 |

A separate serial ABBA run with eight-input SDOT enabled measured
307.8 → 230.4 ms for the three longer Clipstral texts with one versus
eight ranges per worker. Qwen3 4B Q8_0 measured 75.2 → 75.3 tokens/s
for 32-token prefill. Both sample ranges overlapped. The existing
eight-range scheduler is shared with the other CPU kernels. A comparison
of the final build and the original kernel selected the same Qwen tokens
after a fixed 128-token prefill and eight forced decode steps.

## ARM64 I8MM experiment

Set `GOPHERLLM_Q8_I8MM=1` to try the I8MM kernel on supported macOS or
Linux ARM64 CPUs. It prepackages four activation rows once per batch
and computes two output rows at a time with SMMLA and INT32 block sums.
The startup check and range tests compare outputs bit for bit with the
SDOT path. SDOT remains the default.

On the M2 Max, a serial ABBA run with `GOMAXPROCS=8` used the official
Q8_0 checkpoint and CPU dynamic INT8. Each setting contributed four
benchmark rounds of five timed calls on warm models. Median batch
latency for nine short inputs was 198.6 ms with SDOT and 211.7 ms with
I8MM. For three inputs of 33, 41 and 49 tokens, the medians were 284.5
and 365.7 ms. The short-batch samples overlapped.

## Metal dynamic INT8 experiments

Two prototypes quantized activations on the GPU in groups of 32 and
shared the quantized input across parallel projections. The first used
signed INT32 dot products. The second computed the same integer block
products with FP16 operands and FP32 accumulation on Metal's tiled
matrix units. Each sum fits in the exact integer range of FP32.

A serial interleaved comparison on the M2 Max used the same Q8_0
checkpoint and reference inputs. These are warm request latencies in
milliseconds.

| Metal kernel | Short text | Nine texts | Image (224 px) | Video (4 frames, 112 px) |
| --- | ---: | ---: | ---: | ---: |
| FP32 activations | 16.4 | 24.0 | 38.8 | 57–58 |
| Dynamic INT8, INT32 dot products | 16.7 | 186.5 | 321.1 | 405.1 |
| Dynamic INT8, tiled matrix units | 16.7 | 31.5 | 49.6 | 66.9 |

Both experiments reproduced the three reference retrieval decisions.
The tiled prototype failed the strict single-versus-batch parity check.
Its lowest single-versus-batch cosine was 0.999318 and maximum absolute
component delta was 0.01368. Both prototypes were removed. The Metal
graph uses the FP32 activation path.
[Metal Shading Language specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)
