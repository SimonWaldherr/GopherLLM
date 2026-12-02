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
go run ./cmd/clipstral-embed -model ./clipstral -image windmill.jpg -image cathedral.jpg
go run ./cmd/clipstral-embed -model ./clipstral -frame frame-00.png -frame frame-01.png
```

Images use Clipstral's keep-ratio area resize and RGB normalization. The
longest side defaults to 448 pixels for images and 224 for video. Each side
rounds up to the model's patch merge unit. `-size` overrides the longest side.
Video input consists of decoded frames in presentation order. The caller
controls decoding and sampling. Video preprocessing reuses a single
normalized RGB buffer and shares resize weights across consecutive frames
with the same dimensions. Single-image, image-batch, and video requests
borrow that buffer and the resize tables with their pooled inference
scratch. The image and video pixel APIs also accept normalized planar RGB
data for custom preprocessing.
One clip can use up to 24,576 merged temporal positions, including
16 square frames at 1,036 pixels (21,904 positions). The per-frame vision
limit is 8,192 patches. Each temporal query attends across all frames.

The Go API exposes `OpenClipstral`, `EmbedText`, `EmbedBatch`, `EmbedImage`,
`EmbedImages`, and `EmbedVideoFrames`. `EmbedImages` returns one vector per
image in input order. On Metal, images with the same resized patch grid
share a bounded vision pass with independent attention and pooling.
Repeated CLI `-image` flags return an `embeddings` array. The single-image
response continues to use `embedding`. Pass the model to
`rag.Options.Embedder` for text retrieval, or to
`server.HandlerOptions.RAGEmbedder` with a stable
`RAGEmbedderID` for the server knowledge base. Use different IDs for
different checkpoints or activation precision. The text batch API packs
causal sequences without padding. Each sequence starts its own RoPE
positions, attends within its own prefix, and pools its first EOS token.
Shared matrix projections run in chunks of up to 128 token rows. Longer
inputs use a dedicated pass. The final text block on CPU and Metal
computes only the EOS queries and keeps the full prefix keys and values
for each sequence.
Results preserve the caller's order.

For multimodal RAG, insert the results of `EmbedImages` or
`EmbedVideoFrames` with `rag.Index.AddVectors`. Each `rag.VectorDoc`
contains a document ID, optional caption and metadata, and the embedding.
Text queries use `Search` with the same Clipstral model as the index's
embedder. Image and video queries use `SearchVector` with the corresponding
Clipstral vector. Both use the index's ordinary kind filters, rank limits
and snapshot storage. Use a matching `EmbedderID` when reloading snapshots.

The standard server can load a local Clipstral checkpoint directory or
GGUF alongside a chat model or on its own:

```sh
gopherllm --serve 127.0.0.1:8080 --clipstral-model ./clipstral
curl -sS http://127.0.0.1:8080/v1/multimodal/embeddings \
  -H 'Content-Type: application/json' -d '{"text":"iconic windmill"}'
```

The JSON config key is `server.clipstral_model`. Add `--metal` on a Metal
build to use the GPU. Applications embedding the server can set
`server.ServeOptions.ClipstralModel` or `server.HandlerOptions.ClipstralModel`
and close the model after the server stops.
Pass a chat model selector explicitly to serve both models.

POST `/v1/multimodal/embeddings` takes exactly one of `text`, `texts`,
`image`, `images`, or `frames` in JSON. Text batches accept up to 128
strings and 256 KiB of text. Images and frames are base64-encoded PNG or
JPEG bytes. Use `size` to override the resize for visual inputs.
Video requests accept up to 16 frames with a decoded source-pixel
budget large enough for sixteen 1,036-pixel squares. The request body
limit for every request is 16 MiB.
The handler returns `{"object":"embedding","embedding":[...]}` for one
input. Use `images` for up to 128 independent images with a combined
budget of 16,777,216 decoded source pixels. Both `texts` and `images` return
`{"object":"list","data":[...]}` with one indexed embedding per input.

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

Text and vision GPU workspace is bounded by 256 MiB per tower.
The large temporal graph uses up to 640 MiB. Long bidirectional graphs
hold the full attention sequence and reuse FFN workspace in blocks of
up to 512 rows. The large CPU temporal path keeps all keys and values
and reuses 128-row buffers for queries and FFN. Video frames are grouped
within the vision budget. A sequence that exceeds the GPU workspace runs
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

## High-resolution video on the M2 Max

The test samples Mistral's demo clip into 16 frames. It center-crops
the source frames to squares before passing them to both processors,
then compares Go's embedding to Mistral's FP32 PyTorch result. Each
unprofiled entry below is one serial Metal request with eight CPU
threads. Model loading and source decoding happen before timing. The
timer includes resize, both towers, pooling and the final projection.
RSS is the maximum host-process reading from `/usr/bin/time -l`.

| Square clip | Temporal positions | Weights | Latency | Peak RSS | Reference cosine |
| --- | ---: | --- | ---: | ---: | ---: |
| 16 × 672 px | 9,216 | BF16 | 9.26 s | 264.2 MiB | 1.000000 |
| 16 × 672 px | 9,216 | Q8_0 | 9.42 s | 290.2 MiB | 0.999835 |
| 16 × 1,036 px | 21,904 | BF16 | 33.58 s | 391.4 MiB | 1.000000 |
| 16 × 1,036 px | 21,904 | Q8_0 | 33.84 s | 415.8 MiB | 0.999826 |

The 1,036-pixel BF16 embedding differed by at most `2.36e-6` per
component. It also passed with Metal API validation enabled. The test
requires both GPU towers to accept the geometry when Metal is selected.

The same 16-frame 672-pixel fixture passed with Q8_0 and dynamic INT8
in a pure-Go ARM64 build (`CGO_ENABLED=0`). That separate CPU run took
182.95 s, peaked at 789.7 MiB RSS, and matched the reference with cosine
0.999070 and a largest component difference of `3.96e-3`.

In a separate instrumented BF16 run at 1,036 pixels, Metal command-buffer
timestamps totalled 30.01 s for the 16 vision passes and 3.71 s for the
temporal pass. The complete request took 36.31 s. The graphs allocated
147.05 MiB of vision scratch and 532.07 MiB of temporal scratch,
with 512 rows per FFN block. Physical DRAM traffic remains unmeasured.

On the M2 Max, bidirectional vision attention at 1,024 channels and
2,304 or more patches per image keeps each query block in registers while
iterating over key tiles. At 5,476 or more patches, the rotary kernel
also groups K/V by attention head so each head can load consecutive
rows with a stride of 128 floats. It reuses the normalized-input and
attention buffers after their previous values are dead. If a specialized
pipeline cannot compile, automatic selection falls back. Set
`GOPHERLLM_METAL_ENCODER_QUERY_REGISTERS=0` to disable the variant or `1`
to request it on a GPU and shape that supports tiled bidirectional attention.
Set `GOPHERLLM_METAL_ENCODER_HEAD_MAJOR=0` to keep the original K/V layout
or `1` to request the head-major layout explicitly.

Each weight format used four serial runs in baseline/variant/variant/baseline
order, each warming the shape before timing three images. Values are the
means of two runs per setting. The two attention kernels used the same
weights and the same host preprocessing implementation.

| Square image | Weights | Baseline | Query registers | Latency reduction |
| --- | --- | ---: | ---: | ---: |
| 672 px | BF16 | 516.8 ms | 493.4 ms | 4.5% |
| 1,036 px | BF16 | 1,878.3 ms | 1,791.2 ms | 4.6% |
| 672 px | Q8_0 | 530.3 ms | 497.3 ms | 6.2% |
| 1,036 px | Q8_0 | 1,898.9 ms | 1,805.6 ms | 4.9% |

After enabling pooled resize scratch, the K/V layout comparison kept
query registers enabled in both settings and used the same serial
four-run protocol. The smaller gains at 672 pixels did not justify
automatic selection for that shape.

| Square image | Weights | Original K/V | K/V grouped by head | Latency reduction |
| --- | --- | ---: | ---: | ---: |
| 672 px | BF16 | 493.8 ms | 486.0 ms | 1.6% |
| 1,036 px | BF16 | 1,783.6 ms | 1,724.7 ms | 3.3% |
| 672 px | Q8_0 | 495.3 ms | 490.3 ms | 1.0% |
| 1,036 px | Q8_0 | 1,805.3 ms | 1,749.4 ms | 3.1% |

Before changing the K/V layout, a 16-frame 1,036-pixel video took 33.01 s
with BF16 weights and query registers forced on for both towers. The
largest component error against PyTorch was `2.36e-6`. In a separate
Q8_0 run, automatic query-register selection took 32.44 s and reached
cosine similarity 0.999826.

After the layout change, the final automatic path passed the same
16-frame test at 33.99 s with BF16 and 31.92 s with Q8_0. Peak host RSS
was 392.4 MiB and 416.0 MiB respectively. The BF16 maximum component
error stayed at `2.36e-6` and the Q8_0 cosine at 0.999826. These were
individual reference runs outside the paired still-image benchmark.

In a separate five-iteration BF16 run with automatic selection and pooled
resize scratch, Go heap allocations fell from about 5.51 MB to 4,459 bytes
per 672-pixel image and from 13.04 MB to 4,590 bytes per 1,036-pixel image.
The scratch pool may retain its buffers between requests. These figures
measure allocation traffic during warm inference.

```sh
python scripts/clipstral_reference.py ./clipstral ./media /tmp/clipstral-square1036 \
  --video-only --square-video --video-size 1036 --frames 16
GOMAXPROCS=8 GOPHERLLM_CLIPSTRAL_METAL=1 GOPHERLLM_CLIPSTRAL_MODEL=./clipstral \
GOPHERLLM_CLIPSTRAL_LARGE_VIDEO_REFERENCE=/tmp/clipstral-square1036 \
  go test -tags metal ./internal/engine -run '^TestClipstralLargeVideoReference$' -count=1 -v
GOMAXPROCS=8 GOPHERLLM_CLIPSTRAL_METAL=1 GOPHERLLM_CLIPSTRAL_MODEL=./clipstral \
GOPHERLLM_CLIPSTRAL_LARGE_VIDEO_REFERENCE=/tmp/clipstral-square1036 \
GOPHERLLM_METAL_ENCODER_QUERY_REGISTERS=1 GOPHERLLM_METAL_ENCODER_HEAD_MAJOR=0 \
  go test -tags metal ./internal/engine \
  -run '^$' -bench '^BenchmarkClipstralLargeCheckpoint$/^image-(672|1036)$' -benchtime=3x
```

## CPU attention for large images and video

On the M2 Max, unmasked attention with 128 channels per head and at least
2,304 key rows runs four queries from the same head together when possible.
The shared NEON dot-product and weighted-value kernels keep the existing
score order, per-query softmax and ordered FP32 value accumulation. Each
worker uses four score rows and a small output tile. K/V remain in their
projection layout. The text encoder retains its causal attention path.

An initial profile of the 16-frame 672-pixel Q8_0 clip attributed 83.9% of
CPU samples to the baseline attention worker and its callees. The following
comparisons ran on the M2 Max with eight CPU threads and `CGO_ENABLED=0`.
Each setting ran twice in baseline/tiled/tiled/baseline order. The table
reports the median of the two warm runs for each setting.

| Workload | Single queries | Four-query tiles |
| --- | ---: | ---: |
| Attention only, 128 queries and 2,304 keys, 8 heads | 19.45 ms | 9.41 ms |
| Attention only, 128 queries and 9,216 keys, 8 heads | 129.93 ms | 68.29 ms |
| Real Clipstral Q8_0 image at 672 px, dynamic INT8 | 9.57 s | 5.93 s |

In two separate profiled reference runs, the real 16-frame 672-pixel
Q8_0 clip took 186.44 s with single queries and 118.11 s with tiled
attention. Both used dynamic INT8. Peak host RSS was 766.9 MiB and
768.7 MiB respectively. Both runs reached cosine similarity 0.99906981
and a largest component error of `3.96e-3` against PyTorch. The grouped
attention unit test gives bitwise agreement across heads, value tiles
and partial query groups.

Set `GOPHERLLM_CLIPSTRAL_CPU_QUERY_TILES=0` for the single-query path.
Set it to `1` for the tiled path on supported ARM64 shapes.

### Paired key rows

The M2 Max uses a second NEON kernel within the four-query tile. It packs
the four 128-channel queries once on the stack, then shares each query
load across two key rows. Vector lanes represent queries. The accumulators
and reduction tree preserve the previous FP32 dot-product order, including
the last key when the row count is odd. The key and value layout is shared
with the projections.

The follow-up M2 Max runs used the same eight-thread, pure-Go CPU settings.
For the image, the table gives the median of two warm runs per setting in
`off/on/on/off` order. The attention-only row uses two serial 500 ms Go
benchmark rounds per setting. The video row gives one profiled reference
run per setting.

| Workload | Previous four-query kernel | Paired key rows |
| --- | ---: | ---: |
| Attention only, 128 queries and 9,216 keys, 8 heads | 68.67 ms | 34.54 ms |
| Real Clipstral Q8_0 image at 672 px, dynamic INT8 | 6.27 s | 4.60 s |
| Real Clipstral Q8_0 video, 16 frames at 672 px, dynamic INT8 | 117.62 s | 89.01 s |

The large video runs both reached cosine similarity 0.99906981 and a largest
component error of `3.96e-3` against PyTorch. Peak host RSS was 782.3 MiB and
769.8 MiB respectively. The attention-only runs reported zero allocations
per operation after warmup. A bulk prototype using four separate query
rows measured 50.08 and 72.40 ms for the 9,216-key workload. The packed
kernel measured 34.65 and 34.44 ms.

On the M2 Max the paired-row kernel is automatic for vision or video
attention with at least 2,304 keys and 128 channels per head. Set
`GOPHERLLM_ARM64_BULK_ATTENTION_SCORES=0` to compare with the previous
four-query kernel. Set it to `1` to try it on other ARM64 hosts while
keeping `GOPHERLLM_CLIPSTRAL_CPU_QUERY_TILES=1`.

The same kernel also serves grouped CPU attention with four queries per
KV head and a complete FP32 key span. On the M2 Max its automatic threshold
is 4,096 keys for 128-channel heads. The attention tests cover packed scores,
strided key rows and partial-cache fallback.

On Ministral 3 3B Instruct Q4_K_M, a fixed 4,096-token prefix and eight
forced decode positions gave bit-identical full logits. The M2 Max used
eight CPU threads. Each position ran both paths twice in alternating
order. Median decode-step time fell from 52.62 ms to 42.88 ms, including
the vocabulary projection. This measurement excludes the shared prefill.

```sh
CGO_ENABLED=0 GOMAXPROCS=8 GOPHERLLM_CLIPSTRAL_CPU_QUERY_TILES=1 \
  go test ./internal/engine -run '^(TestClipstralAttentionTilesBitExact|TestAttentionScores4x128BitExact)$' \
  -bench '^BenchmarkClipstralCPUAttention$' -benchtime=300ms
```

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

## Independent image batches and patch projection

The Metal vision pass groups independent images by resized grid. It
shares the encoder projections and then pools each image separately.
The CPU patch merger uses bounded cross-frame blocks after the vision
pass. In the Q8_0 weight-only path, the block stays below the threshold
that would expand packed weights and copy activations for Accelerate,
unless one image already needs a full-sized block.

On the M2 Max with eight CPU threads, a serial ABBA comparison measured
each variant twice, with four timed requests per warm run. The eight images are
independently embedded frames from Mistral's demo clip at 224 pixels.
They were decoded before timing.

| Weights | Eight separate calls → one batch | Images per second | Peak RSS |
| --- | ---: | ---: | ---: |
| BF16 | 290.5 → 231.8 ms | 27.5 → 34.5 | 131.2 → 136.0 MiB |
| Q8_0 | 300.1 → 235.4 ms | 26.7 → 34.0 | 156.4 → 161.9 MiB |

Go heap allocation fell from about 3.40 MB to 0.46 MB per eight-image
request in both formats. Peak RSS is the maximum host process reading
across the two rounds. In the separate 16-frame video comparison, the
patch merger took BF16 from 476.3 to 466.0 ms end to end. Q8_0 was
478.2 → 475.9 ms with overlapping ranges and about 180 MiB peak host
RSS. The first Q8_0 prototype allowed expanded weight tiles and reached
210 MiB peak RSS, so the final block uses the lower memory path.

The official reference used Mistral's two images at 448 pixels and a
16-frame clip at 224 pixels. BF16 Metal, Q8_0 Metal, and CPU Q8_0 with
dynamic INT8 matched the three PyTorch retrieval decisions. Their
minimum embedding cosines were 0.99999994, 0.99981785, and 0.998716.
Using the same fixture, the RAG index matched PyTorch's top result for
three text-to-media queries and three media-to-text queries in all
three execution modes. Run `TestClipstralCrossModalRetrieval` in
`./rag` with the same model and reference environment variables.

```sh
GOMAXPROCS=8 GOPHERLLM_CLIPSTRAL_METAL=1 \
GOPHERLLM_CLIPSTRAL_MODEL=/path/to/clipstral \
GOPHERLLM_CLIPSTRAL_REFERENCE=/path/to/reference \
  go test -tags metal ./internal/engine -run '^$' \
    -bench '^BenchmarkClipstralCheckpoint$/(images-independent|images-batch|video)$' -benchtime=4x
```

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

## Two-output-row SDOT kernel

For eight inputs, the ARM64 SDOT kernel can compute two adjacent weight
rows per call. Both rows use the same loaded int8 activations and FP32
activation scales. Each output keeps its own INT32 dot products and the
original FP32 accumulation order. Odd output rows and the four-token and
scalar tails use the existing kernels. I8MM continues to use its own path.

The pair kernel is selected automatically on an identified M2 Max after
its bitwise startup check. Set `GOPHERLLM_Q8_SDOT_ROW_PAIRS=0` to disable it
or `1` to try it on another ARM64 CPU that supports SDOT. Both the encoder
and generative prefill use the shared Q8_0 projection path.

Serial comparisons on the M2 Max used `CGO_ENABLED=0` and `GOMAXPROCS=8`.
The projection and text workloads used two ABBA sequences. The image,
video and Qwen runs used one. Figures are medians after warming the
corresponding workload in each process.

| Workload | One output row | Two output rows |
| --- | ---: | ---: |
| Effective weight throughput, 32 inputs and a 59.5 MiB matrix | 11.08 GB/s | 21.09 GB/s |
| Clipstral Q8_0, nine short texts | 130.0 ms | 78.3 ms |
| Clipstral Q8_0, three longer texts | 281.5 ms | 171.7 ms |
| Clipstral Q8_0, image at 448 px | 1,223.5 ms | 932.1 ms |
| Clipstral Q8_0, 16 video frames at size 224 | 4,651.1 ms | 3,209.3 ms |
| Qwen3 4B Q8_0, 128-token CPU prefill | 84.3 tokens/s | 143.6 tokens/s |

The projection benchmark counts logical weight bytes per full projection.
It includes activation packing and stores. Physical DRAM traffic still
needs hardware counters. A separate Go loop experiment that scanned eight
weight rows per activation panel kept the same assembly and measured
130.2 to 129.9 ms on the short text batch. The video benchmark
measured 610.6–611.3 MiB peak host RSS with one output row and
612.5–613.3 MiB with the automatically selected pair kernel.

The pair kernel preserved bitwise output across range boundaries and tails.
The real Clipstral checkpoint matched the PyTorch image/video retrieval
decisions and passed the reference embedding tolerances. The Qwen3 run
matched all logits bit for bit after the fixed prefill and eight forced
continuation steps.

```sh
CGO_ENABLED=0 GOMAXPROCS=8 GOPHERLLM_Q8_I8MM=0 GOPHERLLM_Q8_SDOT_ROW_PAIRS=1 \
  GOPHERLLM_CLIPSTRAL_MODEL=./clipstral-q8_0.gguf GOPHERLLM_CLIPSTRAL_REFERENCE=./fixture \
  GOPHERLLM_CLIPSTRAL_INT8=1 go test ./internal/engine -run '^$' \
  -bench '^BenchmarkClipstralCheckpoint$/^(text-batch|text-batch-long|image)$' -benchtime=5x
CGO_ENABLED=0 GOMAXPROCS=8 GOPHERLLM_Q8_SDOT_ROW_PAIRS=1 \
  GOPHERLLM_QWEN3_MODEL=./qwen3-4b-q8_0.gguf go test ./internal/engine \
  -run '^TestQ8PairPrefillBitParity$' -bench '^BenchmarkQ8PairPrefillCheckpoint$' -benchtime=3x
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
