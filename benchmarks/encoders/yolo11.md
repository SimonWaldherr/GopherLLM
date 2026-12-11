# YOLO11n native detection on M2 Max

The Apple CPU path uses bounded Accelerate matrix products for YOLO11's
spatial attention, with up to 512 KiB of score scratch per detection.
Large convolution outputs use Accelerate for channel bias and SiLU.
The stride-one 3×3 convolution packs whole channel planes and clears the
padding at the borders, so a reused patch matrix needs no bulk clear.
The portable build retains Go attention and activation kernels.

## Timing, 2026-12-02

The measurements use the trained [YOLO11n checkpoint](https://huggingface.co/Ultralytics/YOLO11/tree/8b8ac7d1fae7468f85dbf89670dd66f41f485aab)
and the upstream [bus and football photographs](https://github.com/ultralytics/ultralytics/tree/v8.3.0/ultralytics/assets).
Both images are letterboxed to 640×640. Timing includes preprocessing,
the network and non-max suppression. Model loading, JPEG decoding and warmup
are outside the timer. The M2 Max runs Go 1.27.4 with eight workers and
`GOGC=200`. Fresh test processes ran serially in before/after/after/before/
after/before order, with 14 timed detections per photo in each process.

| Photo | Before, ms | After, ms | Median reduction |
| --- | ---: | ---: | ---: |
| Bus | 52.02, 54.49, 50.58 | 34.70, 33.90, 35.04 | 33.3% |
| Football | 47.38, 47.76, 47.48 | 36.17, 33.87, 32.94 | 28.7% |

Without vector SiLU, the intermediate comparison showed only a small
end-to-end gain despite faster attention. On a synthetic 20×20, two-head
PSA block, the median fell from 4.86 to 0.78 ms with the attention and
convolution changes. Reused stride-one im2col scratch took 136 to 74 µs at
32×80×80. The version that allocates a fresh matrix showed little change
(225 to 224 µs). Each operator comparison used two serial samples per
variant. Host background load and cache residency were uncontrolled.

## Detection parity

At 320 and 640 input pixels, the bus photograph retains five detections.
The football photograph retains three. Class IDs and detection order agree
with the previous build in all four comparisons. The largest confidence
delta was 0.00000074, and the largest box coordinate delta was 0.0001
source-image pixels. The annotated PNGs are byte-identical.

Both photos also pass a trained YOLOv8n regression check at 640 input pixels
with the shared convolution changes. Class IDs and order agree. The largest
confidence and box coordinate deltas were 0.0000011 and 0.00012 pixels.
These checks measure implementation parity on the two photos at the default
confidence and IoU thresholds.

## Activation workspace reuse, 2026-12-02

The next change recycles activation buffers after their last graph consumer
and reuses intermediate buffers across layers. Each concurrent forward owns
its workspace. A loaded model can retain one idle workspace with up to 32 MiB
of reusable activation buffers. The caller owns the returned detection
tensor. The activation cache is separate from the existing im2col scratch.

The existing optimized kernels above form the baseline. Three serial samples
per variant used 22 warm detections per photo, with `GOMAXPROCS=8` and
`GOGC=200`. The table shows allocated bytes per complete 640×640 detection
expressed in MiB. The idle cache limit and the allocated bytes per operation
both differ from process peak RSS.

| Photo | Before | After |
| --- | ---: | ---: |
| Bus | 151.58 MiB | 33.24 MiB |
| Football | 152.69 MiB | 24.99 MiB |

The latency retest used two 12-iteration samples per variant. On the busy
host, the bus measurements spanned 95.5–96.9 ms before and 67.0–136.5 ms
after. The football measurements spanned 77.8–77.9 ms before and
55.7–107.7 ms after.

A subsequent serial run used three 22-iteration samples per variant with
the same settings. The 1-minute host load fell from 27.5 to 24.8 during
this run, after reaching about 112 in the earlier latency retest.

| Photo | Median before | Median after | Allocated MiB per detection |
| --- | ---: | ---: | ---: |
| Bus | 35.26 ms | 33.28 ms | 146.25 → 31.79 |
| Football | 34.83 ms | 31.59 ms | 143.71 → 28.04 |

The raw FP32 head outputs and detection JSON are byte-identical with and
without workspace reuse. This holds for trained YOLO11n and YOLOv8n on both
photos at 320×320 and 640×640.

## Confidence filtering before box decoding

`Detect` ranks the sigmoid scores directly from each class head and
decodes boxes only for anchors that pass the confidence threshold.
`Forward` continues to provide the complete FP32 head tensor. Both paths
share the box arithmetic, and detection preserves the original
anchor order and class tie-breaking.

On the M2 Max with eight workers and `GOGC=200`, the existing workspace
path was compared with the new head decoding on the same trained YOLO11n
checkpoint at 640×640. Medians use three serial samples of 16 warm
detections per photo and build.

| Photo | Latency before → after | Allocated MiB per detection |
| --- | ---: | ---: |
| Bus | 37.56 → 33.13 ms | 34.55 → 27.95 |
| Football | 33.11 → 31.36 ms | 27.74 → 24.08 |

Detection JSON matched byte for byte for both photographs and both
resolutions, 320×320 and 640×640, with trained YOLO11n and YOLOv8n.

## Parallel letterboxing and low-confidence logits

The resize distributes large images across independent output rows and
keeps the existing bilinear taps and rounding. At confidence thresholds
of 0.25 or higher, class logits at or below −2 cannot contribute a
detection. The classifier skips their sigmoid calculations while retaining
the first class's existing NaN behavior and ordering among eligible scores.

On the M2 Max with eight workers, the same loaded YOLO11n checkpoint ran
32 detections per sample at 640×640. The median of three alternating
samples per build was 29.82 → 28.79 ms for the bus image and 28.66 →
28.80 ms for the football image.

## Depthwise convolution and input workspace reuse

The stride-one 3×3 depthwise convolution processes the interior with nine
fixed taps in the original accumulation order. The generic kernel handles
the padded edges. `Detect` borrows its letterboxed CHW input from the
activation workspace, so the first convolution can release it for use by
later layers. The idle workspace still holds at most 32 MiB.

On the M2 Max with eight workers and `GOGC=200`, four fresh processes per
build ran in ABBA ABBA order. Each process measured 32 warm detections per
photo with the real YOLO11n checkpoint at 640×640.

| Photo | Median latency before → after | Go allocation traffic per detection |
| --- | ---: | ---: |
| Bus | 33.77 → 29.02 ms | 26.61 → 23.01 MiB |
| Football | 33.43 → 28.36 ms | 24.26 → 19.98 MiB |

Baseline samples spanned 29.9–48.8 ms across both photos; the candidate
spanned 26.1–34.8 ms. A separate ABBA microbenchmark on a 32×80×80 tensor
measured the median depthwise kernel at 495.8 → 123.7 µs.
Detection JSON was byte-identical across builds for YOLO11n and YOLOv8n,
both photos, 320×320 and 640×640, and confidence thresholds of 0.1 and 0.25.

## Reproduction

Use the local checkpoint and the two photographs above. The opt-in benchmark
reads local files and uses the same default detection configuration as the CLI.

```sh
export GOPHERLLM_YOLO11_MODEL=/path/to/yolo11n.pt
export GOPHERLLM_YOLO11_IMAGES=/path/to/photos
CGO_ENABLED=1 GOMAXPROCS=8 GOGC=200 go test ./internal/vision/yolo -run '^$' \
  -bench '^BenchmarkYOLO11Detect$' -benchtime=32x
CGO_ENABLED=1 GOMAXPROCS=8 go test ./internal/vision/yolo -run '^$' \
  -bench '^Benchmark(YOLOAttention|YOLOIm2colInto|YOLODepthwise)$' -benchtime=300ms
go run ./cmd/yolo-detect -model "$GOPHERLLM_YOLO11_MODEL" \
  -image "$GOPHERLLM_YOLO11_IMAGES/bus.jpg" -size 640 -json -out /tmp/yolo-bus.png
```
