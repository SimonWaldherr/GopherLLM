# CPU expert streaming

Set these experimental options before opening a runner.
Telemetry, caching and prefetching are opt-in. Start with telemetry alone.
If the OS already keeps the working set resident, extra copies and page touches can slow
down inference.

| Setting | Effect |
|---|---|
| `GOPHERLLM_MOE_TELEMETRY=1` | Emit one JSON record on stderr at runner close, including activation counts per sparse layer and expert. |
| `GOPHERLLM_MOE_CACHE_MIB=64` | Set an upper bound of 64 MiB of packed data per runner, plus bookkeeping. Pressure can reduce it. |
| `GOPHERLLM_MOE_PREFETCH=1` | Predict one expert per upcoming sparse layer, starting two layers ahead. |
| `GOPHERLLM_MOE_PREFETCH_WORKERS=2` | Allow 1–4 page-warming workers, capped at the number of sparse layers. Defaults to two. |
| `GOPHERLLM_MOE_READAHEAD` | On Linux, `targeted` forces per-expert read hints, even alone. `os` keeps kernel defaults. Unset enables targeted hints with cache or prefetch when an out-of-core model exceeds the memory budget. |

```sh
GOPHERLLM_MOE_TELEMETRY=1 GOPHERLLM_MOE_CACHE_MIB=64 GOPHERLLM_MOE_PREFETCH=1 \
  bin/gopherllm /path/to/model.gguf --out-of-core \
  --max-tokens 64 --prompt 'Write a Go function that removes duplicates.'
```

The common sparse CPU path covers models including Granite MoE, Mixtral,
Qwen MoE and GPT-OSS. Accelerator-only paths and separate graphs such as
native Gemma 4 bypass this policy. The legacy Qwen4 expert cache has
priority for any layers it owns. The generic cache budget is additional
to other model and KV budgets. Only experts with raw plane views are
eligible for copying and prefetch.

## How to read the counters

- A route is one single-token visit to a sparse layer, including serial
  prompt processing. `Selections` counts all chosen experts. Divide
  `Consecutive` by `Selections` for immediate reuse, and `ReuseIntervalSum`
  by `Reuses` for the mean interval in visits to the same layer. Grouped
  CPU prefill has separate counters and leaves the predictor unchanged.
  History spans requests until close. Activation arrays follow sparse
  layer order, then expert ID.
- Divide `Hits` by `Selections` for the share served by existing cache
  entries. Each selection adds one point, and scores halve every eight
  visits. Admission requires three points. When full, a candidate must
  beat an inactive resident by at least two points. Slots are allocated
  on demand and reused across layers. Each fits the largest eligible
  expert, so `AllocatedBytes` can exceed the sum of resident plane sizes.
- `Matches / Evaluated` measures prediction accuracy. `Late` counts jobs
  unfinished at the target visit. Outstanding predictions at close are
  excluded from the denominator. `PrefetchBytes` and `WrongBytes` count
  logical plane sizes, including work skipped after a missed deadline.
  Physical disk reads can be zero even for many incorrect predictions.

## How the scheduling works

The predictor takes the highest-scoring uncached expert from each upcoming
layer's last route. It schedules up to four sparse layers ahead, wrapping
at token boundaries and capping the distance at the layer count.
Every 32 single-token routes, it compares observed queue and service time
with the time between layers. If at least one in eight predictions ran
late or average latency exceeded 75% of the available time, it looks
one layer further ahead. With enough slack and at most one late job in 32,
it steps back toward two. `Lookahead`, `MaxLookahead` and `DistanceChanges`
report the controller state.

Workers touch immutable weight pages in parallel. Each layer has at most
one pending prediction. A full queue increments `Dropped` without blocking
the caller. Expired queued jobs are skipped. The router always chooses the
experts independently of the predictions. Close joins all workers before
unmapping the weights.

On Linux, targeted read-ahead uses `MADV_RANDOM` on mapped expert banks to
reduce reads of neighboring experts. When the router knows which weights it
will use, it issues `MADV_WILLNEED` for their contiguous planes, skipping
cache hits. Workers also issue this hint for predicted planes. Grouped
prefill issues hints once per distinct uncached expert in a batch.
Other platforms keep their usual mapping behavior.

For out-of-core runners, a model above the memory budget starts with at
most 1/16 of detected capacity for packed copies. If a slot cannot fit,
the cache stays empty. Every 64 single-token routes Linux checks for
repeated cgroup v2 high/max events or, without a finite cgroup v2 limit,
major faults. macOS uses the system pressure signal. Pressure halves the
budget down to a quarter of its starting size or one slot, whichever is
larger. The coldest copies are released first. Two quiet windows restore
one eighth of the starting budget or one slot at a time. `BudgetBytes`
reports the current limit, `PeakBytes` the peak live slot storage.
Releasing slots makes them eligible for Go garbage collection. Resident
memory can fall later.

## Reproduce

The tiny test builds a three-expert Q8_0 GGUF with fused gate/up weights.
The configured test uses a local model. Both compare every logit bit across
24 fixed steps in direct, cache, prefetch and combined modes.

```sh
go test ./internal/engine -run '^TestExpertStreaming' -count=1
export GOPHERLLM_MOE_MODEL=/path/to/granite-3.0-1b-a400m-instruct-Q4_K_M.gguf
go test -tags benchusage ./internal/engine -run '^TestExpertStreamingConfigured$' \
  -bench '^BenchmarkExpertStreaming$' -benchtime=3x -count=3
```

The Linux/macOS benchmark uses eight CPU threads and replays the first 24
tokens of a fixed programming prompt one at a time, including the logits
projection. The cache and routing history survive replays. Model loading
and tokenization are excluded. Disk counters cover the whole process.
macOS needs cgo and the benchusage tag for disk bytes. Faults and p95
latency help identify stalls but cannot isolate I/O wait. For cold runs
use a separate process and independently cold file cache for each mode.
Skipping prefault alone does not guarantee cold pages.

## Granite with adaptive prefetch and targeted reads

With a 512 MiB limit, the Linux runner reached **32.29 tokens/s** in
prefetch mode. In the same build, requesting only the selected experts
without speculative work reached **32.52 tokens/s**. Try this first when
running the 784 MiB Granite checkpoint under memory pressure on Linux.

```sh
GOPHERLLM_MOE_READAHEAD=targeted bin/gopherllm /path/to/granite.gguf --out-of-core \
  --max-tokens 64 --prompt 'Write a Go function that removes duplicates.'
```

The [84 raw measurements](../benchmarks/generative/granite-memory-comparison-2026-12-16.csv)
come from a second disposable VM using the original settings below.
The original binary ran first (`old`), then the optimized binary (`new`).
Both used the original three rounds and mode order. Nine extra runs
isolated targeted hints, and three more used prefetch with kernel
read-ahead at 512 MiB. No sample experienced an OOM. Separate correctness
runs at both 512 and 256 MiB matched the direct path bit for bit across
all 24 sets of logits with cache, prefetch and both enabled.

The table reports the median of three samples per cell. Original refers to
the [first sweep](../benchmarks/generative/granite-memory-2026-12-16.csv).
The final four columns compare the two binaries in the second VM.
Read volume is MiB per token from the guest. The p95 column shows the
median of the per-run 95th percentiles for one token, in milliseconds.

| RAM MiB | Mode | Original tok/s | Old tok/s | New tok/s | Reads old → new | p95 old → new |
|---:|---|---:|---:|---:|---:|---:|
| 1024 | `direct` | 44.36 | 41.61 | 53.26 | 24.5 → 24.5 | 21.5 → 13.3 |
| 1024 | `cache` | 45.59 | 52.31 | 52.30 | 24.5 → 24.5 | 16.4 → 14.9 |
| 1024 | `prefetch` | 45.33 | 47.33 | 55.78 | 24.5 → 24.5 | 22.2 → 11.8 |
| 1024 | `both` | 41.47 | 40.00 | 51.37 | 24.5 → 24.5 | 20.9 → 14.9 |
| 1024 | `targeted` | — | — | 73.29 | — → 22.0 | — → 18.4 |
| 512 | `direct` | 2.51 | 2.30 | 4.31 | 684.1 → 680.3 | 667.9 → 293.7 |
| 512 | `cache` | 2.46 | 2.61 | 31.42 | 766.6 → 78.2 | 566.9 → 43.2 |
| 512 | `prefetch` | 4.09 | 3.26 | 32.29 | 687.2 → 74.6 | 524.6 → 41.8 |
| 512 | `both` | 3.83 | 2.93 | 29.96 | 772.9 → 79.2 | 550.8 → 46.8 |
| 512 | `targeted` | — | — | 32.52 | — → 75.2 | — → 41.0 |
| 512 | `prefetch_os` | — | — | 6.27 | — → 685.6 | — → 190.3 |
| 256 | `direct` | 2.99 | 2.11 | 4.17 | 820.8 → 817.9 | 978.5 → 254.0 |
| 256 | `cache` | 2.78 | 2.69 | 7.86 | 817.8 → 361.6 | 570.9 → 139.8 |
| 256 | `prefetch` | 3.41 | 3.99 | 7.63 | 823.8 → 374.6 | 339.7 → 149.5 |
| 256 | `both` | 3.74 | 4.25 | 7.95 | 824.5 → 369.7 | 279.1 → 146.1 |
| 256 | `targeted` | — | — | 7.79 | — → 366.1 | — → 143.7 |

- `direct` is unchanged. Its times varied substantially between sweeps.
  The VM shares host resources, and host builds overlapped part of the old
  run. Use the same-build comparisons and read counts when interpreting
  timing differences. All measurements cover short, fixed sequences.
- At 512 and 256 MiB, the new cache and prefetch modes automatically used
  targeted hints. The 64 MiB cache setting ended at 8 and 4 MiB respectively.
  The 1024 MiB runs kept the full cache allowance and default Linux read-ahead
  except in the explicit `targeted` test.
- At 512 MiB, prefetch reduced guest reads from 687 to 75 MiB/token.
  With targeted hints, the controller stayed at two layers and the median
  fraction of unfinished predictions at demand fell to zero. With
  `GOPHERLLM_MOE_READAHEAD=os` and the `prefetch` benchmark
  (CSV mode `prefetch_os`), it extended to four layers in all three runs,
  with 67.57% late and 6.27 tokens/s. The `targeted` benchmark isolates
  the hints without workers or cache.
- At 256 MiB, the combined mode reached 7.95 tokens/s and targeted hints
  alone reached 7.79. The difference is small relative to run variation.
  These data support targeting reads first on this checkpoint. They do
  not establish a general advantage for extra cache copies or workers.

## Original Granite 3.0 1B-A400M measurements on Apple M2 Max

[Q4_K_M checkpoint](https://huggingface.co/bartowski/granite-3.0-1b-a400m-instruct-GGUF)
with SHA-256 `074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc`.
Medians of three runs on 2026-12-16 with Go 1.27.5. Each sample includes
three replays. The cache and prefetch modes also record telemetry.

| Mode | Tokens/s | p95 ms | Cache hits | Prediction accuracy |
|---|---:|---:|---:|---:|
| Direct mmap | 132.3 | 8.12 | — | — |
| Telemetry | 135.6 | 7.99 | — | — |
| Cache, 64 MiB | 124.7 | 9.62 | 21.28% | — |
| Prefetch | 128.6 | 8.41 | — | 73.12% |
| Both | 122.6 | 10.19 | 21.28% | 50.47% |

All timed samples reported zero disk read bytes. The cache copied about
2.88 MB/token. Once it held frequently used experts, the predictor faced
less predictable candidates. This warm test establishes correctness and
measures overhead. Evaluating SSD savings requires a larger working set
or controlled memory pressure.

## Original tests with a hard RAM limit

The [Granite memory sweep](../benchmarks/generative/granite-memory-2026-12-16.csv)
uses a disposable Alpine 3.24.4 Linux ARM64 guest on the same M2 Max, with
eight virtual CPUs, 2 GiB of guest RAM and no swap. Linux cgroup v2 charges
both anonymous memory and the model's file-backed pages to the benchmark.
The 64 MiB expert cache comes out of that same allowance. A Go heap limit
alone would leave the mmap working set outside the limit.

To reproduce, build the test executable on the Mac and copy it and the
single GGUF checkpoint to the guest's local disk.

```sh
GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go test -c -o moe.test ./internal/engine
```

For each sample, start with a cold guest file cache and a fresh cgroup.
Set `memory.max` to the desired limit in bytes, set `memory.swap.max` to
zero and put the test process in that group before opening the model.
Keep cache resets confined to a dedicated disposable guest. Record
`memory.peak` and check `memory.events` for OOMs after exit. For example,
inside the limited group, select one mode per invocation.

```sh
export GOPHERLLM_MOE_MODEL=/path/to/granite-3.0-1b-a400m-instruct-Q4_K_M.gguf
mode=direct  # direct, cache, prefetch or both
./moe.test -test.run=NONE -test.bench="^BenchmarkExpertStreaming$/^${mode}$" \
  -test.benchtime=1x
```

Each sample runs one 24-token sequence. The first round used descending
budgets and the mode order above. The second reversed both orders. The
third used descending budgets with cache, direct, both and prefetch.
The CSV preserves execution order. Guest read bytes come from Linux
`/proc/self/io` during the timed sequence. The host may satisfy virtual
disk reads from its own cache. These figures cannot measure physical SSD
traffic or predict native macOS throughput.

Median tokens/s over three runs per cell, with no OOM events in 36 runs.

| RAM limit | Direct | Cache | Prefetch | Both |
|---|---:|---:|---:|---:|
| 1024 MiB | 44.36 | 45.59 | 45.33 | 41.47 |
| 512 MiB | 2.51 | 2.46 | 4.09 | 3.83 |
| 256 MiB | 2.99 | 2.78 | 3.41 | 3.74 |

At 512 MiB, prefetch alone beat direct mmap in all three rounds despite
similar guest reads (685 vs 682 MiB/token). The median late rate was
92.74%. A late job may still have warmed some pages by the time the CPU
needs them. At 256 MiB, the combined mode had the highest median but
lost to direct mmap in the first round. Run-to-run variation and short
sequences limit generalization. Keep both controls opt-in.
