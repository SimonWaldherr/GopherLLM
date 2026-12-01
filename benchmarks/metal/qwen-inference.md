# Qwen inference on Metal

These measurements used an M2 Max with 32 GiB of unified memory, Go 1.27.4,
and eight CPU workers on 2026-12-01. Benchmark processes ran sequentially.

## Qwen3.8-27B Q4_K_M feed-forward layer

The hybrid decoder reads the 16-byte Q4_K header in one aligned load for
the 17,408 × 5,120 gate and up projections. It unpacks scales and minima
in registers. The older loader covers unaligned offsets and unavailable
specialized pipelines. The decode and short-batch kernels keep the same
floating-point accumulation order.

The table uses the three packed tensors from the first FFN of the pinned
GGUF. The down projection is Q6_K. Each of three passes compares 24 warm
measurements per mode in ABBA order. Values are the medians of the pass
medians. Every output float matched bitwise. This times one FFN from
input to output with weights resident. Complete model throughput remains
unmeasured for this change.
[Checkpoint](https://huggingface.co/lmstudio-community/Qwen3.8-27B-GGUF/blob/e5219952fac956963e391fb54888cc8ae679550c/Qwen3.8-27B-Q4_K_M.gguf)

| Tokens per FFN call | Scalar header | Aligned header |
| ---: | ---: | ---: |
| 1 | 1.039 ms | 1.004 ms |
| 4 | 3.366 ms | 3.204 ms |
| 8 | 6.461 ms | 6.328 ms |

Repeating the comparison with the final default selected gave one-token
medians of 1.018 → 0.985 ms. The two later passes improved by 3.1–3.2%.
The first pass was slower in both modes and showed a 9.7% improvement.

With the complete GGUF, the request-level test compares the two loaders
and checks generated tokens and live state.

~~~sh
GOPHERLLM_DECODE_Q4_FFN_AB=1 GOPHERLLM_DECODE_TOKENS=32 GOPHERLLM_DECODE_CYCLES=1 \
  GOPHERLLM_DECODE_MODEL=/path/to/Qwen3.8-27B-Q4_K_M.gguf \
  go test -tags metal ./internal/engine -run '^TestConfiguredDecodePaging$' -count=1 -v
~~~

Set `GOPHERLLM_METAL_QWEN_Q4_WORD_HEADER=0` to use the scalar loader.
[Gate and up scheduling experiment](optimization-experiments.md#concurrent-gate-and-up-for-qwen38)

## Qwen3 4B Q8_0 short prefill

The dense `qwen3` decoder keeps generation prefill blocks of 1–15 tokens in
one Metal submission when the resident graph supports the checkpoint. The
timed case uses the local `qwen3-4b-thinking-2507.Q8_0.gguf` from the
`Ma7ee7/Qwen3.8_4B_Distilled_GGUF` collection. Four timed samples per
route alternate after warmup. The table gives medians for appending to a
128-token prefix. Timing covers prompt processing through the final hidden
state and excludes the vocabulary projection and all generated tokens.

| Appended tokens | Mixed path | Resident Metal |
| ---: | ---: | ---: |
| 1 | 45.6 ms | 16.0 ms |
| 4 | 79.3 ms | 36.3 ms |
| 8 | 123.5 ms | 48.6 ms |
| 12 | 197.3 ms | 49.7 ms |
| 15 | 246.5 ms | 50.2 ms |

Greedy choices matched in all ten tested empty-prefix and append cases.
The maximum relative L2 distance of FP32 logits was 5.70e-6.

~~~sh
GOPHERLLM_NO_METAL_WARMUP=1 GOPHERLLM_QWEN3_MODEL=/path/to/qwen3-4b-thinking-2507.Q8_0.gguf \
  go test -tags metal ./internal/engine \
    -run '^TestMetalQwen3ShortPrefillModel$/(prefix0|prefix128)/(N1|N4|N8|N12|N15)$' \
    -count=1 -v
~~~
