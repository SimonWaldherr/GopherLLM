# BERT and Nomic-BERT native embeddings

On macOS, eligible resident BERT encoders now submit bidirectional attention
to Accelerate for sequences of 128–8,192 tokens. The model's own context
limit still applies. The implementation handles separate Q/K/V projections
and fused Nomic QKV, with at most 4 MiB of accelerated score scratch.
Attention uses the FFN slab before the FFN needs it. The projection backend
receives contiguous activation slices so it can avoid copies where the
backend supports that layout. The portable and out-of-core paths keep
their established attention implementations.

The ModernBERT/mmBERT path used by Laya also applies vector exponential to
long visible score ranges. Its local attention masks and FP64 softmax sum
are preserved.

## Timing, 2026-12-02

The M2 Max ran the GGUFs with Go 1.27.4 and eight workers. Each variant has
two fresh serial ABBA samples of three warm embeddings, excluding model
loading. The host was under variable background load.

| Model | Tokens | Before, ms | After, ms |
| --- | ---: | ---: | ---: |
| BGE-small-en-v1.5 F16 | 482 | 225.04, 211.64 | 78.88, 92.39 |
| Granite Embedding 278M Multilingual Q4_K_M | 354 | 436.35, 273.24 | 224.23, 193.50 |
| Nomic Embed Text v1.5 Q4_K_M | 482 | 357.44, 345.28 | 546.04, 351.27 |

Both BGE samples improve on the previous build. Granite and Nomic showed
variable timings between the initial and final runs, and the 66-token BGE
comparison showed overlapping samples. Short-input and Nomic latency need
a quieter macOS run. The same applies to the size of Granite's gain.

The synthetic 512-token ModernBERT layer took 18.9–22.8 ms before and
17.3–18.6 ms after. This microbenchmark covers the layer and its attention
mask without loading a trained Laya classifier.

## Numerical checks

The split, fused and mixed synthetic BERT graphs were checked against Go
attention, including an incomplete query tile and reuse with a shorter
input. An overflow test verifies fallback without modifying Q/K/V.
The GGUF comparison uses the configured production embedding API, then
checks the same tokens with the previous projection layout and Go attention.

| Trained checkpoint | Maximum observed absolute component delta |
| --- | ---: |
| BGE-small-en-v1.5 F16 | 1.20e-7 |
| Granite Embedding 278M Multilingual Q4_K_M | 4.85e-8 |
| Nomic Embed Text v1.5 Q4_K_M | 2.17e-7 |

The trained embedding comparisons agree to at least 0.999999999999
cosine similarity. The independent synthetic ModernBERT/Laya reference
tests cover classification and auxiliary outputs.

## Reproduction

```sh
export GOPHERLLM_BENCH_EMBED_MODEL=/path/to/model.gguf
GOPHERLLM_BENCH_THREADS=8 GOPHERLLM_BENCH_EMBED_UNITS=120 \
  go test ./internal/engine -run '^$' \
  -bench '^BenchmarkEmbeddingConfiguredModel/production$' -benchtime=3x
go test ./internal/engine -run '^TestBERTCheckpointAcceleratedParity$' -v
```
