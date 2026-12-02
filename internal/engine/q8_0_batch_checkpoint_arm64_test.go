package engine

import (
	"io"
	"math"
	"os"
	"testing"
)

func openQ8PairPrefill(t testing.TB) (*Runner, []uint32) {
	t.Helper()
	path := os.Getenv("GOPHERLLM_QWEN3_MODEL")
	if path == "" {
		t.Skip("set GOPHERLLM_QWEN3_MODEL for CPU prefill validation")
	}
	if !hasDotProd {
		t.Skip("ARM64 SDOT unavailable")
	}
	if !q8_0PackedPairsOK {
		t.Fatal("packed 2x8 SDOT startup self-check failed")
	}
	previousQ8, previousI8MM := useQ8Activations.Swap(true), q8_0I8MMEnabled
	q8_0I8MMEnabled = false
	t.Cleanup(func() {
		useQ8Activations.Store(previousQ8)
		q8_0I8MMEnabled = previousI8MM
	})
	r, _, err := RunnerFromPathWithOptions(path, LoadOptions{BorrowQuantized: true, LogWriter: io.Discard})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	if r.kind != loadedStandard || r.arch != "qwen3" || len(r.standard.Layers) == 0 || r.standard.Layers[0].WQ.Type != GGMLTypeQ8_0 {
		t.Fatalf("want standard Qwen3 with Q8_0 projections, got %s", r.arch)
	}
	tokens := make([]uint32, 128)
	for i := range tokens {
		tokens[i] = uint32(i+3) % uint32(r.config.VocabSize)
	}
	return r, tokens
}

func TestQ8PairPrefillBitParity(t *testing.T) {
	r, tokens := openQ8PairPrefill(t)
	c := r.config
	initial := q8_0PackedPairsEnabled
	t.Cleanup(func() { q8_0PackedPairsEnabled = initial })
	t.Logf("packed row pairs selected by default: %t", initial)
	first := make([][]float32, 9)
	for _, pair := range []bool{false, true} {
		q8_0PackedPairsEnabled = pair
		cache := NewKVCache(c.NLayers, c.KVDim, c.NKVHeads*c.ValueDim, len(tokens)+8)
		buf := NewDecodeBuffer(c, c.HeadDim, c.NKVHeads, c.ValueDim)
		var logits []float32
		ForwardBatchInto(c, r.standard, cache, buf, tokens, 0, true, &logits)
		for step := range first {
			if step > 0 {
				ForwardInto(c, r.standard, cache, buf, uint32(200+step), len(tokens)+step-1, &logits)
			}
			if !pair {
				first[step] = append([]float32(nil), logits...)
				continue
			}
			if len(logits) != len(first[step]) {
				t.Fatalf("step %d: got %d logits, want %d", step, len(logits), len(first[step]))
			}
			for i, want := range first[step] {
				if math.Float32bits(logits[i]) != math.Float32bits(want) {
					t.Fatalf("step %d, logit %d differs %g != %g", step, i, logits[i], want)
				}
			}
		}
		t.Logf("pair=%t, next token after eight forced steps=%d", pair, argmaxFiniteToken(logits))
	}
}

func BenchmarkQ8PairPrefillCheckpoint(b *testing.B) {
	r, tokens := openQ8PairPrefill(b)
	c := r.config
	cache := NewKVCache(c.NLayers, c.KVDim, c.NKVHeads*c.ValueDim, len(tokens)+8)
	buf := NewDecodeBuffer(c, c.HeadDim, c.NKVHeads, c.ValueDim)
	ForwardBatchInto(c, r.standard, cache, buf, tokens, 0, false, nil)
	b.ReportAllocs()
	for b.Loop() {
		ForwardBatchInto(c, r.standard, cache, buf, tokens, 0, false, nil)
	}
	b.ReportMetric(float64(len(tokens)*b.N)/b.Elapsed().Seconds(), "tokens/s")
}
