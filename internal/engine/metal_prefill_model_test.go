//go:build darwin && cgo && metal

package engine

import (
	"context"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"testing"
	"time"
)

// Optional checkpoint validation compares the complete submission with the
// established mixed CPU/GPU graph, then continues from its published Go KV.
func TestMetalWholePrefillModelParity(t *testing.T) {
	path := os.Getenv("GOPHERLLM_VALIDATE_MODEL")
	if path == "" {
		t.Skip("set GOPHERLLM_VALIDATE_MODEL for checkpoint validation")
	}
	if !MetalAvailable() {
		t.Fatal(MetalError())
	}
	forceExactMetalReference(t)
	r, _, err := RunnerFromPathWithOptions(path, LoadOptions{UseMetal: true, LogWriter: io.Discard})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	if r.kind != loadedStandard {
		t.Fatal("standard dense model required")
	}
	c := r.config
	if !metalDenseEligible(c, r.standard, NewKVCache(c.NLayers, c.KVDim, c.NKVHeads*c.ValueDim, 96)) {
		t.Fatal("checkpoint is not eligible")
	}
	ck, cb := metalPrefillBuffer(t, c, 96)
	gk, gb := metalPrefillBuffer(t, c, 96)
	var want, got []float32
	for _, chunk := range []struct{ start, n int }{{0, 64}, {64, 17}, {19, 17}} {
		tokens := make([]uint32, chunk.n)
		for i := range tokens {
			tokens[i] = uint32(i+chunk.start+3) % uint32(c.VocabSize)
		}
		t.Setenv("GOPHERLLM_METAL_WHOLE_PREFILL", "0")
		ForwardBatchInto(c, r.standard, ck, cb, tokens, chunk.start, true, &want)
		t.Setenv("GOPHERLLM_METAL_WHOLE_PREFILL", "1")
		if err := forwardBatchIntoContext(context.Background(), c, r.standard, gk, gb, tokens, chunk.start, true, &got, nil); err != nil {
			t.Fatal(err)
		}
		if gb.metalDense == nil || gb.metalDense.decoder.PrefillScratchBytes() == 0 {
			t.Fatal("whole GPU path inactive")
		}
		var error2, norm2 float64
		for i, v := range want {
			if !finite32(got[i]) {
				t.Fatal("nonfinite logits")
			}
			d := float64(got[i] - v)
			error2 += d * d
			norm2 += float64(v) * float64(v)
		}
		relative := math.Sqrt(error2 / math.Max(norm2, 1e-30))
		t.Logf("start=%d n=%d relative logit L2=%g scratch=%d", chunk.start, chunk.n, relative, gb.metalDense.decoder.PrefillScratchBytes())
		if relative > .002 {
			t.Fatalf("logit mismatch %g", relative)
		}
		if argmaxFiniteToken(got) != argmaxFiniteToken(want) {
			t.Fatal("prefill greedy token differs")
		}
	}
	// The next CPU steps must see complete F32 cache rows from every GPU layer.
	cpu := r.standard
	cpu.Layers = append([]LayerWeights(nil), cpu.Layers...)
	cpu.Output.Metal = nil
	for i := range cpu.Layers {
		l := &cpu.Layers[i]
		l.WQ.Metal = nil
		l.WK.Metal = nil
		l.WV.Metal = nil
		l.WO.Metal = nil
		l.W1.Metal = nil
		l.W3.Metal = nil
		l.W2.Metal = nil
	}
	token := argmaxFiniteToken(want)
	for pos := 36; pos < 40; pos++ {
		ForwardInto(c, cpu, ck, cb, token, pos, &want)
		ForwardInto(c, cpu, gk, gb, token, pos, &got)
		if argmaxFiniteToken(got) != argmaxFiniteToken(want) {
			t.Fatalf("CPU fallback greedy differs at %d", pos)
		}
		token = argmaxFiniteToken(want)
	}
}

func TestMetalMinistralShortPrefillModel(t *testing.T) {
	testMetalDenseShortPrefillModel(t, "GOPHERLLM_MINISTRAL_MODEL", "ministral", "mistral3", "llama")
}

func TestMetalQwen3ShortPrefillModel(t *testing.T) {
	testMetalDenseShortPrefillModel(t, "GOPHERLLM_QWEN3_MODEL", "qwen3")
}

// Compare the prefill routes using the same cached prefix and fixed suffix IDs.
func testMetalDenseShortPrefillModel(t *testing.T, modelEnv string, architectures ...string) {
	t.Helper()
	path := os.Getenv(modelEnv)
	if path == "" {
		t.Skipf("set %s for short-prefill validation", modelEnv)
	}
	if !MetalAvailable() {
		t.Fatal(MetalError())
	}
	setPerformanceThreads(t, 8)
	r, _, err := RunnerFromPathWithOptions(path, LoadOptions{UseMetal: true, Prefault: MmapPrefaultNone, LogWriter: io.Discard})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if !r.IsMapped() || r.kind != loadedStandard || !slices.Contains(architectures, r.arch) {
		t.Fatalf("requires a mapped dense checkpoint with architecture in %v, got %q", architectures, r.arch)
	}
	const prefix = 128
	sizes := []int{1, 2, 4, 8, 9, 12, 15, 16}
	modes := [2]string{"0", "1"}
	setting, route := "GOPHERLLM_METAL_WHOLE_PREFILL", "mixed → resident"
	switch os.Getenv("GOPHERLLM_PREFILL_SHORT_AB") {
	case "mistral":
		if r.arch != "ministral" && r.arch != "mistral3" && !metalMistralSmall(r.config) {
			t.Fatal("requires Ministral or Mistral Small")
		}
		sizes = []int{1}
		modes[1] = "" // Exercise the runtime shape check.
		t.Setenv("GOPHERLLM_METAL_PREFILL_SINGLE_VECTOR", "1")
		setting, route = "GOPHERLLM_METAL_MINISTRAL_DECODE", "single-vector → Mistral"
	case "compact":
		sizes = []int{4, 5, 6, 7}
		setting, route = "GOPHERLLM_METAL_SHORT_PREFILL_MATRIX", "vector → automatic tile"
	case "matrix":
		sizes = []int{8, 9, 12, 15, 16}
		setting, route = "GOPHERLLM_METAL_SHORT_PREFILL_MATRIX", "previous → 16-token tile"
	case "concurrent":
		sizes = []int{8, 15, 16, 27, 32}
		setting, route = "GOPHERLLM_METAL_CONCURRENT_PREFILL", "serial → concurrent"
	default:
		if os.Getenv("GOPHERLLM_PREFILL_SINGLE_AB") == "1" {
			sizes = []int{1}
			setting, route = "GOPHERLLM_METAL_PREFILL_SINGLE_VECTOR", "batched → single-vector"
		}
	}
	capacity := prefix + sizes[len(sizes)-1]
	k, b := r.generationWorkspace(capacity)
	tokens := make([]uint32, capacity)
	for i := range tokens {
		tokens[i] = uint32(i+3) % uint32(r.config.VocabSize)
	}
	t.Setenv("GOPHERLLM_METAL_WHOLE_PREFILL", "1")
	ForwardBatchInto(r.config, r.standard, k, b, tokens[:prefix], 0, false, nil)
	if b.metalDense == nil || b.metalDense.decoder.PrefillScratchBytes() == 0 {
		t.Fatal("requires resident Metal prefill")
	}
	for _, depth := range []int{0, prefix} {
		for _, n := range sizes {
			t.Run(fmt.Sprintf("prefix%d/N%d", depth, n), func(t *testing.T) {
				var times [2][]time.Duration
				var logits []float32
				var exact [2][]float32
				// The mixed route can use Q8 activations on the CPU. Compare
				// both routes with FP32 activations before timing the defaults.
				func() {
					q8 := useQ8Activations.Swap(false)
					defer useQ8Activations.Store(q8)
					for mode := range exact {
						t.Setenv(setting, modes[mode])
						if err := r.prefillBatchedAt(context.Background(), k, b, tokens[depth:depth+n], depth, &exact[mode]); err != nil {
							t.Fatal(err)
						}
					}
				}()
				if len(exact[0]) != r.config.VocabSize || len(exact[1]) != r.config.VocabSize {
					t.Fatal("incomplete logits")
				}
				var error2, norm2 float64
				for i, v := range exact[0] {
					if !finite32(v) || !finite32(exact[1][i]) {
						t.Fatal("nonfinite logits")
					}
					d := float64(exact[1][i]) - float64(v)
					error2 += d * d
					norm2 += float64(v) * float64(v)
				}
				relative := math.Sqrt(error2 / max(norm2, 1e-30))
				if relative > .0001 {
					t.Fatalf("FP32 activation relative logit L2 = %g", relative)
				}
				fp32Token := argmaxFiniteToken(exact[1])
				if fp32Token != argmaxFiniteToken(exact[0]) {
					t.Fatal("FP32 activation greedy token differs")
				}
				var nextByMode [2]uint32
				for i, mode := range []int{0, 1, 1, 0, 0, 1, 1, 0, 0, 1} {
					t.Setenv(setting, modes[mode])
					begin := time.Now()
					err := r.prefillBatchedAt(context.Background(), k, b, tokens[depth:depth+n], depth, nil)
					elapsed := time.Since(begin)
					if err != nil {
						t.Fatal(err)
					}
					next, ok := r.greedyOutputToken(b, nil, 1, &logits)
					if !ok {
						t.Fatal("greedy output unavailable")
					}
					if i < 2 {
						nextByMode[mode] = next
						continue
					}
					if next != nextByMode[mode] {
						t.Fatalf("unstable greedy token in mode %d: %d != %d", mode, next, nextByMode[mode])
					}
					times[mode] = append(times[mode], elapsed)
				}
				if setting == "GOPHERLLM_METAL_MINISTRAL_DECODE" && nextByMode[0] != nextByMode[1] {
					t.Fatalf("single-token greedy choices differ: %v", nextByMode)
				}
				before, after := specABDuration(times[0]), specABDuration(times[1])
				t.Logf("%s: %s → %s (%.1f → %.1f tokens/s), greedy %v, FP32 L2 %.3g, FP32 greedy %d", route, before, after, float64(n)/before.Seconds(), float64(n)/after.Seconds(), nextByMode, relative, fp32Token)
			})
		}
		// The zero-prefix cases overwrite the first few cache rows. Rebuild
		// the fixed prefix before measuring append latency.
		if depth == 0 {
			t.Setenv("GOPHERLLM_METAL_WHOLE_PREFILL", "1")
			ForwardBatchInto(r.config, r.standard, k, b, tokens[:prefix], 0, false, nil)
		}
	}
}

func BenchmarkMetalWholePrefillModel(b *testing.B) {
	path := os.Getenv("GOPHERLLM_VALIDATE_MODEL")
	if path == "" {
		b.Skip("set GOPHERLLM_VALIDATE_MODEL")
	}
	if !MetalAvailable() {
		b.Fatal(MetalError())
	}
	r, _, err := RunnerFromPathWithOptions(path, LoadOptions{UseMetal: true, LogWriter: io.Discard})
	if err != nil {
		b.Fatal(err)
	}
	defer r.Close()
	if r.kind != loadedStandard {
		b.Fatal("standard dense model required")
	}
	c := r.config
	for _, n := range []int{32, 128, 256} {
		for _, whole := range []string{"0", "1"} {
			b.Run(fmt.Sprintf("P%d/whole_%s", n, whole), func(b *testing.B) {
				b.Setenv("GOPHERLLM_METAL_WHOLE_PREFILL", whole)
				k, buf := metalPrefillBuffer(b, c, 512)
				tokens := make([]uint32, n)
				for i := range tokens {
					tokens[i] = uint32(i+3) % uint32(c.VocabSize)
				}
				ForwardBatchInto(c, r.standard, k, buf, tokens, 0, false, nil)
				if buf.metalDense == nil || (whole == "1" && buf.metalDense.decoder.PrefillScratchBytes() == 0) {
					b.Fatal("required GPU path inactive")
				}
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					ForwardBatchInto(c, r.standard, k, buf, tokens, 0, false, nil)
				}
			})
		}
	}
}
