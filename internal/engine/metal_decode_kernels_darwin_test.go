//go:build darwin && cgo && metal

package engine

import (
	"fmt"
	"math"
	"slices"
	"testing"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

// Compare the previous single submission and generic loops with the default
// schedule on the same weights, including the 32/128/256 attention boundaries.
func TestMetalDenseScheduleExact(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	t.Setenv("GOPHERLLM_METAL_DENSE_FUSED_ATTENTION", "1")
	t.Setenv("GOPHERLLM_METAL_DENSE_SINGLE_ATTENTION_TILE", "1")
	t.Setenv("GOPHERLLM_METAL_DENSE_FUSED_RESIDUAL_NORM", "1")
	for _, dim := range []int{768, 1024, 2560, 3072, 4096, 5120} {
		t.Run(fmt.Sprint(dim), func(t *testing.T) {
			c, _, w := metalResidualNormFixture(t, "qwen3", dim)
			// Reuse the two layer fixtures to exercise early submission.
			w.Layers = slices.Repeat(w.Layers, 4)
			c.NLayers = len(w.Layers)
			cache, buf := metalPrefillBuffer(t, c, 257)
			for i := range cache.K {
				copy(cache.K[i], metalTestVector(len(cache.K[i])))
				copy(cache.V[i], metalTestVector(len(cache.V[i])))
			}
			for _, pos := range []int{7, 8, 31, 32, 127, 128, 255, 256, 129} {
				var logits, want []float32
				for _, mode := range []string{"0", ""} {
					t.Setenv("GOPHERLLM_METAL_DENSE_UNROLL", mode)
					t.Setenv("GOPHERLLM_METAL_DENSE_OVERLAP", mode)
					var next uint32
					if !tryMetalDenseStep(c, w, cache, buf, uint32(pos%16), pos, &logits, nil, 1, &next) {
						t.Fatal("dense decode unavailable:", MetalError())
					}
					if next != argmaxFiniteToken(logits) {
						t.Fatalf("greedy token differs from logits at position %d", pos)
					}
					state := append(slices.Clone(logits), buf.X...)
					state = append(state, buf.XN...)
					for i := range cache.K {
						state = append(state, cache.K[i][pos*c.KVDim:(pos+1)*c.KVDim]...)
						state = append(state, cache.V[i][pos*c.KVDim:(pos+1)*c.KVDim]...)
					}
					if mode == "0" {
						want = state
					} else {
						metalDenseMemoryExact(t, fmt.Sprintf("position %d", pos), state, want)
					}
				}
			}
		})
	}
}

// Each lane visits three blocks at 768 columns, so its last block has no
// partner. The wider cases exercise the two Ministral input widths.
func TestMetalDenseQ8GateExact(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	t.Setenv("GOPHERLLM_METAL_DENSE_VECTOR", "1")
	for _, dim := range []int{768, 3072, 5120} {
		t.Run(fmt.Sprint(dim), func(t *testing.T) {
			c, _, w := metalResidualNormFixture(t, "ministral", dim)
			gate, g := metalQ8Fixture(t, c.HiddenDim, dim, 124)
			up, u := metalQ8Fixture(t, c.HiddenDim, dim, 125)
			gate.Metal, up.Metal = &MetalWeight{q8: g}, &MetalWeight{q8: u}
			w.Layers[0].W1, w.Layers[0].W3 = gate, up
			run := func(fused string) []float32 {
				t.Setenv("GOPHERLLM_METAL_DENSE_FUSED_GATE", fused)
				cache, buf := metalPrefillBuffer(t, c, 4)
				var logits, state []float32
				for _, pos := range []int{0, 1, 2, 1, 2, 3} {
					if !tryMetalDenseDecodeOutput(c, w, cache, buf, uint32(pos), pos, &logits) {
						t.Fatal("dense Q8_0 decode inactive:", MetalError())
					}
					state = append(state, logits...)
					state = append(state, buf.X...)
					state = append(state, buf.XN...)
				}
				return state
			}
			metalDenseMemoryExact(t, "fused Q8_0 gate", run("1"), run("0"))
		})
	}
}

func TestMetalMinistralDecode(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	forceExactMetalReference(t)
	t.Setenv("GOPHERLLM_METAL_DENSE_VECTOR", "1")
	t.Setenv("GOPHERLLM_METAL_DENSE_Q4_WORD_HEADER", "1")
	t.Setenv("GOPHERLLM_METAL_DENSE_Q4_SPLIT_SUM", "1")
	for _, dim := range []int{768, 3072, 5120, 6656} {
		t.Run(fmt.Sprint(dim), func(t *testing.T) {
			c, _, w := metalResidualNormFixture(t, "ministral", dim)
			if dim == 6656 {
				// Reuse a wide Q4_K matrix for the Muse vocabulary projection.
				w.Output = w.Layers[0].W1
				c.VocabSize = w.Output.Rows
				w.TokenEmbd = w.Output
			} else {
				// A Q6_K vocabulary exercises the two submissions as well as the
				// alternate reduction. The 768-wide case has an odd block count.
				n, _ := GGMLTypeQ6_K.DataSize(dim)
				raw := w.Layers[0].WK.Raw[:n*c.VocabSize]
				head := &MetalWeight{q6: metalbackend.PrepareQ6K(raw, c.VocabSize, dim, false)}
				if head.q6 == nil {
					t.Fatal(MetalError())
				}
				t.Cleanup(func() { releaseMetalWeight(head) })
				w.Output = Weight{Raw: raw, Rows: c.VocabSize, Cols: dim, Type: GGMLTypeQ6_K, Metal: head}
			}
			run := func(mode, fused, concurrent string) []float32 {
				t.Setenv("GOPHERLLM_METAL_MINISTRAL_DECODE", mode)
				t.Setenv("GOPHERLLM_METAL_DENSE_FUSED_GATE", fused)
				t.Setenv("GOPHERLLM_METAL_DENSE_CONCURRENT", concurrent)
				cache, buf := metalPrefillBuffer(t, c, 16)
				wantRows := 4
				if mode == "1" {
					wantRows = 2
				}
				if got := metalDenseDefaultRows(c, w, cache, buf); got != wantRows {
					t.Fatalf("default SIMD groups = %d, want %d", got, wantRows)
				}
				var logits, state []float32
				for _, pos := range []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 6, 7} {
					var next uint32
					if !tryMetalDenseStep(c, w, cache, buf, uint32(pos), pos, &logits, nil, 1, &next) {
						t.Fatal("dense decode inactive:", MetalError())
					}
					if next != argmaxFiniteToken(logits) {
						t.Fatalf("greedy token differs from logits at position %d", pos)
					}
					state = append(state, logits...)
					state = append(state, buf.X...)
					state = append(state, buf.XN...)
					for i := range cache.K {
						state = append(state, cache.K[i][pos*c.KVDim:(pos+1)*c.KVDim]...)
						state = append(state, cache.V[i][pos*c.KVDim:(pos+1)*c.KVDim]...)
					}
				}
				return state
			}
			want, got := run("0", "1", "1"), run("1", "1", "1")
			if slices.Equal(got, want) {
				t.Fatal("specialized reduction did not change any FP32 values")
			}
			assertMetalFiniteClose(t, got, want)
			// At Muse width the separate Q4_K projections pair adjacent
			// rows, while the fused kernel pairs gate and up for one row.
			metalDenseMemoryExact(t, "separate gates", run("1", "0", "1"), got)
			metalDenseMemoryExact(t, "serial encoder", run("1", "1", "0"), got)
		})
	}
}

// Split sums change rounding. Use the common GPU/CPU numerical bound for
// complete decoder states rather than requiring the previous FP32 additions.
func TestMetalDenseQ4SplitSums(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	forceExactMetalReference(t)
	t.Setenv("GOPHERLLM_METAL_DENSE_VECTOR", "1")
	t.Setenv("GOPHERLLM_METAL_DENSE_FUSED_GATE", "1")
	for _, dim := range []int{256, 768, 3072} {
		for _, arch := range []string{"ministral", "qwen3"} {
			t.Run(fmt.Sprintf("%s/%d", arch, dim), func(t *testing.T) {
				c, _, w := metalResidualNormFixture(t, arch, dim)
				run := func(mode string) []float32 {
					t.Setenv("GOPHERLLM_METAL_DENSE_Q4_SPLIT_SUM", mode)
					cache, buf := metalPrefillBuffer(t, c, 32)
					var state, logits []float32
					for _, pos := range []int{0, 1, 2, 7, 8, 17, 9, 18} {
						if !tryMetalDenseDecodeOutput(c, w, cache, buf, uint32(pos%16), pos, &logits) {
							t.Fatal("dense decoder inactive:", MetalError())
						}
						state = append(state, logits...)
						state = append(state, buf.X...)
						state = append(state, buf.XN...)
						for i := range cache.K {
							state = append(state, cache.K[i][:((pos+1)*cache.PerPosKDim)]...)
							state = append(state, cache.V[i][:((pos+1)*cache.PerPosVDim)]...)
						}
					}
					return state
				}
				want, got := run("0"), run("1")
				assertMetalFiniteClose(t, got, want)
				var maxScaledError float64
				for i, v := range want {
					scaledError := math.Abs(float64(got[i]-v)) / math.Max(1, math.Abs(float64(v)))
					maxScaledError = math.Max(maxScaledError, scaledError)
				}
				t.Logf("maximum error / max(1, |reference|): %.8g", maxScaledError)
				t.Setenv("GOPHERLLM_METAL_DENSE_FUSED_GATE", "0")
				metalDenseMemoryExact(t, "separate/fused Q4 gate", run("1"), got)
			})
		}
	}
}

// Q6 fusion keeps each projection's addition order, including across streaming
// compaction. Check the residual, normalized vector and newly written KV bits.
func TestVoxtralMetalQ6FusedGateExact(t *testing.T) {
	cfg, w, state, rng := voxtralMetalDecoderFixture(t)
	t.Setenv("GOPHERLLM_METAL_DENSE_VECTOR", "1")
	reference := newVoxtralFastDecoder(cfg, w, state)
	optimized := newVoxtralFastDecoder(cfg, w, state)
	if reference == nil || optimized == nil {
		if reference != nil {
			reference.Close()
		}
		if optimized != nil {
			optimized.Close()
		}
		t.Fatal("Metal decoder inactive")
	}
	defer reference.Close()
	defer optimized.Close()
	a, b := reference.(*voxtralMetalDecoder), optimized.(*voxtralMetalDecoder)
	ka, va := make([]float32, 128), make([]float32, 128)
	kb, vb := make([]float32, 128), make([]float32, 128)
	ar, an := make([]float32, cfg.Decoder.HiddenSize), make([]float32, cfg.Decoder.HiddenSize)
	br, bn := make([]float32, cfg.Decoder.HiddenSize), make([]float32, cfg.Decoder.HiddenSize)
	for pos := 0; pos < a.capacity+9; pos++ {
		input := make([]float32, cfg.Decoder.HiddenSize)
		for i := range input {
			input[i] = float32(rng.NormFloat64()) * .2
		}
		t.Setenv("GOPHERLLM_METAL_DENSE_FUSED_GATE", "0")
		want, err := a.step(input, pos, true, ar, an)
		if err != nil {
			t.Fatal(err)
		}
		t.Setenv("GOPHERLLM_METAL_DENSE_FUSED_GATE", "1")
		got, err := b.step(input, pos, true, br, bn)
		if err != nil || got != want {
			t.Fatalf("position %d: token %d vs %d, error %v", pos, got, want, err)
		}
		metalDenseMemoryExact(t, "residual", br, ar)
		metalDenseMemoryExact(t, "normalized", bn, an)
		for layer := range w.Decoder.Layers {
			if !a.decoder.Cache(layer, a.physical-1, ka, va, false) || !b.decoder.Cache(layer, b.physical-1, kb, vb, false) {
				t.Fatal("KV readback failed")
			}
			metalDenseMemoryExact(t, "key", kb, ka)
			metalDenseMemoryExact(t, "value", vb, va)
		}
	}
}
