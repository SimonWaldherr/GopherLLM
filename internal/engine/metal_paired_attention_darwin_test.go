//go:build darwin && cgo && metal

package engine

import (
	"fmt"
	"math/rand"
	"testing"
)

func TestMetalDensePairedAttentionParity(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	forceExactMetalReference(t)
	for _, kvHeads := range []int{1, 2} {
		t.Run(fmt.Sprintf("%dKVHeads", kvHeads), func(t *testing.T) {
			cfg, _, w := metalResidualNormFixture(t, "ministral", 256)
			cfg.NKVHeads, cfg.KVDim, cfg.KVMul = kvHeads, kvHeads*cfg.HeadDim, cfg.NHeads/kvHeads
			cfg.SlidingWindow = 1055
			if kvHeads == 2 {
				for i := range w.Layers {
					l := &w.Layers[i]
					for _, projection := range []*Weight{&l.WK, &l.WV} {
						raw := projection.Raw
						projection.Raw = append(raw[:len(raw):len(raw)], raw...)
						projection.Rows *= 2
					}
				}
			}
			cache, buffer := metalPrefillBuffer(t, cfg, 1152)
			// Give each K/V head and position a distinct, populated prefix.
			rng := rand.New(rand.NewSource(77830))
			for i := range cache.K {
				for j := range cache.K[i] {
					cache.K[i][j] = rng.Float32() - 0.5
					cache.V[i][j] = rng.Float32() - 0.5
				}
			}
			for _, concurrent := range []string{"0", "1"} {
				t.Setenv("GOPHERLLM_METAL_DENSE_CONCURRENT", concurrent)
				for _, pos := range []int{511, 512, 991, 992, 1055, 1151} {
					var want string
					var logits []float32
					for _, mode := range []string{"0", "1"} {
						t.Setenv("GOPHERLLM_METAL_DENSE_PAIRED_ATTENTION", mode)
						t.Setenv("GOPHERLLM_METAL_DENSE_PARALLEL_MAX", mode)
						t.Setenv("GOPHERLLM_METAL_DENSE_Q4_WORD_HEADER", mode)
						if !tryMetalDenseDecodeOutput(cfg, w, cache, buffer, uint32(pos%cfg.VocabSize), pos, &logits) {
							t.Fatal("dense decode unavailable", MetalError())
						}
						values := [][]float32{buffer.X, buffer.XN, logits}
						for layer := range cache.K {
							values = append(values, cache.K[layer][pos*cache.PerPosKDim:(pos+1)*cache.PerPosKDim],
								cache.V[layer][pos*cache.PerPosVDim:(pos+1)*cache.PerPosVDim])
						}
						got := ministralDecodeFloatDigest(t, values...)
						if mode == "0" {
							want = got
						} else if want != got {
							t.Fatalf("position %d, concurrent=%s: residual, logits or KV bits changed", pos, concurrent)
						}
					}
				}
			}
		})
	}
}

func TestMetalDenseWideAttentionParity(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	t.Setenv("GOPHERLLM_METAL_DENSE_PAIRED_ATTENTION", "1")
	cfg, _, weights := metalResidualNormFixture(t, "ministral", 256)
	cfg.SlidingWindow = 768
	cache, buffer := metalPrefillBuffer(t, cfg, 800)
	rng := rand.New(rand.NewSource(8192))
	for i := range cache.K {
		for j := range cache.K[i] {
			cache.K[i][j], cache.V[i][j] = rng.Float32()-0.5, rng.Float32()-0.5
		}
	}
	for _, pos := range []int{511, 512, 767, 768, 793} {
		var logits [2][]float32
		for i, mode := range []string{"0", "1"} {
			t.Setenv("GOPHERLLM_METAL_DENSE_WIDE_ATTENTION", mode)
			if !tryMetalDenseDecodeOutput(cfg, weights, cache, buffer, uint32(pos%cfg.VocabSize), pos, &logits[i]) {
				t.Fatal("dense decode unavailable:", MetalError())
			}
		}
		checkAttentionRelativeL2(t, logits[1], logits[0])
		if argmaxFiniteToken(logits[1]) != argmaxFiniteToken(logits[0]) {
			t.Fatalf("greedy token differs at position %d", pos)
		}
	}
}
