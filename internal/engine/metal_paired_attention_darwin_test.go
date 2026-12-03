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

func TestMetalDenseAttentionTileParity(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	t.Setenv("GOPHERLLM_METAL_DENSE_PAIRED_ATTENTION", "1")
	t.Setenv("GOPHERLLM_METAL_DENSE_F16_KV", "1")
	t.Setenv("GOPHERLLM_METAL_DENSE_SHARED_KV", "1")
	cfg, _, weights := metalResidualNormFixture(t, "ministral", 256)
	cfg.SlidingWindow = 768
	const capacity = 800
	for _, tc := range []struct {
		name   string
		format kvFormat
	}{{"FP32", kvF32}, {"FP16", kvF16}} {
		t.Run(tc.name, func(t *testing.T) {
			cache := newKVCacheWithFormat(cfg.NLayers, cfg.KVDim, cfg.KVDim, capacity, tc.format)
			buffer := NewDecodeBuffer(cfg, cfg.HeadDim, cfg.NKVHeads, cfg.ValueDim)
			t.Cleanup(func() {
				if buffer.metalDense != nil {
					buffer.metalDense.close()
				}
			})
			rng := rand.New(rand.NewSource(8192))
			k, v := make([]float32, cfg.KVDim), make([]float32, cfg.KVDim)
			for layer := range cfg.NLayers {
				for pos := range capacity {
					for i := range k {
						k[i], v[i] = rng.Float32()-0.5, rng.Float32()-0.5
					}
					cache.storeKV(layer, pos, k, v)
				}
			}
			for _, pos := range []int{511, 512, 767, 768, 793} {
				var logits [3][]float32
				for i, mode := range [][2]string{{"0", "0"}, {"1", "0"}, {"0", "1"}} {
					t.Setenv("GOPHERLLM_METAL_DENSE_WIDE_ATTENTION", mode[0])
					t.Setenv("GOPHERLLM_METAL_DENSE_MID_ATTENTION", mode[1])
					if !tryMetalDenseDecodeOutput(cfg, weights, cache, buffer, uint32(pos%cfg.VocabSize), pos, &logits[i]) {
						t.Fatal("dense decode unavailable:", MetalError())
					}
				}
				for i := 1; i < len(logits); i++ {
					checkAttentionRelativeL2(t, logits[i], logits[0])
					if argmaxFiniteToken(logits[i]) != argmaxFiniteToken(logits[0]) {
						t.Fatalf("greedy token differs at position %d with schedule %d", pos, i)
					}
				}
			}
		})
	}
}
