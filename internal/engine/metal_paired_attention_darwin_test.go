//go:build darwin && cgo && metal

package engine

import (
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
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
			modes := [][2]string{{"0", "0"}, {"1", "0"}, {"0", "1"}}
			if tc.format == kvF16 {
				modes = append(modes, [2]string{"0", "128"})
			}
			for _, pos := range []int{511, 512, 767, 768, 793} {
				logits := make([][]float32, len(modes))
				for i, mode := range modes {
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

func TestMetalLittleBitAttentionTileParity(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	if !metalDenseDecodeEnabled {
		t.Skip("resident Metal decode disabled")
	}
	t.Setenv("GOPHERLLM_METAL_LITTLEBIT_RESIDENT", "1")
	t.Setenv("GOPHERLLM_METAL_DENSE_PAIRED_ATTENTION", "1")
	fixture := newLittleBitModelFixture(t, 256, 288, 2, 2, 1, 35, 7, 2, true)
	path := filepath.Join(t.TempDir(), "littlebit.gguf")
	if err := os.WriteFile(path, writeLittleBitFixture(t, fixture.meta, fixture.packed), 0600); err != nil {
		t.Fatal(err)
	}
	runner, _, err := RunnerFromPathWithOptions(path, LoadOptions{UseMetal: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { runner.Close() })
	config := runner.Config()
	const capacity = 801
	cache, buffer := metalPrefillBuffer(t, config, capacity)
	rng := rand.New(rand.NewSource(8192))
	for layer := range cache.K {
		for i := range cache.K[layer] {
			cache.K[layer][i], cache.V[layer][i] = rng.Float32()-0.5, rng.Float32()-0.5
		}
	}
	modes := []struct{ wide, mid string }{{"0", "0"}, {"0", "1"}, {"1", "0"}}
	changed := make([]bool, len(modes))
	for _, pos := range []int{511, 512, 767, 768, capacity - 1} {
		var logits []float32
		var reference, referenceHidden []float32
		for i, mode := range modes {
			t.Setenv("GOPHERLLM_METAL_DENSE_WIDE_ATTENTION", mode.wide)
			t.Setenv("GOPHERLLM_METAL_DENSE_MID_ATTENTION", mode.mid)
			if !tryMetalDenseDecode(config, runner.standard, cache, buffer, uint32(pos%config.VocabSize), pos) {
				t.Fatal("LittleBit dense decode unavailable:", MetalError())
			}
			ProjectLogitsInto(config, runner.standard, buffer, &logits)
			if i == 0 {
				reference, referenceHidden = slices.Clone(logits), slices.Clone(buffer.XN)
				continue
			}
			checkAttentionRelativeL2(t, buffer.XN, referenceHidden)
			checkAttentionRelativeL2(t, logits, reference)
			if argmaxFiniteToken(logits) != argmaxFiniteToken(reference) {
				t.Fatalf("greedy token differs at position %d with schedule %d", pos, i)
			}
			changed[i] = changed[i] || !slices.Equal(referenceHidden, buffer.XN)
		}
	}
	for i := 1; i < len(changed); i++ {
		if !changed[i] {
			t.Fatalf("schedule %d never changed the FP32 reduction", i)
		}
	}
}

func TestMetalDenseSingleAttentionTileParity(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	t.Setenv("GOPHERLLM_METAL_DENSE_FUSED_ATTENTION", "1")
	t.Setenv("GOPHERLLM_METAL_DENSE_SHARED_KV", "1")
	t.Setenv("GOPHERLLM_METAL_DENSE_F16_KV", "1")
	cfg, _, weights := metalResidualNormFixture(t, "ministral", 256)
	cfg.SlidingWindow = 31
	for _, tc := range []struct {
		name   string
		format kvFormat
	}{{"FP32", kvF32}, {"FP16", kvF16}} {
		t.Run(tc.name, func(t *testing.T) {
			const capacity = 40
			cache := newKVCacheWithFormat(cfg.NLayers, cfg.KVDim, cfg.KVDim, capacity, tc.format)
			buffer := NewDecodeBuffer(cfg, cfg.HeadDim, cfg.NKVHeads, cfg.ValueDim)
			t.Cleanup(func() {
				if buffer.metalDense != nil {
					buffer.metalDense.close()
				}
			})
			rng := rand.New(rand.NewSource(334))
			keys, values := make([]float32, cfg.KVDim), make([]float32, cfg.KVDim)
			for layer := range cfg.NLayers {
				for pos := range capacity {
					for i := range keys {
						keys[i], values[i] = rng.Float32()-0.5, rng.Float32()-0.5
					}
					cache.storeKV(layer, pos, keys, values)
				}
			}
			for _, pos := range []int{0, 15, 31, 32, 39} {
				var logits []float32
				var control string
				for _, mode := range []string{"0", "1"} {
					t.Setenv("GOPHERLLM_METAL_DENSE_SINGLE_ATTENTION_TILE", mode)
					if !tryMetalDenseDecodeOutput(cfg, weights, cache, buffer, uint32(pos%cfg.VocabSize), pos, &logits) {
						t.Fatal("dense decode unavailable:", MetalError())
					}
					digest := ministralDecodeFloatDigest(t, buffer.X, buffer.XN, logits)
					if mode == "0" {
						control = digest
					} else if control != digest {
						t.Fatalf("position %d: single tile changed residual or logits", pos)
					}
				}
			}
		})
	}
}
