//go:build darwin && arm64 && !ios

package engine

import (
	"math"
	"math/rand"
	"slices"
	"strconv"
	"testing"
)

// Q4_K_M and Q8_0 models with the same geometry use the same FP32 KV
// attention once Q/K/V projection has finished.
func ministralF32AttentionFixture(positions int) (Config, *KVCache, *DecodeBuffer) {
	cfg := Config{NHeads: 32, NKVHeads: 8, HeadDim: 128, ValueDim: 128, KVMul: 4, AttentionScale: 0.0883883476}
	cache := NewKVCache(1, cfg.NKVHeads*cfg.HeadDim, cfg.NKVHeads*cfg.ValueDim, positions)
	rng := rand.New(rand.NewSource(8472))
	for _, row := range [][]float32{cache.K[0], cache.V[0]} {
		for i := range row {
			row[i] = rng.Float32()*2 - 1
		}
	}
	buf := &DecodeBuffer{Q: randomVec(rng, cfg.NHeads*cfg.HeadDim), AttnOut: make([]float32, cfg.NHeads*cfg.ValueDim)}
	return cfg, cache, buf
}

func TestMinistralF32AttentionSchedule(t *testing.T) {
	setPerformanceThreads(t, 8)
	const start = 3
	cfg, cache, buf := ministralF32AttentionFixture(start + 1024)
	for _, span := range []int{32, 95, 96, 127, 128, 257, 1024} {
		if got := shouldParallelGroupedGQAAttention(cache, &cfg, span); got != (span >= 96) {
			t.Fatalf("span %d: grouped parallel dispatch = %t", span, got)
		}
		pos := start + span - 1
		clear(buf.AttnOut)
		if span < 128 {
			attendHeadGroupsRange(&cfg, cache, buf, 0, pos, start, cfg.AttentionScale, cfg.KVMul, 0, cfg.NKVHeads)
		} else {
			parallelAttendHeads(cfg, LayerWeights{}, cache, buf, 0, pos, start, cfg.AttentionScale, cfg.KVMul)
		}
		want := slices.Clone(buf.AttnOut)
		clear(buf.AttnOut)
		parallelAttendHeadGroups(cfg, cache, buf, 0, pos, start, cfg.AttentionScale, cfg.KVMul)
		for i, v := range want {
			if math.Float32bits(buf.AttnOut[i]) != math.Float32bits(v) {
				t.Fatalf("span %d, output %d: got %g, want %g", span, i, buf.AttnOut[i], v)
			}
		}
	}
}

func BenchmarkMinistralF32AttentionSchedule(b *testing.B) {
	for _, span := range []int{64, 96, 128, 256, 512, 1024} {
		b.Run("ctx"+strconv.Itoa(span), func(b *testing.B) {
			cfg, cache, buf := ministralF32AttentionFixture(span)
			b.Run("serial", func(b *testing.B) {
				for b.Loop() {
					clear(buf.AttnOut)
					attendHeadGroupsRange(&cfg, cache, buf, 0, span-1, 0, cfg.AttentionScale, cfg.KVMul, 0, cfg.NKVHeads)
				}
			})
			b.Run("grouped", func(b *testing.B) {
				for b.Loop() {
					clear(buf.AttnOut)
					parallelAttendHeadGroups(cfg, cache, buf, 0, span-1, 0, cfg.AttentionScale, cfg.KVMul)
				}
			})
			b.Run("separate", func(b *testing.B) {
				for b.Loop() {
					clear(buf.AttnOut)
					parallelAttendHeads(cfg, LayerWeights{}, cache, buf, 0, span-1, 0, cfg.AttentionScale, cfg.KVMul)
				}
			})
		})
	}
}
