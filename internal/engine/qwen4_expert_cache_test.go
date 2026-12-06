package engine

import (
	"bytes"
	"math"
	"testing"
)

func TestQwen4ExpertCacheExactFallbackAndEviction(t *testing.T) {
	const dim, experts = 256, 3
	setPerformanceThreads(t, 3)
	packed, _ := iq4XSTestMatrix(experts*2*dim, dim)
	packed.fp32Input = true
	gate := ExpertWeight{Weight: packed, Input: dim, Output: dim, Experts: experts, StorageOutput: 2 * dim}
	up := gate
	up.RowOffset = dim
	down := moeDownWeightForTest(GGMLTypeQ4_K, dim, dim, experts)
	down.Weight.fp32Input = true
	router := make([]float32, experts*dim)
	router[0], router[dim+1], router[2*dim+2] = 1, 1, 1
	w := &SparseMoEWeights{
		Gate: gate, Up: up, Down: down, Router: Weight{F32: router},
		ExpertUsed: 2, NormalizeTopK: true, Scale: 1,
	}
	mapped := *w
	banks := []qwen4Layer{{moe: w}, {moe: &mapped}}
	expertBytes := int64(len(gate.Weight.Raw)+len(down.Weight.Raw)) / experts
	if cache := newQwen4ExpertCache(banks, 2*expertBytes-1); cache != nil {
		t.Fatal("cache enabled with less than one expert plane per layer")
	}
	// Attach only layer 0. Keep the independent mapped oracle unchanged.
	second := *w
	banks[1].moe = &second
	cache := newQwen4ExpertCache(banks, 2*expertBytes)
	if cache == nil || cache.reservedBytes != 2*expertBytes || cache.stats.allocatedBytes != 0 {
		t.Fatalf("unexpected reservation: %+v", cache)
	}
	first, reversed, replacement := make([]float32, dim), make([]float32, dim), make([]float32, dim)
	first[0], first[1] = 4, 3             // 0, 1
	reversed[0], reversed[1] = 3, 4       // 1, 0, still protect the existing expert
	replacement[1], replacement[2] = 4, 3 // 1, 2, replace expert 0
	var got, want DecodeBuffer
	for i, input := range [][]float32{first, first, reversed, replacement, replacement} {
		banks[0].forwardMoE(input, &got)
		sparseMoEForward(&mapped, input, &want)
		for j, expected := range want.Proj {
			if math.Float32bits(got.Proj[j]) != math.Float32bits(expected) {
				t.Fatalf("token %d output %d = %g, mapped output %g", i, j, got.Proj[j], expected)
			}
		}
	}
	stats := cache.stats
	if stats.hits != 2 || stats.misses != 8 || stats.admissions != 2 || stats.evictions != 1 ||
		stats.allocatedBytes != expertBytes || stats.copiedBytes != 2*expertBytes {
		t.Fatalf("unexpected cache counters: %+v", stats)
	}
	if banks[0].expertCache.gate[0] != nil || banks[0].expertCache.gate[1] == nil || banks[1].expertCache.arena != nil {
		t.Fatal("eviction did not replace expert 0 within its own layer")
	}
	for _, weight := range []ExpertWeight{w.Gate, w.Up, w.Down} {
		for expert := range experts {
			plane, _ := expertPlaneWeight(weight, expert)
			original, _ := expertBackingPlaneWeight(weight, expert)
			isCopy := &plane.Raw[0] != &original.Raw[0]
			if isCopy != (expert == 1) || !bytes.Equal(plane.Raw, original.Raw) {
				t.Fatalf("expert %d packed bytes or source differed", expert)
			}
		}
	}
}
