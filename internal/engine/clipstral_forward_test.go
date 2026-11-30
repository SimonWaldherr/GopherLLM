package engine

import (
	"math/rand"
	"testing"
)

func TestClipstralPackedCPUEOS(t *testing.T) {
	const dim = 32
	rng := rand.New(rand.NewSource(732))
	weight := func() Weight {
		values := randomVec(rng, dim*dim)
		ScaleF32(values, 0.1)
		return Weight{Rows: dim, Cols: dim, F32: values}
	}
	norm := make([]float32, dim)
	for i := range norm {
		norm[i] = 0.8 + float32(i)/100
	}
	block := clipstralBlock{norm: norm, ffnNorm: norm,
		q: weight(), k: weight(), v: weight(), o: weight(), gate: weight(), up: weight(), down: weight()}
	cfg := clipstralTowerConfig{dim: dim, hidden: dim, heads: 4, headDim: 8, eps: 1e-5, theta: 10000}
	tower := clipstralTower{config: cfg, blocks: []clipstralBlock{block, block}}
	ends := []uint32{1, 4, 11, 13}
	n := int(ends[len(ends)-1])
	var packed, local clipstralBatch
	packed.resize(n, dim)
	copy(packed.flat, randomVec(rng, n*dim))
	var scratch clipstralScratch
	want := make([]float32, len(ends)*dim)
	starts := make([]uint32, n)
	start, longest := 0, 0
	for i, end := range ends {
		count := int(end) - start
		longest = max(longest, count)
		local.resize(count, dim)
		copy(local.flat, packed.flat[start*dim:int(end)*dim])
		if err := tower.forwardCPU(t.Context(), &scratch, &local, scratch.prepareRoPE(count, cfg.headDim, cfg.theta, 0), true, nil); err != nil {
			t.Fatal(err)
		}
		copy(want[i*dim:], local.rows[count-1])
		for row := start; row < int(end); row++ {
			starts[row] = uint32(start)
		}
		start = int(end)
	}
	rope := scratch.prepareRoPE(longest, cfg.headDim, cfg.theta, 0)
	rope.starts = starts
	if err := tower.forwardCPU(t.Context(), &scratch, &packed, rope, true, ends); err != nil {
		t.Fatal(err)
	}
	for i, end := range ends {
		for j, got := range packed.rows[end-1] {
			if expected := want[i*dim+j]; !finite32(got) || abs32(got-expected) > 1e-5 {
				t.Fatalf("sequence %d channel %d: got %g, want %g", i, j, got, expected)
			}
		}
	}
}
