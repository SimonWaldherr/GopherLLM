package engine

import (
	"math"
	"math/rand"
	"testing"
)

func TestClipstralAxisRoPEMatchesDirectPhases(t *testing.T) {
	const n, width, height, head, theta = 27, 4, 3, 128, 10000
	var scratch clipstralScratch
	check := func(phases []float32, row, pair, pos int, freq float32) {
		t.Helper()
		sin, cos := math.Sincos(float64(float32(pos) * freq))
		base := row*head + 2*pair
		if phases[base] != float32(cos) || phases[base+1] != float32(sin) {
			t.Fatalf("row %d pair %d: phases %v, want %g/%g", row, pair, phases[base:base+2], cos, sin)
		}
	}
	spatial := scratch.prepareRoPE(n, head, theta, width)
	for row := range n {
		for pair := range head / 2 {
			pos, index := row/width, 2*pair
			if pair >= head/4 {
				pos, index = row%width, 2*(pair-head/4)+1
			}
			check(spatial.cosSin, row, pair, pos, float32(1/math.Pow(theta, float64(2*index)/head)))
		}
	}
	temporal := scratch.temporalRoPE(n, height, width, clipstralTowerConfig{headDim: head, theta: theta})
	const spatialPairs = (head / 2) / 3
	const temporalPairs = head/2 - 2*spatialPairs
	for row := range n {
		for pair := range head / 2 {
			pos, index, pairs := row/(height*width), pair, temporalPairs
			if pair >= temporalPairs {
				pos, index, pairs = (row/width)%height, (pair-temporalPairs)%spatialPairs, spatialPairs
			}
			if pair >= temporalPairs+spatialPairs {
				pos = row % width
			}
			check(temporal.cosSin, row, pair, pos, float32(math.Pow(theta, -float64(index)/float64(pairs))))
		}
	}
}

func BenchmarkClipstralRotaryPhases(b *testing.B) {
	b.Run("Image448", func(b *testing.B) {
		var scratch clipstralScratch
		scratch.prepareRoPE(32*18, 128, 10000, 32)
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			scratch.prepareRoPE(32*18, 128, 10000, 32)
		}
	})
	b.Run("Video16x224", func(b *testing.B) {
		var scratch clipstralScratch
		config := clipstralTowerConfig{headDim: 128, theta: 10000}
		scratch.temporalRoPE(16*5*8, 5, 8, config)
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			scratch.temporalRoPE(16*5*8, 5, 8, config)
		}
	})
}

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
