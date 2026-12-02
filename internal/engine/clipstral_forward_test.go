package engine

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

func clipstralAttentionFixture(dim, queries, keys int) (a clipstralAttentionTask, out []float32) {
	rng := rand.New(rand.NewSource(95))
	makeBatch := func(rows int) (b clipstralBatch) {
		b.resize(rows, dim)
		for i := range b.flat {
			b.flat[i] = rng.Float32()*2 - 1
		}
		return b
	}
	q, k, v, result := makeBatch(queries), makeBatch(keys), makeBatch(keys), makeBatch(queries)
	return clipstralAttentionTask{q: q.rows, k: &k, out: result.rows, values: v.flat,
		dim: dim, head: 128, scale: float32(1 / math.Sqrt(128))}, result.flat
}

func TestClipstralAttentionTilesBitExact(t *testing.T) {
	if !hasFastDotF32x4 {
		t.Skip("four-query SIMD unavailable")
	}
	for _, shape := range []struct{ dim, queries, keys int }{
		{1024, 129, 513}, {256, 7, 4129}, {1024, 5, 257}, {256, 4, 128},
	} {
		t.Run(fmt.Sprintf("%dx%d-dim%d", shape.queries, shape.keys, shape.dim), func(t *testing.T) {
			a, out := clipstralAttentionFixture(shape.dim, shape.queries, shape.keys)
			a.positions = clipstralQueries{first: 13}
			heads := a.dim / a.head
			a.runRows(0, len(a.q)*heads)
			want := append([]float32(nil), out...)
			for i := range out {
				out[i] = -999
			}
			count := ((len(a.q) + 3) / 4) * heads
			tiles := clipstralAttentionTiles{clipstralAttentionTask: &a, bulkScores: true}
			tiles.runRows(1, min(3, count))
			for _, row := range a.out[:4] {
				for _, value := range row[:a.head] {
					if value != -999 {
						t.Fatalf("tile worker overwrote another worker's output: %g", value)
					}
				}
			}
			parallelChunksTask(count, tiles)
			for i, value := range out {
				if math.Float32bits(value) != math.Float32bits(want[i]) {
					t.Fatalf("row %d channel %d: tiled %g, baseline %g", i/a.dim, i%a.dim, value, want[i])
				}
			}
		})
	}
}

func BenchmarkClipstralCPUAttention(b *testing.B) {
	for _, keys := range []int{2304, 9216} {
		b.Run(fmt.Sprintf("128x%d", keys), func(b *testing.B) {
			a, _ := clipstralAttentionFixture(1024, 128, keys)
			a.run()
			b.ReportAllocs()
			for b.Loop() {
				a.run()
			}
		})
	}
}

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
