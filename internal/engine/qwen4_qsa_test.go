package engine

import (
	"math"
	"slices"
	"testing"
)

func qwen4QSAHeadFixture(positions int, f16 bool) qwen4QSAHeads {
	c := qwen4QSAConfig{Heads: 16, KVHeads: 2, HeadDim: 256, CacheF16: f16}
	width := c.KVHeads * c.HeadDim * 2
	cache := new(qwen4QSACache)
	values := make([]float32, width)
	for pos := range positions {
		for i := range values {
			values[i] = float32((pos*37+i*21)%91-45) / 39
		}
		if f16 {
			f32ToF16Row(qwen4QSAWriteRow(&cache.pages16, pos, width), values)
		} else {
			copy(qwen4QSAWriteRow(&cache.pages, pos, width), values)
		}
	}
	q := make([]float32, c.Heads*c.HeadDim*2)
	for i := range q {
		q[i] = float32((i*33)%37-18) / 32
	}
	return qwen4QSAHeads{
		config: c, cache: cache, q: q, out: make([]float32, c.Heads*c.HeadDim),
		scores: make([]float32, c.Heads*positions), n: positions, scale: 1.0 / 16,
	}
}

func TestQwen4QSAParallelHeadsMatchSerial(t *testing.T) {
	setPerformanceThreads(t, 4)
	for _, f16 := range []bool{false, true} {
		task := qwen4QSAHeadFixture(257, f16)
		var scratch qwen4QSAScratch
		task.scores = scratch.scoreBuffer(task.n, 1)
		task.runRows(0, task.config.Heads)
		want := slices.Clone(task.out)
		task.scores, task.stride = scratch.scoreBuffer(task.n, task.config.Heads), task.n
		parallelChunksTask(task.config.Heads, &task)
		if !slices.Equal(want, task.out) {
			t.Fatalf("parallel attention differs from serial with f16=%t", f16)
		}
	}
}

func TestQwen4QSAScoreBufferGrowth(t *testing.T) {
	const heads, positions = 16, 5*qwen4QSAPage + 1
	var scratch qwen4QSAScratch
	grow := func() {
		for n := 1; n <= positions; n++ {
			rows := 1
			if n >= 256 {
				rows = heads
			}
			scores := scratch.scoreBuffer(n, rows)
			if len(scores) != n*rows {
				t.Fatalf("n=%d rows=%d: got %d scores", n, rows, len(scores))
			}
		}
	}
	// Four serial pages, then parallel rows at 256, 257 and 321.
	if allocs := testing.AllocsPerRun(10, func() {
		scratch.scores = nil
		grow()
	}); allocs > 7 {
		t.Fatalf("score buffer grew %g times, want at most 7", allocs)
	}
	if capacity, limit := cap(scratch.scores), 6*qwen4QSAPage*heads; capacity > limit {
		t.Fatalf("score buffer retained %d floats, want at most %d", capacity, limit)
	}
	if allocs := testing.AllocsPerRun(10, grow); allocs != 0 {
		t.Fatalf("replaying a shorter prefix and growing again allocated %g times", allocs)
	}
}

func BenchmarkQwen4QSAScoreBufferGrowth(b *testing.B) {
	for _, mode := range []string{"exact", "paged"} {
		b.Run(mode, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				var scratch qwen4QSAScratch
				for n := 1; n <= 512; n++ {
					rows := 1
					if n >= 256 {
						rows = 16
					}
					if mode == "exact" {
						ensureLenNoClear(&scratch.scores, n*rows)
					} else {
						scratch.scoreBuffer(n, rows)
					}
				}
			}
		})
	}
}

func BenchmarkQwen4QSAHeads(b *testing.B) {
	setPerformanceThreads(b, 8)
	task := qwen4QSAHeadFixture(2048, false)
	b.Run("serial", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			task.runRows(0, task.config.Heads)
		}
	})
	b.Run("parallel", func(b *testing.B) {
		task.stride = task.n
		b.ReportAllocs()
		for b.Loop() {
			parallelChunksTask(task.config.Heads, &task)
		}
	})
}

func TestQwen4QSAKeepsBestPoolAndTail(t *testing.T) {
	c := qwen4QSAConfig{
		Heads: 2, KVHeads: 1, HeadDim: 1, RMSEps: 1e-6,
		IndexHeads: 1, IndexDim: 1, IndexPool: 2, IndexTopK: 2,
	}
	ln3 := float32(math.Log(3))
	w := qwen4QSALayer{
		Q: Weight{F32: []float32{0, 0, 0, 0, 0, 0, 0, ln3}},
		K: Weight{F32: []float32{0, 0}}, V: Weight{F32: []float32{1, 0}},
		O:      Weight{F32: []float32{1, 0, 0, 1}},
		IndexQ: Weight{F32: []float32{0, 1}},
		IndexK: Weight{F32: []float32{0, 1}},
		QNorm:  []float32{1}, KNorm: []float32{1},
		IndexQNorm: []float32{1}, IndexKNorm: []float32{1},
	}
	steps := []struct {
		input    [2]float32
		selected []int
		mean     float32
	}{
		{input: [2]float32{1, 1}, mean: 1},
		{input: [2]float32{3, 1}, mean: 2},
		{input: [2]float32{10, -1}, mean: 14.0 / 3},
		{input: [2]float32{14, -1}, selected: []int{2, 3}, mean: 12},
		{input: [2]float32{8, 1}, selected: []int{0, 1, 4}, mean: 4},
		{input: [2]float32{16, 1}, selected: []int{0, 1}, mean: 2},
	}
	var cache qwen4QSACache
	var scratch qwen4QSAScratch
	var out [2]float32
	for pass := range 2 {
		for pos, step := range steps {
			if err := qwen4QSAStep(c, &w, &cache, &scratch, step.input[:], out[:], pos); err != nil {
				t.Fatalf("pass %d position %d: %v", pass, pos, err)
			}
			if !slices.Equal(scratch.positions, step.selected) {
				t.Fatalf("pass %d position %d: select %v, want %v", pass, pos, scratch.positions, step.selected)
			}
			secondGate := float32(0.75)
			if step.input[1] < 0 {
				secondGate = 0.25
			}
			want := [2]float32{step.mean / 2, step.mean * secondGate}
			for i := range out {
				if !finite32(out[i]) || math.Abs(float64(out[i]-want[i])) > 1e-6 {
					t.Fatalf("pass %d position %d: output %v, want %v", pass, pos, out, want)
				}
			}
		}
		cache.reset()
	}
	if err := qwen4QSAStep(c, &w, &cache, &scratch, steps[0].input[:], out[:], 1); err == nil {
		t.Fatal("accepted an unwritten position after resetting the cache")
	}
}

func TestQwen4QSAPoolsBeforeNormalizationAndRotation(t *testing.T) {
	c := qwen4QSAConfig{
		Heads: 1, KVHeads: 1, HeadDim: 4, RopeDim: 2, RopeTheta: 10000, RMSEps: 0.1,
		IndexHeads: 1, IndexDim: 4, IndexPool: 2, IndexTopK: 16,
	}
	w := qwen4QSALayer{
		IndexK:     Weight{F32: []float32{1, 0, 0, 1, 1, 1, 1, -1}},
		IndexKNorm: []float32{1, 2, 3, 4},
	}
	var cache qwen4QSACache
	var scratch qwen4QSAScratch
	for pos, input := range [][2]float32{{0, 0}, {0, 0}, {4, 0}, {0, 2}} {
		rope := scratch.prepareRope(c, pos, false)
		qwen4QSAIndex(c, &w, &cache, &scratch, input[:], pos, rope)
	}
	got := qwen4QSAReadRow(cache.indexPages, 1, c.IndexDim)
	// The raw key mean is [2,1,3,1]. First apply learned RMS weights,
	// then rotate the first pair using the block's first position (two).
	rms := math.Sqrt(15.0/4 + 0.1)
	s, co := math.Sincos(2)
	want := []float64{2 * (co - s) / rms, 2 * (s + co) / rms, 9 / rms, 4 / rms}
	for i := range got {
		if !finite32(got[i]) || math.Abs(float64(got[i])-want[i]) > 1e-6 {
			t.Fatalf("pooled key %v, want %v", got, want)
		}
	}
}

func TestQwen4QSAPagedSoftmax(t *testing.T) {
	var pages [][]float32
	for pos := range 2*qwen4QSAPage + 1 {
		row := qwen4QSAWriteRow(&pages, pos, 4)
		row[0], row[1] = float32(pos), -1
		row[2], row[3] = float32(pos)/10, 2
	}
	if len(pages) != 3 {
		t.Fatalf("allocated %d pages, want 3", len(pages))
	}
	positions := []int{0, qwen4QSAPage - 1, qwen4QSAPage, 2 * qwen4QSAPage}
	got, scores := make([]float32, 2), make([]float32, len(positions))
	qwen4QSAHead(got, []float32{1, 1}, pages, scores, positions, 2, 0, 0.05, DotF32, AxpyF32)
	var sum, weighted float64
	for _, pos := range positions {
		v := math.Exp((float64(pos) - 1) * 0.05)
		sum += v
		weighted += v * float64(pos) / 10
	}
	if !finite32(got[0]) || !finite32(got[1]) || math.Abs(float64(got[0])-weighted/sum) > 2e-6 || math.Abs(float64(got[1])-2) > 1e-6 {
		t.Fatalf("softmax output %v, want [%g 2]", got, weighted/sum)
	}
}

func TestQwen4QSAF16RoundsOnlyCachedKeysAndValues(t *testing.T) {
	c := qwen4QSAConfig{
		Heads: 1, KVHeads: 1, HeadDim: 1, RMSEps: 1e-6,
		IndexHeads: 1, IndexDim: 1, IndexPool: 2, IndexTopK: 2, CacheF16: true,
	}
	identity := Weight{F32: []float32{1}}
	w := qwen4QSALayer{
		Q: Weight{F32: []float32{0, 0}}, K: identity, V: identity, O: identity,
		IndexQ: identity, IndexK: identity,
		QNorm: []float32{1}, KNorm: []float32{1.12345},
		IndexQNorm: []float32{1}, IndexKNorm: []float32{1.12345},
	}
	var cache qwen4QSACache
	var scratch qwen4QSAScratch
	var output [1]float32
	input := []float32{1.12345}
	for pos := range 2 {
		if err := qwen4QSAStep(c, &w, &cache, &scratch, input, output[:], pos); err != nil {
			t.Fatal(err)
		}
	}
	if len(cache.pages) != 0 || len(cache.pages16) != 1 || len(cache.indexPages) != 1 {
		t.Fatal("half-precision KV and full-precision index pages were not kept separately")
	}
	kv := qwen4QSAReadRow(cache.pages16, 1, 2)
	index := qwen4QSAReadRow(cache.indexPages, 0, 1)
	if kv[0] != F32ToF16(index[0]) || F16ToF32(kv[0]) == index[0] || kv[1] != F32ToF16(input[0]) {
		t.Fatalf("cached K/V %v, index %v, input %v", kv, index, input)
	}
	if want := 0.5 * F16ToF32(kv[1]); output[0] != want {
		t.Fatalf("output %g, want half the rounded value %g", output[0], want)
	}
}
