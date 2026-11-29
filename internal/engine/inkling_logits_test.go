package engine

import (
	"math"
	"math/rand"
	"runtime"
	"slices"
	"testing"
)

func TestInklingLogitSoftcapMatchesScalar(t *testing.T) {
	setPerformanceThreads(t, 4)
	var scratch inklingScratch
	for _, size := range []int{33, 32*1024 + 1, 200058} {
		source := inklingTestLogits(size)
		copy(source, []float32{float32(math.Inf(-1)), float32(math.Inf(1)), float32(math.NaN()), -270, 270})
		want := slices.Clone(source)
		softcapF32(want, 30)
		scratch.softcapLogits(source, 30)
		for i, got := range source {
			if math.Float32bits(got) != math.Float32bits(want[i]) {
				t.Fatalf("size %d, logit %d: got %g, want %g", size, i, got, want[i])
			}
		}
	}
}

func BenchmarkInklingLogitSoftcap(b *testing.B) {
	const cap = 30
	source := inklingTestLogits(200058)
	b.Run("serial", func(b *testing.B) {
		logits := make([]float32, len(source))
		b.ReportAllocs()
		for b.Loop() {
			copy(logits, source)
			softcapF32(logits, cap)
		}
	})
	b.Run("parallel", func(b *testing.B) {
		setPerformanceThreads(b, runtime.GOMAXPROCS(0))
		logits := make([]float32, len(source))
		var scratch inklingScratch
		b.ReportAllocs()
		for b.Loop() {
			copy(logits, source)
			scratch.softcapLogits(logits, cap)
		}
	})
}

func inklingTestLogits(size int) []float32 {
	rng := rand.New(rand.NewSource(592))
	logits := make([]float32, size)
	for i := range logits {
		logits[i] = float32(10 * rng.NormFloat64())
	}
	return logits
}
