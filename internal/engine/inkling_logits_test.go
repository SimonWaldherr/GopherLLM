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
	for _, size := range []int{33, 32*1024 - 1, 32 * 1024, 32*1024 + 1, 200058} {
		source := inklingTestLogits(size)
		copy(source, []float32{float32(math.Inf(-1)), float32(math.Inf(1)), float32(math.NaN()), -270, 270})
		want := slices.Clone(source)
		softcapF32(want, 30)
		softcapLogits(source, 30)
		for i, got := range source {
			if math.Float32bits(got) != math.Float32bits(want[i]) {
				t.Fatalf("size %d, logit %d: got %g, want %g", size, i, got, want[i])
			}
		}
	}
}

func TestInklingGreedySoftcapMatchesMaterialized(t *testing.T) {
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	for _, cap := range []float32{math.SmallestNonzeroFloat32, .125, 30, math.MaxFloat32} {
		for _, logits := range [][]float32{
			{nan, 9 * cap, inf, -inf},
			{cap * .2, cap * .2, cap * .19},
			{0, -0, nan, -1},
			{-inf, -9 * cap, -1},
			{nan, nan},
			inklingTestLogits(200058),
		} {
			recent := []uint32{0, 0, 1, 2, 2, 5, uint32(len(logits) - 1), uint32(len(logits))}
			for _, penalty := range []float32{1, 1.1, math.MaxFloat32} {
				wantLogits := slices.Clone(logits)
				softcapF32(wantLogits, cap)
				applyRepeatPenalty(wantLogits, recent, penalty)
				want := argmaxFiniteToken(wantLogits)
				got, ok := argmaxInklingSoftcap(logits, cap, recent, penalty)
				if got != want || ok != finite32(wantLogits[want]) {
					t.Fatalf("cap %g, penalty %g, %d logits: selected %d/%v, want %d/%v", cap, penalty, len(logits), got, ok, want, finite32(wantLogits[want]))
				}
			}
		}
	}
}

func BenchmarkInklingLogitSoftcap(b *testing.B) {
	benchmarkLogitSoftcap(b, 200058)
}

func benchmarkLogitSoftcap(b *testing.B, size int) {
	const cap = 30
	source := inklingTestLogits(size)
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
		b.ReportAllocs()
		for b.Loop() {
			copy(logits, source)
			softcapLogits(logits, cap)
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
