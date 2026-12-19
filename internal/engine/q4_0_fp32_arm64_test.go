package engine

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

func TestQ4_0FP32BitExact(t *testing.T) {
	rng := rand.New(rand.NewSource(40109))
	for _, cols := range []int{0, 31, 32, 64, 95, 256, 1024, 3072, 9216} {
		for trial := range 12 {
			row, x := legacyQ4TestRow(rng, GGMLTypeQ4_0, cols), randomVec(rng, cols)
			if trial == 1 && len(row) > 0 {
				row = row[:len(row)-1]
			}
			got, want := DotQ4_0F32(row, x, cols), dotQ4_0F32Scalar(row, x, cols)
			if math.Float32bits(got) != math.Float32bits(want) {
				t.Fatalf("cols=%d trial=%d: got %g (%08x), want %g (%08x)",
					cols, trial, got, math.Float32bits(got), want, math.Float32bits(want))
			}
		}
	}
}

func BenchmarkQ4_0FP32Row(b *testing.B) {
	rng := rand.New(rand.NewSource(40110))
	for _, cols := range []int{1024, 2560, 3072} {
		row, x := legacyQ4TestRow(rng, GGMLTypeQ4_0, cols), randomVec(rng, cols)
		for _, kernel := range []struct {
			name string
			fn   quantRowDot
		}{{"scalar", dotQ4_0F32Scalar}, {"neon", DotQ4_0F32}} {
			b.Run(fmt.Sprintf("%d/%s", cols, kernel.name), func(b *testing.B) {
				b.ReportAllocs()
				b.SetBytes(int64(len(row)))
				for b.Loop() {
					kernel.fn(row, x, cols)
				}
			})
		}
	}
}
