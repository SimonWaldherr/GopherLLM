//go:build arm64

package engine

import (
	"math"
	"math/rand"
	"testing"
)

func TestQ4KFP32RowPairsPreserveReduction(t *testing.T) {
	rng := rand.New(rand.NewSource(74))
	const rows, start, end = 8, 1, 6
	for _, cols := range []int{256, 2048, 8192} {
		rowBytes := (cols / 256) * 144
		data := make([]byte, 0, rows*rowBytes)
		for range rows {
			data = append(data, randomQ4KRow(rng, cols)...)
		}
		x := randomVec(rng, cols)
		var scratch []float32
		sums := fillQ4KXSums(x, cols, &scratch)
		got := make([]float32, rows)
		if next := dotQ4KRowsPaired(data, x, sums, cols, rowBytes, start, end, got); next != end-1 {
			t.Fatalf("width %d: paired rows ended at %d, want %d", cols, next, end-1)
		}
		dotQ4KRowsWithXSums(data, x, sums, cols, rowBytes, start, end, got)
		for row, value := range got {
			var want float32
			if row >= start && row < end {
				offset := row * rowBytes
				want = dotQ4KF32SIMDWithXSums(data[offset:offset+rowBytes], x, sums, cols)
			}
			if math.Float32bits(value) != math.Float32bits(want) {
				t.Fatalf("width %d row %d: got %g, want %g", cols, row, value, want)
			}
		}
	}
}
