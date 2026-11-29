package engine

import (
	"math"
	"testing"
)

func TestQ8_0Block32Matvec(t *testing.T) {
	const cols, rows = 1152, 8
	withQ8Activations(true, func() {
		if !useQ8_0Block32(cols) {
			t.Skip("ARM64 dot product unavailable")
		}
		data := quantExpertWeightForTest(GGMLTypeQ8_0, cols, rows, 1, 1234).Weight.Raw
		input := randomExpertInput(cols, 4321)
		// Include a zero block and distinguish the partial final 256-column group.
		clear(input[32:64])
		input[cols-1] = -2
		q8, scales, lease := acquireQ8Block32(input)
		defer releaseQ8(q8, scales, lease)
		var got []float32
		MatvecQ8_0Into(data, input, rows, cols, &got)
		rowBytes := len(data) / rows
		for row := range got {
			want := dotQ8_0Block32Scalar(data[row*rowBytes:(row+1)*rowBytes], q8, scales)
			if delta := math.Abs(float64(got[row] - want)); !finite32(got[row]) || delta > 1e-5*max(1, math.Abs(float64(want))) {
				t.Fatalf("row %d: got %g, want %g", row, got[row], want)
			}
		}
	})
}

func BenchmarkQ8_0ExpertDown1152(b *testing.B) {
	const cols, rows = 1152, 2304
	if !useQ8_0Block32(cols) {
		b.Skip("ARM64 dot product unavailable")
	}
	data := quantExpertWeightForTest(GGMLTypeQ8_0, cols, rows, 1, 1234).Weight.Raw
	input := randomExpertInput(cols, 4321)
	for _, test := range []struct {
		name string
		q8   bool
	}{{"Float", false}, {"SDOT", true}} {
		b.Run(test.name, func(b *testing.B) {
			original := useQ8Activations.Swap(test.q8)
			defer useQ8Activations.Store(original)
			out := make([]float32, rows)
			b.SetBytes(int64(len(data)))
			b.ReportAllocs()
			for b.Loop() {
				MatvecQ8_0Into(data, input, rows, cols, &out)
			}
		})
	}
}
