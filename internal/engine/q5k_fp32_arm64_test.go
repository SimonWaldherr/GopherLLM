package engine

import (
	"math"
	"math/rand"
	"testing"
)

func TestMatvecQ5KFP32MatchesScalar(t *testing.T) {
	const rows, cols = 17, 2048
	rng := rand.New(rand.NewSource(71))
	x := make([]float32, cols)
	values := make([]float32, cols)
	rowBytes := cols / 256 * 176
	data := make([]byte, 0, rows*rowBytes)
	for i := range x {
		x[i] = 2*rng.Float32() - 1
	}
	for range rows {
		for i := range values {
			values[i] = rng.Float32() - 0.7
		}
		data = append(data, QuantizeRowQ5K(values, cols)...)
	}
	var got []float32
	matvecQ5KInto(data, x, rows, cols, &got, false)
	for r, v := range got {
		want := DotQ5KF32(data[r*rowBytes:][:rowBytes], x, cols)
		if diff := math.Abs(float64(v - want)); diff > 0.0001 {
			t.Errorf("row %d: NEON %g, scalar %g (difference %g)", r, v, want, diff)
		}
	}
}
