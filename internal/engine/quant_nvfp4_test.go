package engine

import (
	"math"
	"math/rand"
	"slices"
	"testing"
)

func TestNVFP4PackedLayout(t *testing.T) {
	var packed [nvfp4BlockBytes]byte
	copy(packed[:], []byte{0x38, 0x40, 0x01, 0x7f})
	for i := range 32 {
		code := byte(i % 8)
		packed[4+i] = code | ((code + 8) << 4)
	}
	want := []float32{
		0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6,
		0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
		0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	}
	for i := 32; i < 48; i++ {
		want[i] /= 1024
	}
	var got [nvfp4BlockSize]float32
	dequantRowNVFP4Into(packed[:], len(got), got[:])
	if !slices.Equal(got[:], want) {
		t.Fatalf("NVFP4 row = %v, want %v", got, want)
	}
	for i := range want {
		var x [nvfp4BlockSize]float32
		x[i] = 1
		if v := dotNVFP4Row(packed[:], x[:], len(x)); v != want[i] {
			t.Fatalf("NVFP4 weight %d = %g, want %g", i, v, want[i])
		}
	}
}

func TestNVFP4ExpertMatvec(t *testing.T) {
	const cols, rows = 1152, 5
	rowBytes := cols / nvfp4BlockSize * nvfp4BlockBytes
	data := make([]byte, rows*rowBytes)
	rng := rand.New(rand.NewSource(71))
	if _, err := rng.Read(data); err != nil {
		t.Fatal(err)
	}
	x := randomVec(rng, cols)
	w := Weight{Raw: data, Type: GGMLTypeNVFP4, Rows: rows, Cols: cols}
	withQ8Activations(false, func() {
		for i, got := range w.Matvec(x) {
			packed := data[i*rowBytes : (i+1)*rowBytes]
			want := DotF32(w.Row(i, cols), x)
			for _, value := range []float32{got, dotNVFP4Scalar(packed, x, cols)} {
				if !finite32(value) || math.Abs(float64(value-want)) > 2e-5*max(1, math.Abs(float64(want))) {
					t.Errorf("row %d = %g, want %g", i, value, want)
				}
			}
		}
	})
}
