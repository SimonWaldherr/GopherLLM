package engine

import (
	"encoding/binary"
	"math"
	"math/bits"
	"testing"
)

func TestWeightHadamardProjections(t *testing.T) {
	const cols, rows, block = 128, 3, 64
	signs := make([]float32, cols)
	x := make([]float32, cols)
	for i := range x {
		signs[i] = 1 - 2*float32((i*11+i/4)%2)
		x[i] = float32(i%17-8) / 17
	}
	raw := make([]byte, rows*cols/64*18)
	dense := make([][]float32, rows)
	for r := range rows {
		dense[r] = make([]float32, cols)
		for b := range cols / 64 {
			d := float32((b+1)*(r+1)) / 16
			q := raw[(r*cols/64+b)*18:][:18]
			binary.LittleEndian.PutUint16(q, F32ToF16(d))
			for i := range 64 {
				code := (i*(r+1) + i/7 + r + b) % 4
				q[2+i/4] |= byte(code << (2 * (i % 4)))
				dense[r][b*64+i] = float32(code-1) * d
			}
		}
	}
	manifest := testWeightHadamardMetadata(signs, block)
	transforms, err := parseWeightHadamard(manifest)
	if err != nil {
		t.Fatal(err)
	}
	h := transforms["output.weight"]
	embedding := Weight{Raw: raw, Type: GGMLTypeQ2_0, Rows: rows, Cols: cols, hadamard: transforms["token_embd.weight"]}
	w := embedding
	w.hadamard = h
	want := make([]float32, rows)
	for r, packed := range dense {
		original := make([]float32, cols)
		// Build the signed matrix D*H directly. This checks the transform
		// orientation without using the butterfly or the quantized row dot.
		for i := range original {
			start := i / block * block
			for j := range block {
				parity := bits.OnesCount(uint((i%block)&j)) % 2
				original[i] += packed[start+j] * float32(1-2*parity)
			}
			original[i] *= signs[i] / float32(math.Sqrt(block))
			want[r] += original[i] * x[i]
		}
		checkHadamardRow(t, embedding.Row(r, cols), original)
	}
	checkHadamardRow(t, w.Matvec(x), want)
	negative := make([]float32, cols)
	for i, v := range x {
		negative[i] = -v
	}
	xs := [][]float32{x, negative}
	outs := [][]float32{make([]float32, rows), make([]float32, rows)}
	matvecBatchWithQ8(w, xs, outs, false)
	checkHadamardRow(t, outs[0], want)
	for i := range want {
		outs[1][i] = -outs[1][i]
	}
	checkHadamardRow(t, outs[1], want)
	var a, b, c, scratch []float32
	if !tryMatvec3Into(w, w, w, x, &scratch, &a, &b, &c) || !tryMatvec2Into(w, w, x, &scratch, &a, &b) {
		t.Fatal("shared rotation failed on compatible projections")
	}
	for _, out := range [][]float32{a, b, c} {
		checkHadamardRow(t, out, want)
	}
	if token, ok := w.ArgmaxMatvec(x); !ok || token != argmaxFiniteToken(want) {
		t.Fatalf("greedy token = %d, supported = %v, want %d", token, ok, argmaxFiniteToken(want))
	}
}

func checkHadamardRow(t *testing.T, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length = %d, want %d", len(got), len(want))
	}
	for i, value := range got {
		if !(math.Abs(float64(value-want[i])) <= 2e-6) {
			t.Fatalf("index %d: value = %v, want %v", i, value, want[i])
		}
	}
}

func testWeightHadamardMetadata(signs []float32, block uint32) *GGUFFile {
	dims := []uint64{uint64(len(signs)), 3}
	signValues := make([]MetaValue, len(signs))
	for i, sign := range signs {
		signValues[i] = MetaValue{Kind: "i32", Value: int32(sign)}
	}
	return &GGUFFile{
		Tensors: []TensorInfo{
			{Name: "output.weight", Dims: dims, DType: GGMLTypeQ2_0},
			{Name: "token_embd.weight", Dims: dims, DType: GGMLTypeQ2_0},
		},
		Metadata: map[string]MetaValue{
			"prism.hadamard.version":              {Value: uint32(1)},
			"prism.hadamard.block_size":           {Value: block},
			"prism.hadamard.transform":            {Value: "normalized-sylvester-walsh-hadamard"},
			"prism.hadamard.axis":                 {Value: "input-last-dimension"},
			"prism.hadamard.sign_mode":            {Value: "explicit"},
			"prism.hadamard.sign_widths":          {Value: []uint32{uint32(len(signs))}},
			"prism.hadamard.sign_values":          {Value: signValues},
			"prism.hadamard.weight_names":         {Value: []string{"output.weight"}},
			"prism.hadamard.inverse_weight_names": {Value: []string{"token_embd.weight"}},
		},
	}
}

func TestWeightHadamardRejectsInvalidManifest(t *testing.T) {
	signs := make([]float32, 64)
	for i := range signs {
		signs[i] = 1
	}
	validManifest := testWeightHadamardMetadata(signs, 64)
	values := validManifest.Metadata[prismHadamardPrefix+"sign_values"].Value.([]MetaValue)
	invalidValues := append([]MetaValue(nil), values...)
	invalidValues[12].Value = int32(0)
	for _, tt := range []struct {
		key   string
		value any
	}{
		{"version", uint32(2)},
		{"block_size", uint32(3)},
		{"sign_values", values[:63]},
		{"sign_values", append(append([]MetaValue(nil), values...), values[0])},
		{"sign_values", invalidValues},
		{"sign_values", signs},
		{"sign_widths", []uint32{128}},
		{"weight_names", []string{"absent.weight"}},
		{"weight_names", []string{"output.weight", "output.weight"}},
		{"inverse_weight_names", []string{"output.weight"}},
	} {
		manifest := testWeightHadamardMetadata(signs, 64)
		manifest.Metadata[prismHadamardPrefix+tt.key] = MetaValue{Value: tt.value}
		if _, err := parseWeightHadamard(manifest); err == nil {
			t.Errorf("invalid %s %v accepted", tt.key, tt.value)
		}
	}
}
