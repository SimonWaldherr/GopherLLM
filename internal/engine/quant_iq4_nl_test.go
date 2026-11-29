package engine

import (
	"encoding/binary"
	"math"
	"math/rand"
	"slices"
	"strings"
	"testing"
)

func TestIQ4NLWeight(t *testing.T) {
	// The raw fixture covers the whole codebook in ascending order in the low
	// nibbles and in descending order in the high nibbles.
	block := []byte{0x00, 0x38, 0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87, 0x78, 0x69, 0x5a, 0x4b, 0x3c, 0x2d, 0x1e, 0x0f}
	golden := []float32{
		-63.5, -52, -41.5, -32.5, -24.5, -17.5, -11, -5, 0.5, 6.5, 12.5, 19, 26.5, 34.5, 44.5, 56.5,
		56.5, 44.5, 34.5, 26.5, 19, 12.5, 6.5, 0.5, -5, -11, -17.5, -24.5, -32.5, -41.5, -52, -63.5,
	}
	negative := slices.Clone(block)
	negative[1] = 0xbc // binary16 -1, twice the magnitude of block's scale.
	scaled := make([]float32, len(golden))
	for i, v := range golden {
		scaled[i] = -2 * v
	}
	wantRows := [][]float32{append(slices.Clone(golden), scaled...), append(slices.Clone(scaled), golden...)}
	raw := append(slices.Clone(block), negative...)
	raw = append(raw, negative...)
	raw = append(raw, block...)
	const name = "matrix.weight"
	model := buildGGUF(3, nil, []ggufTensor{{name: name, dims: []uint64{64, 2}, dtype: GGMLTypeIQ4_NL, data: raw}})
	file, err := ParseGGUFQuiet(model)
	if err != nil {
		t.Fatal(err)
	}
	index, sizes := indexTensors(file), inferTensorSizes(model, file)
	weights, err := loadWeight(model, file.DataOffset, name, index, sizes, false, true, false, false)
	if err != nil {
		t.Fatal(err)
	}
	if &weights.Raw[0] != &model[file.DataOffset] || weights.F32 != nil {
		t.Fatal("IQ4_NL load did not borrow its packed bytes")
	}
	f32, err := loadWeight(model, file.DataOffset, name, index, sizes, true, false, false, false)
	if err != nil {
		t.Fatal(err)
	}
	xs, batch := make([][]float32, 3), make([][]float32, 3)
	for i := range xs {
		xs[i] = make([]float32, 64)
		batch[i] = make([]float32, 2)
		for j := range xs[i] {
			xs[i][j] = float32((13*j+17*i)%41-20) / 7
		}
	}
	matvecBatchNoQ8(weights, xs, batch)
	for _, row := range []int{1, 0} {
		extracted := make([]float32, 64)
		weights.RowInto(row, 64, &extracted)
		if !slices.Equal(extracted, wantRows[row]) || !slices.Equal(f32.F32[row*64:(row+1)*64], wantRows[row]) {
			t.Fatalf("IQ4_NL row %d did not match the decoded fixture", row)
		}
		for tok, x := range xs {
			var want float64
			for i, v := range wantRows[row] {
				want += float64(v) * float64(x[i])
			}
			for _, got := range []float32{weights.Matvec(x)[row], batch[tok][row]} {
				if math.Abs(float64(got)-want) > 0.0002 {
					t.Fatalf("IQ4_NL projection row %d token %d = %g, want %g", row, tok, got, want)
				}
			}
		}
	}
}

func TestIQ4NLExpertRow(t *testing.T) {
	const cols = 2304
	data, x := iq4NLTestMatrix(8, cols)
	rowBytes := len(data) / 8
	for row := range 8 {
		raw := data[row*rowBytes : (row+1)*rowBytes]
		got, want := dotIQ4NLRow(raw, x, cols), dotIQ4NLScalar(raw, x, cols)
		if !finite32(got) || math.Abs(float64(got-want)) > 1e-5*max(1, math.Abs(float64(want))) {
			t.Fatalf("IQ4_NL expert row %d = %g, want %g", row, got, want)
		}
	}
}

func TestIQ4NLExpertQ8Row(t *testing.T) {
	const cols, rows = 1152, 8
	withQ8Activations(true, func() {
		if !useIQ4NLQ8(cols) {
			t.Skip("ARM64 dot product unavailable")
		}
		data, x := iq4NLTestMatrix(rows, cols)
		clear(x[32:64])
		q8, scales, lease := acquireQ8Block32(x)
		defer releaseQ8(q8, scales, lease)
		if scales[1] != 0 {
			t.Fatal("zero activation block has a nonzero scale")
		}
		for i, v := range x {
			scale := scales[i/iq4NLBlockSize]
			if err := math.Abs(float64(v - float32(q8[i])*scale)); err > 0.501*float64(scale) {
				t.Fatalf("activation %d exceeds half a quantization step: %g", i, err)
			}
		}
		rowBytes := len(data) / rows
		for row := range rows {
			raw := data[row*rowBytes : (row+1)*rowBytes]
			got, want := dotIQ4NLQ8Row(raw, q8, scales), dotIQ4NLQ8Scalar(raw, q8, scales)
			if !finite32(got) || math.Abs(float64(got-want)) > 1e-5*max(1, math.Abs(float64(want))) {
				t.Fatalf("IQ4_NL × Q8 row %d = %g, want %g", row, got, want)
			}
		}
	})
}

func iq4NLTestMatrix(rows, cols int) ([]byte, []float32) {
	rng := rand.New(rand.NewSource(37))
	packed := make([]byte, rows*cols/iq4NLBlockSize*iq4NLBlockBytes)
	for i := 0; i < len(packed); i += iq4NLBlockBytes {
		block := packed[i : i+iq4NLBlockBytes]
		// Small normal binary16 scales, plus negative scales on every fifth block.
		scale := uint16(0x1c00 + rng.Intn(1024))
		if i/iq4NLBlockBytes%5 == 0 {
			scale |= 0x8000
		}
		binary.LittleEndian.PutUint16(block, scale)
		_, _ = rng.Read(block[2:])
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = 2*rng.Float32() - 1
	}
	return packed, x
}

func BenchmarkIQ4NLExpertMatvec(b *testing.B) {
	const rows, cols = 1152, 2304
	weights, x := iq4NLTestMatrix(rows, cols)
	rowBytes := len(weights) / rows
	for _, test := range []struct {
		name   string
		matvec func([]byte, []float32, int, int, *[]float32)
	}{
		{"Reference", matvecScalarRows(rowBytes, dotIQ4NLScalar)},
		{"NEONFloat", matvecScalarRows(rowBytes, dotIQ4NLRow)},
		{"Native", matvecIQ4NLInto},
	} {
		b.Run(test.name, func(b *testing.B) {
			out := make([]float32, rows)
			b.SetBytes(int64(len(weights)))
			b.ReportAllocs()
			for b.Loop() {
				test.matvec(weights, x, rows, cols, &out)
			}
		})
	}
}

func TestIQ4NLRejectsMalformedTensor(t *testing.T) {
	const name = "matrix.weight"
	for _, test := range []struct {
		dims     []uint64
		raw      []byte
		inferred map[string]int
		message  string
	}{
		{[]uint64{16, 2}, make([]byte, 18), nil, "dimensions"},
		{[]uint64{32, 0}, make([]byte, 18), nil, "dimensions"},
		{[]uint64{32, math.MaxUint64}, make([]byte, 18), nil, "dimensions"},
		{[]uint64{32, 1}, make([]byte, 17), nil, "byte range"},
		{[]uint64{32, 1}, make([]byte, 18), map[string]int{name: 16}, "byte range"},
	} {
		index := map[string]TensorInfo{name: {Name: name, Dims: test.dims, DType: GGMLTypeIQ4_NL}}
		_, err := loadWeight(test.raw, 0, name, index, test.inferred, false, true, false, false)
		if err == nil || !strings.Contains(err.Error(), test.message) {
			t.Fatalf("dimensions %v, file bytes %d, inferred %v: got %v, want %q", test.dims, len(test.raw), test.inferred, err, test.message)
		}
	}
}
