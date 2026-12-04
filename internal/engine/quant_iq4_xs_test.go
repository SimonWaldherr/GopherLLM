package engine

import (
	"encoding/binary"
	"math"
	"testing"
)

func iq4XSReferenceBlock() [iq4XSBlockBytes]byte {
	// d = 1/16. The scale fields encode [-32, 31, -16, 16, -1, 0, -31, 30].
	block := [iq4XSBlockBytes]byte{0, 0x2c, 0xdc, 0xc9, 0xf0, 0, 0x0f, 0xe1}
	for i := 8; i < len(block); i++ {
		lane := byte((i - 8) % 16)
		block[i] = lane | (15-lane)<<4
	}
	return block
}

func TestIQ4XSDecodeReference(t *testing.T) {
	block := iq4XSReferenceBlock()
	var got [256]float32
	decode := iqBlockDecoderFor(GGMLTypeIQ4_XS)
	if decode == nil {
		t.Fatal("IQ4_XS decoder not registered")
	}
	decode(block[:], got[:])
	values := [16]float32{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
	groupScales := [8]float32{-32, 31, -16, 16, -1, 0, -31, 30}
	for group, scale := range groupScales {
		for lane := range 16 {
			i := group*32 + lane
			lo, hi := scale*values[lane]/16, scale*values[15-lane]/16
			if math.Float32bits(got[i]) != math.Float32bits(lo) || math.Float32bits(got[i+16]) != math.Float32bits(hi) {
				t.Fatalf("group %d lane %d = (%g, %g), want (%g, %g)", group, lane, got[i], got[i+16], lo, hi)
			}
		}
	}
}

func TestIQ4XSPackedDot(t *testing.T) {
	const cols, rows = 3 * iqBlockSize, 3
	w, x := iq4XSTestMatrix(rows, cols)
	got := []float32{-1, -1, -1}
	dotIQRows(w, x, 1, 3, got)
	if got[0] != -1 {
		t.Fatal("packed dot wrote outside its destination range")
	}
	rowBytes := cols / iqBlockSize * iq4XSBlockBytes
	for row := 1; row < rows; row++ {
		var decoded [cols]float32
		dequantIQRow(w.Type, w.Raw[row*rowBytes:(row+1)*rowBytes], cols, decoded[:])
		var want, magnitude float64
		for col, v := range decoded {
			product := float64(v) * float64(x[col])
			want += product
			magnitude += math.Abs(product)
		}
		if diff := math.Abs(float64(got[row]) - want); diff > 4e-7*max(1, magnitude) {
			t.Fatalf("packed dot row %d = %g, want %g (abs error %g)", row, got[row], want, diff)
		}
	}
	zero := make([]byte, iq4XSBlockBytes)
	large := make([]float32, iqBlockSize)
	large[0] = math.MaxFloat32
	if value := dotIQ4XSRow(zero, large, len(large)); value != 0 {
		t.Fatalf("zero weights with large FP32 input yielded %g", value)
	}
}

func iq4XSTestMatrix(rows, cols int) (Weight, []float32) {
	blocks := rows * cols / iqBlockSize
	raw := make([]byte, blocks*iq4XSBlockBytes)
	var seed uint32 = 0x1944be4e
	for b := range blocks {
		block := raw[b*iq4XSBlockBytes : (b+1)*iq4XSBlockBytes]
		binary.LittleEndian.PutUint16(block, [...]uint16{0, 0x0001, 0x2c00, 0xb000, 0x3c00}[b%5])
		for i := 2; i < len(block); i++ {
			seed = seed*1664525 + 1013904223
			block[i] = byte(seed >> 24)
		}
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(math.Sin(float64(i+1)*0.251)) * 0.5
	}
	return Weight{Raw: raw, Rows: rows, Cols: cols, Type: GGMLTypeIQ4_XS}, x
}

func BenchmarkIQ4XSRowDot(b *testing.B) {
	const cols = 2048
	w, x := iq4XSTestMatrix(1, cols)
	b.Run("dequantize-and-dot", func(b *testing.B) {
		var scratch [iqBlockSize]float32
		var result float32
		b.ReportAllocs()
		for range b.N {
			result = 0
			for i := range cols / iqBlockSize {
				decodeIQ4XSBlock(w.Raw[i*iq4XSBlockBytes:(i+1)*iq4XSBlockBytes], scratch[:])
				result += DotF32(scratch[:], x[i*iqBlockSize:(i+1)*iqBlockSize])
			}
		}
		if math.IsNaN(float64(result)) {
			b.Fatal("nonfinite result")
		}
	})
	b.Run("packed", func(b *testing.B) {
		var result float32
		b.ReportAllocs()
		for range b.N {
			result = dotIQ4XSRow(w.Raw, x, cols)
		}
		if math.IsNaN(float64(result)) {
			b.Fatal("nonfinite result")
		}
	})
}
