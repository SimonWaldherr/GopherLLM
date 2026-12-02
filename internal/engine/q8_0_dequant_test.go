package engine

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestDequantRowQ8_0CompleteBlocks(t *testing.T) {
	scales := []uint16{0, 0x8000, 1, 0x3c00, 0xbc00, 0x7bff, 0x7c00, 0x7e01}
	// One leading byte exercises packed rows without an aligned starting address.
	row := make([]byte, 1+34*len(scales))[1:]
	quants := []int8{-128, 127, 0, -1, 1, -32, 63}
	for b, scale := range scales {
		binary.LittleEndian.PutUint16(row[b*34:], scale)
		for i := range 32 {
			row[b*34+2+i] = byte(quants[(b+i)%len(quants)])
		}
	}
	for _, shape := range []struct{ bytes, cols, blocks int }{
		{len(row), 32 * len(scales), len(scales)},
		{len(row) - 1, 32 * len(scales), len(scales) - 1},
		{len(row), 65, 2},
		{33, 32, 0},
	} {
		out := make([]float32, shape.cols+1)
		for i := range out {
			out[i] = 123
		}
		DequantRowQ8_0Into(row[:shape.bytes], shape.cols, out)
		for i, got := range out {
			want := float32(123)
			if b := i / 32; b < shape.blocks {
				want = F16ToF32(scales[b]) * float32(quants[(b+i%32)%len(quants)])
			}
			if math.IsNaN(float64(want)) && math.IsNaN(float64(got)) {
				continue
			}
			if math.Float32bits(got) != math.Float32bits(want) {
				t.Fatalf("shape %+v float %d: got %08x, want %08x", shape, i, math.Float32bits(got), math.Float32bits(want))
			}
		}
	}
}
