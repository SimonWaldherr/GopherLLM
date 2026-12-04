package engine

import (
	"encoding/binary"
	"math"
	"math/rand"
	"strconv"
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

func TestDotQ8_0F32MatchesScalarBits(t *testing.T) {
	for _, cols := range []int{32, 64, 256, 512, 2048, 8192} {
		for seed := range 12 {
			row, x := q8_0F32DotFixture(cols, int64(seed))
			for _, shape := range []struct{ bytes, cols int }{
				{len(row), cols},
				{len(row) - 1, cols},
				{len(row), cols - 1},
			} {
				raw := row[:shape.bytes]
				want := dotQ8_0F32Scalar(raw, x, shape.cols)
				got := DotQ8_0F32(raw, x, shape.cols)
				if math.Float32bits(got) != math.Float32bits(want) {
					t.Fatalf("shape %+v seed %d: dot %#08x, scalar %#08x", shape, seed, math.Float32bits(got), math.Float32bits(want))
				}
			}
		}
	}
}

func BenchmarkDotQ8_0F32Kernels(b *testing.B) {
	for _, cols := range []int{512, 2048, 8192} {
		row, x := q8_0F32DotFixture(cols, 1)
		for _, kernel := range []struct {
			name string
			dot  func([]byte, []float32, int) float32
		}{
			{"scalar", dotQ8_0F32Scalar},
			{"dispatch", DotQ8_0F32},
		} {
			b.Run(strconv.Itoa(cols)+"/"+kernel.name, func(b *testing.B) {
				b.SetBytes(int64(len(row) + 4*len(x)))
				b.ReportAllocs()
				for b.Loop() {
					kernel.dot(row, x, cols)
				}
			})
		}
	}
}

func q8_0F32DotFixture(cols int, seed int64) ([]byte, []float32) {
	rng := rand.New(rand.NewSource(seed))
	row := make([]byte, 1+34*(cols/32))[1:]
	x := make([]float32, cols)
	for b := range cols / 32 {
		scale := uint16(rng.Intn(0x7c00)) | uint16(rng.Intn(2))<<15
		binary.LittleEndian.PutUint16(row[b*34:], scale)
		for i := range 32 {
			row[b*34+2+i] = byte(rng.Intn(256))
			x[b*32+i] = rng.Float32()*2 - 1
		}
	}
	return row, x
}
