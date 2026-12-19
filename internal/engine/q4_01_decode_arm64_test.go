//go:build arm64

package engine

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"testing"
)

func TestLegacyQ4DecodeBitExact(t *testing.T) {
	requireDotProd(t)
	if !q4_01DecodeAsmOK || !q4_0DotAsmOK || !q4_1DotAsmOK {
		t.Fatal("legacy Q4 decode startup check failed")
	}
	rng := rand.New(rand.NewSource(40107))
	for _, typ := range []GGMLType{GGMLTypeQ4_0, GGMLTypeQ4_1} {
		stride, reference := 18, q4_0DotQ8KRowBlock
		if typ == GGMLTypeQ4_1 {
			stride, reference = 20, q4_1DotQ8KRowBlock
		}
		for _, blocks := range []int{1, 2, 3, 4, 8, 12, 16, 27, 36, 64} {
			cols := blocks * 256
			q8 := make([]int8, cols)
			scales, sums := make([]float32, blocks), make([]float32, blocks*8)
			for trial := range 32 {
				row := legacyQ4TestRow(rng, typ, cols)
				for i := range q8 {
					q8[i] = int8(rng.Intn(256) - 128)
				}
				for i := range scales {
					scales[i] = float32(rng.NormFloat64() * 0.17)
				}
				for i := range sums {
					sums[i] = float32(rng.NormFloat64() * 17)
				}
				if trial == 0 {
					halves := [...]uint16{0, 0x8000, 1, 0x03ff, 0x0400, 0xbc00, 0x7bff, 0xfbff}
					for i := range sums {
						binary.LittleEndian.PutUint16(row[i*stride:], halves[i%8])
						if typ == GGMLTypeQ4_1 {
							binary.LittleEndian.PutUint16(row[i*stride+2:], halves[(i+3)%8])
						}
					}
					for i := range q8 {
						q8[i] = []int8{-128, 127}[i%2]
					}
				}
				got := legacyQ4TestDot(typ, row, q8, scales, sums, blocks)
				want := reference(row, q8, scales, sums, blocks)
				if math.Float32bits(got) != math.Float32bits(want) {
					t.Fatalf("%s blocks=%d trial=%d: got %g (%08x), want %g (%08x)",
						typ, blocks, trial, got, math.Float32bits(got), want, math.Float32bits(want))
				}
			}
		}
	}
}

func TestLegacyQ4DecodeBounds(t *testing.T) {
	if got := q4_01RowDecode(GGMLTypeQ4_0, nil, nil, nil, nil, 0); got != 0 {
		t.Fatalf("empty row = %v", got)
	}
	for _, tc := range []struct {
		name                          string
		typ                           GGMLType
		row, q8, scales, sums, blocks int
	}{
		{"Q4_0", GGMLTypeQ4_0, 143, 256, 1, 8, 1},
		{"Q4_1", GGMLTypeQ4_1, 159, 256, 1, 8, 1},
		{"activations", GGMLTypeQ4_0, 144, 255, 1, 8, 1},
		{"scales", GGMLTypeQ4_0, 144, 256, 0, 8, 1},
		{"sums", GGMLTypeQ4_0, 144, 256, 1, 7, 1},
		{"type", GGMLTypeQ4_K, 144, 256, 1, 8, 1},
		{"overflow", GGMLTypeQ4_0, 144, 256, 1, 8, int(^uint(0) >> 1)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			defer func() {
				if recover() == nil {
					t.Fatal("invalid inputs reached assembly")
				}
			}()
			q4_01RowDecode(tc.typ, make([]byte, tc.row), make([]int8, tc.q8),
				make([]float32, tc.scales), make([]float32, tc.sums), tc.blocks)
		})
	}
}

func BenchmarkLegacyQ4DecodeRow(b *testing.B) {
	if !q4_01DecodeAsmOK || !q4_0DotAsmOK || !q4_1DotAsmOK {
		b.Skip("legacy Q4 SDOT unavailable")
	}
	for _, typ := range []GGMLType{GGMLTypeQ4_0, GGMLTypeQ4_1} {
		block, full := q4_0DotQ8KRowBlock, q4_0DotQ8KRow
		if typ == GGMLTypeQ4_1 {
			block, full = q4_1DotQ8KRowBlock, q4_1DotQ8KRow
		}
		for _, cols := range []int{1024, 3072, 9216} {
			rng := rand.New(rand.NewSource(40108))
			row, x := legacyQ4TestRow(rng, typ, cols), randomVec(rng, cols)
			blocks := cols / 256
			q8, scales := make([]int8, cols), make([]float32, blocks)
			q8kQuantize(x, q8, scales, blocks)
			var sums []float32
			fillQ4KXSums(x, cols, &sums)
			for _, kernel := range []struct {
				name string
				fn   func([]byte, []int8, []float32, []float32, int) float32
			}{{"block", block}, {"row", full}} {
				b.Run(fmt.Sprintf("%s/%d/%s", typ, cols, kernel.name), func(b *testing.B) {
					b.ReportAllocs()
					b.SetBytes(int64(len(row)))
					for b.Loop() {
						kernel.fn(row, q8, scales, sums, blocks)
					}
				})
			}
		}
	}
}
