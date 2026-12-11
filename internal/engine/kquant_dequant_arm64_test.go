//go:build arm64

package engine

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"
)

var arm64KQuantRows = [...]struct {
	name             string
	blockBytes       int
	row              func(*rand.Rand, int) []byte
	scalar, dispatch func([]byte, int, []float32)
}{
	{"Q4_K", 144, randomQ4KRow, dequantRowQ4KScalar, DequantRowQ4KInto},
	{"Q6_K", 210, randomQ6KRow, dequantRowQ6KScalar, DequantRowQ6KInto},
}

func TestKQuantDequantARM64BitExact(t *testing.T) {
	for _, k := range arm64KQuantRows {
		t.Run(k.name, func(t *testing.T) {
			row := k.row(rand.New(rand.NewSource(74)), 8192)
			// Negative zero, subnormal, smallest normal and finite half extremes.
			for i, scale := range []struct{ d, dmin uint16 }{
				{0x8000, 0}, {1, 0x8000}, {0x0400, 1}, {0x7bff, 0x7bff}, {0xfbff, 0x3c00},
			} {
				block := row[i*k.blockBytes : (i+1)*k.blockBytes]
				if k.name == "Q4_K" {
					binary.LittleEndian.PutUint16(block, scale.d)
					binary.LittleEndian.PutUint16(block[2:], scale.dmin)
					// Exercise all six bits of the packed scales and minima.
					block[4], block[8], block[12], block[16] = 0xff, 0xff, 0xff, 0xf0
				} else {
					binary.LittleEndian.PutUint16(block[208:], scale.d)
					copy(block[192:], []byte{0x80, 0xff, 0, 1, 0x7f})
					// First three signed quants are -32, 31 and 0.
					block[0], block[1], block[2] = 0, 0xff, 0
					block[128], block[129], block[130] = 0, 0xff, 0xaa
				}
			}
			for _, offset := range []int{0, 1} {
				src := append(make([]byte, offset), row...)[offset:]
				for _, tc := range [][2]int{
					{0, 0}, {255, k.blockBytes}, {256, k.blockBytes - 1},
					{256, k.blockBytes}, {512, 2*k.blockBytes - 1},
					{513, 3 * k.blockBytes}, {8192, len(src)},
				} {
					cols, size := tc[0], tc[1]
					// Leave room to detect a full stray block after the logical end.
					want := slices.Repeat([]float32{math.Float32frombits(0x7fc01234)}, 1+cols+256)
					got := slices.Clone(want)
					k.scalar(src[:size:size], cols, want[1:cols+1:cols+1])
					k.dispatch(src[:size:size], cols, got[1:cols+1:cols+1])
					for j, v := range got {
						if math.Float32bits(v) != math.Float32bits(want[j]) {
							t.Fatalf("offset=%d cols=%d bytes=%d lane=%d: got %08x, want %08x",
								offset, cols, size, j-1, math.Float32bits(v), math.Float32bits(want[j]))
						}
					}
				}
			}
		})
	}
}

func TestQ6KFP32SubBlockDots(t *testing.T) {
	rng := rand.New(rand.NewSource(6109))
	for range 64 {
		row := randomQ6KRow(rng, 256)
		// Unit scales recover the signed quants independently of the SIMD unpack.
		binary.LittleEndian.PutUint16(row[208:], 0x3c00)
		for i := range row[192:208] {
			row[192+i] = 1
		}
		var quants [256]float32
		dequantRowQ6KScalar(row, 256, quants[:])
		for i := range quants {
			quants[i] += 32
		}
		x := randomVec(rng, 256)
		var dots [16]float32
		q6kQDots16(&row[0], &row[128], &x[0], &dots[0])
		for i, got := range dots {
			start := i * 16
			want := arm64DotTreeReference(quants[start:start+16], x[start:start+16], 8)
			arm64RequireDotBits(t, fmt.Sprintf("sub-block %d", i), got, want)
		}
	}
}

func BenchmarkKQuantDequantARM64(b *testing.B) {
	for _, k := range arm64KQuantRows {
		for _, cols := range []int{2048, 8192} {
			row := k.row(rand.New(rand.NewSource(74)), cols)
			out := make([]float32, cols)
			for _, mode := range []string{"scalar", "dispatch"} {
				b.Run(fmt.Sprintf("%s/%d/%s", k.name, cols, mode), func(b *testing.B) {
					dequant := k.scalar
					if mode == "dispatch" {
						dequant = k.dispatch
					}
					b.ReportAllocs()
					b.SetBytes(int64(len(row)))
					for b.Loop() {
						dequant(row, cols, out)
					}
				})
			}
		}
	}
}
