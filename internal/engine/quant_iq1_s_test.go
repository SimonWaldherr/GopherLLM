package engine

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"testing"
)

func TestIQ1SPackedDotMatchesDecodedBlocks(t *testing.T) {
	// Each row starts at an odd byte offset. Exercise partial worker ranges,
	// odd block counts and both projection widths in Ministral 3B.
	const rows = 19
	rng := rand.New(rand.NewSource(119))
	scales := [...]uint16{0, 0x8000, 1, 0x2def, 0xbc00, 0x427b, 0x7bff}
	for _, cols := range []int{256, 768, 3072, 9216} {
		rowBytes, _ := GGMLTypeIQ1_S.DataSize(cols)
		raw := make([]byte, rows*rowBytes+1)[1:]
		rng.Read(raw)
		for i := 0; i < len(raw); i += 50 {
			binary.LittleEndian.PutUint16(raw[i:], scales[rng.Intn(len(scales))])
		}
		w := Weight{Type: GGMLTypeIQ1_S, Raw: raw, Rows: rows, Cols: cols}
		x := randomExpertInput(cols+1, 53)[1:]
		got := make([]float32, rows)
		got[0], got[rows-1] = -1, -1
		dotIQRows(w, x, 1, rows-1, got)
		if got[0] != -1 || got[rows-1] != -1 {
			t.Fatal("packed dot wrote outside its worker range")
		}
		decoded := make([]float32, cols)
		expanded := make([]float32, cols+2)
		expand := dequantRowInto(w, cols)
		for row := 1; row < rows-1; row++ {
			src := raw[row*rowBytes : (row+1)*rowBytes]
			// Compare both SIMD paths with the independent Go decoder.
			for i := 0; i < cols; i += iqBlockSize {
				decodeIQ1SBlock(src[i/iqBlockSize*50:], decoded[i:])
			}
			expanded[0], expanded[cols+1] = -1, -1
			expand(src, cols, expanded[1:cols+1])
			if expanded[0] != -1 || expanded[cols+1] != -1 {
				t.Fatal("prefill wrote outside its destination row")
			}
			for i, want := range decoded {
				if got := expanded[i+1]; math.Float32bits(got) != math.Float32bits(want) {
					t.Fatalf("cols=%d row=%d lane=%d: prefill %g, decoded %g", cols, row, i, got, want)
				}
			}
			var want float32
			for i := 0; i < cols; i += iqBlockSize {
				want += DotF32(decoded[i:i+iqBlockSize], x[i:i+iqBlockSize])
			}
			if math.Float32bits(got[row]) != math.Float32bits(want) {
				t.Fatalf("cols=%d row=%d: packed dot %g, decoded %g", cols, row, got[row], want)
			}
		}
	}
}

func TestIQ1SRowStopsAtWholeBlocks(t *testing.T) {
	expand := dequantRowInto(Weight{Type: GGMLTypeIQ1_S}, 512)
	for _, tc := range []struct{ bytes, cols, blocks int }{
		{0, 512, 0}, {49, 512, 0}, {99, 512, 1}, {100, 511, 1}, {100, 0, 0},
	} {
		dst := make([]float32, 512)
		for i := range dst {
			dst[i] = 1
		}
		expand(make([]byte, tc.bytes), tc.cols, dst)
		for i, got := range dst {
			want := float32(1)
			if i < tc.blocks*iqBlockSize {
				want = 0
			}
			if got != want {
				t.Fatalf("%+v lane %d: got %g, want %g", tc, i, got, want)
			}
		}
	}
}

func BenchmarkIQ1SPrefill(b *testing.B) {
	const rows = 64
	for _, cols := range []int{3072, 9216} {
		w := iqProjectionWeight(GGMLTypeIQ1_S, rows, cols, 21)
		b.Run(fmt.Sprintf("cols=%d/expand", cols), func(b *testing.B) {
			expand := dequantRowInto(w, cols)
			dst := make([]float32, cols)
			rowBytes := len(w.Raw) / rows
			b.SetBytes(int64(len(w.Raw)))
			b.ReportAllocs()
			for b.Loop() {
				for i := 0; i < len(w.Raw); i += rowBytes {
					expand(w.Raw[i:i+rowBytes], cols, dst)
				}
			}
		})
		for _, p := range []int{4, 8, 32} {
			b.Run(fmt.Sprintf("cols=%d/tokens=%d", cols, p), func(b *testing.B) {
				xs, outs := make([][]float32, p), make([][]float32, p)
				for i := range xs {
					xs[i] = randomExpertInput(cols, int64(i))
					outs[i] = make([]float32, rows)
				}
				b.ReportAllocs()
				for b.Loop() {
					matvecBatchNoQ8(w, xs, outs)
				}
			})
		}
	}
}
