package engine

import (
	"encoding/binary"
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
		for row := 1; row < rows-1; row++ {
			dequantIQRow(w.Type, raw[row*rowBytes:(row+1)*rowBytes], cols, decoded)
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
