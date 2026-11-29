package engine

import (
	"encoding/binary"
	"hash/fnv"
	"math"
	"strings"
	"testing"
)

func TestIQCodebookWeights(t *testing.T) {
	// Known hashes of all decoded float32 values, in little-endian order.
	// Produced with the four dequantize_row_iq* entry points of ggml 1.1.1.
	for _, fixture := range []struct {
		typ        GGMLType
		blockBytes int
		hash       uint64
	}{
		{GGMLTypeIQ2_XS, 74, 0x3aa129b798287de9},
		{GGMLTypeIQ2_S, 82, 0x101edc01e3eab048},
		{GGMLTypeIQ3_XXS, 98, 0xebcb12df8dd45ccf},
		{GGMLTypeIQ3_S, 110, 0x10e167bee01aa674},
	} {
		t.Run(fixture.typ.String(), func(t *testing.T) {
			const name, rows, cols = "packed.weight", 3, 512
			raw := make([]byte, fixture.blockBytes*6)
			for i := range raw {
				raw[i] = byte((i*131 + (i*i)>>3 + int(fixture.typ)*17) ^ (i>>2)*61)
			}
			for b, scale := range []uint16{0x3f40, 0xbc00, 0x3421, 0x0400, 0x8000, 0} {
				binary.LittleEndian.PutUint16(raw[b*fixture.blockBytes:], scale)
			}
			model := buildGGUF(3, nil, []ggufTensor{{name: name, dims: []uint64{cols, rows}, dtype: fixture.typ, data: raw}})
			file, err := ParseGGUFQuiet(model)
			if err != nil {
				t.Fatal(err)
			}
			index, sizes := indexTensors(file), inferTensorSizes(model, file)
			weight, err := loadWeight(model, file.DataOffset, name, index, sizes, false, true, false, false)
			if err != nil {
				t.Fatal(err)
			}
			if weight.F32 != nil || &weight.Raw[0] != &model[file.DataOffset] {
				t.Fatal("decoded or copied borrowed GGUF tensor")
			}
			decoded, err := loadWeight(model, file.DataOffset, name, index, sizes, true, false, false, false)
			if err != nil {
				t.Fatal(err)
			}
			h := fnv.New64a()
			var lane [4]byte
			for _, v := range decoded.F32 {
				binary.LittleEndian.PutUint32(lane[:], math.Float32bits(v))
				h.Write(lane[:])
			}
			if got := h.Sum64(); got != fixture.hash {
				t.Fatalf("decoded hash %016x, ggml %016x", got, fixture.hash)
			}
			for row := range rows {
				requireMoEPrefillExact(t, weight.Row(row, cols), decoded.F32[row*cols:(row+1)*cols])
			}
			xs, outs := make([][]float32, 5), make([][]float32, 5)
			for i := range xs {
				xs[i] = randomExpertInput(cols, int64(7100+i))
				outs[i] = make([]float32, rows)
			}
			matvecBatchNoQ8(weight, xs, outs)
			for i, x := range xs {
				out := weight.Matvec(x)
				for row := range rows {
					var want, norm float64
					for j, v := range decoded.F32[row*cols : (row+1)*cols] {
						term := float64(v) * float64(x[j])
						want += term
						norm += math.Abs(term)
					}
					for _, got := range []float32{out[row], outs[i][row]} {
						if !finite32(got) || math.Abs(float64(got)-want) > 1e-6*max(1, norm) {
							t.Fatalf("token %d row %d = %g, want %g", i, row, got, want)
						}
					}
				}
			}
			for _, malformed := range []struct {
				dims []uint64
				data []byte
				want string
			}{
				{[]uint64{128, 2}, raw, "dimensions"},
				{[]uint64{cols, math.MaxUint64}, raw, "dimensions"},
				{[]uint64{cols, rows}, raw[:len(raw)-1], "byte range"},
			} {
				index := map[string]TensorInfo{name: {Dims: malformed.dims, DType: fixture.typ}}
				_, err := loadWeight(malformed.data, 0, name, index, nil, false, true, false, false)
				if err == nil || !strings.Contains(err.Error(), malformed.want) {
					t.Fatalf("got %v, want %q", err, malformed.want)
				}
			}
		})
	}
}
