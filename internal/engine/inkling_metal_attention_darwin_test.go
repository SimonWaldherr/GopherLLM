//go:build darwin && cgo && metal

package engine

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestInklingMetalAttention(t *testing.T) {
	if !MetalAvailable() {
		t.Skipf("Metal unavailable: %s", MetalError())
	}
	const cols = 512
	formats := [6]GGMLType{GGMLTypeQ6_K, GGMLTypeQ4_K, GGMLTypeQ8_0, GGMLTypeQ5_K, GGMLTypeBF16, GGMLTypeQ8_0}
	rows := [6]int{128, 64, 64, 32, 7, 128}
	var matrices [6]Weight
	var storage []byte
	var offsets [7]int
	for i, typ := range formats {
		for row := range rows[i] {
			values := randomExpertInput(cols, int64(3010+i*rows[0]+row))
			switch typ {
			case GGMLTypeQ4_K:
				storage = append(storage, QuantizeRowQ4K(values, cols)...)
			case GGMLTypeQ5_K:
				storage = append(storage, QuantizeRowQ5K(values, cols)...)
			case GGMLTypeQ6_K:
				storage = append(storage, QuantizeRowQ6K(values, cols)...)
			case GGMLTypeQ8_0:
				storage = append(storage, QuantizeRowQ8_0(values, cols)...)
			case GGMLTypeBF16:
				for _, v := range values {
					storage = binary.LittleEndian.AppendUint16(storage, uint16(math.Float32bits(v)>>16))
				}
			}
		}
		offsets[i+1] = len(storage)
	}
	path := filepath.Join(t.TempDir(), "inkling-attention.bin")
	if err := os.WriteFile(path, storage, 0600); err != nil {
		t.Fatal(err)
	}
	mapping, err := OpenMmap(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { mapping.Close() })
	for i, typ := range formats {
		matrices[i] = Weight{Raw: mapping.Bytes()[offsets[i]:offsets[i+1]], Type: typ, Rows: rows[i], Cols: cols}
	}
	group := bindMetalAttentionGroup(matrices[:], true)
	if group == nil {
		t.Fatalf("bind: %s", MetalError())
	}
	t.Cleanup(func() { releaseMetalAttentionGroup(group) })
	qkv := bindMetalAttentionGroup(matrices[:3], true)
	if qkv == nil {
		t.Fatalf("bind QKV: %s", MetalError())
	}
	t.Cleanup(func() { releaseMetalAttentionGroup(qkv) })
	withQ8Activations(false, func() {
		var buf DecodeBuffer
		for shared := range 2 {
			for i := range buf.inkling.inputs {
				buf.inkling.inputs[i] = randomExpertInput(cols, int64(7210+shared*3+i))
			}
			if !inklingMetalAttention(group, shared == 1, &buf) {
				t.Fatalf("dispatch: %s", MetalError())
			}
			out := [6][]float32{buf.Q, buf.K, buf.V, buf.inkling.rel, buf.inkling.sinks, buf.AttnGate}
			if shared == 1 {
				var short [3][]float32
				if !qkv.project(buf.inkling.inputs[0], nil, nil, [6]*[]float32{&short[0], &short[1], &short[2]}) {
					t.Fatal("QKV projection failed")
				}
				for i := range short {
					assertMetalFiniteClose(t, short[i], out[i])
				}
			}
			for i, matrix := range matrices {
				x := buf.inkling.inputs[0]
				if shared == 0 && (i == 1 || i == 2) {
					x = buf.inkling.inputs[i]
				}
				for row, want := range matrix.Matvec(x) {
					got := out[i][row]
					if !finite32(got) || math.Abs(float64(got-want)) > 0.000035*(1+math.Abs(float64(want))) {
						t.Fatalf("matrix %d row %d: Metal %g, CPU %g", i, row, got, want)
					}
				}
			}
		}
	})
}
