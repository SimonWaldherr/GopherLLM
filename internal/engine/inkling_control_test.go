package engine

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"unsafe"
)

func TestInklingBorrowedF32Control(t *testing.T) {
	const name, cols, rows = "ctrl.weight", 64, 3
	values := randomExpertInput(cols*rows, 4441)
	raw := make([]byte, 0, 4*len(values))
	for _, v := range values {
		raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(v))
	}
	path := filepath.Join(t.TempDir(), "control.gguf")
	model := buildGGUF(3, nil, []ggufTensor{{name: name, dims: []uint64{cols, rows}, dtype: GGMLTypeF32, data: raw}})
	if err := os.WriteFile(path, model, 0600); err != nil {
		t.Fatal(err)
	}
	mapping, err := OpenMmap(path)
	if err != nil {
		t.Fatal(err)
	}
	defer mapping.Close()
	data := mapping.Bytes()
	file, err := ParseGGUFQuiet(data)
	if err != nil {
		t.Fatal(err)
	}
	l := inklingTensorLoader{data: data, offset: file.DataOffset, tensors: indexTensors(file), inferred: inferTensorSizes(data, file), borrow: true}
	weight := l.controlMatrix(name, cols, rows)
	if l.err != nil {
		t.Fatal(l.err)
	}
	if binary.NativeEndian.Uint32([]byte{1, 0, 0, 0}) != 1 {
		if weight.F32 != nil {
			t.Fatal("big-endian host borrowed an F32 view")
		}
		return
	}
	if !slices.Equal(weight.F32, values) || unsafe.Pointer(&weight.F32[0]) != unsafe.Pointer(&data[file.DataOffset]) {
		t.Fatal("aligned F32 view did not preserve the mapped weights")
	}
	x := randomExpertInput(cols, 4442)
	if !slices.Equal(weight.Matvec(x), (Weight{F32: values}).Matvec(x)) {
		t.Fatal("borrowed view did not take the F32 matvec path")
	}
	l.data = append([]byte{0}, data...)[1:]
	if fallback := l.controlMatrix(name, cols, rows); l.err != nil || fallback.F32 != nil || len(fallback.Raw) != len(raw) {
		t.Fatalf("unaligned F32 storage did not fall back to the raw path: %v", l.err)
	}
}
