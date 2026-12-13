package mlximport

import (
	"bytes"
	"encoding/binary"
	"slices"
	"testing"

	"github.com/SimonWaldherr/GopherLLM/internal/formats/gguf"
	"github.com/SimonWaldherr/GopherLLM/internal/formats/safetensors"
)

func TestPackBonsaiRow(t *testing.T) {
	packed := make([]byte, 64)
	for i := range packed {
		packed[i] = byte(i * 7)
	}
	scales := []byte{0, 0x38, 0, 0x3c} // 0.5, 1.0
	biases := []byte{0, 0xb8, 0, 0xbc}
	dst := make([]byte, 72)
	if err := packBonsaiRow(dst, packed, scales, biases); err != nil {
		t.Fatal(err)
	}
	for i := range 4 {
		if !bytes.Equal(dst[18*i:18*i+2], scales[2*(i/2):2*(i/2)+2]) ||
			!bytes.Equal(dst[18*i+2:18*i+18], packed[16*i:16*i+16]) {
			t.Fatalf("Q2_0 block %d did not preserve the scale and packed codes", i)
		}
	}
	biases[1] = 0x38
	if err := packBonsaiRow(dst, packed, scales, biases); err == nil {
		t.Fatal("accepted an asymmetric affine group")
	}
	scales[1], biases[1] = 0x7c, 0xfc
	if err := packBonsaiRow(dst, packed, scales, biases); err == nil {
		t.Fatal("accepted a nonfinite scale")
	}
}

func TestBonsaiGroupedGDNRoundTrip(t *testing.T) {
	const rows, columns = 14, 128
	tensor := exportTensor{
		PlannedTensor: gguf.PlannedTensor{Dims: []uint64{columns, rows}, DType: gguf.GGMLTypeQ2_0},
		weights:       make([]byte, rows*32), scales: make([]byte, rows*2), biases: make([]byte, rows*2), group: 128,
		gdnOrder: gdnRowOrder{start: 2, groups: 2, repetitions: 3, unit: 2},
	}
	for row := range rows {
		binary.LittleEndian.PutUint16(tensor.scales[2*row:], uint16(row)+0x3800)
		binary.LittleEndian.PutUint16(tensor.biases[2*row:], uint16(row)+0xb800)
		tensor.weights[32*row] = byte(row)
	}
	var out bytes.Buffer
	if err := tensor.write(&out); err != nil {
		t.Fatal(err)
	}
	var got []byte
	for row := range rows {
		block := out.Bytes()[36*row:]
		source := block[2]
		got = append(got, source)
		if binary.LittleEndian.Uint16(block[:2]) != uint16(source)+0x3800 || !bytes.Equal(block[:2], block[18:20]) {
			t.Fatalf("row %d does not carry its source group's scale", row)
		}
	}
	want := []byte{0, 1, 2, 3, 8, 9, 4, 5, 10, 11, 6, 7, 12, 13}
	if !slices.Equal(got, want) {
		t.Fatalf("tiled rows %v, want %v", got, want)
	}
}
func TestInterleaveLlamaPackedRows(t *testing.T) {
	tensor := exportTensor{
		PlannedTensor:  gguf.PlannedTensor{Dims: []uint64{32, 4}, DType: gguf.GGMLTypeQ4_1},
		weights:        make([]byte, 4*16),
		scales:         make([]byte, 4*2),
		biases:         make([]byte, 4*2),
		sourceType:     safetensors.F16,
		group:          32,
		interleaveHead: 4,
	}
	for row := range 4 {
		for i := range 16 {
			tensor.weights[row*16+i] = byte(row) * 0x11
		}
		binary.LittleEndian.PutUint16(tensor.scales[row*2:], 0x3c00+uint16(row))
		binary.LittleEndian.PutUint16(tensor.biases[row*2:], 0xbc00+uint16(row))
	}
	var dst bytes.Buffer
	if err := tensor.write(&dst); err != nil {
		t.Fatal(err)
	}
	for output, source := range []uint16{0, 2, 1, 3} {
		block := dst.Bytes()[output*20 : (output+1)*20]
		if binary.LittleEndian.Uint16(block) != 0x3c00+source ||
			binary.LittleEndian.Uint16(block[2:]) != 0xbc00+source ||
			!bytes.Equal(block[4:], bytes.Repeat([]byte{byte(source) * 0x11}, 16)) {
			t.Fatalf("row %d does not contain source row %d: %x", output, source, block)
		}
	}
}

func TestCanonicalScalesPreservesNonzeroCodesAndSource(t *testing.T) {
	weights := make([]byte, 4*32)
	weights[63] = 0x10
	scales := []byte{0xd7, 0xb3, 0xd7, 0x33, 0x80, 0x7f, 0x80, 0x38}
	original := bytes.Clone(scales)
	scratch := make([]byte, len(scales))
	got := canonicalScales(scratch, weights, scales, 64)
	if !bytes.Equal(scales, original) || !bytes.Equal(got, []byte{0, 0, 0xd7, 0x33, 0x80, 0x7f, 0x80, 0x38}) {
		t.Fatalf("scales %x, source %x", got, scales)
	}
	weights[0] = 1
	if !bytes.Equal(canonicalScales(scratch, weights, scales, 64), original) {
		t.Fatal("second row inherited a zero scale from the first")
	}
}

func TestHybridOutputColumnOrder(t *testing.T) {
	// Two key heads with three value heads each. Keep each entire block,
	// including its coefficients, with its corresponding recurrent state.
	v := exportTensor{
		PlannedTensor: gguf.PlannedTensor{Dims: []uint64{192, 1}, DType: gguf.GGMLTypeQ4_1},
		weights:       make([]byte, 96), scales: make([]byte, 12), biases: make([]byte, 12),
		bits: 4, group: 32, sourceType: safetensors.F16,
		columnOrder: gdnRowOrder{groups: 2, repetitions: 3, unit: 32},
	}
	for i := range 6 {
		v.weights[16*i] = byte(i)
		v.scales[2*i] = byte(i + 1)
	}
	var buf bytes.Buffer
	if err := v.write(&buf); err != nil {
		t.Fatal(err)
	}
	for i, src := range []byte{0, 3, 1, 4, 2, 5} {
		block := buf.Bytes()[i*20:]
		if block[0] != src+1 || block[4] != src {
			t.Fatalf("block %d = %x", i, block[:5])
		}
	}
}
