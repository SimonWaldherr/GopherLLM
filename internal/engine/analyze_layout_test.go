package engine

import (
	"bytes"
	"math"
	"slices"
	"testing"
)

func TestGGUFLayoutAccounting(t *testing.T) {
	var buf bytes.Buffer
	writer, err := NewGGUFWriter(&buf, nil, []PlannedTensor{
		{Name: "quant", Dims: []uint64{256}, DType: GGMLTypeIQ1_S},
		{Name: "float", Dims: []uint64{2}, DType: GGMLTypeF32},
	}, 64)
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range []int{50, 8} {
		if err := writer.WriteTensor(make([]byte, n)); err != nil {
			t.Fatal(err)
		}
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	g, err := ParseGGUFQuiet(buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	slices.Reverse(g.Tensors)
	length := int64(buf.Len())
	l := CheckGGUFLayout(g, length)
	if !l.Complete || l.Alignment != 64 || l.HeaderBytes != int64(g.DataOffset) || l.TensorBytes != 58 ||
		l.PaddingBytes != 14 || l.Errors != 0 || l.Warnings != 0 || g.Tensors[0].Name != "float" {
		t.Fatalf("unexpected report or mutated header: %+v", l)
	}
	for _, n := range []int64{0, 1, 56} {
		l := CheckGGUFLayout(g, length+n)
		if !l.Complete || l.PaddingBytes != 14+n || l.Warnings != 0 {
			t.Fatalf("optional final padding %d: %+v", n, l)
		}
	}
	if l := CheckGGUFLayout(g, length-1); l.Complete || l.Errors != 1 || l.Issues[0].Code != "out_of_bounds" {
		t.Fatalf("missed truncated last tensor: %+v", l)
	}
	g.Tensors[0].Offset += 64
	l = CheckGGUFLayout(g, length+64+56+10)
	if !l.Complete || l.GapBytes != 64 || l.TrailingBytes != 10 || l.Warnings != 2 ||
		l.FileBytes != l.HeaderBytes+l.TensorBytes+l.PaddingBytes+l.GapBytes+l.TrailingBytes {
		t.Fatalf("unexpected extra space: %+v", l)
	}
}

func TestGGUFLayoutMalformedTensors(t *testing.T) {
	for _, tc := range []struct {
		tensor TensorInfo
		code   string
	}{
		{TensorInfo{Dims: []uint64{0}}, "invalid_dimensions"},
		{TensorInfo{Dims: []uint64{1 << 62, 4}}, "invalid_dimensions"},
		{TensorInfo{Dims: []uint64{1 << 61}, DType: GGMLTypeF64}, "size_overflow"},
		// The element count is divisible by the block width but the rows are not.
		{TensorInfo{Dims: []uint64{16, 2}, DType: GGMLTypeQ4_0}, "block_width"},
		{TensorInfo{Dims: []uint64{1}, Offset: math.MaxUint64 - 31}, "out_of_bounds"},
		{TensorInfo{Dims: []uint64{1}, Offset: 4}, "tensor_alignment"},
	} {
		tc.tensor.Name = "bad"
		l := CheckGGUFLayout(&GGUFFile{Version: 3, DataOffset: 32, Tensors: []TensorInfo{tc.tensor}}, 256)
		if l.Complete || l.Errors != 1 || l.Issues[0].Code != tc.code || l.Issues[0].Tensor != "bad" {
			t.Errorf("%s: %+v", tc.code, l)
		}
	}
	unknown := TensorInfo{Name: "unknown", DType: GGMLTypeUnknown, Dims: []uint64{7, 4}}
	if n, size, ok := ggufTensorSize(unknown); n != 28 || size != 0 || ok {
		t.Fatalf("unknown type: %d elements, %d bytes, known=%t", n, size, ok)
	}
	l := CheckGGUFLayout(&GGUFFile{Version: 3, DataOffset: 32, Tensors: []TensorInfo{unknown}}, 256)
	if l.Complete || l.Errors != 0 || l.Warnings != 1 || l.Issues[0].Code != "unknown_type" {
		t.Fatalf("cannot account for unknown encoding: %+v", l)
	}
}

func TestGGUFLayoutOverlapAndIssueLimit(t *testing.T) {
	g := &GGUFFile{Version: 3, DataOffset: 32, Tensors: []TensorInfo{
		{Name: "nested", Offset: 64, Dims: []uint64{1}},
		{Name: "outer", Dims: []uint64{32}},
		{Name: "nested", Offset: 32, Dims: []uint64{1}},
	}}
	l := CheckGGUFLayout(g, 160)
	if l.Errors != 3 || l.Issues[0].Code != "duplicate_name" ||
		l.Issues[1].Code != "overlap" || l.Issues[2].Code != "overlap" {
		t.Fatalf("expected duplicate and both nested overlaps: %+v", l)
	}
	g.Tensors = slices.Repeat(g.Tensors[1:2], 100)
	l = CheckGGUFLayout(g, 160)
	if l.Errors != 198 || len(l.Issues) != ggufLayoutIssueLimit {
		t.Fatalf("findings not bounded: %d total, %d reported", l.Errors, len(l.Issues))
	}
}

func TestGGUFLayoutShards(t *testing.T) {
	g := &GGUFFile{Version: 3, Metadata: map[string]MetaValue{
		"split.no":    {Kind: "u16", Value: uint16(1)},
		"split.count": {Kind: "u16", Value: uint16(2)},
	}, DataOffset: 32, Tensors: []TensorInfo{{Name: "w", Dims: []uint64{4}}}}
	if l := CheckGGUFLayout(g, 48); !l.Complete || l.SplitIndex != 1 || l.SplitCount != 2 {
		t.Fatalf("single shard: %+v", l)
	}
	g.Metadata = nil
	g.Tensors = append(g.Tensors, TensorInfo{Name: "v", Dims: []uint64{4}, Shard: make([]byte, 16)})
	if l := CheckGGUFLayout(g, 48); l.Complete || l.Errors != 0 || l.Warnings != 1 || l.Issues[0].Code != "merged_shards" {
		t.Fatalf("separate offset spaces: %+v", l)
	}
}

func TestGGUFLayoutMalformedHeader(t *testing.T) {
	for _, v := range []uint32{0, 1, 2, 3, 99} {
		l := CheckGGUFLayout(&GGUFFile{Version: v, DataOffset: 32}, 32)
		if l.Complete != (v == 2 || v == 3) {
			t.Errorf("unexpected version %d check: %+v", v, l)
		}
	}
	for _, v := range []any{uint32(0), int16(-1), int64(-1), uint64(1<<32 + 32), "32"} {
		g := &GGUFFile{Version: 3, DataOffset: 32, Metadata: map[string]MetaValue{"general.alignment": {Value: v}}}
		if l := CheckGGUFLayout(g, 32); l.Complete || l.Errors == 0 {
			t.Errorf("accepted alignment %T(%v): %+v", v, v, l)
		}
	}
	if l := CheckGGUFLayout(&GGUFFile{Version: 3, DataOffset: 64}, 32); l.Complete || l.Errors != 1 || l.Issues[0].Code != "truncated_header" {
		t.Fatalf("missed truncated header: %+v", l)
	}
}
