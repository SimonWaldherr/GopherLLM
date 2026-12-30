package engine

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
)

func TestCompareGGUF(t *testing.T) {
	base := &GGUFFile{Version: 2, Tensors: []TensorInfo{
		{Name: "z", DType: GGMLTypeF16, Dims: []uint64{2}},
		{Name: "a", DType: GGMLTypeF32, Dims: []uint64{32, 2}},
		{Name: "same", DType: GGMLTypeF32, Dims: []uint64{1}, Offset: 320},
	}, Metadata: map[string]MetaValue{
		"tokens": {Kind: "array", Value: []string{"a", "secret string"}},
		"q":      {Kind: "u32", Value: uint32(1)},
		"scores": {Kind: "array", Value: []float32{float32(math.NaN())}},
	}}
	other := &GGUFFile{Version: 3, Tensors: []TensorInfo{
		{Name: "same", DType: GGMLTypeF32, Dims: []uint64{1}},
		{Name: "b", DType: GGMLTypeF16, Dims: []uint64{4}},
		{Name: "a", DType: GGMLTypeQ4_0, Dims: []uint64{32, 1}},
	}, Metadata: map[string]MetaValue{
		"a":      {Kind: "str", Value: "secret string"},
		"scores": {Kind: "array", Value: []float32{float32(math.NaN())}},
		"tokens": {Kind: "array", Value: []string{"a", "different"}},
	}}
	d := CompareGGUF(base, other)
	if d.TensorBytesDelta == nil || *d.TensorBytesDelta != 30-264 || *d.BaseTensorBytes != 264 || *d.OtherTensorBytes != 30 {
		t.Fatalf("unexpected payload sizes: %+v", d)
	}
	if d.TensorsAdded != 1 || d.TensorsRemoved != 1 || d.TensorsChanged != 1 || d.TensorsReshaped != 1 || d.TensorsRetyped != 1 ||
		len(d.TensorChanges) != 3 || d.TensorChanges[0].Name != "a" || d.TensorChanges[1].Name != "b" || d.TensorChanges[2].Name != "z" {
		t.Fatalf("tensor changes: %+v", d)
	}
	if d.MetadataAdded != 1 || d.MetadataRemoved != 1 || d.MetadataChanged != 1 ||
		!slices.Equal(d.MetadataChanges, []GGUFMetadataChange{{"a", "added"}, {"q", "removed"}, {"tokens", "changed"}}) {
		t.Fatalf("metadata changes: %+v", d)
	}
	if base.Tensors[0].Name != "z" || other.Tensors[0].Name != "same" {
		t.Fatal("comparison reordered descriptors")
	}
	other.Tensors[2].Dims[0] = 128
	var text strings.Builder
	d.WriteText(&text)
	if !strings.Contains(text.String(), "F32 [32 2] -> Q4_0 [32 1]") || !strings.Contains(text.String(), "(-234)") {
		t.Fatal(text.String())
	}
	data, err := json.Marshal(d)
	if err != nil || strings.Contains(string(data)+text.String(), "secret string") || !strings.Contains(string(data), `"tensor_bytes_delta":-234`) {
		t.Fatalf("comparison output: %s %v", data, err)
	}
}

func TestCompareGGUFBounds(t *testing.T) {
	g := &GGUFFile{Metadata: make(map[string]MetaValue)}
	for i := 99; i >= 0; i-- {
		key := fmt.Sprintf("k%02d", i)
		g.Tensors = append(g.Tensors, TensorInfo{Name: key, Dims: []uint64{32}, DType: GGMLTypeUnknown})
		g.Metadata[key] = MetaValue{Kind: "u32", Value: uint32(i)}
	}
	d := CompareGGUF(&GGUFFile{}, g)
	if d.OtherTensorBytes != nil || d.TensorBytesDelta != nil || d.TensorsAdded != 100 || d.MetadataAdded != 100 ||
		len(d.TensorChanges) != ggufChangeLimit || len(d.MetadataChanges) != ggufChangeLimit ||
		d.TensorChanges[0].Name != "k00" || d.MetadataChanges[0].Key != "k00" {
		t.Fatalf("comparison: %+v", d)
	}
	var text strings.Builder
	d.WriteText(&text)
	if strings.Count(text.String(), "88 more") != 2 {
		t.Fatal(text.String())
	}
}
