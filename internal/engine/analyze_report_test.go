package engine

import (
	"encoding/json"
	"math"
	"slices"
	"strings"
	"testing"
)

func TestGGUFReportPagesAndStorage(t *testing.T) {
	g := &GGUFFile{Tensors: []TensorInfo{
		{Name: "blk.10.attn_v.weight", Dims: []uint64{32}, DType: GGMLTypeQ4_0},
		{Name: "blk.2.attn_q.weight", Dims: []uint64{32}, DType: GGMLTypeQ4_0},
		{Name: "blk.2.attn_k.weight", Dims: []uint64{32}, DType: GGMLTypeF16},
		{Name: "output_norm.weight", Dims: []uint64{8}, DType: GGMLTypeF32},
		{Name: "blk.4294967295.unknown", Dims: []uint64{2}, DType: GGMLTypeUnknown},
	}}
	opts := GGUFReportOptions{TensorFilter: "ATTN_", Offset: 1, Limit: 1}
	r, err := BuildGGUFReport(g, nil, -1, opts)
	if err != nil {
		t.Fatal(err)
	}
	if r.Layout != nil || r.Matches != 3 || r.TensorCount != 5 || len(r.Tensors) != 1 || r.Tensors[0].Name != "blk.10.attn_v.weight" || *r.Tensors[0].Bytes != 18 {
		t.Fatalf("page %+v", r)
	}
	if len(r.Blocks) != 3 || r.Blocks[0].Name != "global" || r.Blocks[0].UnknownSizes != 1 || r.Blocks[1].Name != "blk.2" || r.Blocks[2].Name != "blk.10" || !slices.Equal(r.Blocks[1].Types, []string{"F16", "Q4_0"}) {
		t.Fatalf("blocks %+v", r.Blocks)
	}
	if len(r.Components) != 3 || r.Components[0].Name != "Attention" || r.Components[0].Bytes != 100 || r.Components[1].Bytes != 32 {
		t.Fatalf("components %+v", r.Components)
	}
	opts.Offset = math.MaxInt
	r, err = BuildGGUFReport(g, nil, -1, opts)
	if err != nil || r.Matches != 3 || r.Tensors == nil || len(r.Tensors) != 0 {
		t.Fatalf("empty page %+v, %v", r, err)
	}
	for _, opts := range []GGUFReportOptions{{Limit: 501}, {Limit: -1}, {Offset: -1}, {ContextTokens: -2}} {
		if _, err := BuildGGUFReport(g, nil, -1, opts); err == nil {
			t.Errorf("accepted %+v", opts)
		}
	}
}

func TestGGUFReportNonfiniteMetadata(t *testing.T) {
	g := &GGUFFile{Version: 3, DataOffset: 128, Metadata: map[string]MetaValue{
		"general.architecture": {Value: "llama"},
		"llama.rope.freq_base": {Value: float32(math.NaN())},
	}}
	r, err := BuildGGUFReport(g, nil, 128, GGUFReportOptions{})
	if err != nil || r.Layout.Warnings != 1 || r.Layout.Issues[0].Code != "invalid_rope" {
		t.Fatalf("report %+v: %v", r, err)
	}
	if _, err := json.Marshal(r); err != nil {
		t.Fatal(err)
	}
}

func TestGGUFReportDoesNotExposeShardOrMetadata(t *testing.T) {
	g := &GGUFFile{Tensors: []TensorInfo{{Name: "unrecognized", Dims: []uint64{1}, DType: GGMLTypeUnknown, Shard: []byte("private")}}, Metadata: map[string]MetaValue{"description": {Kind: "string", Value: "private"}}}
	r, err := BuildGGUFReport(g, nil, -1, GGUFReportOptions{})
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(r)
	if err != nil || r.Tensors[0].Bytes != nil || strings.Contains(string(data), "private") || strings.Contains(string(data), "cHJpdmF0ZQ==") {
		t.Fatalf("unexpected report %s: %v", data, err)
	}
}
