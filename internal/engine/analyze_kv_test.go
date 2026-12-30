package engine

import (
	"math"
	"testing"
)

func TestEstimateGGUFKV(t *testing.T) {
	g := &GGUFFile{Metadata: map[string]MetaValue{
		"general.architecture":          {Value: "llama"},
		"llama.context_length":          {Value: uint32(8192)},
		"llama.block_count":             {Value: uint32(3)},
		"llama.attention.head_count_kv": {Value: uint32(2)},
		"llama.attention.key_length":    {Value: uint32(64)},
		"llama.attention.value_length":  {Value: uint32(32)},
	}}
	a := AnalyzeGGUF(g, nil)
	for _, n := range []int{1, 123, 4096, 8192} {
		got, err := EstimateGGUFKV(g, n)
		elements := int64(n * 3 * 2 * (64 + 32))
		want := GGUFKVEstimate{ContextTokens: n, Layers: 3, F32Bytes: 4 * elements, F16Bytes: 2 * elements, I8Bytes: elements / 32 * 34}
		if err != nil || got != want {
			t.Fatalf("context %d: got %+v, %v, want %+v", n, got, err, want)
		}
		if n == 4096 && (a.KVCacheBytesAt4K != got.F32Bytes || a.KVCacheBytesAt4KF16 != got.F16Bytes || a.KVCacheBytesAt4KI8 != got.I8Bytes) {
			t.Errorf("4K estimate disagrees with analysis: %+v", a)
		}
		if n == 8192 && (a.KVCacheBytesAtFullContext != got.F32Bytes || a.KVCacheBytesAtFullContextF16 != got.F16Bytes || a.KVCacheBytesAtFullContextI8 != got.I8Bytes) {
			t.Errorf("full estimate disagrees with analysis: %+v", a)
		}
	}
	for _, n := range []int{-1, 0, 8193, math.MaxInt} {
		if _, err := EstimateGGUFKV(g, n); err == nil {
			t.Fatalf("accepted context length %d", n)
		}
	}
}

func TestEstimateGGUFKVQwen4Pages(t *testing.T) {
	g := &GGUFFile{Metadata: map[string]MetaValue{
		"general.architecture":                      {Value: qwen4Arch},
		qwen4Arch + ".block_count":                  {Value: uint32(3)},
		qwen4Arch + ".nextn_predict_layers":         {Value: uint32(1)},
		qwen4Arch + ".attention.key_length":         {Value: uint32(32)},
		qwen4Arch + ".attention.indexer.key_length": {Value: uint32(8)},
		qwen4Arch + ".attention.recurrent_layers":   {Value: []bool{true, false, false}},
		qwen4Arch + ".attention.compress_ratios":    {Value: []uint32{0, 2, 2}},
	}}
	for _, tc := range []struct{ tokens, pages int }{{1, 0}, {128, 1}, {129, 1}, {130, 2}} {
		got, err := EstimateGGUFKV(g, tc.tokens)
		elements := int64(tc.tokens * 2 * 32)
		index := int64(tc.pages * 64 * 8 * 4)
		if err != nil || got.Layers != 1 || got.F32Bytes != 4*elements+index || got.F16Bytes != 2*elements+index || got.I8Bytes != 0 {
			t.Fatalf("context %d: %+v, %v", tc.tokens, got, err)
		}
	}
}

func TestEstimateGGUFKVInvalidGeometry(t *testing.T) {
	for _, g := range []*GGUFFile{
		nil, {},
		{Metadata: map[string]MetaValue{
			"general.architecture": {Value: "gemma4"},
			"gemma4.block_count":   {Value: uint32(math.MaxUint32)},
		}},
		{Metadata: map[string]MetaValue{
			"general.architecture":          {Value: "llama"},
			"llama.block_count":             {Value: uint32(1000)},
			"llama.attention.head_count_kv": {Value: uint32(100000)},
			"llama.attention.key_length":    {Value: uint32(100000000)},
		}},
	} {
		if _, err := EstimateGGUFKV(g, 2048); err == nil {
			t.Fatalf("accepted invalid geometry: %+v", g)
		}
		if g != nil && AnalyzeGGUF(g, nil).KVCacheBytesAtFullContext != 0 {
			t.Fatal("invalid geometry produced a wrapped cache size")
		}
	}
}

func TestAnalyzeGGUFStableTiesAndOverflow(t *testing.T) {
	g := &GGUFFile{Tensors: []TensorInfo{
		{Name: "z", DType: GGMLTypeF16, Dims: []uint64{2}},
		{Name: "a", DType: GGMLTypeF32, Dims: []uint64{1}},
	}}
	a := AnalyzeGGUF(g, nil)
	if a.DTypes[0].Type != GGMLTypeF32 || a.LargestTensors[0].Name != "a" {
		t.Fatalf("wrong tie order: %+v", a)
	}
	g.Tensors = []TensorInfo{
		{Name: "x", DType: GGMLTypeF16, Dims: []uint64{1 << 61}},
		{Name: "y", DType: GGMLTypeF16, Dims: []uint64{1 << 61}},
		{Name: "z", DType: GGMLTypeF16, Dims: []uint64{1 << 62}},
		{Name: "bad", DType: GGMLTypeF16, Dims: []uint64{math.MaxUint64, 3}},
	}
	a = AnalyzeGGUF(g, nil)
	if a.Params != 1<<62 || a.FileBytes != 1<<62 || a.DTypes[0].Bytes != 1<<62 || a.DTypes[0].Params != 1<<62 || a.BitsPerWeight != 0 {
		t.Fatalf("wrapped totals: %+v", a)
	}
}
