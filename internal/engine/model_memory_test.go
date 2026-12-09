package engine

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestMappedModelMemoryAdmission(t *testing.T) {
	const gib = 1 << 30
	options := LoadOptions{UseMetal: true, PrepareQuantized: true, Prefault: MmapPrefaultAll}
	for _, tc := range []struct {
		name     string
		bytes    int64
		capacity uint64
		paged    bool
	}{
		{"unknown memory", 40 * gib, 0, false},
		{"fits with workspace", 30 * gib, 32 * gib, false},
		{"workspace would not fit", 30*gib + 1, 32 * gib, true},
		{"larger than RAM", 40 * gib, 32 * gib, true},
		{"small container", 768, 1024, false},
		{"small container over budget", 769, 1024, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := admitMappedModel(options, tc.bytes, tc.capacity)
			if tc.paged {
				if !got.OutOfCore || got.UseMetal || got.PrepareQuantized || got.Prefault != MmapPrefaultNone {
					t.Fatalf("expected fully lazy CPU load, got %+v", got)
				}
			} else if !reflect.DeepEqual(got, options) {
				t.Fatalf("options for a fitting model changed to %+v", got)
			}
		})
	}
}

func TestQwen4EngramExcludedFromMetalAdmission(t *testing.T) {
	const fileBytes = int64(36078191840)
	const tableBytes = int64(14080315392)
	const capacity = uint64(32 << 30)
	gguf := &GGUFFile{
		Metadata:   map[string]MetaValue{"general.architecture": {Kind: "str", Value: qwen4Arch}},
		DataOffset: 32,
		Tensors: []TensorInfo{
			{Name: qwen4PLETableName, DType: GGMLTypeQ5_0, Dims: []uint64{128, 160003584}, Offset: 4096},
			{Name: "output.weight", DType: GGMLTypeQ6_K, Dims: []uint64{2048, 248320}, Offset: 4096 + uint64(tableBytes)},
		},
	}
	if got := qwen4EngramBytes(gguf, fileBytes); got != tableBytes {
		t.Fatalf("Engram occupies %d bytes, want %d", got, tableBytes)
	}
	metal := LoadOptions{UseMetal: true}
	if before, after := admitMappedModel(metal, fileBytes, capacity), admitMappedModel(metal, fileBytes-tableBytes, capacity); !before.OutOfCore || after.OutOfCore || !after.UseMetal {
		t.Fatalf("unexpected admission: full file %+v, active tensors %+v", before, after)
	}
	if !qwen4PreferSelectiveMetal("", fileBytes, capacity) ||
		qwen4PreferSelectiveMetal("1", fileBytes, capacity) || qwen4PreferSelectiveMetal("", fileBytes, 64<<30) {
		t.Fatal("oversized Qwen4 should use selective offload unless residency is explicitly requested")
	}
	for _, tc := range []struct {
		name   string
		change func(*GGUFFile)
	}{
		{"overlap at end", func(g *GGUFFile) { g.Tensors[1].Offset-- }},
		{"overlap at start", func(g *GGUFFile) { g.Tensors[1].Offset = 0 }},
		{"past EOF", func(g *GGUFFile) { g.Tensors[0].Offset = uint64(fileBytes) - 1024 }},
		{"overflowing dimensions", func(g *GGUFFile) { g.Tensors[0].Dims = []uint64{128, 1 << 60} }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			broken := *gguf
			broken.Tensors = append([]TensorInfo(nil), gguf.Tensors...)
			tc.change(&broken)
			if got := qwen4EngramBytes(&broken, fileBytes); got != 0 {
				t.Fatalf("discounted %d bytes for an invalid tensor", got)
			}
		})
	}
}

func TestOversizedMappedDecoderBatchesWithoutExpandingWeights(t *testing.T) {
	t.Setenv("GOPHERLLM_MODEL_MEMORY_MIB", "1")
	t.Setenv("GOPHERLLM_PREFILL_CHUNK", "128")
	t.Setenv("GOPHERLLM_NO_BATCH_PREFILL", "")
	path := filepath.Join(t.TempDir(), "decoder.gguf")
	if err := os.WriteFile(path, buildTinyLlamaGGUF(), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, 2*modelMemoryMiB); err != nil {
		t.Fatal(err)
	}
	r, info, err := RunnerFromPathWithOptions(path, LoadOptions{PrepareQuantized: true, UseMetal: true})
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if !info.OutOfCore || !r.OutOfCore() || !r.IsMapped() || !rawScalarWeight(r.standard.Layers[0].WQ) {
		t.Fatal("oversized model must retain its CPU weights as mapped scalar views")
	}
	if _, err := measureDecodeMsPerToken(path, LoadOptions{}, 1); err != errMetalProbeDemandPaged {
		t.Fatalf("Metal timing must skip a demand-paged runner, got %v", err)
	}
	if !r.canBatchPrefill() || r.prefillChunkSize() != 32 {
		t.Fatal("oversized model must use bounded dense prefill")
	}
	cache, buf := r.generationWorkspace(70)
	tokens := make([]uint32, 67)
	for i := range tokens {
		tokens[i] = uint32(3 + i%(r.config.VocabSize-3))
	}
	var got, want []float32
	if err := r.prefillBatched(context.Background(), cache, buf, tokens, &got); err != nil {
		t.Fatal(err)
	}
	k, v, head, kvHeads, value := r.cacheDims()
	serialCache := NewKVCache(r.config.NLayers, k, v, 70)
	serialBuf := NewDecodeBuffer(r.config, head, kvHeads, value)
	for pos, token := range tokens {
		r.forwardTokenInto(serialCache, serialBuf, token, pos, &want)
	}
	requireQwen35BatchValuesWithin(t, "prefill logits", got, want, 5e-5)
	for pos := len(tokens); pos < 70; pos++ {
		token := argmaxFiniteToken(got)
		if wantToken := argmaxFiniteToken(want); token != wantToken {
			t.Fatalf("decode token at position %d: got %d, want %d", pos, token, wantToken)
		}
		r.forwardTokenInto(cache, buf, token, pos, &got)
		r.forwardTokenInto(serialCache, serialBuf, token, pos, &want)
	}
	if next, _ := r.generationWorkspace(74); next.MaxLen != 74 {
		t.Fatalf("out-of-core cache grew to %d positions, want 74", next.MaxLen)
	}
}

func TestMappedScalarExpansionCountsOnlyValidNarrowMatrices(t *testing.T) {
	gguf := &GGUFFile{DataOffset: 32, Tensors: []TensorInfo{
		{DType: GGMLTypeF16, Dims: []uint64{256, 2}},
		{DType: GGMLTypeBF16, Offset: 1024, Dims: []uint64{16, 8, 2}},
		{DType: GGMLTypeF32, Offset: 1536, Dims: []uint64{16, 8}},
		{DType: GGMLTypeF16, Offset: 2048, Dims: []uint64{16}},
		{DType: GGMLTypeF16, Offset: 2080, Dims: []uint64{16, 1 << 60}},
		{DType: GGMLTypeF16, Offset: 4096, Dims: []uint64{16, 8}},
	}}
	if got := mappedScalarExpansion(gguf, 4096); got != 1536 {
		t.Fatalf("widened matrices add %d bytes, want 1536", got)
	}
}
