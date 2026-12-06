//go:build darwin && cgo && metal

package engine

import (
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"testing"
)

func TestMetalSplitMistralBorrowsDenseWeights(t *testing.T) {
	if !MetalAvailable() {
		t.Skip(MetalError())
	}
	forceExactMetalReference(t)
	oldDecode := metalDenseDecodeEnabled
	metalDenseDecodeEnabled = true
	t.Cleanup(func() { metalDenseDecodeEnabled = oldDecode })

	single, shard := writeMetalSplitMistralFixture(t)
	load := func(path string) *Runner {
		r, _, err := RunnerFromPathWithOptions(path, LoadOptions{UseMetal: true, Prefault: MmapPrefaultNone})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = r.Close() })
		if !r.IsMapped() || r.OutOfCore() {
			t.Fatalf("Metal model %q was not loaded from a mapping", filepath.Base(path))
		}
		return r
	}
	ref, split := load(single), load(shard)
	if len(split.metalShardMappings) != 2 {
		t.Fatalf("Metal runner retained %d shard ranges, want 2", len(split.metalShardMappings))
	}
	var borrowBytes int64
	for i := range split.standard.Layers {
		for _, matrix := range metalDenseMemoryMatrices(&split.standard.Layers[i]) {
			if !weightBytesInMetalMappings(matrix.Raw, nil, split.metalShardMappings) {
				t.Fatal("packed projection does not reference its shard")
			}
			if matrix.Metal == nil {
				borrowBytes += int64(len(matrix.Raw))
			}
		}
	}
	if borrowBytes == 0 {
		t.Fatal("fixture has no lazily bound projections")
	}

	type state struct {
		r     *Runner
		cache *KVCache
		buf   *DecodeBuffer
	}
	workspace := func(r *Runner) state {
		cache, buf := r.generationWorkspace(40)
		return state{r, cache, buf}
	}
	want, got := workspace(ref), workspace(split)
	step := func(s state, pos int, token uint32) uint32 {
		if !tryMetalDenseDecodeOutput(s.r.config, s.r.standard, s.cache, s.buf, token, pos, nil) {
			t.Fatalf("dense Metal decode declined at position %d: %s", pos, MetalError())
		}
		var logits []float32
		s.r.standard.Output.MatvecInto(s.buf.XN, &logits)
		return argmaxFiniteToken(logits)
	}
	var token uint32 = 3
	for pos := range 12 {
		next, refNext := step(got, pos, token), step(want, pos, token)
		metalDenseMemoryExact(t, "dense hidden state", got.buf.XN, want.buf.XN)
		if next != refNext {
			t.Fatalf("token at position %d: got %d, want %d", pos, next, refNext)
		}
		token = next
	}
	s := got.buf.metalDense
	if s.borrowedWeightBytes != borrowBytes || s.copiedWeightBytes != 0 {
		t.Fatalf("Metal weight bytes: borrowed=%d copied=%d, want %d/0", s.borrowedWeightBytes, s.copiedWeightBytes, borrowBytes)
	}
}

func writeMetalSplitMistralFixture(t *testing.T) (string, string) {
	t.Helper()
	c, w, _ := metalPrefillFixtureWithFFN(t, "mistral3", metalQ6KDirectMinRows, GGMLTypeQ6_K)
	base, err := ParseGGUFQuiet(buildTinyQuantizedMistralGGUF())
	if err != nil {
		t.Fatal(err)
	}
	for key, value := range map[string]int{
		"block_count": c.NLayers, "embedding_length": c.Dim, "feed_forward_length": c.HiddenDim,
		"attention.head_count": c.NHeads, "attention.head_count_kv": c.NKVHeads,
		"attention.key_length": c.HeadDim, "attention.value_length": c.ValueDim,
		"rope.dimension_count": c.RopeDimensionCount,
	} {
		base.Metadata[c.Arch+"."+key] = MetaValue{Kind: "u32", Value: uint32(value)}
	}
	tokens, _ := base.Metadata["tokenizer.ggml.tokens"].AsStringArray()
	base.Metadata["tokenizer.ggml.tokens"] = MetaValue{Kind: "array", Value: tokens[:c.VocabSize]}
	base.Metadata["tokenizer.ggml.scores"] = MetaValue{Kind: "array", Value: make([]float32, c.VocabSize)}
	matrix := func(name string, w Weight) ggufTensor {
		return ggufTensor{name: name, dims: []uint64{uint64(w.Cols), uint64(w.Rows)}, dtype: w.Type, data: w.Raw}
	}
	vector := func(name string, v []float32) ggufTensor {
		return ggufTensor{name: name, dims: []uint64{uint64(len(v))}, dtype: GGMLTypeF32, data: f32Bytes(v)}
	}
	tensors := []ggufTensor{
		matrix("token_embd.weight", Weight{Rows: c.VocabSize, Cols: c.Dim, Type: GGMLTypeF32, Raw: f32Bytes(w.TokenEmbd.F32)}),
		vector("output_norm.weight", w.OutputNorm),
		matrix("output.weight", w.Output),
	}
	for i, layer := range w.Layers {
		prefix := fmt.Sprintf("blk.%d.", i)
		// Each row of the gate is one Q6_K block. Reinterpret the existing
		// blocks as single-block rows so the real loader prepares this gate.
		gate := Weight{Rows: c.HiddenDim, Cols: c.Dim, Type: GGMLTypeQ6_K, Raw: layer.W2.Raw}
		tensors = append(tensors, vector(prefix+"attn_norm.weight", layer.AttnNorm),
			matrix(prefix+"attn_q.weight", layer.WQ), matrix(prefix+"attn_k.weight", layer.WK),
			matrix(prefix+"attn_v.weight", layer.WV), matrix(prefix+"attn_output.weight", layer.WO),
			vector(prefix+"ffn_norm.weight", layer.FFNNorm), matrix(prefix+"ffn_gate.weight", gate),
			matrix(prefix+"ffn_up.weight", layer.W3), matrix(prefix+"ffn_down.weight", layer.W2))
	}

	write := func(path string, metadata map[string]MetaValue, tensors []ggufTensor) {
		t.Helper()
		file, err := os.Create(path)
		if err != nil {
			t.Fatal(err)
		}
		defer file.Close()
		plan := make([]PlannedTensor, len(tensors))
		for i, tensor := range tensors {
			plan[i] = PlannedTensor{Name: tensor.name, Dims: tensor.dims, DType: tensor.dtype}
		}
		writer, err := NewGGUFWriter(file, metadata, plan, 32)
		if err != nil {
			t.Fatal(err)
		}
		for _, tensor := range tensors {
			if err := writer.WriteTensor(tensor.data); err != nil {
				t.Fatal(err)
			}
		}
		if err := writer.Close(); err != nil {
			t.Fatal(err)
		}
	}
	dir := t.TempDir()
	single, prefix := filepath.Join(dir, "single.gguf"), filepath.Join(dir, "split")
	write(single, base.Metadata, tensors)
	middle := len(tensors) / 2
	for i, part := range [][]ggufTensor{tensors[:middle], tensors[middle:]} {
		metadata := make(map[string]MetaValue)
		if i == 0 {
			maps.Copy(metadata, base.Metadata)
		}
		metadata["split.no"] = MetaValue{Kind: "u16", Value: uint16(i)}
		metadata["split.count"] = MetaValue{Kind: "u16", Value: uint16(2)}
		write(splitShardPath(prefix, i+1, 2), metadata, part)
	}
	return single, splitShardPath(prefix, 2, 2)
}
