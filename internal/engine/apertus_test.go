package engine

import (
	"math"
	"slices"
	"strings"
	"testing"
)

func TestApertusGGUFToLogits(t *testing.T) {
	const dim = 4
	meta := []ggufKV{
		{"general.architecture", ggufStr, "apertus"},
		{"apertus.block_count", ggufU32, uint32(1)},
		{"apertus.embedding_length", ggufU32, uint32(dim)},
		{"apertus.feed_forward_length", ggufU32, uint32(dim)},
		{"apertus.attention.head_count", ggufU32, uint32(1)},
		{"apertus.attention.head_count_kv", ggufU32, uint32(1)},
		{"apertus.context_length", ggufU32, uint32(32)},
		{"xielu.alpha_n", ggufArr, ggufArray{ggufF32, []any{float32(-.75)}}},
		{"xielu.alpha_p", ggufArr, ggufArray{ggufF32, []any{float32(.25)}}},
		{"xielu.beta", ggufF32, float32(.5)},
		{"xielu.eps", ggufF32, float32(-1e-6)},
		{"tokenizer.ggml.model", ggufStr, "llama"},
		{"tokenizer.ggml.tokens", ggufArr, ggufArray{ggufStr, []any{"<unk>", "<s>", "</s>", "a"}}},
		{"tokenizer.ggml.bos_token_id", ggufU32, uint32(1)},
		{"tokenizer.ggml.eos_token_id", ggufU32, uint32(2)},
	}
	matrix := func(name string, values []float32) ggufTensor {
		return ggufTensor{name: name, dtype: GGMLTypeF32, dims: []uint64{dim, dim}, data: f32Bytes(values)}
	}
	norm := func(name string) ggufTensor {
		return ggufTensor{name: name, dtype: GGMLTypeF32, dims: []uint64{dim}, data: f32Bytes(onesF32(dim))}
	}
	identity := []float32{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}
	tensors := []ggufTensor{
		matrix("token_embd.weight", []float32{.5, .5, .5, .5, 1, -1, .5, -.5, .5, -.5, 1, -1, -2, -.25, 1.5, 3}),
		norm("output_norm.weight"), matrix("output.weight", identity),
		norm("blk.0.attn_norm.weight"), matrix("blk.0.attn_q.weight", identity), matrix("blk.0.attn_k.weight", identity),
		matrix("blk.0.attn_v.weight", identity), matrix("blk.0.attn_output.weight", make([]float32, dim*dim)),
		norm("blk.0.ffn_norm.weight"), matrix("blk.0.ffn_up.weight", identity), matrix("blk.0.ffn_down.weight", identity),
		norm("blk.0.attn_q_norm.weight"), norm("blk.0.attn_k_norm.weight"),
	}
	r, err := RunnerFromGGUFBytes(buildGGUF(3, meta, tensors))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if !r.config.usesPlainMLP() || ropeInterleaved(r.arch) || !r.canBatchPrefill() {
		t.Fatalf("incorrect Apertus graph for %q", r.arch)
	}
	// Independent float64 reference, with zero attention output and identity
	// up/down projections. xIELU still covers both activation branches.
	want := [...]float32{-.6624672143, -.0936062376, .7223799308, 1.7408442141}
	check := func(logits []float32) {
		t.Helper()
		if len(logits) != len(want) {
			t.Fatalf("got %d logits, want %d", len(logits), len(want))
		}
		for i, value := range logits {
			if !finite32(value) || math.Abs(float64(value-want[i])) > 2e-6 {
				t.Errorf("logit %d = %g, want %g", i, value, want[i])
			}
		}
	}
	var logits []float32
	cache := NewKVCache(1, dim, dim, 8)
	buf := NewDecodeBuffer(r.config, dim, 1, dim)
	ForwardInto(r.config, r.standard, cache, buf, 1, 0, &logits)
	ForwardInto(r.config, r.standard, cache, buf, 3, 1, &logits)
	check(logits)
	ForwardBatchInto(r.config, r.standard, NewKVCache(1, dim, dim, 8), buf, []uint32{1, 3}, 0, true, &logits)
	check(logits)
	_, err = RunnerFromGGUFBytes(buildGGUF(3, meta, tensors[:len(tensors)-1]))
	if err == nil || !strings.Contains(err.Error(), "attn_q_norm and attn_k_norm") {
		t.Fatalf("missing Q/K norm accepted: %v", err)
	}
	missingAlpha := slices.DeleteFunc(meta, func(kv ggufKV) bool { return kv.key == "xielu.alpha_n" })
	_, err = RunnerFromGGUFBytes(buildGGUF(3, missingAlpha, tensors))
	if err == nil || !strings.Contains(err.Error(), "xielu.alpha_n") {
		t.Fatalf("missing xIELU parameter accepted: %v", err)
	}
}
