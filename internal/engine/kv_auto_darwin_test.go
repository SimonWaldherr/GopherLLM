//go:build darwin && arm64 && cgo && metal

package engine

import (
	"testing"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

func TestMetalKVAutoEligibility(t *testing.T) {
	t.Setenv("GOPHERLLM_METAL_DENSE_F16_KV", "1")
	t.Setenv("GOPHERLLM_METAL_DENSE_SHARED_KV", "1")
	t.Setenv("GOPHERLLM_METAL_DENSE_PREFILL", "1")
	t.Setenv("GOPHERLLM_METAL_WHOLE_PREFILL", "1")
	oldDecode, oldAttention, oldFFN := metalDenseDecodeEnabled, metalBatchAttentionEnabled, metalFusedFFNEnabled
	metalDenseDecodeEnabled, metalBatchAttentionEnabled, metalFusedFFNEnabled = true, true, true
	t.Cleanup(func() {
		metalDenseDecodeEnabled, metalBatchAttentionEnabled, metalFusedFFNEnabled = oldDecode, oldAttention, oldFFN
	})

	newRunner := func(dim, hidden, layers int) *Runner {
		c := Config{Arch: "ministral", Dim: dim, HiddenDim: hidden, NHeads: 32, NKVHeads: 8, NLayers: layers,
			HeadDim: 128, ValueDim: 128, RopeDimensionCount: 128, KVMul: 4, KVDim: 1024, MaxSeqLen: 16384,
			ResidualScale: 1, VocabSize: 131072}
		weight := func(rows, cols int) Weight {
			return Weight{Rows: rows, Cols: cols, Type: GGMLTypeQ4_K}
		}
		norm := make([]float32, c.Dim)
		layer := LayerWeights{AttnNorm: norm, FFNNorm: norm, WQ: weight(4096, c.Dim), WK: weight(1024, c.Dim),
			WV: weight(1024, c.Dim), WO: weight(c.Dim, 4096), W1: weight(c.HiddenDim, c.Dim),
			W3: weight(c.HiddenDim, c.Dim), W2: weight(c.Dim, c.HiddenDim)}
		layer.W1.Metal = &MetalWeight{q4: &metalbackend.Weight{}}
		w := ModelWeights{OutputNorm: norm, Output: weight(c.VocabSize, c.Dim), Layers: make([]LayerWeights, c.NLayers)}
		w.Output.Metal = layer.W1.Metal
		for i := range w.Layers {
			w.Layers[i] = layer
		}
		// Only metadata and prepared-handle identity are read during selection.
		return &Runner{config: c, standard: w, metalMapping: []byte{1}}
	}
	for _, tt := range []struct {
		name   string
		change func(*Runner)
	}{
		{"CPU checkpoint", func(r *Runner) { r.metalMapping = nil }},
		{"hybrid runtime", func(r *Runner) { r.kind = loadedQwen35 }},
		{"other dense architecture", func(r *Runner) { r.config.Arch = "qwen3" }},
		{"other geometry", func(r *Runner) { r.config.NLayers-- }},
		{"short model context", func(r *Runner) { r.config.MaxSeqLen = 4095 }},
		{"sliding window", func(r *Runner) { r.config.SlidingWindow = 4096 }},
		{"unsupported resident projection", func(r *Runner) { r.standard.Layers[0].WK.Type = GGMLTypeQ5_K }},
		{"unprepared output head", func(r *Runner) { r.standard.Output.Metal = nil }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := newRunner(3072, 9216, 26)
			tt.change(r)
			if r.metalKVAutoEligible() {
				t.Fatal("ineligible model enabled automatic FP16 KV")
			}
		})
	}
	r := newRunner(3072, 9216, 26)
	other := newRunner(5120, 16384, 40)
	t.Setenv("GOPHERLLM_KV_F16", "")
	r.enableAutoMetalKV()
	if !r.autoMetalKV || other.autoMetalKV {
		t.Fatal("auto tuning should enable the policy on the selected runner only")
	}
	if got, auto := r.generationKVFormat(4096, false); got != kvF16 || !auto {
		t.Fatalf("eligible long runner format=%v automatic=%v", got, auto)
	}
	t.Setenv("GOPHERLLM_KV_F16", "0")
	if got, auto := r.generationKVFormat(4096, false); got != kvF32 || auto {
		t.Fatalf("explicit precise format=%v automatic=%v", got, auto)
	}
	t.Setenv("GOPHERLLM_KV_F16", "auto")
	for _, tt := range []struct {
		capacity int
		want     kvFormat
	}{
		{4095, kvF32}, {4096, kvF16}, {16384, kvF16}, {16385, kvF32},
	} {
		if got, auto := other.generationKVFormat(tt.capacity, false); got != tt.want || auto != (tt.want == kvF16) {
			t.Errorf("14B with capacity %d selected format=%v automatic=%v, want %v", tt.capacity, got, auto, tt.want)
		}
	}
	t.Setenv("GOPHERLLM_METAL_DENSE_F16_KV", "0")
	if _, auto := r.generationKVFormat(4096, false); auto {
		t.Fatal("disabled resident FP16 path was selected")
	}
}
