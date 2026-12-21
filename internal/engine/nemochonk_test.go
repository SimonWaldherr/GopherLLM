package engine

import (
	"context"
	"encoding/binary"
	"math"
	"slices"
	"testing"
)

func TestIQ1SBlock(t *testing.T) {
	var block [50]byte
	binary.LittleEndian.PutUint16(block[:], 0x3c00)   // d = 1
	block[2] = 1                                      // grid 1 begins with +1 followed by seven -1s
	binary.LittleEndian.PutUint16(block[36:], 0xa000) // multiplier 5, negative offset
	block[33] = 255
	binary.LittleEndian.PutUint16(block[48:], 7<<9) // final grid 2047
	out, ok := dequantTensor(GGMLTypeIQ1_S, block[:], 256)
	if !ok {
		t.Fatal("missing IQ1_S decoder")
	}
	for i, want := range map[int]float32{0: 1.125, 1: -0.875, 31: -0.875, 32: -5.625, 63: -5.625, 64: -0.875, 255: 1.125} {
		if out[i] != want {
			t.Errorf("out[%d] = %g, want %g", i, out[i], want)
		}
	}
}

func TestNemoChonkPrefaultSkipsPaddedBanks(t *testing.T) {
	const name = "blk.3.ffn_down_exps.weight"
	bank := TensorInfo{Name: name, Dims: []uint64{4096, 768, 512, 1}}
	if !isSparseExpertTensor(name, bank) {
		t.Fatal("padded expert bank treated as dense")
	}
	bank.Dims[3] = 2
	if isSparseExpertTensor(name, bank) {
		t.Fatal("discarded non-unit axis")
	}
}

func TestNemoChonkDeltaAndReset(t *testing.T) {
	s := nemoState{recurrent: []float32{2, 4, 0, 1}, history: []float32{2}, keys: [][]float32{{1}}}
	nemoDeltaUpdate(s.recurrent, []float32{1, 0}, []float32{4, 2}, 0.5)
	nemoDeltaUpdate(s.recurrent, []float32{1, 0}, []float32{1, 3}, 0.5)
	if !slices.Equal(s.recurrent, []float32{2, 4, 2, 1}) {
		t.Fatal(s.recurrent)
	}
	s.reset()
	if !slices.Equal(s.recurrent, make([]float32, 4)) || s.history[0] != 0 || len(s.keys[0]) != 0 {
		t.Fatal("state survived reset")
	}
}

func TestNemoChonkStreams(t *testing.T) {
	s := nemoState{streams: [3][]float32{{1}, {2}, {3}}}
	s.write(nemoLink{mix: []float32{0, 1, 0, 0, 0, 1, 1, 0, 0}, write: []float32{1, 2, -1}}, []float32{5})
	for i, want := range []float32{7, 13, -4} {
		if s.streams[i][0] != want {
			t.Errorf("stream %d = %g, want %g", i, s.streams[i][0], want)
		}
	}
}

func TestNemoChonkSparseAttention(t *testing.T) {
	// ReLU applies to each head before weighting. Break ties by position
	// and restore chronological order in the gathered cache.
	keys := make([]float32, 4*nemoIndexDim)
	for i, k := range []float32{-2, 3, 3, 5} {
		keys[i*nemoIndexDim] = k
	}
	query := make([]float32, 2*nemoIndexDim)
	query[0], query[nemoIndexDim] = 1, -1
	for _, format := range []kvFormat{kvF32, kvF16, kvI8} {
		var s nemoState
		chosen := s.indexTopK(keys, query, []float32{1, 2}, 3)
		if chosen[0].position != 0 || chosen[1].position != 1 || chosen[2].position != 3 {
			t.Fatal(chosen)
		}
		cache := newKVCacheWithFormat(2, 32, 32, 4, format)
		q, v := make([]float32, 32), make([]float32, 32)
		for i := range 4 {
			v[0] = float32(i)
			cache.storeKV(1, i, q, v)
		}
		compact := s.gatherRows(cache, 1, chosen)
		out := make([]float32, 32)
		compact.attendHead(0, 0, q, 32, 32, 0, 2, 1, 0, out)
		if diff := math.Abs(float64(out[0]) - 4.0/3); !(diff < 0.01) {
			t.Errorf("format %v: mean = %v", format, out[0])
		}
	}
}

func TestNemoChonkChat(t *testing.T) {
	tok := newChatTokenizer("[MODEL_SETTINGS]", "[/MODEL_SETTINGS]")
	r := &Runner{tok: tok, arch: nemoChonkArch, gguf: &GGUFFile{Metadata: map[string]MetaValue{
		"tokenizer.chat_template": {Kind: "str", Value: "[MODEL_SETTINGS]...[/MODEL_SETTINGS][INST]...[/INST]"},
	}}}
	got, _, _, err := r.renderMistralInstMessages([]ChatMessage{UserMessage("hi")}, "", nil)
	if err != nil {
		t.Fatal(err)
	}
	start := slices.Index(got, tok.TokenToID["[MODEL_SETTINGS]"])
	end := slices.Index(got, tok.TokenToID["[/MODEL_SETTINGS]"])
	if r.chatTemplateKind() != "mistral-inst" || start < 1 || end <= start || !slices.Equal(got[start+1:end], tok.EncodeWithoutBOS(`{"reasoning_effort": "high"}`)) {
		t.Fatal(got)
	}
}

func TestNemoChonkWorkspace(t *testing.T) {
	w := &nemoWeights{layers: make([]nemoLayer, 2), attentionLayers: 1, topK: 2048}
	r := &Runner{kind: loadedNemoChonk, nemo: w, config: Config{
		Arch: nemoChonkArch, NLayers: 2, Dim: 3072, NHeads: 16, NKVHeads: 1, HeadDim: 256, ValueDim: 256, KVDim: 256, MaxSeqLen: 8192,
	}}
	cache, _ := r.generationWorkspace(16)
	if cache.layerCount() != 1 || r.prefixCacheSupported(cache) {
		t.Fatal("unexpected recurrent cache layout")
	}
	want := kvCacheBytes(1, 256, 256, 16, cache.kvFormat()) + w.stateBytes(16, cache.kvFormat())
	if got := kvCacheStorageBytes(cache); got != want {
		t.Fatalf("cache bytes = %d, want %d", got, want)
	}
	cache.nemo.recurrent[0] = 1
	next, _ := r.generationChatWorkspace(32, false)
	if next.nemo != cache.nemo || next.nemo.recurrent[0] != 0 {
		t.Fatal("growth did not recycle and clear recurrent state")
	}
}

// A device can decline both projections after the parallel path has
// started. The CPU fallback must not alias the shared FFN or the next layer.
type nemoDecliningDevice struct{ calls, batches int }

func (*nemoDecliningDevice) newDeltaState(int) nemoSharedState { return nil }
func (*nemoDecliningDevice) delta(*nemoLayer, *nemoState, []float32, []float32, float32, float32, *[3][]float32) bool {
	return false
}

func (*nemoDecliningDevice) close()                                     {}
func (*nemoDecliningDevice) feedForward(*nemoLayer, *DecodeBuffer) bool { return false }
func (*nemoDecliningDevice) routed(*nemoExperts, []ExpertScore, []float32, float32, []float32, *[]float32) bool {
	return false
}
func (d *nemoDecliningDevice) project(*nemoExperts, []ExpertScore, []float32, []float32) bool {
	d.calls++
	return false
}

func (d *nemoDecliningDevice) prefill(_ context.Context, _ *Runner, cache *KVCache, _ *DecodeBuffer, _ []uint32) bool {
	d.batches++
	cache.nemo.history = []float32{1}
	cache.nemo.recurrent = []float32{2}
	return false
}

func TestNemoChonkParallelFallback(t *testing.T) {
	const dim = 16
	var seed int64
	matrix := func(in, out int) Weight {
		seed++
		return Weight{F32: randomExpertInput(in*out, seed), Cols: in, Rows: out}
	}
	link := nemoLink{read: []float32{1, 1, 1}, write: []float32{1, 0, 1},
		mix: []float32{1, 0, 0, 0, 1, 0, 0, 0, 1}, norm: randomExpertInput(dim, 1)}
	m := &nemoExperts{
		read: link.read, preNorm: link.norm, routedNorm: randomExpertInput(nemoLatent, 2),
		router: matrix(dim, 1), bias: []float32{0}, compress: matrix(dim, nemoLatent), expand: matrix(nemoLatent, dim),
		up:   ExpertWeight{Input: nemoLatent, Output: 9, Experts: 1, Weight: matrix(nemoLatent, 9)},
		down: ExpertWeight{Input: 9, Output: nemoLatent, Experts: 1, Weight: matrix(9, nemoLatent)},
	}
	w := &nemoWeights{layers: make([]nemoLayer, 2), attentionLayers: 2, head: link.read, topK: 2048}
	for i := range w.layers {
		w.layers[i] = nemoLayer{slot: i, attn: link, ffn: link, q: matrix(dim, dim), k: matrix(dim, dim), v: matrix(dim, dim), o: matrix(dim, dim), up: matrix(dim, 32), down: matrix(32, dim), moe: m}
	}
	r := Runner{nemo: w, config: Config{Dim: dim, NHeads: 1, HeadDim: dim, ValueDim: dim, ExpertCount: 1, ExpertUsedCount: 1, ExpertWeightsScale: 1, RMSNormEps: 1e-5}}
	r.standard.TokenEmbd = matrix(dim, 3)
	r.standard.OutputNorm = link.norm
	run := func(d nemoDevice) []float32 {
		w.device = d
		cache := newKVCacheWithFormat(2, dim, dim, 3, kvF32)
		cache.nemo = w.newState()
		var b DecodeBuffer
		var out []float32
		for i := range 3 {
			r.forwardNemoChonk(cache, &b, uint32(i), i)
			out = append(out, b.XN...)
		}
		return out
	}
	want := run(nil)
	declined := new(nemoDecliningDevice)
	if got := run(declined); declined.calls != 6 || !slices.Equal(got, want) {
		t.Fatalf("parallel fallback changed output (%d projections)", declined.calls)
	}

	t.Setenv("GOPHERLLM_NO_BATCH_PREFILL", "")
	cache := newKVCacheWithFormat(2, dim, dim, 3, kvF32)
	cache.nemo = w.newState()
	var b DecodeBuffer
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	tokens := []uint32{0, 1, 2}
	if err := r.prefillNemo(ctx, cache, &b, tokens, 0, nil); err != context.Canceled || declined.batches != 0 {
		t.Fatalf("canceled prefill returned %v after %d batches", err, declined.batches)
	}
	if err := r.prefillNemo(t.Context(), cache, &b, tokens, 0, nil); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(cache.nemo.history, []float32{0}) || !slices.Equal(cache.nemo.recurrent, []float32{0}) || !slices.Equal(b.XN, want[2*dim:]) {
		t.Fatal("failed batch left partial state or changed the replayed output")
	}

	// A continuation must preserve both the prefix and recurrent state.
	cache.nemo.history[0] = 7
	if err := r.prefillNemo(t.Context(), cache, &b, tokens[1:], 1, nil); err != nil {
		t.Fatal(err)
	}
	if declined.batches != 1 || cache.nemo.history[0] != 7 || !slices.Equal(b.XN, want[2*dim:]) {
		t.Fatal("continuation reset the prefix or used fresh-prompt batching")
	}
}
