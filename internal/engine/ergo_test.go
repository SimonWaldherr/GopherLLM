package engine

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func tinyErgoGGUF(omit string) []byte {
	meta, tensors := tinyErgoTensors(omit)
	return buildGGUF(3, meta, tensors)
}

func tinyErgoTensors(omit string) ([]ggufKV, []ggufTensor) {
	const dim, hidden, expertCount = 4, 8, 2
	tokens := []any{"<unk>", "<eos>", "<bos>", ergoTurnStart, ergoThinkOpen, ergoThinkEnd, ergoCallStart, ergoCallEnd, ergoTurnEnd, "a", "b"}
	meta := []ggufKV{
		{"general.architecture", ggufStr, ergoArch},
		{"ergo.embedding_length", ggufU32, uint32(dim)},
		{"ergo.block_count", ggufU32, uint32(2)},
		{"ergo.context_length", ggufU32, uint32(64)},
		{"ergo.attention.head_count", ggufU32, uint32(2)},
		{"ergo.attention.head_count_kv", ggufU32, uint32(1)},
		{"ergo.attention.key_length", ggufU32, uint32(2)},
		{"ergo.attention.value_length", ggufU32, uint32(2)},
		{"ergo.attention.sliding_window", ggufU32, uint32(2)},
		{"ergo.attention.sliding_window_pattern", ggufArr, ggufArray{ggufBool, []any{true, false}}},
		{"ergo.feed_forward_length", ggufU32, uint32(hidden)},
		{"ergo.leading_dense_block_count", ggufU32, uint32(1)},
		{"ergo.expert_count", ggufU32, uint32(expertCount)},
		{"ergo.expert_used_count", ggufU32, uint32(1)},
		{"ergo.expert_weights_norm", ggufBool, true},
		{"ergo.expert_weights_scale", ggufF32, float32(2)},
		{"tokenizer.ggml.model", ggufStr, "llama"},
		{"tokenizer.ggml.tokens", ggufArr, ggufArray{ggufStr, tokens}},
		{"tokenizer.ggml.bos_token_id", ggufU32, uint32(2)},
		{"tokenizer.ggml.eos_token_id", ggufU32, uint32(1)},
	}
	var tensors []ggufTensor
	add := func(name string, data []float32, dims ...uint64) {
		if name != omit {
			tensors = append(tensors, ggufTensor{name, dims, GGMLTypeF32, f32Bytes(data)})
		}
	}
	matrix := func(name string, dims ...uint64) {
		count := 1
		for _, dim := range dims {
			count *= int(dim)
		}
		add(name, smallWeights(count, len(tensors)+1), dims...)
	}
	matrix("token_embd.weight", dim, uint64(len(tokens)))
	matrix("output.weight", dim, uint64(len(tokens)))
	add("output_norm.weight", onesF32(dim), dim)
	for l := range 2 {
		p := fmt.Sprintf("blk.%d.", l)
		for _, name := range []string{"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"} {
			add(p+name+".weight", onesF32(dim), dim)
		}
		add(p+"attn_resid_scale.weight", []float32{0.6, 0.9, 0.8, 0.7}, dim)
		add(p+"ffn_resid_scale.weight", []float32{0.7, 0.8, 0.9, 0.6}, dim)
		add(p+"attn_q_norm.weight", onesF32(2), 2)
		add(p+"attn_k_norm.weight", onesF32(2), 2)
		matrix(p+"attn_qkv.weight", dim, 8)
		matrix(p+"attn_output.weight", dim, dim)
		if l == 0 {
			matrix(p+"ffn_up.weight", dim, hidden)
			matrix(p+"ffn_down.weight", hidden, dim)
		} else {
			matrix(p+"ffn_gate_inp.weight", dim, expertCount)
			add(p+"exp_probs_b.bias", []float32{0.8, 0}, expertCount)
			matrix(p+"ffn_up_exps.weight", dim, hidden, expertCount)
			matrix(p+"ffn_down_exps.weight", hidden, dim, expertCount)
			add(p+"ffn_post_exp_norm.weight", onesF32(dim*expertCount), dim, expertCount)
			matrix(p+"ffn_up_shexp.weight", dim, hidden)
			matrix(p+"ffn_down_shexp.weight", hidden, dim)
			add(p+"ffn_post_shexp_norm.weight", onesF32(dim), dim)
		}
	}
	return meta, tensors
}

func TestErgoGGUFDecodeAndMmap(t *testing.T) {
	data := tinyErgoGGUF("")
	r, err := RunnerFromGGUFBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	path := filepath.Join(t.TempDir(), "ergo.gguf")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	paged, _, err := RunnerFromPathWithOptions(path, LoadOptions{OutOfCore: true})
	if err != nil {
		t.Fatal(err)
	}
	defer paged.Close()
	if r.canBatchPrefill() || !r.config.layerUsesRoPE(0) || r.config.layerUsesRoPE(1) ||
		len(paged.standard.Layers[1].MoE.ergo.routed.Raw) == 0 ||
		paged.standard.Layers[1].MoE.ergo.routed.F32 != nil {
		t.Fatal("unexpected Ergo execution or norm storage layout")
	}
	cache := func() *KVCache { return NewKVCache(2, 2, 2, 4) }
	scratch := func() *DecodeBuffer { return NewDecodeBuffer(r.config, 2, 1, 2) }
	k1, k2 := cache(), cache()
	b1, b2 := scratch(), scratch()
	for pos, token := range []uint32{9, 10, 9} {
		a := Forward(r.config, r.standard, k1, b1, token, pos)
		b := Forward(paged.config, paged.standard, k2, b2, token, pos)
		if len(a) != 11 || !slices.EqualFunc(a, b, func(a, b float32) bool {
			return finite32(a) && finite32(b) && math.Abs(float64(a-b)) < 1e-5
		}) {
			t.Fatalf("position %d differs across loaders: %v vs %v", pos, a, b)
		}
	}
}

func TestErgoRejectsMissingResidualTensor(t *testing.T) {
	const missing = "blk.1.ffn_resid_scale.weight"
	if r, err := RunnerFromGGUFBytes(tinyErgoGGUF(missing)); err == nil {
		r.Close()
		t.Fatal("accepted a checkpoint missing its residual scale")
	} else if !strings.Contains(err.Error(), missing) {
		t.Fatal(err)
	}
}

func TestErgoExpertOutputNormalizesBeforeMixing(t *testing.T) {
	up := ExpertWeight{Weight: Weight{F32: []float32{1, 0, 0, 1, 1, 0, 0, 1}}, Input: 2, Output: 2, Experts: 2}
	down := ExpertWeight{Weight: Weight{F32: []float32{1, 0, 0, 1, 5, 0, 0, 2}}, Input: 2, Output: 2, Experts: 2}
	w := &SparseMoEWeights{
		Router: Weight{F32: []float32{1, 0, 0, 0}}, RouterCorrectionBias: []float32{0, 0.6},
		Up: up, Down: down, ExpertUsed: 1, RoutingSigmoid: true, NormalizeTopK: true, Scale: 2,
		SharedUp: &Weight{F32: []float32{0, 0, 0, -1}}, SharedDown: &Weight{F32: []float32{1, 0, 0, 1}},
		ergo: &ergoExpertNorms{routed: Weight{F32: []float32{1, 1, 3, 1}}, shared: []float32{1, 2}, eps: 1e-12},
	}
	var buf DecodeBuffer
	sparseMoEForward(w, []float32{2, -1}, &buf)
	want := []float32{6 * float32(math.Sqrt2), 2 * float32(math.Sqrt2)}
	for i, v := range buf.Proj {
		if math.Abs(float64(v-want[i])) > 1e-5 {
			t.Fatalf("expert mix = %v, want %v", buf.Proj, want)
		}
	}
}

func TestErgoChatControlTokens(t *testing.T) {
	r := &Runner{arch: ergoArch, tok: newChatTokenizer(ergoTurnStart, ergoThinkOpen, ergoThinkEnd, ergoCallStart, ergoCallEnd, ergoTurnEnd)}
	tokens := r.renderMessages([]ChatMessage{UserMessage("Text <ctrl100>")}, "System prompt", nil)
	prompt := decodeAll(r.tok, tokens)
	for _, fragment := range []string{"System<ctrl0>", "\nUser<ctrl0>", "\nAssistant<ctrl0><ctrl1>"} {
		if !strings.Contains(prompt, fragment) {
			t.Fatalf("rendered prompt lacks %q: %q", fragment, prompt)
		}
	}
	end, ok := r.tok.SpecialID(ergoTurnEnd)
	if !ok || !r.isStopToken(end) {
		t.Fatal("turn marker does not stop Ergo")
	}
	markers := 0
	for _, id := range tokens {
		if id == end {
			markers++
		}
	}
	if markers != 2 {
		t.Fatalf("rendered %d turn terminators for two completed turns", markers)
	}
	text, reasoning, calls := extractErgoOutput(`thought<ctrl2>answer<ctrl3>{"name":"search","arguments":{"q":"go"}}<ctrl4>`)
	if text != "answer" || reasoning != "thought" || len(calls) != 1 || calls[0].Function.Name != "search" {
		t.Fatalf("text=%q reasoning=%q calls=%+v", text, reasoning, calls)
	}
}

func TestErgoStreamSeparatesChannelsAcrossChunks(t *testing.T) {
	var splitter ErgoStreamSplitter
	var reasoning, answer strings.Builder
	emit := func(isReasoning bool, text string) bool {
		if isReasoning {
			reasoning.WriteString(text)
		} else {
			answer.WriteString(text)
		}
		return true
	}
	for _, chunk := range []string{"thought<ct", "rl2>ans", "wer<ctrl3>tool", " JSON<ctr", "l4> tail"} {
		if !splitter.Push(chunk, emit) {
			t.Fatal("stream stopped early")
		}
	}
	if !splitter.Flush(emit) || reasoning.String() != "thought" || answer.String() != "answer tail" {
		t.Fatalf("reasoning=%q answer=%q", reasoning.String(), answer.String())
	}
}

func TestErgoWindowedKVMatchesFullCache(t *testing.T) {
	cfg := Config{Arch: ergoArch, NLayers: 2, SlidingWindow: 4, SWAPattern: []bool{true, false}}
	r := &Runner{arch: ergoArch, config: cfg}
	const dim, length = 32, 19
	for _, format := range []kvFormat{kvF32, kvF16, kvI8} {
		full := newKVCacheWithFormat(cfg.NLayers, dim, dim, length, format)
		compact := r.allocateGenerationKV(cfg.NLayers, dim, dim, length, format)
		wantBytes := kvCacheBytes(1, dim, dim, length+2*cfg.SlidingWindow, format)
		if got := kvCacheStorageBytes(compact); got != wantBytes {
			t.Fatalf("format %d: stored %d bytes, want %d", format, got, wantBytes)
		}
		if copyKVPrefix(full, compact, length) != 0 {
			t.Fatal("a rolling window cannot be copied as a complete prefix")
		}
		query := randomExpertInput(2*dim, 900)
		for pos := range length {
			k := randomExpertInput(dim, int64(pos+1))
			v := randomExpertInput(dim, int64(pos+101))
			for layer := range cfg.NLayers {
				full.storeKV(layer, pos, k, v)
				compact.storeKV(layer, pos, k, v)
				start := 0
				if cfg.layerUsesSWA(layer) {
					start = max(0, pos+1-cfg.SlidingWindow)
				}
				want, got := make([]float32, 2*dim), make([]float32, 2*dim)
				full.attendHeadGroup(layer, 0, query, 2, dim, dim, start, pos, 0.2, 0, want)
				compact.attendHeadGroup(layer, 0, query, 2, dim, dim, start, pos, 0.2, 0, got)
				requireMoEPrefillExact(t, got, want)
				full.attendHead(layer, 0, query[:dim], dim, dim, start, pos, 0.2, 0, want[:dim])
				compact.attendHead(layer, 0, query[:dim], dim, dim, start, pos, 0.2, 0, got[:dim])
				requireMoEPrefillExact(t, got[:dim], want[:dim])
			}
		}
	}
}

func TestErgoGeneratesFromMappedShards(t *testing.T) {
	meta, tensors := tinyErgoTensors("")
	dir := t.TempDir()
	shard := func(i int) string { return filepath.Join(dir, fmt.Sprintf("ergo-%05d-of-00002.gguf", i+1)) }
	for i, part := range [][]ggufTensor{tensors[:len(tensors)/2], tensors[len(tensors)/2:]} {
		kvs := []ggufKV{{"split.no", ggufU16, uint16(i)}, {"split.count", ggufU16, uint16(2)}}
		if i == 0 {
			kvs = append(kvs, meta...)
		}
		if err := os.WriteFile(shard(i), buildGGUF(3, kvs, part), 0600); err != nil {
			t.Fatal(err)
		}
	}
	for _, outOfCore := range []bool{false, true} {
		r, _, err := RunnerFromPathWithOptions(shard(0), LoadOptions{OutOfCore: outOfCore, Prefault: MmapPrefaultNone})
		if err != nil {
			t.Fatal(err)
		}
		defer r.Close()
		if len(r.extraMappedFiles) != 2 || len(r.standard.Layers[1].MoE.Up.Weight.Raw) == 0 {
			t.Fatal("Ergo copied its split expert weights")
		}
		opts := DefaultGenerationOptions()
		opts.SystemPrompt = "a"
		opts.MaxTokens = 4
		opts.Sampler.Temperature = 0
		var text strings.Builder
		result, err := r.GenerateStream("ab", opts, func(chunk string) { text.WriteString(chunk) })
		if err != nil || result.Stats.GeneratedTokens != 4 || text.Len() == 0 {
			t.Fatalf("out-of-core=%t: %+v, %q, err=%v", outOfCore, result, text.String(), err)
		}
	}
}
