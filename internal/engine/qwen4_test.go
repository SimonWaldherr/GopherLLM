package engine

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestQwen4NativeGenerationAndNextN(t *testing.T) {
	raw := tinyQwen4GGUF(t, 6)
	r, err := RunnerFromGGUFBytes(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if r.kind != loadedQwen4 || r.config.NLayers != 2 || r.qwen4.deltaSlots != 1 || r.qwen4.qsaSlots != 1 || r.qwen4.draft == nil {
		t.Fatal("Qwen4 did not load both trunk mixers and the separate NextN block")
	}
	cache, buf := r.generationWorkspace(8)
	inputs := []uint32{3, 5, 6, 3, 8, 7}
	run := func() []float32 {
		var logits []float32
		for pos, token := range inputs {
			r.forwardTokenInto(cache, buf, token, pos, &logits)
		}
		for _, v := range logits {
			if !finite32(v) {
				t.Fatal("forward produced non-finite logits")
			}
		}
		return logits
	}
	if first := run(); !slices.Equal(first, run()) {
		t.Fatal("reusing the workspace at position zero changed logits")
	}
	// Force layer-major prompt chunks with a scalar MoE fallback. The last
	// token spans three prompts chunks and all prior cache rows remain usable.
	prompt := slices.Repeat(inputs, 6)
	var serial, chunked []float32
	for pos, token := range prompt {
		r.forwardTokenInto(cache, buf, token, pos, &serial)
	}
	r.qwen4.batchedExperts = true
	if err := r.prefillQwen4(t.Context(), cache, buf, prompt, &chunked); err != nil {
		t.Fatal(err)
	}
	r.qwen4.batchedExperts = false
	if !slices.Equal(serial, chunked) {
		t.Fatal("layer-major prompt logits differ from serial CPU")
	}
	opts := DefaultGenerationOptions()
	opts.MaxTokens, opts.Sampler.Temperature = 4, 0
	target, err := r.Generate("hello", opts)
	if err != nil {
		t.Fatal(err)
	}
	opts.MTPDraftTokens = 1
	draft, err := r.Generate("hello", opts)
	if err != nil {
		t.Fatal(err)
	}
	if draft.Text != target.Text || draft.ReasoningText != target.ReasoningText ||
		draft.FinishReason != target.FinishReason || draft.Stats.GeneratedTokens != target.Stats.GeneratedTokens {
		t.Fatal("NextN changed the target answer, reasoning or completion boundary")
	}
	if s := draft.Stats.Speculation; s == nil || s.DraftedTokens == 0 || s.AcceptedTokens > s.DraftedTokens {
		t.Fatalf("invalid NextN stats: %+v", s)
	}
	if _, err := RunnerFromGGUFBytes(tinyQwen4GGUF(t, 8)); err == nil || !strings.Contains(err.Error(), "attn_qkv_gate.weight") {
		t.Fatalf("malformed QKV/gate shape was accepted: %v", err)
	}
}

func TestQwen4ReusesExactPromptBoundary(t *testing.T) {
	r, err := RunnerFromGGUFBytes(tinyQwen4GGUF(t, 6))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	opts := DefaultGenerationOptions()
	opts.MaxTokens, opts.Sampler.Temperature, opts.Sampler.RepeatPenalty = 1, 0, 1
	complete := func(prompt string, reuse bool) GenerationResult {
		t.Helper()
		res, err := r.Complete(prompt, opts)
		if err != nil {
			t.Fatal(err)
		}
		want := 0
		if reuse {
			want = res.Stats.PromptTokens
		}
		if res.PromptCache == nil || res.PromptCache.Hit != reuse || res.PromptCache.ReusedTokens != want {
			t.Fatalf("prompt %q cache = %+v, want %d reused tokens", prompt, res.PromptCache, want)
		}
		return res
	}
	const prompt = "hello"
	cold := complete(prompt, false)
	if warm := complete(prompt, true); warm.Text != cold.Text || warm.FinishReason != cold.FinishReason {
		t.Fatal("an identical prompt changed its continuation")
	}
	complete(prompt+" world", false)
	complete(prompt, false)
	opts.Sampler.RepeatPenalty = 1.1
	complete(prompt, false) // The old greedy prediction used another penalty.
	complete(prompt, true)  // The new boundary can serve this sampler.

	cache, buf := r.workspaceCache, r.workspaceBuf
	r.forwardQwen4Body(cache, buf, 3, cache.qwen4.next)
	complete(prompt, false)
	opts.MTPDraftTokens = 1
	complete(prompt, false)
	opts.MTPDraftTokens = 0
	complete(prompt, false)
	complete(prompt, true)
	r.ClearConversationCache()
	complete(prompt, false)
}

func TestQwen4ContextBudgetFitsPublishedLayout(t *testing.T) {
	cfg := Config{MaxSeqLen: 1 << 20, SSMHeads: 32, SSMState: 128, SSMGroups: 16, SSMInner: 4096, SSMConv: 4, KVDim: 512}
	w := qwen4Weights{
		qsa: qwen4QSAConfig{IndexDim: 128, IndexPool: 4}, deltaSlots: 30, qsaSlots: 10,
		draft: new(qwen4DraftWeights),
	}
	budget := int64(qwen4DefaultCacheMiB(32<<30)) << 20
	if budget != 512<<20 {
		t.Fatalf("32 GiB host cache budget is %d bytes", budget)
	}
	if got := qwen4MaxContext(cfg, w, budget); got != 9984 {
		t.Fatalf("FP32 K/V context: got %d, want 9984", got)
	}
	w.qsa.CacheF16 = true
	if got := qwen4MaxContext(cfg, w, budget); got != 19456 {
		t.Fatalf("FP16 K/V context: got %d, want 19456", got)
	}
}

func TestQwen4AutoTuneKeepsNativeSchedule(t *testing.T) {
	r, err := RunnerFromGGUFBytes(tinyQwen4GGUF(t, 6))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	res, cached, err := r.AutoTuneOrCached(AutoTuneOptions{TunePrefill: true}, true)
	if err != nil {
		t.Fatal(err)
	}
	if cached || res.Policy == "" || res.PrefillChunk != qwen4PLEPrefetchSpan || res.BaselineDecodeMs != 0 {
		t.Fatalf("expected the native Qwen4 schedule without calibration: %+v", res)
	}
}

func TestQwen4ResidentPolicy(t *testing.T) {
	for _, tt := range []struct {
		setting   string
		outOfCore bool
		fp16      bool
		want      bool
	}{
		{setting: "0"},
		{setting: "1", want: true},
		{setting: "1", outOfCore: true},
		{setting: "1", fp16: true},
		{want: qwen4ResidentAutoAvailable()},
	} {
		got, reason := qwen4ResidentPolicy(tt.setting, tt.outOfCore, tt.fp16)
		if got != tt.want || reason == "" {
			t.Errorf("policy(%q, %t, %t) = %t, %q, want %t", tt.setting, tt.outOfCore, tt.fp16, got, reason, tt.want)
		}
	}
	w := qwen4Weights{qsa: qwen4QSAConfig{IndexTopK: 1024}}
	if !w.residentContextFits(1024) || w.residentContextFits(1025) {
		t.Fatal("resident context must fit the QSA window")
	}
	w.qsa.IndexTopK = 4096
	if !w.residentContextFits(2048) || w.residentContextFits(2049) {
		t.Fatal("resident context must fit the Metal capacity")
	}
}

func TestQwen4MmapRequirementFromEitherShard(t *testing.T) {
	prefix := filepath.Join(t.TempDir(), "checkpoint")
	for i := range 2 {
		meta := map[string]MetaValue{
			"split.no":    {Kind: "u16", Value: uint16(i)},
			"split.count": {Kind: "u16", Value: uint16(2)},
		}
		if i == 0 {
			meta["general.architecture"] = MetaValue{Kind: "str", Value: qwen4Arch}
		}
		var raw bytes.Buffer
		writer, err := NewGGUFWriter(&raw, meta, nil, 32)
		if err != nil {
			t.Fatal(err)
		}
		if err := writer.Close(); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(splitShardPath(prefix, i+1, 2), raw.Bytes(), 0600); err != nil {
			t.Fatal(err)
		}
	}
	for i := range 2 {
		if !qwen4NeedsMappedModel(splitShardPath(prefix, i+1, 2)) {
			t.Fatalf("Qwen4 shard %d could fall back to reading the entire file", i+1)
		}
	}
}

func tinyQwen4GGUF(t *testing.T, qkvRows uint64) []byte {
	t.Helper()
	base := newChatTokenizer("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>")
	vocab := base.Vocab
	meta := map[string]MetaValue{
		"general.architecture":                      {Kind: "str", Value: qwen4Arch},
		"tokenizer.ggml.model":                      {Kind: "str", Value: "llama"},
		"tokenizer.ggml.tokens":                     {Kind: "array", Value: vocab},
		"tokenizer.ggml.add_bos_token":              {Kind: "bool", Value: false},
		"qwen4exp.attention.layer_norm_rms_epsilon": {Kind: "f32", Value: float32(1e-6)},
		"qwen4exp.attention.recurrent_layers":       {Kind: "array", Value: []bool{true, false, false}},
	}
	ints := func(values ...int32) MetaValue {
		array := make([]MetaValue, len(values))
		for i, v := range values {
			array[i] = MetaValue{Kind: "i32", Value: v}
		}
		return MetaValue{Kind: "array", Value: array}
	}
	meta["qwen4exp.attention.compress_ratios"] = ints(0, 2, 2)
	meta["qwen4exp.rope.dimension_sections"] = ints(1, 0, 0, 0)
	for key, val := range map[string]uint32{
		"embedding_length": 4, "block_count": 3, "nextn_predict_layers": 1, "context_length": 256,
		"attention.head_count": 2, "attention.head_count_kv": 1, "attention.key_length": 2, "attention.value_length": 2,
		"attention.indexer.head_count": 2, "attention.indexer.key_length": 2, "attention.indexer.top_k": 4,
		"rope.dimension_count": 2, "hyper_connection.count": 2, "hyper_connection.low_rank": 2,
		"ssm.conv_kernel": 2, "ssm.inner_size": 2, "ssm.state_size": 2, "ssm.time_step_rank": 1, "ssm.group_count": 1,
		"expert_count": 2, "expert_used_count": 1, "expert_feed_forward_length": 4, "expert_shared_feed_forward_length": 4,
	} {
		meta[qwen4Arch+"."+key] = MetaValue{Kind: "u32", Value: val}
	}
	var plan []PlannedTensor
	add := func(name string, dims ...uint64) {
		plan = append(plan, PlannedTensor{Name: name, Dims: dims, DType: GGMLTypeF32})
	}
	hc := func(prefix string, scatter bool) {
		add(prefix+"norm.weight", 8)
		if scatter {
			add(prefix+"down_inject.weight", 8, 4)
		} else {
			add(prefix+"down.weight", 8, 2)
		}
		add(prefix+"up.weight", 2, 8)
	}
	add("token_embd.weight", 4, uint64(len(vocab)))
	add("output.weight", 4, uint64(len(vocab)))
	hc("output_hc_", false)
	for i := range 3 {
		prefix := fmt.Sprintf("blk.%d.", i)
		hc(prefix+"hc_attn_", true)
		hc(prefix+"hc_ffn_", true)
		if i == 0 {
			add(prefix+"attn_qkv_gate.weight", 4, qkvRows+2)
			add(prefix+"ssm_beta_alpha.weight", 4, 2)
			add(prefix+"ssm_a", 1)
			add(prefix+"ssm_dt.bias", 1)
			add(prefix+"ssm_norm.weight", 2)
			add(prefix+"ssm_conv1d.weight", 2, 6)
			add(prefix+"ssm_out.weight", 2, 4)
		} else {
			add(prefix+"attn_q.weight", 4, 8)
			add(prefix+"attn_k.weight", 4, 2)
			add(prefix+"attn_v.weight", 4, 2)
			add(prefix+"attn_output.weight", 4, 4)
			add(prefix+"attn_q_norm.weight", 2)
			add(prefix+"attn_k_norm.weight", 2)
			add(prefix+"indexer.q_proj.weight", 4, 4)
			add(prefix+"indexer.k_proj.weight", 4, 2)
			add(prefix+"indexer.q_norm.weight", 2)
			add(prefix+"indexer.k_norm.weight", 2)
		}
		add(prefix+"ffn_gate_inp.weight", 4, 2)
		for _, name := range []string{"gate", "up", "down"} {
			add(prefix+"ffn_"+name+"_exps.weight", 4, 4, 2)
			add(prefix+"ffn_"+name+"_shexp.weight", 4, 4)
		}
		add(prefix+"ffn_gate_inp_shexp.weight", 4)
		if i == 2 {
			hc(prefix+"nextn.hc_head_", false)
			add(prefix+"nextn.eh_proj.weight", 8, 4)
			add(prefix+"nextn.enorm.weight", 4)
			add(prefix+"nextn.hnorm.weight", 8)
		}
	}
	var raw bytes.Buffer
	writer, err := NewGGUFWriter(&raw, meta, plan, 32)
	if err != nil {
		t.Fatal(err)
	}
	for tensor, desc := range plan {
		n := 1
		for _, d := range desc.Dims {
			n *= int(d)
		}
		data := make([]byte, n*4)
		for i := range n {
			v := float32((i*37+tensor*11)%101-50) / 100
			switch {
			case strings.HasSuffix(desc.Name, ".ssm_a"):
				v = -0.5
			case strings.HasSuffix(desc.Name, "norm.weight"):
				v += 1
			case desc.Name == "output.weight" && i/4 == 2:
				v = 0
			}
			binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(v))
		}
		if err := writer.WriteTensor(data); err != nil {
			t.Fatal(err)
		}
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	return raw.Bytes()
}
