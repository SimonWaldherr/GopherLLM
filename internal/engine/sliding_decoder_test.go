package engine

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
)

func slidingDecoderGGUF(arch string) []byte {
	// The projection is narrower than the residual stream in Muse.
	const dim, hd, ff = 12, 4, 16
	tokens := []any{"<unk>", museBOS, "</s>", museStart, museMessage, museEOM, museEOT, "a", "b", "c", "d", "e"}
	meta := []ggufKV{
		{"general.architecture", ggufStr, arch},
		{"tokenizer.ggml.model", ggufStr, "llama"},
		{"tokenizer.ggml.tokens", ggufArr, ggufArray{ggufStr, tokens}},
		{arch + ".block_count", ggufU32, uint32(2)},
		{arch + ".embedding_length", ggufU32, uint32(dim)},
		{arch + ".feed_forward_length", ggufU32, uint32(ff)},
		{arch + ".attention.head_count", ggufU32, uint32(2)},
		{arch + ".attention.head_count_kv", ggufU32, uint32(1)},
		{arch + ".attention.key_length", ggufU32, uint32(hd)},
		{arch + ".attention.value_length", ggufU32, uint32(hd)},
		{arch + ".attention.sliding_window", ggufU32, uint32(2)},
		{arch + ".attention.sliding_window_pattern", ggufArr, ggufArray{ggufBool, []any{true, false}}},
		{arch + ".rope.freq_base", ggufF32, float32(1e6)},
		{arch + ".rope.freq_base_swa", ggufF32, float32(1e4)},
	}
	if arch == museArch {
		meta = append(meta, ggufKV{arch + ".logit_scale", ggufF32, float32(.25)}, ggufKV{arch + ".final_logit_softcapping", ggufF32, float32(20)})
	}
	var tensors []ggufTensor
	matrix := func(name string, in, out int) {
		tensors = append(tensors, ggufTensor{name, []uint64{uint64(in), uint64(out)}, GGMLTypeF32, f32Bytes(smallWeights(in*out, len(tensors)+1))})
	}
	norm := func(name string, width int) {
		tensors = append(tensors, ggufTensor{name, []uint64{uint64(width)}, GGMLTypeF32, f32Bytes(onesF32(width))})
	}
	matrix("token_embd.weight", dim, len(tokens))
	matrix("output.weight", dim, len(tokens))
	norm("output_norm.weight", dim)
	for i := range 2 {
		p := fmt.Sprintf("blk.%d.", i)
		norm(p+"attn_norm.weight", dim)
		norm(p+"ffn_norm.weight", dim)
		norm(p+"attn_q_norm.weight", hd)
		norm(p+"attn_k_norm.weight", hd)
		matrix(p+"attn_q.weight", dim, 2*hd)
		matrix(p+"attn_k.weight", dim, hd)
		matrix(p+"attn_v.weight", dim, hd)
		matrix(p+"attn_output.weight", 2*hd, dim)
		matrix(p+"ffn_gate.weight", dim, ff)
		matrix(p+"ffn_up.weight", dim, ff)
		matrix(p+"ffn_down.weight", ff, dim)
		if arch == museArch {
			matrix(p+"attn_gate.weight", dim, 2*hd)
			norm(p+"post_attention_norm.weight", dim)
			norm(p+"post_ffw_norm.weight", dim)
		}
	}
	return buildGGUF(3, meta, tensors)
}

func TestMuseAndRelicSlidingDecode(t *testing.T) {
	for _, arch := range []string{museArch, "aion", "relic"} {
		t.Run(arch, func(t *testing.T) {
			r, err := RunnerFromGGUFBytes(slidingDecoderGGUF(arch))
			if err != nil {
				t.Fatal(err)
			}
			defer r.Close()
			c, w := r.config, r.standard
			if c.Arch != arch || c.HeadDim != 4 || c.windowLookback() != 1 || !c.layerUsesSWA(0) || c.layerUsesSWA(1) ||
				!c.layerUsesRoPE(0) || c.layerUsesRoPE(1) == (arch == museArch) || ropeInterleaved(arch) != (arch == museArch) {
				t.Fatalf("invalid attention schedule: %+v", c)
			}
			if arch == museArch && (c.LogitScale != 4 || c.FinalLogitSoftcap != 20 || w.Layers[0].attnGate == nil || c.postNormEpsilon() != 1e-8) {
				t.Fatal("missing Muse transforms")
			}
			cache := func() *KVCache { return NewKVCache(2, 4, 4, 8) }
			buf := func() *DecodeBuffer { return NewDecodeBuffer(c, 4, 1, 4) }
			b, k := buf(), cache()
			if b.RopeSWAInvFreq[1] != .01 || b.RopeInvFreq[1] != .001 {
				t.Fatalf("invalid frequency tables %v %v", b.RopeSWAInvFreq, b.RopeInvFreq)
			}
			tokens := []uint32{7, 8, 9, 10, 11}
			var want, got []float32
			for i, id := range tokens {
				ForwardInto(c, w, k, b, id, i, &want)
			}
			k, b = cache(), buf()
			ForwardBatchInto(c, w, k, b, tokens[:2], 0, false, nil)
			ForwardBatchInto(c, w, k, b, tokens[2:], 2, true, &got)
			requireQwen35BatchValues(t, "prefill", got, want)
			if arch == museArch {
				w.Layers[0].attnGate = nil
				ForwardBatchInto(c, w, cache(), buf(), tokens, 0, true, &got)
				if slices.Equal(got, want) {
					t.Fatal("gate made no difference")
				}
			}
		})
	}
}

func TestSlidingDecoderRejectsIncompleteMetadata(t *testing.T) {
	for _, arch := range []string{museArch, "relic", "aion"} {
		data := slidingDecoderGGUF(arch)
		g, err := ParseGGUF(data)
		if err != nil {
			t.Fatal(err)
		}
		if arch == museArch {
			for i, v := range g.Tensors {
				if v.Name == "blk.1.attn_gate.weight" {
					g.Tensors[i].Name = "missing"
				}
			}
		} else {
			delete(g.Metadata, arch+".rope.freq_base_swa")
		}
		if _, _, err := LoadModel(data, g, false, false, false, nil); err == nil {
			t.Fatalf("%s accepted incomplete model", arch)
		}
	}
}

func TestMuseGateAndScaledLogits(t *testing.T) {
	attn := []float32{2, 3}
	applyAttentionGate(attn, []float32{0, float32(math.Log(2))})
	if attn[0] != 1 || math.Abs(float64(attn[1]-2)) > 1e-5 {
		t.Fatal(attn)
	}
	logits := []float32{80}
	finishLogits(Config{LogitScale: 4, FinalLogitSoftcap: 20}, ModelWeights{}, &logits)
	if math.Abs(float64(logits[0])-20*math.Tanh(1)) > 1e-4 {
		t.Fatal(logits)
	}
}

func TestMuseChatAndStream(t *testing.T) {
	tok := newInklingChatTestTokenizer()
	for _, s := range []string{museBOS, museStart, museEOM, museMessage, museEOT} {
		addSpecial(tok, s)
	}
	r := Runner{arch: museArch, tok: tok}
	ids := r.renderMessages([]ChatMessage{UserMessage("Hello <|eot|>")}, "", nil)
	if s := decodeAll(tok, ids); !strings.HasPrefix(s, museBOS+museStart+"system"+museMessage) || !strings.HasSuffix(s, museStart+"user"+museMessage+"Hello < |eot|>"+museEOT+museStart+"assistant") {
		t.Fatal(s)
	}
	if !r.isStopToken(tok.TokenToID[museEOT]) || r.isStopToken(tok.TokenToID[museEOM]) {
		t.Fatal("incorrect turn stop")
	}
	raw := " to=self" + museMessage + "draft" + museEOM + museStart + "assistant to=user" + museMessage + "a < b" + museEOT + "ignored"
	content, reasoning, _ := r.classifyOutput(raw, nil, nil)
	if content != "a < b" || reasoning != "draft" {
		t.Fatalf("got %q %q", content, reasoning)
	}
	for i := 0; i <= len(raw); i++ {
		var s MuseStreamSplitter
		var text, thought string
		emit := func(reason bool, v string) bool {
			if reason {
				thought += v
			} else {
				text += v
			}
			return true
		}
		s.Push(raw[:i], emit)
		s.Push(raw[i:], emit)
		s.Flush(emit)
		if text != content || thought != reasoning {
			t.Fatalf("split %d: %q %q", i, text, thought)
		}
	}
}

func TestQuokkaAndRelicPromptSuffix(t *testing.T) {
	tok := newInklingChatTestTokenizer()
	addSpecial(tok, "<|im_start|>")
	addSpecial(tok, "<|im_end|>")
	for _, arch := range []string{"quokka", "relic", "aion"} {
		r := Runner{arch: arch, tok: tok}
		prompt := decodeAll(tok, r.renderMessages([]ChatMessage{UserMessage("Hi")}, "", nil))
		suffix := "<|im_start|>assistant\n"
		if arch == quokkaArch {
			suffix += "<think>\n"
		}
		if !strings.HasSuffix(prompt, suffix) || strings.Contains(prompt, "xhigh") != (arch == quokkaArch) {
			t.Fatalf("%s: %q", arch, prompt)
		}
	}
}
