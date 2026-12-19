package engine

import (
	"bytes"
	"slices"
	"strings"
	"testing"
)

func TestMiniCPM5Decoder(t *testing.T) {
	data := buildTinySparseMoEGGUF(miniCPM5Arch, true, 0)
	r, err := RunnerFromGGUFBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	layer := r.standard.Layers[0]
	w := layer.MoE
	if layer.attnGate == nil || w == nil || !w.RoutingSigmoid || !w.NormalizeTopK || w.Scale != 3.66 || !w.SharedAlways || w.SharedGateIn != nil || len(w.RouterCorrectionBias) != 3 {
		t.Fatal("incomplete MiniCPM5 attention or expert routing")
	}
	cache, buf := r.generationWorkspace(4)
	var logits []float32
	for pos, id := range []uint32{1, 3, 4} {
		r.forwardTokenInto(cache, buf, id, pos, &logits)
	}
	if len(logits) != r.config.VocabSize || slices.ContainsFunc(logits, func(v float32) bool { return !finite32(v) }) {
		t.Fatalf("invalid logits %v", logits)
	}
	// The bias selects the top two experts without changing their equal mass.
	copy(w.RouterCorrectionBias, []float32{-2, 1, 2})
	choices, weights := sparseMoERoute(w, make([]float32, r.config.Dim), buf)
	for i, choice := range choices {
		if choice.Index == 0 || weights[i] != .5 {
			t.Fatalf("route %v %v", choices, weights)
		}
	}
	for _, name := range []string{"attn_gate.weight", "exp_probs_b.bias", "ffn_gate_inp.weight"} {
		broken := bytes.Replace(data, []byte(name), []byte("X"+name[1:]), 1)
		if _, err := RunnerFromGGUFBytes(broken); err == nil {
			t.Fatalf("accepted missing %s", name)
		}
	}
}

func TestThinkingHistoryMarkers(t *testing.T) {
	tok := newInklingChatTestTokenizer()
	for _, tag := range []string{"<|im_start|>", "<|im_end|>", "<think>", "</think>"} {
		addSpecial(tok, tag)
	}
	for _, arch := range []string{miniCPM5Arch, quokkaArch} {
		r := Runner{arch: arch, tok: tok}
		ids := r.renderMessages([]ChatMessage{UserMessage("Hi"), {Role: ChatRoleAssistant, Content: "Answer"}, UserMessage("Again")}, "", nil)
		text := decodeAll(tok, ids)
		if !slices.Contains(ids, tok.TokenToID["</think>"]) || !strings.Contains(text, "assistant\n<think>\n\n</think>\n\nAnswer<|im_end|>") || !r.isStopToken(tok.TokenToID["<|im_end|>"]) {
			t.Fatalf("%s history %q", arch, text)
		}
		if arch == miniCPM5Arch && (ids[0] != tok.BOSID || !strings.HasSuffix(text, "assistant\n")) {
			t.Fatalf("MiniCPM5 prefix %q", text)
		}
		if arch == quokkaArch && ids[len(ids)-2] != tok.TokenToID["<think>"] {
			t.Fatal("missing Quokka thinking control token")
		}
	}
}
