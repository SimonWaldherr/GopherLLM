package engine

import (
	"slices"
	"testing"
)

func TestApertusTextChat(t *testing.T) {
	const developer = "Deliberation: disabled\nTool Capabilities: disabled"
	for _, tc := range []struct {
		name     string
		markers  []string
		hasJinja bool
	}{
		{"v1.1", []string{"<SPECIAL_61>", "<SPECIAL_62>", "<SPECIAL_63>", "<SPECIAL_64>",
			"<SPECIAL_65>", "<SPECIAL_66>", "<SPECIAL_67>", "<SPECIAL_68>"}, false},
		{"2509", []string{"<|system_start|>", "<|system_end|>", "<|developer_start|>", "<|developer_end|>",
			"<|user_start|>", "<|user_end|>", "<|assistant_start|>", "<|assistant_end|>"}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tok := newChatTokenizer(tc.markers...)
			r := &Runner{tok: tok, arch: "apertus"}
			if kind := r.chatTemplateKind(); kind != "" {
				t.Fatalf("bare vocabulary selected chat kind %q", kind)
			}
			var ids [8]uint32
			for i, token := range tc.markers {
				ids[i] = tok.TokenToID[token]
			}
			if tc.hasJinja {
				r.gguf = &GGUFFile{Metadata: map[string]MetaValue{"tokenizer.chat_template": {Kind: "str", Value: tc.markers[6]}}}
			} else {
				tok.EOSID = ids[7]
			}
			want := []uint32{tok.BOSID, ids[0]}
			want = append(want, tok.EncodeContinuation("be nice")...)
			want = append(want, ids[1], ids[2])
			want = append(want, tok.EncodeContinuation(developer)...)
			want = append(want, ids[3], ids[4])
			want = append(want, tok.EncodeContinuation("hi")...)
			want = append(want, ids[5], ids[6])
			if got := r.renderMessages([]ChatMessage{UserMessage("hi")}, "be nice", nil); !slices.Equal(got, want) {
				t.Errorf("chat IDs = %v, want %v", got, want)
			}
			if !r.isStopToken(ids[7]) || r.isStopToken(ids[6]) {
				t.Error("only the closing assistant marker should stop generation")
			}
		})
	}
}
