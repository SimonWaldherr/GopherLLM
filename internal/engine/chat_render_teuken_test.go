package engine

import (
	"io"
	"os"
	"slices"
	"strings"
	"testing"
)

func TestRenderTeukenMessages(t *testing.T) {
	vocab := []string{"<unk>", "<s>", "</s>", "<pad>", "<eod>", "<placeholder_tok_0>", "▁", "\n"}
	for c := '!'; c <= '~'; c++ {
		vocab = append(vocab, string(c))
	}
	tok, err := TokenizerFromMetadata(map[string]MetaValue{
		"general.architecture":  {Value: "llama"},
		"general.basename":      {Value: "Teuken"},
		"tokenizer.ggml.model":  {Value: "llama"},
		"tokenizer.ggml.tokens": {Value: vocab},
	})
	if err != nil {
		t.Fatal(err)
	}
	r := &Runner{tok: tok, arch: "llama"}
	var got strings.Builder
	for _, id := range r.renderMessages([]ChatMessage{
		UserMessage("  Hi  "), {Role: ChatRoleAssistant, Content: "Hello."}, UserMessage("Again"),
	}, DefaultGenerationOptions().SystemPrompt, nil) {
		got.WriteString(tok.DecodeToken(id))
	}
	want := " System: " + teukenDefaultSystemPrompt + "\nUser:   Hi  \nAssistant: Hello.</s>\nUser: Again\nAssistant: "
	if got.String() != want {
		t.Fatalf("Teuken prompt = %q, want %q", got.String(), want)
	}
}

func TestTeukenReleasedTokenizerGGUF(t *testing.T) {
	path := os.Getenv("GOPHERLLM_TEUKEN_TOKENIZER_GGUF")
	if path == "" {
		t.Skip("set GOPHERLLM_TEUKEN_TOKENIZER_GGUF to a Teuken 7B Instruct GGUF")
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	header, err := io.ReadAll(io.LimitReader(f, 12<<20))
	if err != nil {
		t.Fatal(err)
	}
	model, err := ParseGGUFQuiet(header)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := TokenizerFromMetadata(model.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	// SentencePiece 0.2.1 using OpenGPT-X's published tokenizer.model.
	for _, item := range []struct {
		input string
		ids   []uint32
	}{
		{"Äpfel,  Öl und Γειά σου.", []uint32{6439, 54356, 517, 518, 15058, 601, 3889, 1723, 1141, 4957, 519}},
		{"Zażółć gęślą jaźń.  Bonjour\u00a0!", []uint32{1148, 3843, 22607, 1105, 518, 49763, 241118, 562, 13061, 3240, 519, 518, 9317, 70384, 518, 636}},
		{"A\u0308pfel, Ａ et ﬁ.\u00a0  🙂", []uint32{6439, 54356, 517, 583, 659, 907, 519, 518, 518, 16657}},
	} {
		if got := tok.Encode(item.input); !slices.Equal(got, item.ids) {
			t.Errorf("token IDs for %q = %v, want %v", item.input, got, item.ids)
		}
	}
	r := &Runner{tok: tok, arch: "llama", gguf: model}
	if got := r.renderMessages([]ChatMessage{UserMessage("Was ist die Hauptstadt von Frankreich?")}, "Antworte auf Deutsch.", nil); !slices.Equal(got, []uint32{
		2349, 532, 37789, 530, 836, 15698, 524, 4157, 532, 5726, 808, 613, 91743, 774, 44080, 761, 192159, 1948, 532, 518,
	}) {
		t.Errorf("one-turn Teuken chat IDs = %v", got)
	}
	if got := r.renderMessages([]ChatMessage{UserMessage("Wo liegt Wien?"), {Role: ChatRoleAssistant, Content: "In Österreich."}, UserMessage("Und Paris?")}, "Antworte auf Deutsch.", nil); !slices.Equal(got, []uint32{
		2349, 532, 37789, 530, 836, 15698, 524, 4157, 532, 14840, 6914, 14478, 761, 192159, 1948, 532, 987, 17767, 519, 2, 529, 4157, 532, 3943, 5044, 761, 192159, 1948, 532, 518,
	}) {
		t.Errorf("multi-turn Teuken chat IDs = %v", got)
	}
}
