package tokenizer

import (
	"slices"
	"testing"

	"github.com/SimonWaldherr/GopherLLM/internal/formats/gguf"
)

func TestTeukenUnigramTokenizer(t *testing.T) {
	vocab := []string{"<unk>", "<s>", "</s>", "<pad>", "<eod>", "<placeholder_tok_0>", "▁", "a", "b", "c", "ab", "bc", "<0xE2>", "<0x82>", "<0xAC>"}
	scores := []float32{0, 0, 0, 0, 0, 0, -0.5, -1, -8, -8, -0.8, -0.9, 0, 0, 0}
	metadata := map[string]gguf.MetaValue{
		"general.architecture":  {Value: "llama"},
		"general.basename":      {Value: "Teuken"},
		"tokenizer.ggml.model":  {Value: "llama"},
		"tokenizer.ggml.pre":    {Value: "default"},
		"tokenizer.ggml.tokens": {Value: vocab},
		"tokenizer.ggml.scores": {Value: scores},
	}
	tok, err := TokenizerFromMetadata(metadata)
	if err != nil {
		t.Fatal(err)
	}
	// BPE chooses ab first. Unigram maximizes the score of the whole path.
	if got := tok.Encode("ａbc"); !slices.Equal(got, []uint32{6, 7, 11}) {
		t.Fatalf("Unigram path = %v, want [6 7 11]", got)
	}
	if got := tok.EncodeContinuation("€"); !slices.Equal(got, []uint32{12, 13, 14}) {
		t.Fatalf("byte fallback = %v, want [12 13 14]", got)
	}
	if got := tok.EncodeContinuation("</s>"); slices.Contains(got, tok.EOSID) {
		t.Fatalf("literal stop marker became a control token: %v", got)
	}
	metadata["general.basename"] = gguf.MetaValue{Value: "Other"}
	other, err := TokenizerFromMetadata(metadata)
	if err != nil {
		t.Fatal(err)
	}
	if got := other.Encode("abc"); !slices.Equal(got, []uint32{1, 6, 10, 9}) {
		t.Fatalf("other Llama vocabulary should retain BPE, got %v", got)
	}
}
