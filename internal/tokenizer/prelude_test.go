package tokenizer

import (
	"os"
	"slices"
	"testing"

	"github.com/SimonWaldherr/GopherLLM/internal/formats/gguf"
	"github.com/SimonWaldherr/GopherLLM/internal/mmapfile"
)

func TestPreludeReleasedTokenizerGGUF(t *testing.T) {
	path := os.Getenv("GOPHERLLM_PRELUDE_GGUF")
	if path == "" {
		t.Skip("set GOPHERLLM_PRELUDE_GGUF to a Prelude Long GGUF or its header")
	}
	mapped, err := mmapfile.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer mapped.Close()
	model, err := gguf.ParseQuiet(mapped.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	tok, err := TokenizerFromMetadata(model.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	if tok.Mode != TokenizerSentencePiece || tok.VocabSize() != 262145 || tok.AddBOS || tok.AddEOS {
		t.Fatalf("unexpected Prelude tokenizer: mode %d, vocab %d, BOS %t, EOS %t", tok.Mode, tok.VocabSize(), tok.AddBOS, tok.AddEOS)
	}
	// IDs from the official openeurollm/prelude-base tokenizer.json using
	// Hugging Face tokenizers. Prelude Long uses the same tokenizer.
	for _, tc := range []struct {
		text string
		ids  []uint32
	}{
		{"The capital of France is", []uint32{1029, 10121, 447, 13936, 532}},
		{"Die wichtigsten Flüsse Deutschlands sind", []uint32{3551, 40206, 2984, 28989, 62497, 2061}},
		{" Ħafna kliem Malti.", []uint32{53357, 25948, 167911, 143100, 261387}},
		{"  leading\tspaces \n", []uint32{369, 47088, 122, 97020, 261367, 123}},
		{"Αθήνα, Київ, Reykjavík.", []uint32{261729, 43025, 3241, 261389, 84812, 261389, 70299, 261387}},
		{"🧑🏻‍💻 12345", []uint32{353, 272, 280, 258, 353, 272, 256, 300, 339, 241, 254, 353, 272, 259, 300, 261367, 261408, 261413, 261428, 261437, 261434}},
		{"cafe\u0301 café", []uint32{149301, 261858, 64259}},
	} {
		if got := tok.Encode(tc.text); !slices.Equal(got, tc.ids) {
			t.Errorf("Encode(%q) = %v, want %v", tc.text, got, tc.ids)
		}
	}
}
