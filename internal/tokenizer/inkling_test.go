package tokenizer

import (
	"slices"
	"testing"
)

func TestInklingPreTokenizer(t *testing.T) {
	// Expected boundaries from the released tokenizer's pre_tokenizer.
	for _, tt := range []struct {
		input string
		want  []string
	}{
		{"XMLHttpRequest isn'T 1234567 /\n\t  Élan café e\u0301", []string{"XMLHttp", "Request", " isn'T", " ", "123", "456", "7", " /\n", "\t ", " Élan", " café", " e\u0301"}},
		{"吾A中UX  abc'ſMore", []string{"吾A中", "UX", " ", " abc'ſ", "More"}},
		{"\u0301AB\t  \r\n\u0085abc  :)", []string{"\u0301", "AB", "\t  \r\n", "\u0085abc", " ", " :)"}},
	} {
		if got := pretokenizeInkling2(tt.input); !slices.Equal(got, tt.want) {
			t.Errorf("pretokenizeInkling2(%q) = %q, want %q", tt.input, got, tt.want)
		}
	}
}

func TestInklingWholePieceBeforeMerges(t *testing.T) {
	enc, dec := buildByteMaps()
	tok := &Tokenizer{
		Mode: TokenizerGPT2BPE, Pre: "inkling2", ByteEncoder: enc, ByteDecoder: dec,
		TokenToID: map[string]uint32{"k": 1, "w": 2, "a": 3, "r": 4, "g": 5, "s": 6, "kwargs": 7},
	}
	if got := tok.Encode("kwargs"); !slices.Equal(got, []uint32{7}) {
		t.Fatalf("Inkling without a merge for 'kwargs' encoded %v", got)
	}
	tok.Pre = "gpt2"
	if got := tok.Encode("kwargs"); !slices.Equal(got, []uint32{1, 2, 3, 4, 5, 6}) {
		t.Fatalf("generic GPT-2 without a merge for 'kwargs' encoded %v", got)
	}
}
