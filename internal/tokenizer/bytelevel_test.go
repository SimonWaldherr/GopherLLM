package tokenizer

import (
	"slices"
	"testing"
)

func TestQuokkaAndMiniCPM5Pretokenization(t *testing.T) {
	for pre, want := range map[string][]string{
		"qwen35":   {"We", "'re", " ", " testing", " ", "1", "9", "9", "9"},
		"minicpm5": {"We", "'re", " ", " testing", " ", "199", "9"},
	} {
		if got := (&Tokenizer{Pre: pre}).pretokenize("We're  testing 1999"); !slices.Equal(got, want) {
			t.Fatalf("%s: %q, want %q", pre, got, want)
		}
	}
}

func TestByteLevelRelic(t *testing.T) {
	tok := Tokenizer{Pre: "gpt-2"}
	got := tok.pretokenize("We're  testing 1999. It's fine.\n\nI'M in Ⅳ!  ")
	want := []string{"We", "'re", " ", " testing", " 1999", ".", " It", "'s", " fine", ".", "\n", "\n", "I", "'", "M", " in", " Ⅳ", "!", "  "}
	if !slices.Equal(got, want) {
		t.Fatalf("got %q, want %q", got, want)
	}
}
