package tokenizer

import (
	"slices"
	"testing"
)

func TestClipstralPretokenization(t *testing.T) {
	text := "e\u0301  Café 42\n\n光🙂"
	want := []string{"e\u0301", " ", " Café", " ", "4", "2", "\n\n", "光", "🙂"}
	if got := pretokenizeClipstral(text); !slices.Equal(got, want) {
		t.Fatalf("got %q, want %q", got, want)
	}
}
