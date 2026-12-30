package tokenizer

import (
	"math/rand"
	"slices"
	"strings"
	"testing"
	"unicode"
)

func TestGPT2MappingWorkspaceMatchesPerPieceBuffers(t *testing.T) {
	var alphabet strings.Builder
	for i := 0; i < 256; i++ {
		alphabet.WriteByte(byte(i))
	}
	for _, pre := range []string{"", "qwen35", "tekken", "kimi"} {
		t.Run(pre, func(t *testing.T) {
			tok := randomGPT2Vocab(rand.New(rand.NewSource(53)), alphabet.String()+" wordBuilder Text", 0.5, 128)
			tok.Pre = pre
			for _, text := range []string{
				"", "Erkläre mir bitte HTTPServer2.", "a\xff\xfe\x00 日本語",
				strings.Repeat("Grüße aus Köln! L'été à Paris; España. ", 128),
				strings.Repeat(tekkenUniqueCorpus(), 8),
				strings.Repeat("日本語", 8192),
				"prefix " + strings.Repeat("日本語", 8192),
			} {
				got := tok.encodeGPT2BPE(text)
				want := referenceEncodeGPT2PieceBuffers(tok, text)
				if !equalIDs(got, want) {
					t.Fatalf("%d-byte input token IDs differ", len(text))
				}
			}
		})
	}
}

func TestGPT2MappingWorkspaceRespectsMutableByteEncoder(t *testing.T) {
	// Public custom byte maps may omit bytes, encode NUL or contain runes
	// that WriteRune replaces with U+FFFD. None can be treated as sentinels.
	tok := &Tokenizer{
		Mode: TokenizerGPT2BPE, Pre: "tekken",
		ByteEncoder: map[byte]rune{'a': 0, 'b': -1, 'c': unicode.MaxRune + 1, 'd': '𐐀'},
		TokenToID:   map[string]uint32{"\x00": 1, "�": 2, "𐐀": 3, "Z": 4},
	}
	text := strings.Repeat("abcde ", 20000)
	for _, mapping := range []map[byte]rune{
		tok.ByteEncoder,
		{'a': 'Z', 'b': '𐐀', 'e': 0},
		nil,
	} {
		tok.ByteEncoder = mapping
		if got, want := tok.encodeGPT2BPE(text), referenceEncodeGPT2PieceBuffers(tok, text); !equalIDs(got, want) {
			t.Fatal("custom byte map token IDs differ")
		}
	}
}

func TestGPT2RepeatedPiecesRespectVocabularyChanges(t *testing.T) {
	tok := &Tokenizer{
		Mode: TokenizerGPT2BPE, Pre: "tekken-num3",
		ByteEncoder: map[byte]rune{'1': '1', '2': '2', '3': '3'},
		TokenToID:   map[string]uint32{"1": 1, "2": 2, "3": 3, "12": 4, "123": 5},
		MergeRanks:  map[Pair]int{{"1", "2"}: 0},
	}
	// Each three-digit group initially resolves directly. Removing it
	// forces ranked merges, then individual tokens and output growth.
	text := strings.Repeat("123", 512)
	for _, group := range [][]uint32{{5}, {4, 3}, {1, 2, 3}} {
		want := slices.Repeat(group, 512)
		if got := tok.encodeGPT2BPE(text); !slices.Equal(got, want) {
			t.Fatalf("expected repeated %v, got %d tokens", group, len(got))
		}
		if len(group) == 1 {
			delete(tok.TokenToID, "123")
		} else {
			clear(tok.MergeRanks)
		}
	}
}
