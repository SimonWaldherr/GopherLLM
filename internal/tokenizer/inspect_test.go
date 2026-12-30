package tokenizer

import (
	"slices"
	"testing"
)

func TestInspectPartialByteTokens(t *testing.T) {
	tok := &Tokenizer{
		noSpacePrefix: true,
		Vocab:         []string{"<0xE2>", "<0x82>", "<0xAC>"},
		TokenToID:     map[string]uint32{"<0xE2>": 0, "<0x82>": 1, "<0xAC>": 2},
	}
	got, err := Inspect(tok, "€")
	if err != nil || !slices.Equal(got.IDs, []uint32{0, 1, 2}) || !slices.Equal(got.Pieces, []InspectedPiece{
		{BytesHex: "e2"}, {BytesHex: "82"}, {BytesHex: "ac"},
	}) {
		t.Fatalf("partial tokens: %+v, %v", got, err)
	}
}

func TestInspectEmptyInputUsesModelBoundaryTokens(t *testing.T) {
	tok := &Tokenizer{
		Mode: TokenizerWordPiece, Vocab: []string{"[CLS]", "[SEP]"},
		AddBOS: true, AddSEP: true, AddEOS: true, SEPID: 1, EOSID: 1,
	}
	got, err := Inspect(tok, "")
	if err != nil || !slices.Equal(got.IDs, []uint32{0, 1}) || got.TokenCount != 2 {
		t.Fatalf("empty wordpiece: %+v, %v", got, err)
	}
	got, err = Inspect(&Tokenizer{}, "")
	if err != nil || got.TokenCount != 0 || got.Pieces == nil || got.IDs == nil {
		t.Fatalf("empty text: %+v, %v", got, err)
	}
}
