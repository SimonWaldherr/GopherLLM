package tokenizer

import (
	"encoding/hex"
	"errors"
	"unicode/utf8"
)

// Inspection describes the standalone input to Encode, including any
// boundary tokens configured by the model. IDs and Pieces are index-aligned.
type Inspection struct {
	TokenCount int              `json:"token_count"`
	IDs        []uint32         `json:"ids"`
	Pieces     []InspectedPiece `json:"pieces"`
}

// InspectedPiece uses BytesHex instead of lossy JSON replacement characters
// when a token represents only part of a UTF-8 character.
type InspectedPiece struct {
	Text     string `json:"text"`
	BytesHex string `json:"bytes_hex,omitempty"`
}

func Inspect(t *Tokenizer, text string) (Inspection, error) {
	if t == nil {
		return Inspection{}, errors.New("model has no tokenizer")
	}
	if len(text) > 64<<10 {
		return Inspection{}, errors.New("text exceeds the 64 KiB token inspection limit")
	}
	ids := t.Encode(text)
	pieces := make([]InspectedPiece, len(ids))
	for i, id := range ids {
		s := t.DecodeToken(id)
		if utf8.ValidString(s) {
			pieces[i].Text = s
		} else {
			pieces[i].BytesHex = hex.EncodeToString([]byte(s))
		}
	}
	return Inspection{TokenCount: len(ids), IDs: ids, Pieces: pieces}, nil
}
