package tokenizer

import (
	"math"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/SimonWaldherr/GopherLLM/internal/formats/gguf"
)

// The original Teuken GGUF labels its SentencePiece vocabulary "llama" and
// omits the model type. Teuken's scored pieces use Unigram, not Llama's BPE.
func isTeukenTokenizer(meta map[string]gguf.MetaValue, ids map[string]uint32) bool {
	arch, _ := meta["general.architecture"].AsString()
	family, _ := meta["general.basename"].AsString()
	_, hasEOD := ids["<eod>"]
	_, hasPlaceholder := ids["<placeholder_tok_0>"]
	return arch == "llama" && strings.EqualFold(family, "teuken") && hasEOD && hasPlaceholder
}

type sentencePieceUnigram struct {
	pieces      []bool
	maxBytes    int
	unknownCost float32
}

func newSentencePieceUnigram(t *Tokenizer, types []uint32) *sentencePieceUnigram {
	u := &sentencePieceUnigram{pieces: make([]bool, len(t.Vocab))}
	var minimum float32
	for i, piece := range t.Vocab {
		if piece == "" || uint32(i) == t.UNKID || isTeukenControl(piece) ||
			(i < len(types) && types[i] != 1) || math.IsNaN(float64(t.Scores[i])) || math.IsInf(float64(t.Scores[i]), 0) {
			continue
		}
		u.pieces[i] = true
		u.maxBytes = max(u.maxBytes, len(piece))
		minimum = min(minimum, t.Scores[i])
	}
	u.unknownCost = minimum - 10 // SentencePiece's penalty for an uncovered rune.
	return u
}

func isTeukenControl(piece string) bool {
	switch piece {
	case "<s>", "</s>", "<pad>", "<eod>":
		return true
	}
	return strings.HasPrefix(piece, "<placeholder_tok_") && strings.HasSuffix(piece, ">") ||
		len(piece) == 6 && strings.HasPrefix(piece, "<0x") && piece[5] == '>'
}

type unigramPath struct {
	score float32
	start int
	id    uint32
	found bool
}

func (t *Tokenizer) encodeUnigram(text string, prefix bool) []uint32 {
	text = normalizeNFKC(text)
	if prefix {
		text = " " + text
	}
	text = strings.ReplaceAll(text, " ", "\u2581")
	path := make([]unigramPath, len(text)+1)
	path[0].found = true
	for start := range text {
		if !path[start].found {
			continue
		}
		_, width := utf8.DecodeRuneInString(text[start:])
		single := false
		for end := start + width; end <= min(start+t.unigram.maxBytes, len(text)); end++ {
			if end < len(text) && !utf8.RuneStart(text[end]) {
				continue
			}
			id, ok := t.TokenToID[text[start:end]]
			if !ok || !t.unigram.pieces[id] {
				continue
			}
			single = single || end == start+width
			score := path[start].score + t.Scores[id]
			if !path[end].found || score > path[end].score {
				path[end] = unigramPath{score, start, id, true}
			}
		}
		if !single {
			end := start + width
			score := path[start].score + t.unigram.unknownCost
			if !path[end].found || score > path[end].score {
				path[end] = unigramPath{score, start, t.UNKID, true}
			}
		}
	}
	ids := make([]uint32, 0, len(text)/3+1)
	for end := len(text); end > 0; {
		node := path[end]
		if node.id == t.UNKID {
			// Backtrace in reverse order, including each unknown rune's bytes.
			const hex = "0123456789ABCDEF"
			for i := end - 1; i >= node.start; i-- {
				b := text[i]
				key := [6]byte{'<', '0', 'x', hex[b>>4], hex[b&15], '>'}
				id, ok := t.TokenToID[string(key[:])]
				if !ok {
					id = t.UNKID
				}
				ids = append(ids, id)
			}
		} else {
			ids = append(ids, node.id)
		}
		end = node.start
	}
	slices.Reverse(ids)
	return ids
}
