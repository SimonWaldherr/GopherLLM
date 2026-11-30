package tokenizer

import (
	"bytes"
	"encoding/json"
	"fmt"
	"sort"
	"unicode"
	"unicode/utf8"
)

// ClipstralTokenizer implements the byte-level Tekken tokenizer shipped with
// Mistral Multimodal Embed, including the single-sequence BOS/EOS template.
type ClipstralTokenizer struct{ bpe LayaTokenizer }

func NewClipstralTokenizer(data []byte, vocabSize int) (*ClipstralTokenizer, error) {
	const splitPattern = `[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
	if len(data) > 32<<20 {
		return nil, fmt.Errorf("clipstral tokenizer: JSON exceeds 32 MiB")
	}
	var raw struct {
		Model struct {
			Type         string            `json:"type"`
			Vocab        map[string]uint32 `json:"vocab"`
			Merges       [][2]string       `json:"merges"`
			IgnoreMerges bool              `json:"ignore_merges"`
			ByteFallback bool              `json:"byte_fallback"`
			Dropout      *float64          `json:"dropout"`
			Prefix       string            `json:"continuing_subword_prefix"`
			Suffix       string            `json:"end_of_word_suffix"`
		} `json:"model"`
		Normalizer json.RawMessage `json:"normalizer"`
		Pre        struct {
			Type   string `json:"type"`
			Stages []struct {
				Type    string `json:"type"`
				Pattern struct {
					Regex string `json:"Regex"`
				} `json:"pattern"`
				Behavior  string `json:"behavior"`
				Invert    bool   `json:"invert"`
				AddPrefix bool   `json:"add_prefix_space"`
				UseRegex  bool   `json:"use_regex"`
			} `json:"pretokenizers"`
		} `json:"pre_tokenizer"`
		Post struct {
			Type   string `json:"type"`
			Single []struct {
				Special *struct {
					ID string `json:"id"`
				} `json:"SpecialToken"`
				Sequence *struct {
					ID string `json:"id"`
				} `json:"Sequence"`
			} `json:"single"`
			Special map[string]struct {
				IDs []uint32 `json:"ids"`
			} `json:"special_tokens"`
		} `json:"post_processor"`
		Added []layaAddedToken `json:"added_tokens"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("clipstral tokenizer: %w", err)
	}
	m := raw.Model
	if m.Type != "BPE" || len(m.Vocab) != vocabSize || !m.IgnoreMerges || m.ByteFallback ||
		m.Prefix != "" || m.Suffix != "" || m.Dropout != nil && *m.Dropout != 0 ||
		!bytes.Equal(raw.Normalizer, []byte("null")) || raw.Pre.Type != "Sequence" || len(raw.Pre.Stages) != 2 {
		return nil, fmt.Errorf("clipstral tokenizer: unsupported tokenizer model")
	}
	a, b := raw.Pre.Stages[0], raw.Pre.Stages[1]
	if a.Type != "Split" || a.Pattern.Regex != splitPattern || a.Behavior != "Isolated" || a.Invert ||
		b.Type != "ByteLevel" || b.UseRegex || b.AddPrefix {
		return nil, fmt.Errorf("clipstral tokenizer: unsupported pretokenization")
	}
	p := raw.Post.Single
	bos, eos := raw.Post.Special["<s>"].IDs, raw.Post.Special["</s>"].IDs
	if raw.Post.Type != "TemplateProcessing" || len(p) != 3 || p[0].Special == nil || p[0].Special.ID != "<s>" ||
		p[1].Sequence == nil || p[1].Sequence.ID != "A" || p[2].Special == nil || p[2].Special.ID != "</s>" ||
		len(bos) != 1 || bos[0] != 1 || len(eos) != 1 || eos[0] != 2 || m.Vocab["<s>"] != 1 || m.Vocab["</s>"] != 2 {
		return nil, fmt.Errorf("clipstral tokenizer: unsupported postprocessing")
	}
	t := &ClipstralTokenizer{bpe: LayaTokenizer{vocab: m.Vocab, ranks: make(map[Pair]int, len(m.Merges)),
		added: raw.Added, split: pretokenizeClipstral, ignoreMerges: true}}
	t.bpe.bytes, _ = buildByteMaps()
	ids := make([]bool, vocabSize)
	for tok, id := range m.Vocab {
		if tok == "" || uint64(id) >= uint64(vocabSize) || ids[id] {
			return nil, fmt.Errorf("clipstral tokenizer: invalid vocabulary entry %q", tok)
		}
		ids[id] = true
	}
	for _, r := range t.bpe.bytes {
		if _, ok := m.Vocab[string(r)]; !ok {
			return nil, fmt.Errorf("clipstral tokenizer: missing byte token")
		}
	}
	for i, pair := range m.Merges {
		key := Pair{pair[0], pair[1]}
		_, left := m.Vocab[key.Left]
		_, right := m.Vocab[key.Right]
		_, merged := m.Vocab[key.Left+key.Right]
		_, duplicate := t.bpe.ranks[key]
		if !left || !right || !merged || duplicate {
			return nil, fmt.Errorf("clipstral tokenizer: invalid merge %d", i)
		}
		t.bpe.ranks[key] = i
	}
	for _, a := range t.bpe.added {
		id, ok := m.Vocab[a.Content]
		if !ok || id != a.ID || a.SingleWord || a.LStrip || a.RStrip {
			return nil, fmt.Errorf("clipstral tokenizer: unsupported added token %q", a.Content)
		}
	}
	sort.SliceStable(t.bpe.added, func(i, j int) bool { return len(t.bpe.added[i].Content) > len(t.bpe.added[j].Content) })
	return t, nil
}

func (t *ClipstralTokenizer) Encode(text string) ([]uint32, error) {
	if !utf8.ValidString(text) {
		return nil, fmt.Errorf("clipstral tokenizer: invalid UTF-8")
	}
	body, err := t.bpe.Encode(text)
	if err != nil {
		return nil, err
	}
	out := make([]uint32, 1, len(body)+2)
	out[0] = 1
	out = append(out, body...)
	return append(out, 2), nil
}

// The HF splitter implements the whitespace lookahead in the shipped regex.
// Keep the final space available to the following word or punctuation run.
func pretokenizeClipstral(text string) []string {
	var pieces []string
	for len(text) > 0 {
		first, width := utf8.DecodeRuneInString(text)
		end := inklingWordEnd(text, first, width)
		if end == 0 {
			if unicode.IsNumber(first) {
				end = width
			} else if punct, ok := matchTekkenPunct(text, 0); ok {
				end = punct
			} else {
				end = inklingWhitespaceEnd(text, width)
			}
		}
		pieces = append(pieces, text[:end])
		text = text[end:]
	}
	return pieces
}
