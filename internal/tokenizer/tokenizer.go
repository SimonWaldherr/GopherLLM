package tokenizer

import (
	"fmt"
	"hash/maphash"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	gguf "github.com/SimonWaldherr/GopherLLM/internal/formats/gguf"
	"github.com/SimonWaldherr/GopherLLM/internal/wordpiece"
)

type TokenizerMode int

const (
	TokenizerSentencePiece TokenizerMode = iota
	TokenizerGPT2BPE
	TokenizerWordPiece
)

type Pair struct {
	Left  string
	Right string
}

// Tokenizer implements the GGUF tokenizer families:
//
//   - TokenizerSentencePiece (tokenizer.ggml.model = "llama"): text is mapped
//     to "▁"-prefixed pieces and greedily merged by vocabulary Scores, with
//     <0xNN> byte tokens as the fallback for uncovered bytes.
//   - TokenizerGPT2BPE ("gpt2", incl. Mistral's Tekken, Qwen, and Kimi):
//     text is pre-tokenized by a regex-equivalent splitter (Pre selects the
//     family-specific variant), bytes are mapped through the GPT-2
//     printable-byte alphabet (ByteEncoder/ByteDecoder), and pieces are
//     merged by MergeRanks.
//   - TokenizerWordPiece ("bert"): text is normalized and split at whitespace,
//     punctuation, and CJK characters, then each word is greedily segmented.
//     Both llama.cpp's phantom-space GGUF vocabulary and raw "##" WordPiece
//     vocabularies are accepted.
//
// AddBOS mirrors tokenizer.ggml.add_bos_token: Encode prepends BOSID when
// set. BERT tokenizers also append SEP/EOS according to their metadata.
// EncodeWithoutBOS never adds any boundary tokens (chat renderers place those
// themselves).
type Tokenizer struct {
	Vocab             []string
	Scores            []float32
	TokenToID         map[string]uint32
	MergeRanks        map[Pair]int
	ByteEncoder       map[byte]rune
	ByteDecoder       map[rune]byte
	Mode              TokenizerMode
	Pre               string
	AddBOS            bool
	AddEOS            bool
	AddSEP            bool
	BOSID             uint32
	EOSID             uint32
	UNKID             uint32
	SEPID             uint32
	Lowercase         bool
	StripAccents      bool
	RawWordPieceVocab bool
	NormalizeNFC      bool
	EOGIDs            []uint32
	unigram           *sentencePieceUnigram
	noSpacePrefix     bool
}

// TokenizerFromMetadata builds a Tokenizer from a GGUF's tokenizer.* keys:
// vocabulary, merge ranks/scores, BOS/EOS ids, and the model/pre strings that
// select the encoding mode.
func TokenizerFromMetadata(metadata map[string]gguf.MetaValue) (*Tokenizer, error) {
	tokensValue, ok := metadata["tokenizer.ggml.tokens"]
	if !ok {
		// A second known GGUF convention for mistralai/Voxtral-Mini-4B-
		// Realtime-2602 (see voxtralTensorNames' doc comment in
		// voxtral_realtime.go) stores its vocabulary under
		// "voxtral.tokenizer.*" instead of the standard "tokenizer.ggml.*"
		// keys this function otherwise reads.
		if _, ok := metadata["voxtral.tokenizer.vocab_token_bytes_b64"]; ok {
			return voxtralTokenizerFromMetadata(metadata)
		}
		return nil, fmt.Errorf("missing tokenizer.ggml.tokens")
	}
	vocab, ok := tokensValue.AsStringArray()
	if !ok {
		return nil, fmt.Errorf("tokenizer.ggml.tokens is not a string array")
	}
	scores := make([]float32, len(vocab))
	if v, ok := metadata["tokenizer.ggml.scores"]; ok {
		if arr, ok := v.AsF32Array(); ok {
			copy(scores, arr)
		}
	}
	tokenToID := make(map[string]uint32, len(vocab))
	for i, tok := range vocab {
		tokenToID[tok] = uint32(i)
	}
	mergeRanks := map[Pair]int{}
	if v, ok := metadata["tokenizer.ggml.merges"]; ok {
		if merges, ok := v.AsStringArray(); ok {
			// Pre-sized: BPE merge lists commonly run to six figures, and an
			// unsized map rehashes (full-table copy) on every doubling as it
			// grows, which showed up as real load-time cost under profiling.
			mergeRanks = make(map[Pair]int, len(merges))
			for rank, merge := range merges {
				if left, right, ok := strings.Cut(merge, " "); ok {
					mergeRanks[Pair{left, right}] = rank
				}
			}
		}
	}
	model, pre := "", ""
	if v, ok := metadata["tokenizer.ggml.model"]; ok {
		model, _ = v.AsString()
	}
	if v, ok := metadata["tokenizer.ggml.pre"]; ok {
		pre, _ = v.AsString()
	}
	mode := TokenizerSentencePiece
	preLower := strings.ToLower(pre)
	if arch, _ := metadata["general.architecture"].AsString(); preLower == "qwen2" && arch == "qwen3" {
		// Qwen3 GGUFs use the qwen2 label for their byte-level split grammar.
		preLower = "qwen3"
	}
	// Several GPT-2 BPE families do not set tokenizer.ggml.model to the literal
	// "gpt2". In particular, Kimi K2 GGUFs identify their tiktoken vocabulary
	// through tokenizer.ggml.pre = "kimi-k2". Classify the pre-tokenizer rather
	// than silently treating such vocabularies as SentencePiece.
	if strings.EqualFold(model, "gpt2") || strings.Contains(preLower, "qwen") || strings.Contains(preLower, "gpt") || strings.Contains(preLower, "tekken") || strings.Contains(preLower, "kimi") || preLower == "inkling2" {
		mode = TokenizerGPT2BPE
	} else if strings.EqualFold(model, "bert") {
		mode = TokenizerWordPiece
	}
	if mode == TokenizerSentencePiece && isTeukenTokenizer(metadata, tokenToID) {
		preLower = "teuken"
	}
	enc, dec := buildByteMaps()
	bosID, eosID, unkID, sepID := uint32(1), uint32(2), uint32(0), uint32(2)
	addBOS, addEOS, addSEP := true, false, false
	if preLower == "inkling2" || preLower == "teuken" || preLower == "qwen4" {
		addBOS = false
	}
	sepFromVocab := false
	if mode == TokenizerWordPiece {
		bosID, eosID, unkID, sepID = 101, 102, 100, 102
		addSEP = true
		// Small and custom BERT vocabularies do not necessarily use the
		// conventional 100-103 IDs. Token text is a useful fallback when the
		// explicit metadata is absent.
		if id, ok := tokenToID["[CLS]"]; ok {
			bosID = id
		}
		if id, ok := tokenToID["[UNK]"]; ok {
			unkID = id
		} else if id, ok := tokenToID["<unk>"]; ok {
			unkID = id
		}
		if id, ok := tokenToID["[SEP]"]; ok {
			sepID, eosID = id, id
			sepFromVocab = true
		}
	}
	readID := func(current uint32, keys ...string) uint32 {
		for _, key := range keys {
			if v, ok := metadata[key]; ok {
				if n, ok := v.AsU32(); ok {
					return n
				}
			}
		}
		return current
	}
	readBool := func(current bool, key string) bool {
		if v, ok := metadata[key]; ok {
			if b, ok := v.AsBool(); ok {
				return b
			}
		}
		return current
	}
	bosID = readID(bosID, "tokenizer.ggml.bos_token_id", "tokenizer.ggml.cls_token_id")
	eosID = readID(eosID, "tokenizer.ggml.eos_token_id")
	unkID = readID(unkID, "tokenizer.ggml.unknown_token_id")
	// llama.cpp's GGUF key has historically used the "seperator" spelling.
	// Accept the corrected spelling too for files produced by other writers.
	sepKeys := []string{
		"tokenizer.ggml.seperator_token_id",
		"tokenizer.ggml.separator_token_id",
		"tokenizer.ggml.sep_token_id",
	}
	hasExplicitSEP := false
	for _, key := range sepKeys {
		if v, ok := metadata[key]; ok {
			if n, ok := v.AsU32(); ok {
				sepID, hasExplicitSEP = n, true
				break
			}
		}
	}
	if mode == TokenizerWordPiece && !hasExplicitSEP && !sepFromVocab {
		// Some GGUF writers only expose the BERT separator as EOS.
		sepID = eosID
	}
	addBOS = readBool(addBOS, "tokenizer.ggml.add_bos_token")
	addEOS = readBool(addEOS, "tokenizer.ggml.add_eos_token")
	addSEP = readBool(addSEP, "tokenizer.ggml.add_sep_token")
	eogIDs, _ := metadata["tokenizer.ggml.eog_token_ids"].AsU32Array()
	// llama.cpp's BertNormalizer defaults to lowercase=true. Keep that default
	// scoped to WordPiece; the field is unused by the other tokenizer modes.
	lowercase := readBool(mode == TokenizerWordPiece, "tokenizer.ggml.normalizer.lowercase")
	// This matches llama.cpp's BERT default: uncased tokenizers strip accents
	// unless the GGUF carries an explicit override.
	stripAccents := readBool(lowercase, "tokenizer.ggml.normalizer.strip_accents")
	rawWordPieceVocab := false
	if mode == TokenizerWordPiece {
		hasPhantomSpace := false
		for _, token := range vocab {
			if strings.HasPrefix(token, "##") {
				rawWordPieceVocab = true
				break
			}
			hasPhantomSpace = hasPhantomSpace || strings.HasPrefix(token, "\u2581")
		}
		if !rawWordPieceVocab {
			rawWordPieceVocab = !hasPhantomSpace
		}
	}
	noSpacePrefix := !readBool(true, "tokenizer.ggml.add_space_prefix")
	if mode == TokenizerSentencePiece {
		// Metaspace models such as Prelude encode leading whitespace only
		// when it occurs in the input. Their GGUF can omit add_space_prefix.
		prepend, _ := metadata["tokenizer.ggml.metaspace.prepend_scheme"].AsString()
		if prepend == "never" {
			noSpacePrefix = true
		}
	}
	t := &Tokenizer{
		Vocab: vocab, Scores: scores, TokenToID: tokenToID, MergeRanks: mergeRanks,
		ByteEncoder: enc, ByteDecoder: dec, Mode: mode, Pre: preLower,
		AddBOS: addBOS, AddEOS: addEOS, AddSEP: addSEP,
		BOSID: bosID, EOSID: eosID, UNKID: unkID, SEPID: sepID,
		Lowercase: lowercase, StripAccents: stripAccents,
		RawWordPieceVocab: rawWordPieceVocab,
		NormalizeNFC:      readBool(false, "tokenizer.ggml.normalizer.nfc"),
		EOGIDs:            eogIDs,
		noSpacePrefix:     noSpacePrefix,
	}
	if preLower == "teuken" {
		types, _ := metadata["tokenizer.ggml.token_type"].AsU32Array()
		t.unigram = newSentencePieceUnigram(t, types)
	}
	return t, nil
}

func (t *Tokenizer) Encode(text string) []uint32 {
	out := make([]uint32, 0, len(text)/3+2)
	if t.AddBOS {
		out = append(out, t.BOSID)
	}
	out = append(out, t.EncodeWithoutBOS(text)...)
	if t.Mode == TokenizerWordPiece {
		if t.AddSEP {
			out = append(out, t.SEPID)
		}
		if t.AddEOS && (!t.AddSEP || t.EOSID != t.SEPID) {
			out = append(out, t.EOSID)
		}
	}
	return out
}

func (t *Tokenizer) EncodeWithoutBOS(text string) []uint32 {
	if text == "" {
		return nil
	}
	if t.Mode == TokenizerGPT2BPE {
		return t.encodeGPT2BPE(text)
	}
	if t.Mode == TokenizerWordPiece {
		return t.encodeWordPiece(text)
	}
	if t.unigram != nil {
		return t.encodeUnigram(text, !t.noSpacePrefix)
	}
	if t.noSpacePrefix {
		return t.encodeSentencePieceText(text)
	}
	return t.encodeSentencePiece(text)
}

// EncodeContinuation encodes text without boundary tokens or the implicit
// leading space used for standalone SentencePiece input.
func (t *Tokenizer) EncodeContinuation(text string) []uint32 {
	if t.Mode != TokenizerSentencePiece || text == "" {
		return t.EncodeWithoutBOS(text)
	}
	if t.unigram != nil {
		return t.encodeUnigram(text, false)
	}
	return t.encodeSentencePieceText(text)
}

func (t *Tokenizer) decodeRaw(id uint32) string {
	if int(id) < len(t.Vocab) {
		return t.Vocab[id]
	}
	return ""
}

// DecodeToken renders one token id back to text: GPT-2 tokens go through the
// byte alphabet, SentencePiece <0xNN> byte tokens decode to their raw byte,
// and "▁" markers become spaces. Byte tokens may produce partial UTF-8; the
// generation loop buffers output until it is valid (validUTF8PrefixLen).
func (t *Tokenizer) DecodeToken(id uint32) string {
	raw := t.decodeRaw(id)
	if t.Mode == TokenizerGPT2BPE {
		return t.decodeGPT2Bytes(raw)
	}
	if t.Mode == TokenizerWordPiece && t.RawWordPieceVocab {
		if strings.HasPrefix(raw, "##") {
			return strings.TrimPrefix(raw, "##")
		}
		if (strings.HasPrefix(raw, "[") && strings.HasSuffix(raw, "]")) ||
			(strings.HasPrefix(raw, "<") && strings.HasSuffix(raw, ">")) {
			return raw
		}
		// Raw Hugging Face vocabularies use the absence of ## to mark a new
		// word. Mirror the leading ▁ carried by converted GGUF vocabularies so
		// token-by-token decoding preserves boundaries.
		return " " + raw
	}
	if strings.HasPrefix(raw, "<0x") && strings.HasSuffix(raw, ">") && len(raw) == 6 {
		if b, err := strconv.ParseUint(raw[3:5], 16, 8); err == nil {
			return string([]byte{byte(b)})
		}
	}
	return strings.ReplaceAll(raw, "\u2581", " ")
}

func (t *Tokenizer) VocabSize() int { return len(t.Vocab) }

func (t *Tokenizer) SpecialID(token string) (uint32, bool) {
	id, ok := t.TokenToID[token]
	return id, ok
}

func (t *Tokenizer) encodeSentencePiece(text string) []uint32 {
	return t.encodeSentencePieceText(" " + text)
}

func (t *Tokenizer) encodeSentencePieceText(text string) []uint32 {
	processed := strings.ReplaceAll(text, " ", "\u2581")
	current := t.seedSentencePiece(processed)
	if len(current) < 2 {
		return current
	}
	syms := newBPESymbols(len(current))
	for i, id := range current {
		syms[i].text = t.decodeRaw(id)
	}
	var heap bpeHeap
	var key []byte
	mergeBPESymbols(syms, &heap,
		func(l, r *bpeSymbol) (float64, uint32, bool) {
			// Concatenating into a reusable buffer keeps the vocabulary
			// probe allocation-free: the compiler elides the copy for a
			// []byte map key.
			key = append(append(key[:0], l.text...), r.text...)
			id, ok := t.TokenToID[string(key)]
			if !ok {
				return 0, 0, false
			}
			score := float32(0)
			if int(id) < len(t.Scores) {
				score = t.Scores[id]
			}
			// The linear scan seeded its best score with -3.4e38 and
			// required a strict improvement, so anything at or below it
			// (and any NaN) never merged.
			if !(score > -3.4e38) {
				return 0, 0, false
			}
			return -float64(score), id, true
		},
		func(l, r *bpeSymbol, id uint32) string {
			// A merge keeps the left seed's slot. Compact the live slots
			// in order once the final merge is known.
			current[l.start] = id
			return t.decodeRaw(id)
		})
	out := current[:0]
	for i := int32(0); i >= 0; i = syms[i].next {
		out = append(out, current[syms[i].start])
	}
	return out
}

// seedSentencePiece splits the ▁-marked text into its initial one-rune
// symbols. Ranging over the string keeps every piece a substring of the
// input, so neither the split nor the vocabulary probe allocates.
func (t *Tokenizer) seedSentencePiece(processed string) []uint32 {
	out := make([]uint32, 0, utf8.RuneCountInString(processed))
	for i := 0; i < len(processed); {
		_, size := utf8.DecodeRuneInString(processed[i:])
		out = t.appendPieceTokens(out, processed[i:i+size])
		i += size
	}
	return out
}

func (t *Tokenizer) encodeWordPiece(text string) []uint32 {
	words := t.preprocessWordPiece(text)
	out := make([]uint32, 0, len(words))
	for _, word := range words {
		wordStart := len(out)
		pieces := []rune(word)
		if !t.RawWordPieceVocab {
			pieces = append([]rune{'\u2581'}, pieces...)
		}
		for start := 0; start < len(pieces); {
			matchEnd := -1
			var matchID uint32
			for end := len(pieces); end > start; end-- {
				candidate := string(pieces[start:end])
				if t.RawWordPieceVocab && start > 0 {
					candidate = "##" + candidate
				}
				if id, ok := t.TokenToID[candidate]; ok {
					matchEnd, matchID = end, id
					break
				}
			}
			if matchEnd < 0 {
				// WordPiece treats a partially covered word as wholly unknown;
				// retaining its earlier pieces would change every later
				// position compared with the model's training tokenizer.
				out = out[:wordStart]
				out = append(out, t.UNKID)
				break
			}
			out = append(out, matchID)
			start = matchEnd
		}
	}
	return out
}

func (t *Tokenizer) preprocessWordPiece(text string) []string {
	words := make([]string, 0, len(text)/5+1)
	current := make([]rune, 0, 16)
	flush := func() {
		if len(current) > 0 {
			words = append(words, string(current))
			current = current[:0]
		}
	}
	for _, r := range text {
		if unicode.IsSpace(r) || unicode.Is(unicode.Z, r) {
			flush()
			continue
		}
		if r == 0 || r == unicode.ReplacementChar || unicode.IsControl(r) || unicode.Is(unicode.Cf, r) {
			continue
		}
		if t.Lowercase {
			r = unicode.ToLower(r)
		}
		if t.StripAccents {
			if unicode.Is(unicode.Mn, r) {
				continue
			}
			r = wordpiece.StripAccent(r)
		}
		if unicode.IsPunct(r) || (r < unicode.MaxASCII && unicode.IsSymbol(r)) || isWordPieceCJK(r) {
			flush()
			words = append(words, string(r))
			continue
		}
		current = append(current, r)
	}
	flush()
	return words
}

func isWordPieceCJK(r rune) bool {
	return (r >= 0x4E00 && r <= 0x9FFF) ||
		(r >= 0x3400 && r <= 0x4DBF) ||
		(r >= 0x20000 && r <= 0x2A6DF) ||
		(r >= 0x2A700 && r <= 0x2B73F) ||
		(r >= 0x2B740 && r <= 0x2B81F) ||
		(r >= 0x2B920 && r <= 0x2CEAF) ||
		(r >= 0xF900 && r <= 0xFAFF) ||
		(r >= 0x2F800 && r <= 0x2FA1F)
}

func (t *Tokenizer) encodeGPT2BPE(text string) []uint32 {
	out := make([]uint32, 0, len(text)/3+8)
	var syms []bpeSymbol
	var heap bpeHeap
	var encoded strings.Builder
	if t.NormalizeNFC {
		text = normalizeNFC(text)
	}
	encode := func(piece string) {
		// Reuse bounded mapping slabs; reserve an unusually large piece in
		// one allocation instead of growing through every smaller capacity.
		if encoded.Len() >= 64<<10 || 2*len(piece) > encoded.Cap()-encoded.Len() {
			encoded.Reset()
		}
		if encoded.Cap() == 0 {
			encoded.Grow(max(2*len(piece), min(2*len(text), 64<<10)))
		}
		start := encoded.Len()
		for i := 0; i < len(piece); i++ {
			if ch, ok := t.ByteEncoder[piece[i]]; ok {
				encoded.WriteRune(ch)
			}
		}
		mapped := encoded.String()[start:]
		if mapped == "" {
			return
		}
		if t.Pre == "inkling2" || t.Pre == "qwen4" || t.Pre == "minicpm5" || t.Pre == "tekken-num3" {
			// The released tokenizer sets ignore_merges. Some vocabulary
			// entries cannot be assembled by any registered BPE merge.
			if id, ok := t.TokenToID[mapped]; ok {
				out = append(out, id)
				return
			}
		}
		syms = mergeRankedPiece(syms, &heap, mapped, t.MergeRanks)
		for i := int32(0); i >= 0; i = syms[i].next {
			out = t.appendPieceTokens(out, syms[i].text)
		}
	}
	if len(text) < 256 {
		t.eachGPT2Piece(text, encode)
		return out
	}

	// Repeated words share the same merge decisions within one prompt.
	// Keep only output offsets so growing out never pins an old backing
	// array. Neither the text nor results survive this call: the tokenizer
	// maps are public and can change between calls.
	var recent [128]struct {
		piece      string
		begin, end int
	}
	seed := maphash.MakeSeed()
	t.eachGPT2Piece(text, func(piece string) {
		entry := &recent[maphash.String(seed, piece)%uint64(len(recent))]
		if entry.piece == piece {
			out = append(out, out[entry.begin:entry.end]...)
			return
		}
		entry.piece = piece
		entry.begin = len(out)
		encode(piece)
		entry.end = len(out)
	})
	return out
}

func (t *Tokenizer) encodeFromPieces(pieces []string) []uint32 {
	out := make([]uint32, 0, len(pieces))
	for _, piece := range pieces {
		out = t.appendPieceTokens(out, piece)
	}
	return out
}

// appendPieceTokens resolves one piece to its token id, falling back to the
// SentencePiece <0xNN> byte tokens for anything the vocabulary lacks.
func (t *Tokenizer) appendPieceTokens(out []uint32, piece string) []uint32 {
	if id, ok := t.TokenToID[piece]; ok {
		return append(out, id)
	}
	for i := 0; i < len(piece); i++ {
		if id, ok := t.TokenToID[spByteTokens[piece[i]]]; ok {
			out = append(out, id)
		}
	}
	return out
}

// spByteTokens is the "<0xNN>" byte-fallback vocabulary, precomputed because
// the fallback is on the per-character seeding path of every prompt.
var spByteTokens = func() (tokens [256]string) {
	const hex = "0123456789ABCDEF"
	for i := range tokens {
		tokens[i] = string([]byte{'<', '0', 'x', hex[i>>4], hex[i&0x0F], '>'})
	}
	return tokens
}()

func (t *Tokenizer) decodeGPT2Bytes(raw string) string {
	// Most ASCII pieces already contain their decoded bytes. Defer the
	// copy until the first change, still consulting the mutable byte map.
	var local [32]byte
	var out []byte
	for i, ch := range raw {
		b, ok := t.ByteDecoder[ch]
		if out == nil {
			if ok && ch < utf8.RuneSelf && b == byte(ch) {
				continue
			}
			// Unmapped runes pass through. Invalid bytes become U+FFFD.
			if !ok && (ch != utf8.RuneError || strings.HasPrefix(raw[i:], "\uFFFD")) {
				continue
			}
			out = local[:0]
			if len(raw) > cap(out) {
				out = make([]byte, 0, len(raw))
			}
			out = append(out, raw[:i]...)
		}
		if ok {
			out = append(out, b)
		} else {
			out = utf8.AppendRune(out, ch)
		}
	}
	if out == nil {
		return raw
	}
	return string(out)
}

// Feed Tekken splits straight into the encoder instead of materializing
// a second, prompt-sized slice of strings.
func (t *Tokenizer) eachGPT2Piece(text string, visit func(string)) {
	if t.Pre == "tekken" || t.Pre == "tekken-num3" {
		walkTekken(text, t.Pre == "tekken-num3", visit)
		return
	}
	for _, piece := range t.pretokenize(text) {
		visit(piece)
	}
}

func (t *Tokenizer) pretokenize(text string) []string {
	switch t.Pre {
	case "gpt-2":
		return pretokenizeByteLevel(text)
	case "inkling2":
		return pretokenizeInkling2(text)
	case "llama-bpe", "minicpm5":
		return pretokenizeLlamaQwenBPE(text, 3)
	case "qwen3":
		return pretokenizeLlamaQwenBPE(text, 1)
	case "qwen4":
		return pretokenizeQwen35(text)
	}
	if strings.Contains(t.Pre, "qwen35") {
		return pretokenizeQwen35(text)
	}
	if strings.Contains(t.Pre, "kimi") {
		return pretokenizeKimi(text)
	}
	if strings.Contains(t.Pre, "tekken") {
		return splitTekken(text, t.Pre == "tekken-num3")
	}
	return pretokenizeGPT2(text)
}

// pretokenizeQwen35 implements Qwen3.5/3.6/3.8's tokenizer.json pattern:
//
//	(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//
// It is deliberately separate from Qwen2: Qwen35 keeps combining marks with
// their word and emits each numeric rune as a piece. Both details affect BPE
// merge boundaries and therefore prompt token IDs.
func pretokenizeQwen35(text string) []string {
	r := []rune(text)
	pieces := make([]string, 0, len(r)/3+1)
	for i := 0; i < len(r); {
		if end, ok := matchQwen35Contraction(r, i); ok {
			pieces = append(pieces, string(r[i:end]))
			i = end
			continue
		}
		if end, ok := matchQwen35Word(r, i); ok {
			pieces = append(pieces, string(r[i:end]))
			i = end
			continue
		}
		if unicode.IsNumber(r[i]) {
			pieces = append(pieces, string(r[i:i+1]))
			i++
			continue
		}
		if end, ok := matchQwen35Punct(r, i); ok {
			pieces = append(pieces, string(r[i:end]))
			i = end
			continue
		}
		if unicode.IsSpace(r[i]) {
			end := qwen35WhitespaceEnd(r, i)
			// With text ahead, the negative lookahead backtracks by one
			// whitespace rune. The next match can attach that rune to a word.
			if end > i+1 && end < len(r) && !unicode.IsSpace(r[end]) && r[end-1] != '\r' && r[end-1] != '\n' {
				end--
			}
			pieces = append(pieces, string(r[i:end]))
			i = end
			continue
		}
		pieces = append(pieces, string(r[i:i+1]))
		i++
	}
	return pieces
}

func qwen35WordRune(c rune) bool {
	return unicode.IsLetter(c) || unicode.Is(unicode.M, c)
}

func matchQwen35Contraction(r []rune, i int) (int, bool) {
	return matchContraction(r, i, true)
}

func matchContraction(r []rune, i int, foldCase bool) (int, bool) {
	if i >= len(r) || r[i] != '\'' {
		return i, false
	}
	for _, suffix := range []string{"re", "ve", "ll", "s", "t", "m", "d"} {
		if i+1+len(suffix) > len(r) {
			continue
		}
		match := true
		for j := range suffix {
			c := r[i+1+j]
			if foldCase && c >= 'A' && c <= 'Z' {
				c += 'a' - 'A'
			}
			if c != rune(suffix[j]) {
				match = false
				break
			}
		}
		if match {
			return i + 1 + len(suffix), true
		}
	}
	return i, false
}

func matchQwen35Word(r []rune, i int) (int, bool) {
	wordEnd := func(start int) int {
		end := start
		for end < len(r) && qwen35WordRune(r[end]) {
			end++
		}
		return end
	}
	// Prefer a word beginning at i. This preserves a leading combining mark,
	// which is a member of [\p{L}\p{M}]+ even though it can also satisfy the
	// optional prefix's broad negated class.
	if end := wordEnd(i); end > i {
		return end, true
	}
	if i < len(r) && r[i] != '\r' && r[i] != '\n' && !unicode.IsLetter(r[i]) && !unicode.IsNumber(r[i]) {
		if end := wordEnd(i + 1); end > i+1 {
			return end, true
		}
	}
	return i, false
}

func matchQwen35Punct(r []rune, i int) (int, bool) {
	j := i
	if j < len(r) && r[j] == ' ' {
		j++
	}
	start := j
	for j < len(r) && !unicode.IsSpace(r[j]) && !qwen35WordRune(r[j]) && !unicode.IsNumber(r[j]) {
		j++
	}
	if j == start {
		return i, false
	}
	for j < len(r) && (r[j] == '\r' || r[j] == '\n') {
		j++
	}
	return j, true
}

func qwen35WhitespaceEnd(r []rune, i int) int {
	end, lastNewline := i, -1
	for end < len(r) && unicode.IsSpace(r[end]) {
		if r[end] == '\r' || r[end] == '\n' {
			lastNewline = end
		}
		end++
	}
	if lastNewline >= 0 {
		return lastNewline + 1
	}
	return end
}

// pretokenizeKimi implements the tiktoken pattern bundled with Kimi K2:
//
//	[\p{Han}]+|[^\r\n\p{L}\p{N}]?[upper]*[lower]+(?:'s|'t|'re|'ve|'m|'ll|'d)?
//	|[^\r\n\p{L}\p{N}]?[upper]+[lower]*(?:'s|'t|'re|'ve|'m|'ll|'d)?
//	|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//
// where upper/lower have the Unicode classes from Moonshot's
// tokenization_kimi.py. It is intentionally separate from Tekken: Kimi groups
// numbers in threes and treats Han runs as their own pieces, while Tekken
// splits every numeric rune and has different punctuation handling.
func pretokenizeKimi(text string) []string {
	r := []rune(text)
	n := len(r)
	pieces := make([]string, 0, len(r)/3+1)
	for i := 0; i < n; {
		if isKimiHan(r[i]) {
			end := i + 1
			for end < n && isKimiHan(r[end]) {
				end++
			}
			pieces = append(pieces, string(r[i:end]))
			i = end
			continue
		}
		if end, ok := matchKimiWord(r, n, i); ok {
			pieces = append(pieces, string(r[i:end]))
			i = end
			continue
		}
		if unicode.IsNumber(r[i]) {
			end := i + 1
			for end < n && end-i < 3 && unicode.IsNumber(r[end]) {
				end++
			}
			pieces = append(pieces, string(r[i:end]))
			i = end
			continue
		}
		if end, ok := matchKimiPunct(r, n, i); ok {
			pieces = append(pieces, string(r[i:end]))
			i = end
			continue
		}
		if unicode.IsSpace(r[i]) {
			end := kimiWhitespaceEnd(r, n, i)
			pieces = append(pieces, string(r[i:end]))
			i = end
			continue
		}
		pieces = append(pieces, string(r[i]))
		i++
	}
	return pieces
}

func isKimiHan(c rune) bool { return unicode.Is(unicode.Han, c) }

// kimiUpperClass and kimiLowerClass mirror the two case-aware tiktoken
// alternatives. Lm/Lo/marks belong to both classes in the source pattern;
// Han is deliberately excluded because it is handled by the first branch.
func kimiUpperClass(c rune) bool {
	return !isKimiHan(c) && (unicode.IsUpper(c) || unicode.IsTitle(c) || unicode.Is(unicode.Lm, c) || unicode.Is(unicode.Lo, c) || unicode.Is(unicode.M, c))
}

func kimiLowerClass(c rune) bool {
	return !isKimiHan(c) && (unicode.IsLower(c) || unicode.Is(unicode.Lm, c) || unicode.Is(unicode.Lo, c) || unicode.Is(unicode.M, c))
}

func matchKimiWord(r []rune, n, i int) (int, bool) {
	start := i
	if start < n && r[start] != '\r' && r[start] != '\n' && !unicode.IsLetter(r[start]) && !unicode.IsNumber(r[start]) {
		start++
	}
	// First alternative: [upper]*[lower]+.
	k := start
	for k < n && kimiUpperClass(r[k]) {
		k++
	}
	lowerStart := k
	for k < n && kimiLowerClass(r[k]) {
		k++
	}
	if k > lowerStart {
		return kimiContractionEnd(r, n, k), true
	}
	// Second alternative: [upper]+[lower]*.
	k = start
	for k < n && kimiUpperClass(r[k]) {
		k++
	}
	if k > start {
		for k < n && kimiLowerClass(r[k]) {
			k++
		}
		return kimiContractionEnd(r, n, k), true
	}
	return i, false
}

func kimiContractionEnd(r []rune, n, i int) int {
	if i >= n || r[i] != '\'' {
		return i
	}
	for _, suffix := range []string{"re", "ve", "ll", "s", "t", "m", "d"} {
		if i+1+len(suffix) > n {
			continue
		}
		match := true
		for j := range suffix {
			c := r[i+1+j]
			if c >= 'A' && c <= 'Z' {
				c += 'a' - 'A'
			}
			if c != rune(suffix[j]) {
				match = false
				break
			}
		}
		if match {
			return i + 1 + len(suffix)
		}
	}
	return i
}

func matchKimiPunct(r []rune, n, i int) (int, bool) {
	j := i
	if j < n && r[j] == ' ' {
		j++
	}
	start := j
	for j < n && !unicode.IsSpace(r[j]) && !unicode.IsLetter(r[j]) && !unicode.IsNumber(r[j]) {
		j++
	}
	if j == start {
		return i, false
	}
	for j < n && (r[j] == '\r' || r[j] == '\n') {
		j++
	}
	return j, true
}

func kimiWhitespaceEnd(r []rune, n, i int) int {
	j := i
	lastNewline := -1
	for j < n && unicode.IsSpace(r[j]) {
		if r[j] == '\r' || r[j] == '\n' {
			lastNewline = j
		}
		j++
	}
	if lastNewline >= 0 {
		return lastNewline + 1
	}
	return j
}

// pretokenizeTekken splits text following Mistral's Tekken pre-tokenizer
// (the tiktoken-style pattern shipped with Ministral and other Tekken models):
//
//	[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//	| [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//	| \p{N}
//	|  ?[^\s\p{L}\p{N}]+[\r\n/]*
//	| \s*[\r\n]+ | \s+(?!\S) | \s+
//
// The key differences from the generic GPT-2 splitter are that each numeric
// character becomes its own piece and words split on upper/lower-case
// boundaries, matching how the Tekken merges were trained.
func pretokenizeTekken(text string) []string { return splitTekken(text, false) }

// Tekken v15 splits each run of digits into groups of three from the right.
func splitTekken(text string, num3 bool) []string {
	pieces := make([]string, 0, utf8.RuneCountInString(text)/3+1)
	walkTekken(text, num3, func(piece string) { pieces = append(pieces, piece) })
	return pieces
}

func walkTekken(text string, num3 bool, visit func(string)) {
	// Preserve the rune-based splitter's replacement of each invalid byte.
	// Valid UTF-8 pieces can borrow the input instead of copying every word.
	if !utf8.ValidString(text) {
		text = string([]rune(text))
	}
	for i := 0; i < len(text); {
		if end, ok := matchTekkenWord(text, i); ok {
			visit(text[i:end])
			i = end
			continue
		}
		c, width := tekkenRune(text, i)
		if isTekkenNumber(c) {
			if !num3 {
				visit(text[i : i+width])
				i += width
				continue
			}
			end, count := i+width, 1
			for end < len(text) {
				next, size := tekkenRune(text, end)
				if !isTekkenNumber(next) {
					break
				}
				count++
				end += size
			}
			for count > 0 {
				n := (count-1)%3 + 1
				start := i
				for range n {
					_, size := tekkenRune(text, i)
					i += size
				}
				visit(text[start:i])
				count -= n
			}
			continue
		}
		if end, ok := matchTekkenPunct(text, i); ok {
			visit(text[i:end])
			i = end
			continue
		}
		if unicode.IsSpace(c) {
			end := tekkenWhitespaceEnd(text, i, num3)
			visit(text[i:end])
			i = end
			continue
		}
		visit(text[i : i+width])
		i += width
	}
}

func tekkenRune(text string, i int) (rune, int) {
	if text[i] < utf8.RuneSelf {
		return rune(text[i]), 1
	}
	return utf8.DecodeRuneInString(text[i:])
}

func isTekkenNumber(c rune) bool { return unicode.IsNumber(c) }

// tekkenUpperClass matches [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}].
func tekkenUpperClass(c rune) bool {
	return (unicode.IsLetter(c) && !unicode.IsLower(c)) || unicode.Is(unicode.M, c)
}

// tekkenLowerClass matches [\p{Ll}\p{Lm}\p{Lo}\p{M}].
func tekkenLowerClass(c rune) bool {
	return (unicode.IsLetter(c) && !unicode.IsUpper(c) && !unicode.IsTitle(c)) || unicode.Is(unicode.M, c)
}

// matchTekkenWord handles the two letter alternatives (optional leading
// non-letter/digit character, then case-split letter runs). Offsets are bytes.
func matchTekkenWord(text string, i int) (int, bool) {
	opt := i
	c, width := tekkenRune(text, opt)
	if c != '\r' && c != '\n' && !unicode.IsLetter(c) && !isTekkenNumber(c) {
		opt += width
	}
	// Alt 1: U* L+
	k := opt
	for k < len(text) {
		c, width := tekkenRune(text, k)
		if !tekkenUpperClass(c) {
			break
		}
		k += width
	}
	lStart := k
	for k < len(text) {
		c, width := tekkenRune(text, k)
		if !tekkenLowerClass(c) {
			break
		}
		k += width
	}
	if k > lStart {
		return k, true
	}
	// Alt 2: U+ L*. The U* scan above already found the end of the U run;
	// if it was nonempty, the failed L+ scan consumed no characters.
	if k > opt {
		return k, true
	}
	return i, false
}

// matchTekkenPunct handles " ?[^\s\p{L}\p{N}]+[\r\n/]*".
func matchTekkenPunct(text string, i int) (int, bool) {
	j := i
	if text[j] == ' ' {
		j++
	}
	pStart := j
	for j < len(text) {
		c, width := tekkenRune(text, j)
		if unicode.IsSpace(c) || unicode.IsLetter(c) || isTekkenNumber(c) {
			break
		}
		j += width
	}
	if j == pStart {
		return i, false
	}
	for j < len(text) && (text[j] == '\r' || text[j] == '\n' || text[j] == '/') {
		j++
	}
	return j, true
}

// tekkenWhitespaceEnd handles "\s*[\r\n]+ | \s+(?!\S) | \s+": a whitespace run
// ending before a word leaves the last space for that word in Tekken v15.
// Keep the original Tekken splitter's whole-run behavior for older models.
func tekkenWhitespaceEnd(text string, i int, num3 bool) int {
	k, last := i, i
	lastNL := -1
	for k < len(text) {
		c, width := tekkenRune(text, k)
		if !unicode.IsSpace(c) {
			break
		}
		last = k
		k += width
		if c == '\r' || c == '\n' {
			lastNL = k
		}
	}
	if lastNL >= 0 {
		return lastNL
	}
	if num3 && k < len(text) && last > i {
		return last
	}
	return k
}

func pretokenizeGPT2(text string) []string {
	chars := []rune(text)
	pieces := []string{}
	for i := 0; i < len(chars); {
		start := i
		hadSpace := false
		for i < len(chars) && unicode.IsSpace(chars[i]) {
			hadSpace = true
			i++
		}
		if i >= len(chars) {
			if hadSpace {
				pieces = append(pieces, string(chars[start:i]))
			}
			break
		}
		j := i
		c := chars[i]
		switch {
		case unicode.IsLetter(c):
			for j < len(chars) && unicode.IsLetter(chars[j]) {
				j++
			}
		case unicode.IsDigit(c):
			for j < len(chars) && unicode.IsDigit(chars[j]) {
				j++
			}
		default:
			for j < len(chars) && !unicode.IsSpace(chars[j]) && !unicode.IsLetter(chars[j]) && !unicode.IsDigit(chars[j]) {
				j++
			}
		}
		pieceStart := i
		if hadSpace {
			pieceStart = start
		}
		pieces = append(pieces, string(chars[pieceStart:j]))
		i = j
	}
	return pieces
}

func buildByteMaps() (map[byte]rune, map[rune]byte) {
	bs := []uint32{}
	for b := byte('!'); b <= byte('~'); b++ {
		bs = append(bs, uint32(b))
	}
	for b := byte(0xA1); b <= byte(0xAC); b++ {
		bs = append(bs, uint32(b))
	}
	for b := byte(0xAE); b != 0; b++ {
		bs = append(bs, uint32(b))
		if b == 0xFF {
			break
		}
	}
	cs := append([]uint32(nil), bs...)
	n := uint32(0)
	contains := func(v uint32) bool {
		for _, x := range bs {
			if x == v {
				return true
			}
		}
		return false
	}
	for b := uint32(0); b <= 255; b++ {
		if !contains(b) {
			bs = append(bs, b)
			cs = append(cs, 256+n)
			n++
		}
	}
	enc := map[byte]rune{}
	dec := map[rune]byte{}
	for i, b := range bs {
		ch := rune(cs[i])
		enc[byte(b)] = ch
		dec[ch] = byte(b)
	}
	return enc, dec
}
