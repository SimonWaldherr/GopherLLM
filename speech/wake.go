package speech

import (
	"errors"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/SimonWaldherr/GopherLLM/internal/tokenizer"
)

// WakePhrase matches complete leading words within one sentence. Case and
// punctuation such as ASR commas and quotes do not affect the match.
// A zero phrase never matches.
type WakePhrase struct {
	words [5]string
	count int
}

// ParseWakePhrase accepts one to five words with at most 64 characters.
// An empty phrase disables matching.
func ParseWakePhrase(text string) (WakePhrase, error) {
	var phrase WakePhrase
	if text == "" {
		return phrase, nil
	}
	if len(text) > 64*utf8.UTFMax || utf8.RuneCountInString(text) > 64 {
		return WakePhrase{}, errors.New("activation phrase exceeds 64 characters")
	}
	inWord := false
	for _, r := range text {
		switch {
		case unicode.IsLetter(r) || unicode.IsDigit(r):
			inWord = true
		case r == ' ' || r == '-':
			inWord = false
		case inWord && unicode.IsMark(r):
		default:
			return WakePhrase{}, errors.New("activation phrase can contain letters, digits, spaces and hyphens")
		}
	}
	for text = strings.TrimLeft(text, " -"); text != ""; {
		word, rest := cutWakeWord(text)
		if phrase.count == len(phrase.words) {
			return WakePhrase{}, errors.New("activation phrase can contain at most five words")
		}
		phrase.words[phrase.count] = tokenizer.NormalizeNFC(word)
		phrase.count++
		text = strings.TrimLeft(rest, " -")
	}
	if phrase.count == 0 {
		return WakePhrase{}, errors.New("activation phrase must contain at least one word")
	}
	return phrase, nil
}

// Match returns the command after a matching activation phrase. Unmatched
// transcripts and wake-only utterances produce an empty command.
func (p WakePhrase) Match(transcript string) (command string, matched bool) {
	if p.count == 0 {
		return "", false
	}
	transcript = strings.TrimLeftFunc(transcript, wakeSeparator)
	for i, want := range p.words[:p.count] {
		word, rest := cutWakeWord(transcript)
		if !strings.EqualFold(word, want) && !strings.EqualFold(tokenizer.NormalizeNFC(word), want) {
			return "", false
		}
		last := i+1 == p.count
		if continuesWakeWord(word, rest, last) {
			return "", false
		}
		transcript = rest
		if !last {
			transcript = strings.TrimLeftFunc(transcript, betweenWakeWords)
		}
	}
	return strings.TrimSpace(strings.TrimLeftFunc(transcript, wakePunctuation)), true
}

func cutWakeWord(text string) (word, rest string) {
	for i, r := range text {
		if !wakeWordRune(r) || i == 0 && unicode.IsMark(r) {
			return text[:i], text[i:]
		}
	}
	return text, ""
}

func wakeWordRune(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsNumber(r) || unicode.IsMark(r)
}

func wakeSeparator(r rune) bool {
	return wakePunctuation(r) && !unicode.Is(unicode.Pc, r)
}

func wakePunctuation(r rune) bool {
	return unicode.IsSpace(r) || unicode.IsPunct(r)
}

func betweenWakeWords(r rune) bool {
	switch r {
	case '\n', '\r', '\u0085', '\u2028', '\u2029', '…':
		return false
	}
	return wakeSeparator(r) && !unicode.Is(unicode.Sentence_Terminal, r)
}

func continuesWakeWord(word, rest string, last bool) bool {
	separator, size := utf8.DecodeRuneInString(rest)
	next, _ := utf8.DecodeRuneInString(rest[size:])
	if !wakeWordRune(next) {
		return false
	}
	if separator == '\'' || separator == '’' || unicode.Is(unicode.Pc, separator) {
		return true
	}
	// An attached hyphen may join two configured words. After all of
	// them, it would make the wake phrase only a prefix of a compound.
	if last && unicode.Is(unicode.Hyphen, separator) {
		return true
	}
	switch separator {
	case '.', ',', '٫', '٬':
		previous, _ := utf8.DecodeLastRuneInString(word)
		return unicode.IsNumber(previous) && unicode.IsNumber(next)
	}
	return false
}
