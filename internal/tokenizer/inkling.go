package tokenizer

import (
	"unicode"
	"unicode/utf8"
)

// Inkling 2 uses the GPT-4o byte-level pretokenizer. Its Unicode word
// classes and punctuation rules are shared with Tekken, with different
// numeric runs, contractions, and trailing whitespace handling.
func pretokenizeInkling2(text string) []string {
	var pieces []string
	for len(text) > 0 {
		first, width := utf8.DecodeRuneInString(text)
		end := inklingWordEnd(text, first, width)
		switch {
		case end > 0:
			end = inklingContractionEnd(text, end)
		case unicode.IsNumber(first):
			end = width
			for i := 1; i < 3 && end < len(text); i++ {
				r, width := utf8.DecodeRuneInString(text[end:])
				if !unicode.IsNumber(r) {
					break
				}
				end += width
			}
		default:
			if punctEnd, ok := matchTekkenPunct(text, 0); ok {
				end = punctEnd
			} else {
				end = inklingWhitespaceEnd(text, width)
			}
		}
		pieces = append(pieces, text[:end])
		text = text[end:]
	}
	return pieces
}

func inklingWordEnd(text string, first rune, width int) int {
	if first == '\r' || first == '\n' || unicode.IsNumber(first) {
		return 0
	}
	if unicode.IsLetter(first) {
		lower, upper := inklingWordAlternatives(text, 0)
		return max(lower, upper)
	}
	// The optional first punctuation or whitespace rune is greedy. A
	// combining mark may also qualify as part of the word without it.
	lower, upper := inklingWordAlternatives(text, width)
	if lower != 0 {
		return lower
	}
	if unicode.Is(unicode.M, first) {
		unprefixed, _ := inklingWordAlternatives(text, 0)
		if unprefixed != 0 {
			return unprefixed
		}
	}
	return upper
}

// The first word alternative is U* L+, the second U+ L*. Neutral letters
// and marks belong to both classes. When L+ cannot start after the longest
// U run, the first alternative backtracks to the run's last neutral rune.
// At most one alternative matches.
func inklingWordAlternatives(text string, start int) (lower, upper int) {
	end, lastNeutral := start, 0
	for end < len(text) {
		r, width := utf8.DecodeRuneInString(text[end:])
		if !tekkenUpperClass(r) {
			break
		}
		end += width
		if tekkenLowerClass(r) {
			lastNeutral = end
		}
	}
	split := end
	for end < len(text) {
		r, width := utf8.DecodeRuneInString(text[end:])
		if !tekkenLowerClass(r) {
			break
		}
		end += width
	}
	if end > split {
		return end, 0
	}
	if lastNeutral > 0 {
		return lastNeutral, 0
	}
	if end > start {
		return 0, end
	}
	return 0, 0
}

func inklingContractionEnd(text string, end int) int {
	if end == len(text) || text[end] != '\'' {
		return end
	}
	next, width := utf8.DecodeRuneInString(text[end+1:])
	letter := unicode.ToLower(next)
	switch letter {
	case 's', 'ſ', 't', 'm', 'd':
		return end + 1 + width
	case 'r', 'v', 'l':
		second, secondWidth := utf8.DecodeRuneInString(text[end+1+width:])
		want := 'e'
		if letter == 'l' {
			want = 'l'
		}
		if unicode.ToLower(second) == want {
			return end + 1 + width + secondWidth
		}
	}
	return end
}

func inklingWhitespaceEnd(text string, firstWidth int) int {
	end, last, newline := 0, 0, 0
	for end < len(text) {
		r, width := utf8.DecodeRuneInString(text[end:])
		if !unicode.IsSpace(r) {
			break
		}
		last, end = end, end+width
		if r == '\r' || r == '\n' {
			newline = end
		}
	}
	if newline > 0 {
		return newline
	}
	// The trailing-whitespace lookahead leaves the final space available
	// as an optional prefix of the next piece.
	if end < len(text) && last > 0 {
		return last
	}
	return max(end, firstWidth)
}
