package tokenizer

import "unicode"

// pretokenizeByteLevel matches the GPT-2 ByteLevel regex exported by
// Relic. Contractions are case sensitive. Only the last ASCII space of
// an interior whitespace run can become part of the next word.
func pretokenizeByteLevel(text string) []string {
	var pieces []string
	r := []rune(text)
	for i := 0; i < len(r); {
		start := i
		if r[i] == '\'' {
			if end, ok := matchContraction(r, i, false); ok {
				pieces = append(pieces, string(r[i:end]))
				i = end
				continue
			}
		}
		if unicode.IsSpace(r[i]) {
			for i < len(r) && unicode.IsSpace(r[i]) {
				i++
			}
			if i == len(r) {
				pieces = append(pieces, string(r[start:]))
				break
			}
			if i-start > 1 {
				pieces = append(pieces, string(r[start:i-1]))
				start = i - 1
			}
			if r[start] != ' ' {
				pieces = append(pieces, string(r[start:i]))
				continue
			}
		}
		letter, number := unicode.IsLetter(r[i]), unicode.IsNumber(r[i])
		i++
		for i < len(r) && !unicode.IsSpace(r[i]) && unicode.IsLetter(r[i]) == letter && unicode.IsNumber(r[i]) == number {
			i++
		}
		pieces = append(pieces, string(r[start:i]))
	}
	return pieces
}
