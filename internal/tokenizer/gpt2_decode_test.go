package tokenizer

import (
	"strings"
	"testing"
)

func TestGPT2DecodeByteMapping(t *testing.T) {
	enc, dec := buildByteMaps()
	tok := &Tokenizer{Mode: TokenizerGPT2BPE, ByteDecoder: dec}
	// Each byte, including a partial UTF-8 character, can be a whole token.
	for i := range 256 {
		raw := string(enc[byte(i)])
		if got := tok.decodeGPT2Bytes(raw); got != string([]byte{byte(i)}) {
			t.Fatalf("byte %02x decoded as %q", i, got)
		}
	}

	// Decode the same inputs after in-place mutations and with no decoder.
	check := func() {
		t.Helper()
		for _, raw := range []string{
			"", "word", "a\x00b", "ĠHello", "東京", "\uFFFD", "\xffab", "word\xe2\x82", "\xef\xff\xfe",
			strings.Repeat("a", 130) + "Ġä🙂\x80",
		} {
			var want strings.Builder
			for _, ch := range raw {
				if b, ok := tok.ByteDecoder[ch]; ok {
					want.WriteByte(b)
				} else {
					want.WriteRune(ch)
				}
			}
			if got := tok.decodeGPT2Bytes(raw); got != want.String() {
				t.Fatalf("decode(%q) = %q, want %q", raw, got, want.String())
			}
		}
	}
	check()
	dec['d'], dec['a'], dec['\uFFFD'], dec['🙂'] = 0, 0x80, 0xff, '!'
	delete(dec, 'Ġ')
	check()
	tok.ByteDecoder = nil
	check()
}

func TestGPT2DecodeIdentityNoAllocations(t *testing.T) {
	_, dec := buildByteMaps()
	tok := &Tokenizer{ByteDecoder: dec}
	raw := strings.Repeat("Hello東京", 32)
	var got string
	allocs := testing.AllocsPerRun(100, func() { got = tok.decodeGPT2Bytes(raw) })
	if got != raw || allocs != 0 {
		t.Fatalf("identity decode unchanged=%t, allocations=%g", got == raw, allocs)
	}
}

func BenchmarkGPT2DecodeToken(b *testing.B) {
	enc, dec := buildByteMaps()
	for _, tc := range []struct {
		name string
		text []string
	}{
		{"identity", []string{"Hello", "HTTP", "Server", "123", "JSON", "function"}},
		{"mixed", []string{"Die", " Hauptstadt", " von", " Österreich", " ist", " Wien", ".", "\n", "42", "€", " ", "\xf0\x9f", "\x99\x82"}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			tok := &Tokenizer{Mode: TokenizerGPT2BPE, ByteDecoder: dec}
			for _, text := range tc.text {
				var raw strings.Builder
				for _, c := range []byte(text) {
					raw.WriteRune(enc[c])
				}
				tok.Vocab = append(tok.Vocab, raw.String())
				if got := tok.decodeGPT2Bytes(raw.String()); got != text {
					b.Fatalf("decode = %q, want %q", got, text)
				}
			}
			b.ReportAllocs()
			for b.Loop() {
				for i := range tok.Vocab {
					tok.DecodeToken(uint32(i))
				}
			}
		})
	}
}
