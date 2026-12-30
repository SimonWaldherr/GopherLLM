package engine

import (
	"context"
	"errors"
	"fmt"

	"github.com/SimonWaldherr/GopherLLM/internal/jsonconstraint"
)

// ErrStructuredOutputIncomplete accompanies a truncated structured response.
// A successful result is a complete JSON object or one of the requested choices.
var ErrStructuredOutputIncomplete = errors.New("structured output incomplete")
var ErrNoValidJSONToken = errors.New("no valid JSON continuation in model vocabulary")

// WithJSONObject constrains sampling to a JSON object grammar. Stops, active
// tools and speculative decoding are incompatible and rejected. Streams carry
// JSON prefixes; only successful completion guarantees a complete object.
func WithJSONObject() GenOption { return func(o *GenerationOptions) { o.JSONObject = true } }

type jsonTokenConstraint struct {
	state  jsonconstraint.State
	pieces []string
}

func newJSONTokenConstraint(tok *Tokenizer) *jsonTokenConstraint {
	c := &jsonTokenConstraint{pieces: make([]string, len(tok.Vocab))}
	for i := range c.pieces {
		c.pieces[i] = tok.DecodeToken(uint32(i))
	}
	return c
}

func (c *jsonTokenConstraint) mask(ctx context.Context, logits []float32, stop func(uint32) bool) error {
	// All candidates extend the same prefix. Outside ordinary string text,
	// reject impossible first bytes once per mask, without copying the full
	// parser state for every token beginning with the same byte.
	inString := c.state.InStringText()
	var starts [256]int8 // 0 unknown, -1 rejected, +1 accepted
	allowed := func(piece string) bool {
		if piece == "" {
			return false
		}
		if inString {
			// Printable ASCII up to a quote or escape leaves the state
			// unchanged. Parse the suffix, including any split UTF-8 rune.
			for j := 0; j < len(piece); j++ {
				b := piece[j]
				if b < 0x20 || b >= 0x80 || b == '"' || b == '\\' {
					_, ok := c.state.Advance(piece[j:])
					return ok
				}
			}
			return true
		}
		first := piece[0]
		if starts[first] == 0 {
			if _, ok := c.state.Advance(piece[:1]); ok {
				starts[first] = 1
			} else {
				starts[first] = -1
			}
		}
		if starts[first] < 0 || len(piece) == 1 {
			return starts[first] > 0
		}
		_, ok := c.state.Advance(piece)
		return ok
	}

	any := false
	for i := range logits {
		if i%256 == 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
		}
		if i < len(c.pieces) && !stop(uint32(i)) && finite32(logits[i]) && allowed(c.pieces[i]) {
			any = true
		} else {
			logits[i] = negInf32
		}
	}
	if !any {
		return ErrNoValidJSONToken
	}
	return nil
}

func (c *jsonTokenConstraint) accept(token uint32) error {
	next, ok := c.state.Advance(c.pieces[token])
	if !ok {
		return fmt.Errorf("JSON constraint rejected sampled token")
	}
	c.state = next
	return nil
}
