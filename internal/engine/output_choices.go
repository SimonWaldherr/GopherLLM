package engine

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"unicode/utf8"
)

// ErrNoValidChoiceToken reports that no choice is reachable with the available
// vocabulary, token budget or finite logits.
var ErrNoValidChoiceToken = errors.New("no valid output choice continuation")

// WithOutputChoices restricts successful output to one literal label without
// modifying the prompt. Supply 1–128 distinct nonempty UTF-8 strings of at
// most 256 bytes each and 4096 bytes combined. Include their meaning in the
// prompt. Incompatible with JSON mode, active tools, stops and speculation.
// Streaming callbacks receive a single complete label on success.
func WithOutputChoices(choices ...string) GenOption {
	labels := append([]string{}, choices...)
	return func(o *GenerationOptions) { o.OutputChoices = append([]string{}, labels...) }
}

// Each accepted non-stop token adds at least one byte, even when it
// represents part of a rune. A leaf ends immediately without requiring
// EOS. Bound both the KV allocation and the space reserved by history
// selection, without assuming any particular tokenizer segmentation.
func (o GenerationOptions) outputTokenLimit() int {
	if len(o.OutputChoices) == 0 {
		return o.MaxTokens
	}
	longest := 0
	for _, label := range o.OutputChoices {
		longest = max(longest, len(label))
	}
	return min(o.MaxTokens, longest)
}

func validateOutputChoices(choices []string) error {
	if len(choices) == 0 || len(choices) > 128 {
		return fmt.Errorf("output choices require 1 to 128 labels")
	}
	seen := make(map[string]bool, len(choices))
	total := 0
	for i, label := range choices {
		if len(label) == 0 || len(label) > 256 || !utf8.ValidString(label) {
			return fmt.Errorf("output choice %d must be valid UTF-8 with 1 to 256 bytes", i)
		}
		if seen[label] {
			return fmt.Errorf("duplicate output choice at index %d", i)
		}
		seen[label] = true
		total += len(label)
		if total > 4096 {
			return fmt.Errorf("output choices exceed 4096 bytes")
		}
	}
	return nil
}

type choicePath struct {
	label string
	// cost[i] is the minimum tokens needed to finish label[i:]. Offsets
	// are bytes because an individual token may split a UTF-8 character.
	cost []int
}

type choiceConstraint struct {
	paths    []choicePath
	pieces   map[string][]uint32
	stops    []uint32
	allowed  []bool
	complete bool
}

func newChoiceConstraint(ctx context.Context, tok *Tokenizer, vocabSize int, labels []string, budget int, stop func(uint32) bool) (*choiceConstraint, error) {
	n := min(len(tok.Vocab), vocabSize)
	c := &choiceConstraint{pieces: make(map[string][]uint32), allowed: make([]bool, n)}
	// Encode may insert a BOS or a leading space and picks only one
	// segmentation. Match decoded pieces instead. The joined string is a
	// cheap filter only, and the paths below check exact label boundaries.
	text := strings.Join(labels, "")
	for i := range n {
		if i%256 == 0 {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		id := uint32(i)
		if stop(id) {
			c.stops = append(c.stops, id)
			continue
		}
		if piece := tok.DecodeToken(id); piece != "" && strings.Contains(text, piece) {
			c.pieces[piece] = append(c.pieces[piece], id)
		}
	}
	for _, label := range labels {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		cost := make([]int, len(label)+1)
		for i := len(label) - 1; i >= 0; i-- {
			cost[i] = len(label) + 1
			for j := i + 1; j <= len(label); j++ {
				if cost[j]+1 < cost[i] && len(c.pieces[label[i:j]]) != 0 {
					cost[i] = cost[j] + 1
				}
			}
		}
		if cost[0] <= min(budget, len(label)) {
			c.paths = append(c.paths, choicePath{label, cost})
		}
	}
	if len(c.paths) == 0 {
		return nil, ErrNoValidChoiceToken
	}
	c.prepare("", budget)
	return c, nil
}

// prepare allows every token that can still reach a whole label. A label
// that prefixes a longer one may end via EOS or continue. Stop immediately
// at leaves so the last token needs no additional model evaluation.
func (c *choiceConstraint) prepare(prefix string, remaining int) (done bool) {
	clear(c.allowed)
	c.complete = false
	more := false
	for _, path := range c.paths {
		if !strings.HasPrefix(path.label, prefix) {
			continue
		}
		if path.label == prefix {
			c.complete = true
			continue
		}
		for j := len(prefix) + 1; j <= len(path.label); j++ {
			if path.cost[j] >= remaining || path.cost[j] > len(path.label) {
				continue
			}
			ids := c.pieces[path.label[len(prefix):j]]
			if len(ids) == 0 || c.allowed[ids[0]] {
				continue
			}
			more = true
			for _, id := range ids {
				c.allowed[id] = true
			}
		}
	}
	if c.complete {
		for _, id := range c.stops {
			c.allowed[id] = true
		}
	}
	return c.complete && !more
}

func (c *choiceConstraint) mask(logits []float32) error {
	any := false
	for i, v := range logits {
		if i < len(c.allowed) && c.allowed[i] && finite32(v) {
			any = true
		} else {
			logits[i] = negInf32
		}
	}
	if !any {
		return ErrNoValidChoiceToken
	}
	return nil
}
