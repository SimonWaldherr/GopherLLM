package engine

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"testing"
	"time"

	"github.com/SimonWaldherr/GopherLLM/internal/jsonconstraint"
)

func jsonFixtureRunner(t *testing.T) *Runner {
	t.Helper()
	r, err := RunnerFromGGUFBytes(buildTinyLlamaGGUF())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.Close() })
	for i := range r.tok.Vocab {
		r.tok.Vocab[i] = "x"
	}
	r.tok.Vocab[3] = "{"
	r.tok.Vocab[4] = "}"
	return r
}
func TestConstrainedJSONRuntimeAndIsolation(t *testing.T) {
	r := jsonFixtureRunner(t)
	o := DefaultGenerationOptions()
	o.JSONObject = true
	o.SystemPrompt = ""
	o.MaxTokens = 8
	o.Sampler.Temperature = 0
	for i := 0; i < 3; i++ {
		res, err := r.Generate("x", o)
		if err != nil || res.Text != "{}" || !json.Valid([]byte(res.Text)) || res.FinishReason != "stop" {
			t.Fatalf("%+v %v", res, err)
		}
	}
	o.MaxTokens = 1
	res, err := r.Generate("x", o)
	if !errors.Is(err, ErrStructuredOutputIncomplete) || res.FinishReason != "length" || res.Text != "{" {
		t.Fatalf("%+v %v", res, err)
	}
	o.MaxTokens = 8
	_, err = r.GenerateChatStreamUntil([]ChatMessage{UserMessage("x")}, o, func(string) bool { return false })
	if !errors.Is(err, ErrGenerationCanceled) {
		t.Fatal(err)
	}
	if _, err := r.Generate("x", o); err != nil {
		t.Fatal(err)
	}
}
func TestRunnerAdmissionCancellationAndBound(t *testing.T) {
	r := jsonFixtureRunner(t)
	r.genLock.Lock()
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	done := make(chan error, 1)
	go func() { _, err := r.Generate("x", DefaultGenerationOptions().WithContext(ctx)); done <- err }()
	select {
	case err := <-done:
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatal(err)
		}
	case <-time.After(time.Second):
		t.Fatal("uncancellable generation wait")
	}
	if r.inferencePending.Load() != 0 {
		t.Fatal("admission leaked")
	}
	r.genLock.Unlock()
	r.inferencePending.Store(64)
	if _, err := r.EmbedContext(context.Background(), "x"); !errors.Is(err, ErrRunnerBusy) {
		t.Fatal(err)
	}
	r.inferencePending.Store(0)
}

func TestJSONLogitMaskMatchesGrammarAtEveryByte(t *testing.T) {
	// Prefixes end inside escapes, UTF-8 characters, literals and numbers.
	// Include tokens that cross grammar boundaries and ones with identical
	// first bytes but different continuations.
	const doc = ` {"name":"Grüße 🌍","esc":"a\u0041\"\\","x":[true,false,null,-12.5e+2,{},[]]} `
	pieces := []string{"", "example", "a\x01", "abc\xff", `x":0}`, `a\"b`, `":`, `":]`, "null", "nulx", "true", "02", "1.5", "ß", "\x9f\x8c\x8d"}
	for b := range 256 {
		pieces = append(pieces, string([]byte{byte(b)}))
	}
	c := jsonTokenConstraint{pieces: pieces}
	for end := 0; end <= len(doc); end++ {
		state, ok := (jsonconstraint.State{}).Advance(doc[:end])
		if !ok {
			t.Fatalf("invalid prefix %q", doc[:end])
		}
		c.state = state
		logits := make([]float32, len(pieces)+2)
		want := make([]float32, len(logits))
		var wantErr error = ErrNoValidJSONToken
		for i := range logits {
			logits[i] = float32(i - end)
			switch (i + end) % 53 {
			case 1:
				logits[i] = float32(math.NaN())
			case 2:
				logits[i] = float32(math.Inf(1))
			case 3:
				logits[i] = negInf32
			}
			want[i] = negInf32
			if i < len(pieces) && (i+end)%17 != 0 && pieces[i] != "" && finite32(logits[i]) {
				if _, valid := state.Advance(pieces[i]); valid {
					want[i] = logits[i]
					wantErr = nil
				}
			}
		}
		calls := 0
		err := c.mask(t.Context(), logits, func(id uint32) bool {
			if int(id) != calls {
				t.Fatalf("stop called out of order at %d, want %d", id, calls)
			}
			calls++
			return (int(id)+end)%17 == 0
		})
		if err != wantErr || calls != len(pieces) || c.state != state {
			t.Fatalf("prefix %q: err=%v want %v, calls=%d, state changed=%v", doc[:end], err, wantErr, calls, c.state != state)
		}
		for i := range logits {
			if logits[i] != want[i] {
				t.Fatalf("prefix %q, token %d: got %g want %g", doc[:end], i, logits[i], want[i])
			}
		}
	}
}

func TestJSONLogitMaskNoContinuationAndCancellation(t *testing.T) {
	c := jsonTokenConstraint{pieces: []string{"", "abc", "{", "{"}}
	logits := []float32{1, 2, 3, negInf32}
	stop := func(id uint32) bool { return id == 2 }
	if err := c.mask(t.Context(), logits, stop); err != ErrNoValidJSONToken {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := c.mask(ctx, logits, stop); err != context.Canceled {
		t.Fatal(err)
	}
}

func BenchmarkJSONLogitMask8192(b *testing.B) {
	tok := &Tokenizer{Vocab: make([]string, 8192)}
	for i := range tok.Vocab {
		tok.Vocab[i] = "example"
	}
	c := newJSONTokenConstraint(tok)
	c.state, _ = c.state.Advance(`{"value":"`)
	logits := make([]float32, len(tok.Vocab))
	ctx := context.Background()
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := c.mask(ctx, logits, func(uint32) bool { return false }); err != nil {
			b.Fatal(err)
		}
	}
}
