package engine

import (
	"context"
	"errors"
	"math"
	"slices"
	"strings"
	"testing"
)

func TestOutputChoicesValidationAndOwnership(t *testing.T) {
	large := make([]string, 17)
	for i := range large {
		large[i] = strings.Repeat(string(rune('a'+i)), 256)
	}
	for _, labels := range [][]string{{}, {""}, {"a", "a"}, {"\xff"}, {strings.Repeat("x", 257)}, large, make([]string, 129)} {
		o := DefaultGenerationOptions()
		WithOutputChoices(labels...)(&o)
		if o.Validate() == nil {
			t.Errorf("accepted invalid list with %d entries", len(labels))
		}
	}
	for _, conflict := range []GenerationOptions{
		{JSONObject: true}, {StopSequences: []string{"!"}}, {MTPDraftTokens: 1},
		{PromptLookupTokens: 1}, {Tools: []ToolDefinition{{Type: "function"}}},
	} {
		conflict.MaxTokens, conflict.Sampler = 4, DefaultSamplerConfig()
		conflict.Sampler.Temperature = 0
		conflict.OutputChoices = []string{"a"}
		if conflict.Validate() == nil {
			t.Fatalf("accepted conflicting options: %+v", conflict)
		}
	}
	labels := []string{"an", "aus"}
	set := WithOutputChoices(labels...)
	labels[0] = "changed"
	o := DefaultGenerationOptions()
	set(&o)
	saved := clonePreparedChatOptions(o)
	o.OutputChoices[1] = "changed"
	set(&o)
	if !slices.Equal(o.OutputChoices, []string{"an", "aus"}) || !slices.Equal(saved.OutputChoices, o.OutputChoices) {
		t.Fatal("choice list aliases the caller, a prepared plan or a previous request")
	}
}

func TestOutputChoicesViablePaths(t *testing.T) {
	// Choosing "ab" cannot reach "abc" without a standalone "c".
	// Two IDs decode to "a", and one label prefixes the other.
	tok := &Tokenizer{Vocab: []string{"</s>", "a", "ab", "bc", "a", "", "abc!"}}
	stop := func(id uint32) bool { return id == 0 }
	newPlan := func(labels []string, budget int) (*choiceConstraint, error) {
		return newChoiceConstraint(t.Context(), tok, len(tok.Vocab), labels, budget, stop)
	}
	if _, err := newPlan([]string{"abc"}, 1); !errors.Is(err, ErrNoValidChoiceToken) {
		t.Fatalf("budget not enforced: %v", err)
	}
	c, err := newPlan([]string{"a", "abc", "unreachable"}, 2)
	if err != nil {
		t.Fatal(err)
	}
	check := func(want ...int) {
		t.Helper()
		logits := make([]float32, len(tok.Vocab)+1)
		if err := c.mask(logits); err != nil {
			t.Fatal(err)
		}
		for i, v := range logits {
			if finite32(v) != slices.Contains(want, i) {
				t.Fatalf("mask %v, want only %v", logits, want)
			}
		}
	}
	check(1, 4)
	if c.prepare("a", 1) || !c.complete {
		t.Fatal("a should allow both EOS and continuation")
	}
	check(0, 3)
	if !c.prepare("abc", 0) || !c.complete {
		t.Fatal("did not stop at complete label")
	}
	if err := c.mask([]float32{float32(math.NaN())}); !errors.Is(err, ErrNoValidChoiceToken) {
		t.Fatalf("nonfinite stop score: %v", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := newChoiceConstraint(ctx, tok, len(tok.Vocab), []string{"a"}, 1, stop); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestOutputChoicesContextReservation(t *testing.T) {
	r := newContextWindowTestRunner(t)
	messages := []ChatMessage{UserMessage("a"), AssistantMessage("b"), UserMessage("c")}
	o := recentContextWindowOptions()
	o.OutputChoices = []string{"a", "ä"}
	o.MaxTokens = 2
	r.config.MaxSeqLen = contextWindowLimitFor(r, messages, o)
	for _, limit := range []int{1, 2, 4096} {
		o.MaxTokens = limit
		got, info, err := r.PrepareChatContext(messages, o)
		want := r.config.MaxSeqLen - contextWindowSafetyTokens - min(limit, 2)
		if err != nil || len(got) != len(messages) || info.PromptBudget != want {
			t.Fatalf("limit %d: wanted prompt budget %d, got %+v, %v", limit, want, info, err)
		}
	}
}

func TestOutputChoicesRuntime(t *testing.T) {
	r := jsonFixtureRunner(t)
	clear(r.standard.Output.F32) // equal logits choose the lowest legal ID
	copy(r.tok.Vocab[3:], []string{"a", "b", "ab", "<0xC3>", "<0xA4>", " <think>x</think> "})
	o := DefaultGenerationOptions()
	o.Sampler.Temperature = 0
	o.SystemPrompt = ""
	for _, tc := range []struct {
		labels []string
		limit  int
		want   string
		count  int
	}{
		{[]string{"ab"}, 1, "ab", 1},
		{[]string{"ab"}, 2, "ab", 2},
		{[]string{"a", "ab"}, 2, "a", 1}, // EOS wins at the shared prefix
		{[]string{"ä"}, 2, "ä", 2},
		{[]string{" <think>x</think> "}, 1, " <think>x</think> ", 1},
	} {
		o.OutputChoices, o.MaxTokens = tc.labels, tc.limit
		var chunks []string
		got, err := r.GenerateStream("x", o, func(s string) { chunks = append(chunks, s) })
		if err != nil || got.Text != tc.want || got.ReasoningText != "" || got.FinishReason != "stop" ||
			got.Stats.GeneratedTokens != tc.count || !slices.Equal(chunks, []string{tc.want}) {
			t.Fatalf("labels=%q budget=%d result=%+v chunks=%q err=%v", tc.labels, tc.limit, got, chunks, err)
		}
	}
	o.OutputChoices = []string{"ä"}
	o.MaxTokens = 1
	if _, err := r.CompleteStream("x", o, func(s string) { t.Fatalf("published incomplete %q", s) }); !errors.Is(err, ErrNoValidChoiceToken) {
		t.Fatal(err)
	}
	o.MaxTokens = 2
	if _, err := r.GenerateChatStreamUntil([]ChatMessage{UserMessage("x")}, o, func(string) bool { return false }); !errors.Is(err, ErrGenerationCanceled) {
		t.Fatal(err)
	}
	o.OutputChoices = nil
	if got, err := r.Complete("x", o); err != nil || got.Text != "xx" {
		t.Fatalf("choice leaked into plain completion: %+v, %v", got, err)
	}
}
