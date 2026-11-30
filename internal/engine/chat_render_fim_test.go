package engine

import (
	"slices"
	"testing"
)

func TestRenderCodestralFIMOrdersSuffixBeforePrefix(t *testing.T) {
	tok := newChatTokenizer("[PREFIX]", "[SUFFIX]", "[MIDDLE]")
	tok.AddBOS = false // FIM includes BOS even when ordinary encoding omits it.
	r := &Runner{tok: tok, arch: "mistral"}

	for _, tc := range []struct {
		suffix string
		want   string
	}{
		{"\n  b", "<s>[SUFFIX]\n  b[PREFIX] a"},
		{" b", "<s>[SUFFIX] b[PREFIX] a"},
		{"", "<s>[SUFFIX][PREFIX] a"},
	} {
		tokens, err := r.renderCodestralFIM("a", tc.suffix)
		if err != nil {
			t.Fatalf("renderCodestralFIM: %v", err)
		}
		if got := decodeAll(tok, tokens); got != tc.want {
			t.Fatalf("FIM suffix %q rendered %q, want %q", tc.suffix, got, tc.want)
		}
	}
}

func TestRenderCodestralFIMErrorsWithoutInfillTokens(t *testing.T) {
	tok := newInstTestTokenizer()
	r := &Runner{tok: tok, arch: "mistral"}
	if _, err := r.renderCodestralFIM("a", "b"); err == nil {
		t.Fatal("expected an error for a vocabulary without FIM control tokens")
	}
}

// A suffix selects the FIM renderer and bypasses chat templating. It must reject
// shapes that are not "exactly one plain user message" rather than silently
// rendering something a caller did not ask for.
func TestRenderMessagesForGenerationDispatchesFIM(t *testing.T) {
	tok := newChatTokenizer("[PREFIX]", "[SUFFIX]", "[INST]", "[/INST]")
	r := &Runner{tok: tok, arch: "mistral"}
	suffix := "suffix text"
	tokens, embeds, err := r.renderMessagesForGeneration([]ChatMessage{UserMessage("prefix text")}, "", nil, &suffix)
	if err != nil {
		t.Fatalf("renderMessagesForGeneration (FIM): %v", err)
	}
	if embeds != nil {
		t.Fatalf("FIM has no image embeddings, got %v", embeds)
	}
	want, err := r.renderCodestralFIM("prefix text", suffix)
	if err != nil || !slices.Equal(tokens, want) {
		t.Fatalf("generation tokens %v, want FIM tokens %v (%v)", tokens, want, err)
	}

	if _, _, err := r.renderMessagesForGeneration([]ChatMessage{UserMessage("a"), UserMessage("b")}, "", nil, &suffix); err == nil {
		t.Fatal("expected an error for more than one message under FIMSuffix")
	}
	if _, _, err := r.renderMessagesForGeneration([]ChatMessage{AssistantMessage("a")}, "", nil, &suffix); err == nil {
		t.Fatal("expected an error for a non-user message under FIMSuffix")
	}
}
