package engine

import (
	"bytes"
	"errors"
	"image"
	"image/png"
	"math"
	"slices"
	"strings"
	"testing"
)

func TestShieldstralPromptAndSelectiveLogits(t *testing.T) {
	specials := []string{"[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[INST]", "[/INST]", "[IMG]", "[IMG_BREAK]", "[IMG_END]", "yes", "▁Yes", "no", "▁No."}
	r, err := RunnerFromGGUFBytesWithVision(buildTinyQuantizedMistralGGUFWithSpecials(specials), buildTinyPixtralVisionGGUF(), LoadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.Close() })
	r.gguf.Metadata["general.name"] = MetaValue{Kind: "str", Value: "Shieldstral test fixture"}
	m := &Model{r: r}
	threshold := 0.0
	req := ShieldstralRequest{
		Instruction: "Use a strict policy.",
		Query:       "Does the document meet the condition?",
		Document:    " A caption with trailing whitespace. ",
		Threshold:   &threshold,
	}

	token := func(value string) uint32 {
		id, found := r.tok.SpecialID(value)
		if !found {
			t.Fatalf("fixture is missing %q", value)
		}
		return id
	}
	prefix := slices.Concat(
		[]uint32{r.tok.BOSID, token("[SYSTEM_PROMPT]")},
		r.tok.EncodeWithoutBOS(shieldstralSystem),
		[]uint32{token("[/SYSTEM_PROMPT]"), token("[INST]")},
	)
	prompt, err := r.shieldstralPrompt()
	if err != nil {
		t.Fatal(err)
	}
	body := "<Instruct>: Use a strict policy.\n\n<Query>: Does the document meet the condition?\n\n<Document>: "
	tokens, embeds, err := r.renderShieldstral(prompt, req)
	want := slices.Concat(prefix, r.tok.EncodeWithoutBOS(body+req.Document), []uint32{token("[/INST]")})
	if err != nil || len(embeds) != 0 || !slices.Equal(tokens, want) {
		t.Fatalf("text template mismatch (%d vs %d tokens, %d images): %v", len(tokens), len(want), len(embeds), err)
	}

	var pngData bytes.Buffer
	if err := png.Encode(&pngData, image.NewRGBA(image.Rect(0, 0, 16, 16))); err != nil {
		t.Fatal(err)
	}
	req.Image = &ImageContent{Bytes: pngData.Bytes()}
	tokens, embeds, err = r.renderShieldstral(prompt, req)
	if err != nil {
		t.Fatal(err)
	}
	beforeImage := slices.Concat(prefix, r.tok.EncodeWithoutBOS(body))
	afterImage := slices.Concat([]uint32{token("[IMG_END]")}, r.tok.EncodeWithoutBOS(" "+req.Document+"\n\n"), []uint32{token("[/INST]")})
	imageEnd := slices.Index(tokens, token("[IMG_END]"))
	if imageEnd <= len(beforeImage) || !slices.Equal(tokens[:len(beforeImage)], beforeImage) || !slices.Equal(tokens[imageEnd:], afterImage) {
		t.Fatalf("image template does not have the expected prefix, image, and caption order")
	}
	if len(embeds) != imageEnd-len(beforeImage) {
		t.Fatalf("got %d embeddings for %d image tokens", len(embeds), imageEnd-len(beforeImage))
	}
	for pos := len(beforeImage); pos < imageEnd; pos++ {
		if len(embeds[pos]) != r.config.Dim || (tokens[pos] != token("[IMG]") && tokens[pos] != token("[IMG_BREAK]")) {
			t.Fatalf("image embedding at position %d does not match prompt", pos)
		}
	}

	got, err := m.ClassifyShieldstral(t.Context(), req)
	if err != nil {
		t.Fatal(err)
	}
	var logits []float32
	ProjectLogitsInto(r.config, r.standard, r.workspaceBuf, &logits)
	yes := max(logits[token("yes")], logits[token("▁Yes")])
	no := max(logits[token("no")], logits[token("▁No.")])
	expected := 1 / (1 + math.Exp(float64(no)-float64(yes)))
	if math.Abs(got.Score-expected) > 1e-5 || !got.Flagged {
		t.Fatalf("selective score = %+v, full output reference = %.8f", got, expected)
	}
	if r.workspaceBuf.ImageEmbeds != nil {
		t.Fatal("image embeddings survived request cleanup")
	}
	if !slices.Equal(r.prefixCache.tokens, prefix) || r.prefixReuse(r.workspaceCache, prefix) != len(prefix) {
		t.Fatal("resident prefix must contain only the fixed system message and control tokens")
	}

	textReq := req
	textReq.Image = nil
	textReq.Document = "Different text after an image request."
	warm, err := m.ClassifyShieldstral(t.Context(), textReq)
	if err != nil {
		t.Fatal(err)
	}
	r.clearPrefixCache()
	cold, err := m.ClassifyShieldstral(t.Context(), textReq)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(warm.Score-cold.Score) > 1e-5 || warm.Flagged != cold.Flagged {
		t.Fatalf("fixed prefix reuse changed the text score: warm=%+v cold=%+v", warm, cold)
	}
	warmImage, err := m.ClassifyShieldstral(t.Context(), req)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(warmImage.Score-got.Score) > 1e-5 || warmImage.Flagged != got.Flagged {
		t.Fatalf("fixed prefix reuse changed the image score: warm=%+v cold=%+v", warmImage, got)
	}
}

func TestShieldstralRejectsUnavailableInputs(t *testing.T) {
	specials := []string{"[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[INST]", "[/INST]", "yes", "no"}
	m, err := OpenBytes(t.Context(), buildTinyQuantizedMistralGGUFWithSpecials(specials))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	valid := ShieldstralRequest{Instruction: "Moderate the content.", Query: "Does this match the policy?", Document: "A document."}
	if _, err := m.ClassifyShieldstral(t.Context(), valid); err == nil || !strings.Contains(err.Error(), "requires a Shieldstral GGUF") {
		t.Fatalf("wrong checkpoint: %v", err)
	}
	m.r.gguf.Metadata["general.name"] = MetaValue{Kind: "str", Value: "Shieldstral test fixture"}
	imageReq := valid
	imageReq.Image = &ImageContent{}
	if _, err := m.ClassifyShieldstral(t.Context(), imageReq); err == nil || !strings.Contains(err.Error(), "no vision projector") {
		t.Fatalf("missing vision projector: %v", err)
	}
	m.r.config.MaxSeqLen = 1
	if _, err := m.ClassifyShieldstral(t.Context(), valid); err == nil || !strings.Contains(err.Error(), "exceeds context length") {
		t.Fatalf("context bound: %v", err)
	}
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := m.ClassifyShieldstral(t.Context(), valid); !errors.Is(err, ErrRunnerClosed) {
		t.Fatalf("closed checkpoint: %v", err)
	}
}
