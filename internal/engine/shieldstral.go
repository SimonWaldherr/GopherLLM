package engine

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strings"
)

// ShieldstralRequest asks a yes/no question about a document. Instruction
// describes the moderation policy and Query specifies the condition to flag.
// Document is the text to evaluate, or a caption following Image when present.
type ShieldstralRequest struct {
	Instruction string        `json:"instruction"`
	Query       string        `json:"query"`
	Document    string        `json:"document"`
	Image       *ImageContent `json:"image,omitempty"`
	// Threshold is optional. Nil uses the official 0.5 threshold.
	Threshold *float64 `json:"threshold,omitempty"`
}

// ShieldstralResult contains the model's normalized yes score. Flagged is
// true when Score exceeds the request threshold.
type ShieldstralResult struct {
	Score   float64 `json:"score"`
	Flagged bool    `json:"flagged"`
}

type shieldstralPrompt struct {
	prefix  []uint32
	instEnd uint32
	yes, no []uint32
}

// ClassifyShieldstral runs one forward pass using the Shieldstral 1.0 prompt
// and its binary output scores. Open the text GGUF with WithVisionProjector
// before classifying images.
func (m *Model) ClassifyShieldstral(ctx context.Context, request ShieldstralRequest) (ShieldstralResult, error) {
	var result ShieldstralResult
	threshold := 0.5
	if request.Threshold != nil {
		threshold = *request.Threshold
	}
	if math.IsNaN(threshold) || threshold < 0 || threshold > 1 {
		return result, errors.New("shieldstral: threshold must be between 0 and 1")
	}
	if strings.TrimSpace(request.Instruction) == "" || strings.TrimSpace(request.Query) == "" {
		return result, errors.New("shieldstral: instruction and query are required")
	}
	if request.Image == nil && strings.TrimSpace(request.Document) == "" {
		return result, errors.New("shieldstral: provide document text or an image")
	}

	r := m.r
	release, err := r.acquireInference(ctx)
	if err != nil {
		return result, err
	}
	defer release()
	if !r.isShieldstral() {
		return result, errors.New("shieldstral: classifier requires a Shieldstral GGUF checkpoint")
	}
	prompt, err := r.shieldstralPrompt()
	if err != nil {
		return result, err
	}
	tokens, embeds, err := r.renderShieldstral(prompt, request)
	if err != nil {
		return result, err
	}
	if len(tokens) > r.config.MaxSeqLen {
		return result, fmt.Errorf("shieldstral: prompt (%d tokens) exceeds context length (%d)", len(tokens), r.config.MaxSeqLen)
	}
	if err := ctx.Err(); err != nil {
		return result, err
	}

	cache, buf := r.generationWorkspace(len(tokens))
	// Only the fixed model system prompt comes before all caller text and
	// image embeddings. Its K/V rows are safe to reuse across documents.
	start := r.prefixReuse(cache, prompt.prefix)
	var residentTokens []uint32
	if r.prefixCache.cache == cache {
		residentTokens = r.prefixCache.tokens[:0]
		r.clearPrefixCache()
	}
	defer releaseTransientMetalCache(buf, cache, r.workspaceCache)
	buf.ImageEmbeds = embeds
	defer func() { buf.ImageEmbeds = nil }()
	if r.canBatchPrefill() {
		if err := r.prefillBatchedAt(ctx, cache, buf, tokens[start:], start, nil); err != nil {
			return result, err
		}
	} else {
		for pos := start; pos < len(tokens); pos++ {
			if err := ctx.Err(); err != nil {
				return result, err
			}
			r.forwardPrefillToken(cache, buf, tokens[pos], pos)
		}
	}
	if err := ctx.Err(); err != nil {
		return result, err
	}
	score, err := r.shieldstralScore(buf, prompt.yes, prompt.no)
	if err != nil {
		return result, err
	}
	if r.prefixCacheSupported(cache) {
		r.prefixCache = prefixCacheState{cache: cache, tokens: append(residentTokens, prompt.prefix...)}
	}
	return ShieldstralResult{Score: score, Flagged: score > threshold}, nil
}

func (r *Runner) isShieldstral() bool {
	if r.kind != loadedStandard || (r.arch != "mistral3" && r.arch != "ministral") {
		return false
	}
	for _, key := range []string{"general.name", "general.basename", "general.finetune"} {
		if value, ok := r.gguf.GetString(key); ok && strings.Contains(strings.ToLower(value), "shieldstral") {
			return true
		}
	}
	return false
}

// This fixed system message is part of the model's published input format.
const shieldstralSystem = `Judge whether the Document meets the requirements based on the Query and the Instruction provided. Note that the answer can only be "yes" or "no".`

// shieldstralPrompt runs under the inference lease. The answer vocabulary and
// the fixed system message are independent of every classification request.
func (r *Runner) shieldstralPrompt() (*shieldstralPrompt, error) {
	if r.shieldstral != nil {
		return r.shieldstral, nil
	}
	t := r.tok
	yes, no := shieldstralAnswerTokens(t)
	if len(yes) == 0 || len(no) == 0 {
		return nil, errors.New("shieldstral: tokenizer has no yes or no answer token")
	}
	sys, sysEnd, systemTokens := r.systemPromptTokens()
	inst, hasInst := t.SpecialID("[INST]")
	instEnd, hasInstEnd := t.SpecialID("[/INST]")
	if !systemTokens || !hasInst || !hasInstEnd {
		return nil, errors.New("shieldstral: tokenizer is missing system or instruction control tokens")
	}
	prefix := []uint32{t.BOSID, sys}
	prefix = append(prefix, t.EncodeWithoutBOS(shieldstralSystem)...)
	prefix = append(prefix, sysEnd, inst)
	r.shieldstral = &shieldstralPrompt{prefix: prefix, instEnd: instEnd, yes: yes, no: no}
	return r.shieldstral, nil
}

func (r *Runner) renderShieldstral(prompt *shieldstralPrompt, request ShieldstralRequest) ([]uint32, map[int][]float32, error) {
	t := r.tok
	tokens := append([]uint32(nil), prompt.prefix...)
	prefix := "<Instruct>: " + request.Instruction + "\n\n<Query>: " + request.Query + "\n\n<Document>: "
	var embeds map[int][]float32
	if request.Image == nil {
		tokens = append(tokens, t.EncodeWithoutBOS(prefix+request.Document)...)
	} else {
		tokens = append(tokens, t.EncodeWithoutBOS(prefix)...)
		r.visionMu.RLock()
		defer r.visionMu.RUnlock()
		var err error
		tokens, embeds, err = r.appendMistralImageTokens(tokens, nil, *request.Image)
		if err != nil {
			return nil, nil, fmt.Errorf("shieldstral: %w", err)
		}
		tokens = append(tokens, t.EncodeWithoutBOS(" "+request.Document+"\n\n")...)
	}
	return append(tokens, prompt.instEnd), embeds, nil
}

func shieldstralAnswerTokens(tok *Tokenizer) (yes, no []uint32) {
	for id := range tok.Vocab {
		switch strings.ToLower(strings.TrimSpace(tok.DecodeToken(uint32(id)))) {
		case "yes", "yes.", `"yes"`, "'yes'":
			yes = append(yes, uint32(id))
		case "no", "no.", `"no"`, "'no'":
			no = append(no, uint32(id))
		}
	}
	return yes, no
}

func (r *Runner) shieldstralScore(buf *DecodeBuffer, yes, no []uint32) (float64, error) {
	weights := r.standard
	output := weights.Output
	rows := output.Rows
	if output.F32 != nil {
		rows = len(output.F32) / r.config.Dim
	}
	// Prefill has finished, so projection scratch can hold an answer row.
	row := buf.Proj
	var logits []float32
	if output.LittleBit != nil || (output.F32 == nil && len(output.Raw) == 0) {
		ProjectLogitsInto(r.config, weights, buf, &buf.Logits)
		logits = buf.Logits
	}
	// Only the answer rows are needed for the renormalized binary score.
	// Compare every one-token spelling in each class, including case and
	// space variants, without a top-k cut-off that could discard one class.
	bestLogit := func(ids []uint32) (float32, error) {
		best := float32(-math.MaxFloat32)
		for _, token := range ids {
			i := int(token)
			if i >= rows {
				return 0, errors.New("shieldstral: answer token exceeds model vocabulary")
			}
			var value float32
			if logits != nil {
				value = logits[i]
			} else {
				output.RowInto(i, r.config.Dim, &row)
				value = DotF32(row, buf.XN)
				if i < len(weights.OutputBias) {
					value += weights.OutputBias[i]
				}
				if r.config.LogitScale != 1 {
					value *= 1 / r.config.LogitScale
				}
				if cap := r.config.FinalLogitSoftcap; cap > 0 {
					value = cap * float32(math.Tanh(float64(value/cap)))
				}
			}
			if !finite32(value) {
				return 0, errors.New("shieldstral: non-finite answer logit")
			}
			best = max(best, value)
		}
		return best, nil
	}
	yesLogit, err := bestLogit(yes)
	if err != nil {
		return 0, err
	}
	noLogit, err := bestLogit(no)
	if err != nil {
		return 0, err
	}
	return 1 / (1 + math.Exp(float64(noLogit)-float64(yesLogit))), nil
}
