package engine

import (
	"fmt"
	"hash/fnv"
)

// renderMessagesForGeneration is renderMessages plus image-embedding and FIM
// support. When no message carries images and fimSuffix is nil it is
// exactly renderMessages (nil map, nil error) — every existing caller
// (context_window.go's token-budget calculations, tests) keeps calling the
// plain renderMessages unchanged. Only the real generation entry point
// (GenerateChatStreamUntil) calls this, since it's the one place that needs
// the embeddings to splice into the forward pass, or a FIM-shaped token
// stream instead of a chat one. When a message does carry an image, only the
// Mistral-family template understands ChatMessage.Images, so this bypasses
// renderMessages' generic multi-template dispatch entirely rather than
// risking a silent fallback to a renderer that would just drop the image;
// fimSuffix bypasses it just as completely, since fill-in-the-middle is not a
// chat turn at all and no chat template (Mistral's included) applies to it.
func (r *Runner) renderMessagesForGeneration(messages []ChatMessage, systemPrompt string, tools []ToolDefinition, fimSuffix *string) ([]uint32, map[int][]float32, error) {
	if fimSuffix != nil {
		if len(messages) != 1 || messages[0].Role != ChatRoleUser || len(messages[0].Images) > 0 || len(messages[0].ToolCalls) > 0 {
			return nil, nil, fmt.Errorf("FIM completion takes exactly one plain user message (the prefix), got %d messages", len(messages))
		}
		tokens, err := r.renderCodestralFIM(messages[0].Content, *fimSuffix)
		return tokens, nil, err
	}
	hasImages := false
	for i := range messages {
		if len(messages[i].Images) > 0 {
			hasImages = true
			break
		}
	}
	if !hasImages {
		return r.renderMessages(messages, systemPrompt, tools), nil, nil
	}
	if r.chatTemplateKind() != "mistral-inst" {
		return nil, nil, fmt.Errorf("image content requires a Mistral-family chat template (this model uses %q)", r.chatTemplateKind())
	}
	tokens, embeds, ok, err := r.renderMistralInstMessages(messages, systemPrompt, tools)
	if err != nil {
		return nil, nil, err
	}
	if !ok {
		return nil, nil, fmt.Errorf("rendering message with image failed: this model's vocabulary is missing [INST]/[/INST]")
	}
	return tokens, embeds, nil
}

// appendMistralImageTokens appends an image block at the current prompt offset.
// The caller holds visionMu for the lifetime of the vision encoder use.
func (r *Runner) appendMistralImageTokens(tokens []uint32, imageEmbeds map[int][]float32, image ImageContent) ([]uint32, map[int][]float32, error) {
	if r.vision == nil {
		return nil, nil, fmt.Errorf("message includes an image but no vision projector is loaded for this model")
	}
	imgTok, hasImage := r.tok.SpecialID("[IMG]")
	breakTok, hasBreak := r.tok.SpecialID("[IMG_BREAK]")
	endTok, hasEnd := r.tok.SpecialID("[IMG_END]")
	if !hasImage || !hasBreak || !hasEnd {
		return nil, nil, fmt.Errorf("this model's vocabulary is missing the [IMG]/[IMG_BREAK]/[IMG_END] special tokens image content requires")
	}
	embeds, rows, cols, err := r.encodeChatImage(image)
	if err != nil {
		return nil, nil, err
	}
	if imageEmbeds == nil {
		imageEmbeds = make(map[int][]float32, len(embeds)+rows-1)
	}
	for row := 0; row < rows; row++ {
		for col := 0; col < cols; col++ {
			imageEmbeds[len(tokens)] = embeds[row*cols+col]
			tokens = append(tokens, imgTok)
		}
		if row < rows-1 {
			imageEmbeds[len(tokens)] = r.vision.ImgBreak
			tokens = append(tokens, breakTok)
		}
	}
	return append(tokens, endTok), imageEmbeds, nil
}

// encodeChatImage decodes, preprocesses, and runs one image through the
// vision tower, memoizing by a content hash of the raw image bytes: a
// generation call may render the same messages more than once
// (context_window.go's budget calculations call renderMessages, not this
// function, precisely to avoid that cost, but a caller could still call
// this directly more than once per request) and re-running the whole vision
// tower each time would be wasteful.
func (r *Runner) encodeChatImage(img ImageContent) (embeds [][]float32, mergedRows, mergedCols int, err error) {
	h := fnv.New64a()
	h.Write(img.Bytes)
	key := h.Sum64()
	if entry, ok := r.visionCacheGet(key); ok {
		return entry.embeds, entry.mergedRows, entry.mergedCols, nil
	}
	decoded, err := DecodeImageBytes(img.Bytes)
	if err != nil {
		return nil, 0, 0, err
	}
	vc := r.visionConfig
	// Dynamic Pixtral sizing is token-budgeted, not just longest-edge limited.
	// Matching this grid exactly keeps the number and layout of substituted
	// [IMG]/[IMG_BREAK] embeddings equal to the checkpoint's reference path.
	pre, err := PreprocessImagePixtralDynamic(decoded, vc.PatchSize, vc.SpatialMergeSize, vc.ImageMinTokens, vc.ImageMaxTokens, vc.ImageMean, vc.ImageStd)
	if err != nil {
		return nil, 0, 0, err
	}
	embeds, mergedRows, mergedCols, err = EncodeImagePixtral(vc, *r.vision, pre)
	if err != nil {
		return nil, 0, 0, err
	}
	r.visionCachePut(key, visionImageCacheEntry{embeds: embeds, mergedRows: mergedRows, mergedCols: mergedCols})
	return embeds, mergedRows, mergedCols, nil
}

// visionCacheGet returns a memoized encoding and marks it most recently used.
func (r *Runner) visionCacheGet(key uint64) (visionImageCacheEntry, bool) {
	r.visionCacheMu.Lock()
	defer r.visionCacheMu.Unlock()
	entry, ok := r.visionImageCache[key]
	if !ok {
		return visionImageCacheEntry{}, false
	}
	r.visionCacheTouch(key)
	return entry, true
}

// visionCacheTouch moves key to the most-recently-used end of the order.
// Callers hold visionCacheMu.
func (r *Runner) visionCacheTouch(key uint64) {
	for i, k := range r.visionImageOrder {
		if k != key {
			continue
		}
		r.visionImageOrder = append(append(r.visionImageOrder[:i], r.visionImageOrder[i+1:]...), key)
		return
	}
	r.visionImageOrder = append(r.visionImageOrder, key)
}

// visionCachePut stores an encoding and evicts least-recently-used entries
// until both caps hold. A single entry larger than the float cap is stored
// anyway and simply evicts everything else: refusing to cache it would make
// the pathological case (one very large image, asked about repeatedly) the one
// case that gets no benefit at all.
func (r *Runner) visionCachePut(key uint64, entry visionImageCacheEntry) {
	r.visionCacheMu.Lock()
	defer r.visionCacheMu.Unlock()
	if r.visionImageCache == nil {
		r.visionImageCache = make(map[uint64]visionImageCacheEntry)
	}
	if old, ok := r.visionImageCache[key]; ok {
		r.visionImageFloats -= visionEntryFloats(old)
	}
	r.visionImageCache[key] = entry
	r.visionImageFloats += visionEntryFloats(entry)
	r.visionCacheTouch(key)

	for len(r.visionImageOrder) > 1 &&
		(len(r.visionImageOrder) > visionImageCacheMaxEntries || r.visionImageFloats > visionImageCacheMaxFloats) {
		oldest := r.visionImageOrder[0]
		r.visionImageOrder = r.visionImageOrder[1:]
		if evicted, ok := r.visionImageCache[oldest]; ok {
			r.visionImageFloats -= visionEntryFloats(evicted)
			delete(r.visionImageCache, oldest)
		}
	}
}

func visionEntryFloats(entry visionImageCacheEntry) int {
	if len(entry.embeds) == 0 {
		return 0
	}
	return len(entry.embeds) * len(entry.embeds[0])
}

// visionCacheReset drops every memoized encoding. Used when the Runner is
// closed or its vision weights are replaced, where the entries would otherwise
// outlive the tower that produced them.
func (r *Runner) visionCacheReset() {
	r.visionCacheMu.Lock()
	defer r.visionCacheMu.Unlock()
	r.visionImageCache = nil
	r.visionImageOrder = nil
	r.visionImageFloats = 0
}
