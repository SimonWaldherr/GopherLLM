package engine

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"
	"unicode/utf8"
)

var ErrGenerationCanceled = errors.New("generation canceled")

// repeatPenaltyWindow bounds the prompt and output history considered by the
// sampler's repeat penalty. Keeping the same window from the first sampled
// token avoids a long-prompt allocation and an O(prompt length) first-token
// penalty pass.
const repeatPenaltyWindow = 64

func (r *Runner) Generate(prompt string, options GenerationOptions) (GenerationResult, error) {
	return r.GenerateChat([]ChatMessage{UserMessage(prompt)}, options)
}

func (r *Runner) GenerateChat(messages []ChatMessage, options GenerationOptions) (GenerationResult, error) {
	return r.GenerateChatStreamUntil(messages, options, nil)
}

func (r *Runner) GenerateStream(prompt string, options GenerationOptions, onToken func(string)) (GenerationResult, error) {
	return r.GenerateChatStream([]ChatMessage{UserMessage(prompt)}, options, onToken)
}

// Complete continues plain text with the model's tokenizer and decoder. It
// uses the declared BOS policy and ignores the chat template and system prompt.
func (r *Runner) Complete(prompt string, options GenerationOptions) (GenerationResult, error) {
	return r.CompleteStream(prompt, options, nil)
}

// CompleteStream is Complete with incremental delivery of the continuation.
func (r *Runner) CompleteStream(prompt string, options GenerationOptions, onToken func(string)) (GenerationResult, error) {
	if options.fimSuffix() != nil || len(options.ActiveTools()) > 0 || normalizedContextWindowMode(options.ContextWindowMode) != ContextWindowFull {
		return GenerationResult{}, fmt.Errorf("text completion does not support FIM, tools or chat history reduction")
	}
	options.completion = true
	return r.GenerateChatStream([]ChatMessage{UserMessage(prompt)}, options, onToken)
}

// GenerateFIM completes prefix/suffix as a Codestral fill-in-the-middle
// request instead of a chat turn — see GenerationOptions.FIMSuffix and
// renderCodestralFIM for the exact wire protocol. It fails on any
// non-Codestral-family checkpoint, since a model without dedicated infill
// tokens cannot do this task at all.
func (r *Runner) GenerateFIM(prefix, suffix string, options GenerationOptions) (GenerationResult, error) {
	return r.GenerateFIMStreamUntil(prefix, suffix, options, nil)
}

// GenerateFIMStream is GenerateFIM with incremental token callbacks; see
// GenerateChatStream.
func (r *Runner) GenerateFIMStream(prefix, suffix string, options GenerationOptions, onToken func(string)) (GenerationResult, error) {
	options.FIMSuffix = suffix
	options.fim = true
	return r.GenerateChatStream([]ChatMessage{UserMessage(prefix)}, options, onToken)
}

// GenerateFIMStreamUntil is GenerateFIM with cancelable streaming; see
// GenerateChatStreamUntil.
func (r *Runner) GenerateFIMStreamUntil(prefix, suffix string, options GenerationOptions, onToken func(string) bool) (GenerationResult, error) {
	options.FIMSuffix = suffix
	options.fim = true
	return r.GenerateChatStreamUntil([]ChatMessage{UserMessage(prefix)}, options, onToken)
}

func (r *Runner) GenerateChatStream(messages []ChatMessage, options GenerationOptions, onToken func(string)) (GenerationResult, error) {
	if onToken == nil {
		return r.GenerateChatStreamUntil(messages, options, nil)
	}
	return r.GenerateChatStreamUntil(messages, options, func(text string) bool {
		onToken(text)
		return true
	})
}

// GenerateChatStreamUntil is the generation entry point everything else wraps
// (Generate, GenerateChat, GenerateStream, ... are thin adapters over it):
// render messages through the model's chat template, prefill the prompt
// (batched when the architecture allows), then decode token by token until
// EOS, a stop sequence, max_tokens, or the context limit. onToken receives
// valid-UTF-8 text increments (bytes are buffered across token boundaries
// until they complete a rune, and the tail is held back while it could still
// be a stop-sequence prefix); returning false cancels generation, yielding
// the partial result with ErrGenerationCanceled. A nil onToken discards
// streamed text and lets generation continue. The final result carries
// content with reasoning and tool calls already extracted (classifyOutput)
// and a FinishReason of "stop", "length", or "tool_calls".
func (r *Runner) GenerateChatStreamUntil(messages []ChatMessage, options GenerationOptions, onToken func(string) bool) (GenerationResult, error) {
	return r.generateChatStreamUntil(messages, options, onToken, nil)
}

func (r *Runner) generateChatStreamUntil(messages []ChatMessage, options GenerationOptions, onToken func(string) bool, prepared *preparedChatData) (GenerationResult, error) {
	admissionStart := time.Now()
	release, err := r.acquireInference(options.generationContext())
	if err != nil {
		return GenerationResult{}, err
	}
	defer release()
	queueTime := time.Since(admissionStart)
	// The vision cache is deliberately NOT cleared here. It used to be, on the
	// grounds that a webcam would otherwise grow it without bound -- true of
	// the unbounded map it was then, but it also threw away the encoding of a
	// still image between every turn of a conversation about that image, which
	// is the common case and costs a full tower pass each time. The cache is
	// bounded now (visionCachePut), so live frames evict themselves while a
	// re-sent still stays warm.
	if r.kind == loadedBERT {
		return GenerationResult{}, fmt.Errorf("%s is an embedding model and cannot generate chat completions", r.arch)
	}
	if err := options.Validate(); err != nil {
		return GenerationResult{}, err
	}
	if r.kind == loadedQwen4 && options.PromptLookupTokens > 0 {
		return GenerationResult{}, fmt.Errorf("prompt_lookup_tokens is not supported by Qwen4")
	}
	mtpDraftTokens, err := r.mtpDraftTokenCount(options)
	if err != nil {
		return GenerationResult{}, err
	}
	var qwen4Draft *qwen4DraftState
	qwen4DraftTokens := 0
	if r.kind == loadedQwen4 && mtpDraftTokens > 0 {
		qwen4DraftTokens = mtpDraftTokens
		mtpDraftTokens = 0 // The legacy workspace and verifier use Qwen3.x state.
		// A request that cannot verify a block must not prefill the NextN
		// attention state or fault its weights into memory. NextN1 uses its
		// own serial verifier and remains available.
		if qwen4DraftTokens == 1 || r.qwen4BlockVerificationEnabled() {
			qwen4Draft = new(qwen4DraftState)
		}
	}
	if len(messages) == 0 {
		return GenerationResult{}, fmt.Errorf("no prompt provided")
	}
	totalStart := time.Now()
	// Capture the opt-in snapshot fence before any prompt rendering. Clear or
	// Disable during tokenization must prevent this already-running request
	// from repopulating the cache after its prefill completes.
	var mistralKVPrefixEpoch uint64
	mistralKVPrefixEnabled := false
	if prepared != nil {
		mistralKVPrefixEpoch, mistralKVPrefixEnabled = prepared.mistralKVPrefixEpoch, prepared.mistralKVPrefixEnabled
	} else if r.kind == loadedStandard {
		mistralKVPrefixEpoch, mistralKVPrefixEnabled = r.mistralKVPrefixCacheEpoch()
	}
	var contextWindow *ContextWindowInfo
	var tokens []uint32
	// Do this at the shared generation entry point rather than only in the
	// HTTP handler. Agentic requests append assistant tool calls and tool
	// results between iterations; each subsequent model call must be budgeted
	// against those effective messages and active tools as well.
	if prepared != nil {
		// Only PreparedChat.Wrap can supply this owned, exact-match plan. Keep
		// its fence from before preflight rendering rather than starting a new
		// cache epoch after a concurrent Clear/Disable.
		info := prepared.info
		contextWindow, tokens = &info, prepared.tokens
	} else if normalizedContextWindowMode(options.ContextWindowMode) != ContextWindowFull {
		prepared, info, err := r.prepareChatContext(messages, options, &tokens)
		if err != nil {
			return GenerationResult{}, err
		}
		messages = prepared
		contextWindow = &info
	}
	var imageEmbeds map[int][]float32
	if options.completion {
		tokens = r.tok.Encode(messages[0].Content)
	} else if tokens == nil {
		tokens, imageEmbeds, err = r.renderMessagesForGeneration(messages, options.SystemPrompt, options.ActiveTools(), options.fimSuffix())
		if err != nil {
			return GenerationResult{}, err
		}
	}
	if len(tokens) == 0 {
		return GenerationResult{}, fmt.Errorf("prompt rendered to zero tokens")
	}
	if r.config.MaxSeqLen <= 0 {
		return GenerationResult{}, fmt.Errorf("model has an invalid context length (%d)", r.config.MaxSeqLen)
	}
	// The KV cache is sized to r.config.MaxSeqLen; without this check a prompt
	// at or beyond that length (easily reached once a request injects a large
	// tool listing) would silently overflow it deeper in the forward pass
	// instead of failing here with a clear error.
	if len(tokens) >= r.config.MaxSeqLen {
		return GenerationResult{}, fmt.Errorf("prompt (%d tokens) leaves no room to generate within the model's context length (%d)", len(tokens), r.config.MaxSeqLen)
	}
	ctx := options.generationContext()
	if err := ctx.Err(); err != nil {
		return GenerationResult{}, err
	}
	stopToken := r.isStopToken
	if options.completion {
		stopToken = func(token uint32) bool { return token == r.tok.EOSID || slices.Contains(r.tok.EOGIDs, token) }
	}
	var choices *choiceConstraint
	var choiceBudget int
	if options.OutputChoices != nil {
		options.MaxTokens = options.outputTokenLimit()
		choiceBudget = min(options.MaxTokens, r.config.MaxSeqLen-len(tokens))
		choices, err = newChoiceConstraint(ctx, r.tok, r.config.VocabSize, options.OutputChoices, choiceBudget, stopToken)
		if err != nil {
			return GenerationResult{}, err
		}
	}
	cacheLen := generationCacheLen(r.config.MaxSeqLen, len(tokens), options.MaxTokens)
	cache, buf := r.generationChatWorkspace(cacheLen, mtpDraftTokens > 0)
	if r.kind == loadedQwen4 {
		w := &r.qwen4
		cache.qwen4DeviceDisabled = qwen4Draft != nil || options.MaxTokens <= 1 ||
			!w.residentContextFits(cacheLen) || !w.resident.admitsRequest()
		defer func() {
			// A completed request can leave its history attached until
			// the next prompt. Free it when the auto policy detects pressure.
			if cache.qwen4 != nil && (ctx.Err() != nil || (w.resident != nil && !w.resident.admitsRequest())) {
				cache.qwen4.device.reset()
			}
		}()
	}
	if r.kind == loadedInkling {
		defer releaseInklingDecode(cache)
	}
	defer releaseTransientMetalCache(buf, cache, r.workspaceCache)
	if r.kind == loadedQwen35 && mtpDraftTokens == 0 && options.PromptLookupTokens == 0 {
		// Serial requests need neither a recurrent verification checkpoint nor
		// draft-head KV. Retire the MTP boundary before releasing those rows so
		// a cancellation cannot leave an apparently reusable draft prefix.
		r.prefixCache.qwen35MTP = nil
		cache.Qwen35MTP = nil
		if r.workspaceCache != nil {
			r.workspaceCache.Qwen35MTP = nil
		}
		buf.speculative = speculativeVerifyScratch{}
	}
	buf.ImageEmbeds = imageEmbeds
	defer func() { buf.ImageEmbeds = nil }()
	cacheInfo := PromptCacheInfo{Mode: "disabled", PromptTokens: len(tokens)}
	greedyFastPath := choices == nil && !options.JSONObject && r.canGreedyOutputFastPath(options)
	var constraint *jsonTokenConstraint
	if options.JSONObject {
		constraint = newJSONTokenConstraint(r.tok)
	}
	reusedTokens := 0
	// Prefix-cache matching is purely token-ID based (sharedTokenPrefix): it
	// cannot distinguish two different images that render to the same
	// placeholder-token count, which would silently reuse a stale KV-cache
	// prefix computed for a different image's pixels. Multimodal turns opt
	// out of prefix-cache reuse entirely rather than risk that — image
	// prefill already dominates a multimodal turn's cost far more than
	// prefix-cache reuse would save.
	cacheEligible := len(imageEmbeds) == 0 && qwen4DraftTokens == 0 && r.prefixCacheSupportedWithMTP(cache, mtpDraftTokens > 0)
	// An ineligible Qwen request can still modify the retained recurrent
	// state. Retire its old prefix metadata before it writes into that state.
	if !cacheEligible && (r.kind == loadedQwen35 || r.kind == loadedQwen4) && r.prefixCache.cache == cache {
		r.clearPrefixCache()
	}
	// A multimodal request overwrites the reusable workspace with image-derived
	// KV rows. It cannot reuse a text prefix itself, but must also invalidate a
	// previously retained text prefix so the next text-only request cannot match
	// placeholder token IDs against stale image state.
	if len(imageEmbeds) > 0 {
		r.clearPrefixCache()
	}
	// The ordinary workspace cache covers the immediately preceding complete
	// prompt. An opt-in Mistral cache additionally keeps immutable K/V snapshots
	// of the static system-and-tools prefix, allowing divergent conversations to
	// share that expensive prefill. Derive it from the renderer and verify it
	// against the already-rendered token stream; images always opt out because
	// token IDs alone cannot identify their substituted embeddings.
	var mistralStaticPrefix []uint32
	if cacheEligible && mistralKVPrefixEnabled && !options.completion {
		mistralStaticPrefix = r.mistralStaticPromptPrefix(messages, options.SystemPrompt, options.ActiveTools(), tokens)
	}
	cachedResidentTokens := r.prefixCache.tokens
	cachedPromptTokens := r.prefixCache.promptTokens
	cachedPromptLogits := r.prefixCache.promptLogits
	cachedPromptGreedyToken := r.prefixCache.promptGreedyToken
	cachedPromptGreedyRepeatPenalty := r.prefixCache.promptGreedyRepeatPenalty
	cachedPromptHasGreedyToken := r.prefixCache.promptHasGreedyToken
	if cacheEligible {
		cacheInfo.Mode = "prefix"
		reusedTokens = r.prefixReuseWithMTP(cache, tokens, mtpDraftTokens > 0)
		residentReuse := reusedTokens
		reusedTokens = r.reuseConversation(cache, tokens, reusedTokens)
		if reusedTokens > residentReuse {
			// The immutable snapshot has overwritten the prior workspace. An
			// intervening cancellation must not leave its old token metadata valid.
			r.clearPrefixCache()
		}
		// Prefer the full, most-recent prompt cache when it has a longer match.
		// The static Mistral snapshot is only a proper token prefix, so it cannot
		// supply final-prompt logits and never takes the identical-prompt fast
		// path below.
		if len(mistralStaticPrefix) > reusedTokens {
			if copied, hit := r.mistralKVPrefixCacheReuse(cache, mistralStaticPrefix); hit && copied > reusedTokens {
				reusedTokens = copied
				r.clearPrefixCache()
			}
		}
		cacheInfo.Hit = reusedTokens > 0
		cacheInfo.ReusedTokens = reusedTokens
	}
	seed := options.Seed
	if seed == 0 {
		seed = uint64(time.Now().UnixNano())
	}
	rng := NewRng(seed)
	if err := ctx.Err(); err != nil {
		return GenerationResult{}, err
	}
	// Once this request writes into the shared workspace, prior metadata is no
	// longer safe. The deferred replacement records only resident KV rows.
	if cacheEligible {
		r.clearPrefixCache()
	}
	prefillOffset := reusedTokens
	logits := buf.Logits
	var initialNextToken uint32
	haveInitialNextToken := false
	promptGreedyToken := uint32(0)
	promptGreedyRepeatPenalty := float32(0)
	promptHasGreedyToken := false
	if prefillOffset == len(tokens) {
		if cachedPromptTokens == len(tokens) && len(cachedPromptLogits) > 0 {
			ensureLenNoClear(&logits, len(cachedPromptLogits))
			copy(logits, cachedPromptLogits)
		} else if cachedPromptTokens == len(tokens) && greedyFastPath && cachedPromptHasGreedyToken &&
			cachedPromptGreedyRepeatPenalty == options.Sampler.RepeatPenalty {
			initialNextToken = cachedPromptGreedyToken
			haveInitialNextToken = true
			promptGreedyToken = cachedPromptGreedyToken
			promptGreedyRepeatPenalty = cachedPromptGreedyRepeatPenalty
			promptHasGreedyToken = true
		} else {
			prefillOffset = max(0, len(tokens)-1)
			if r.kind == loadedQwen35 || r.kind == loadedQwen4 {
				// A cached greedy token cannot support changed sampling. Unlike
				// attention-only K/V, DeltaNet cannot rewind by one position.
				prefillOffset = 0
			}
			cacheInfo.Hit = prefillOffset > 0
			cacheInfo.ReusedTokens = prefillOffset
		}
	}
	if r.kind == loadedQwen4 && prefillOffset == len(tokens) {
		// Decode can leave newer positions on the GPU. Rewind it so the
		// next submission starts from the retained CPU prompt state.
		if cache.qwen4DeviceDisabled {
			cache.qwen4.device.reset()
		} else {
			cache.qwen4.device.rewind(false)
		}
	}
	if r.kind == loadedQwen35 && prefillOffset == 0 {
		cache.Qwen35.reset()
		if mtpDraftTokens > 0 {
			cache.Qwen35MTP.reset()
		}
	}
	prefillBegan := time.Now()
	var residentTokens []uint32
	var promptLogits []float32
	if cacheEligible {
		// Only the retired prefix's storage is writable scratch. A temporary
		// noneligible workspace can leave another retained prefix usable.
		residentTokens = cachedResidentTokens[:0]
		promptLogits = cachedPromptLogits[:0]
	}
	recent := recentTokenWindowInto(buf.RecentTokens[:0], tokens)
	prefillComplete := false
	defer func() {
		buf.Logits = logits
		// Clone only after the full prompt prefill succeeded. A canceled or
		// failed prefill may have written a partial set of rows, which must never
		// become a reusable prefix. This deliberately runs after streaming/decode
		// so copying an opt-in snapshot does not add to TTFT.
		if cacheEligible && prefillComplete && len(mistralStaticPrefix) > 0 && mistralKVPrefixEpoch != 0 {
			r.putMistralKVPrefixSnapshot(cache, mistralStaticPrefix, mistralKVPrefixEpoch)
		}
		if !cacheEligible {
			return
		}
		if len(residentTokens) == 0 {
			r.clearPrefixCache()
			return
		}
		if r.kind == loadedQwen4 {
			if !prefillComplete || cache.qwen4 == nil || cache.qwen4.next != len(tokens) {
				return
			}
			// With resident decode, only Metal advanced past the prompt.
			residentTokens = residentTokens[:len(tokens)]
		}
		var qwen35Boundary *Qwen35Cache
		var qwen35MTP []float32
		if r.kind == loadedQwen35 {
			// The live state is already at the exact advertised resident token
			// boundary. genLock and prefix invalidation keep it unchanged until
			// the next request either resumes it or starts a cold sequence.
			// Retaining a clone here would double Qwen3.8-27B's 150 MiB state.
			qwen35Boundary = cache.Qwen35
			if qwen35Boundary == nil {
				r.clearPrefixCache()
				return
			}
			if mtpDraftTokens > 0 {
				qwen35MTP = cache.Qwen35MTP.pendingSnapshot()
				if qwen35MTP == nil {
					r.clearPrefixCache()
					return
				}
			}
		}
		state := prefixCacheState{
			cache:                     cache,
			tokens:                    residentTokens,
			promptTokens:              len(tokens),
			promptLogits:              promptLogits,
			promptGreedyToken:         promptGreedyToken,
			promptGreedyRepeatPenalty: promptGreedyRepeatPenalty,
			promptHasGreedyToken:      promptHasGreedyToken,
			qwen35:                    qwen35Boundary,
			qwen35MTP:                 qwen35MTP,
		}
		r.prefixCache = state
	}()
	if prefillOffset < len(tokens) {
		// The MTP head consumes every target hidden state in chronological
		// order, after the target's independent projections have been batched.
		qwenBatch := r.canBatchQwen35Metal(cache) || r.canBatchQwen35() && (mtpDraftTokens == 0 || r.canVerifyQwen35())
		// Sparse MTP keeps its established chronological target/head path.
		if mtpDraftTokens > 0 && r.config.Arch == "qwen35moe" {
			qwenBatch = false
		}
		if qwenBatch || r.canBatchPrefill() || r.canBatchNativeGemma4() || r.kind == loadedInkling || r.kind == loadedNemoChonk {
			// Greedy output needs only the final normalized hidden state. Asking
			// the batch graph to omit its vocabulary projection lets
			// greedyOutputToken retain a direct Metal Q6_K reduction on-device;
			// unsupported heads still materialize logits immediately afterwards.
			if greedyFastPath {
				logits = logits[:0]
			}
			var batchLogits *[]float32
			if !greedyFastPath || r.kind == loadedInkling {
				batchLogits = &logits
			}
			var prefillErr error
			if qwenBatch {
				if mtpDraftTokens > 0 {
					prefillErr = r.prefillQwen35MTPAt(ctx, cache, buf, tokens[prefillOffset:], prefillOffset, batchLogits)
				} else {
					prefillErr = r.prefillQwen35At(ctx, cache, buf, tokens[prefillOffset:], prefillOffset, batchLogits)
				}
			} else if r.kind == loadedNemoChonk {
				prefillErr = r.prefillNemo(ctx, cache, buf, tokens[prefillOffset:], prefillOffset, batchLogits)
			} else if r.kind == loadedInkling {
				prefillErr = r.prefillInklingAt(ctx, cache, buf, tokens[prefillOffset:], prefillOffset, batchLogits)
			} else {
				prefillErr = r.prefillBatchedAt(ctx, cache, buf, tokens[prefillOffset:], prefillOffset, batchLogits)
			}
			if prefillErr != nil {
				return GenerationResult{}, prefillErr
			}
		} else if r.kind == loadedQwen4 && (qwen4Draft == nil || qwen4DraftTokens > 1) {
			var output *[]float32
			if !greedyFastPath {
				output = &logits
			}
			var prefillErr error
			if qwen4Draft != nil {
				prefillErr = r.prefillQwen4Draft(ctx, cache, buf, qwen4Draft, tokens, output)
			} else {
				var resident bool
				initialNextToken, resident, prefillErr = r.tryQwen4ResidentPrefill(ctx, cache, buf, tokens, recent,
					options.Sampler.RepeatPenalty, output)
				if resident && greedyFastPath {
					haveInitialNextToken = true
				}
				if !resident && prefillErr == nil {
					prefillErr = r.prefillQwen4(ctx, cache, buf, tokens, output)
				}
			}
			if prefillErr != nil {
				return GenerationResult{}, prefillErr
			}
		} else {
			for pos := prefillOffset; pos < len(tokens); pos++ {
				if err := ctx.Err(); err != nil {
					return GenerationResult{}, err
				}
				r.prefetchQwen4Prompt(cache, tokens, pos)
				if qwen4Draft != nil {
					qwen4Draft.step(r, tokens[pos], pos)
				}
				if pos == len(tokens)-1 && !greedyFastPath {
					r.forwardTokenInto(cache, buf, tokens[pos], pos, &logits)
				} else {
					r.forwardPrefillToken(cache, buf, tokens[pos], pos)
				}
				if qwen4Draft != nil {
					copy(qwen4Draft.pending, buf.qwen4.residual)
				}
				if mtpDraftTokens > 0 {
					qwen35MTPProcess(r.config, r.qwen35.MTP, cache.Qwen35MTP, tokens[pos], buf.XN, pos)
				}
			}
		}
		if greedyFastPath && r.kind != loadedInkling && !haveInitialNextToken {
			if next, ok := r.greedyOutputToken(buf, recent, options.Sampler.RepeatPenalty, &logits); ok {
				initialNextToken = next
				haveInitialNextToken = true
				promptGreedyToken = next
				promptGreedyRepeatPenalty = options.Sampler.RepeatPenalty
				promptHasGreedyToken = true
			}
		}
	}
	if r.kind == loadedQwen4 && options.MaxTokens > 1 && ctx.Err() == nil && (!haveInitialNextToken || !stopToken(initialNextToken)) {
		r.prepareQwen4GPUDecode(cache)
	}
	if cacheEligible && (r.kind != loadedQwen4 || !promptHasGreedyToken) {
		ensureLenNoClear(&promptLogits, len(logits))
		copy(promptLogits, logits)
	}
	residentTokens = append(residentTokens, tokens...)
	prefillComplete = true
	prefillTime := time.Since(prefillBegan)
	decodeStart := time.Now()
	var ttft time.Duration
	output := strings.Builder{}
	maxStopLen := 0
	for _, stop := range options.StopSequences {
		maxStopLen = max(maxStopLen, len(stop))
	}
	streamBuf := buf.StreamBytes[:0]
	flushStream := func(final bool) bool {
		if len(streamBuf) == 0 {
			return true
		}
		n := validUTF8PrefixLen(streamBuf)
		if n == 0 {
			if final {
				streamBuf = streamBuf[:0]
			}
			return true
		}
		if !final && maxStopLen > 1 {
			hold := maxStopLen - 1
			if n <= hold {
				return true
			}
			n -= hold
			// A byte-counted stop prefix can start inside a rune.
			for n > 0 && !utf8.RuneStart(streamBuf[n]) {
				n--
			}
			if n == 0 {
				return true
			}
		}
		text := string(streamBuf[:n])
		if !onToken(text) {
			return false
		}
		copy(streamBuf, streamBuf[n:])
		streamBuf = streamBuf[:len(streamBuf)-n]
		if final && !utf8.Valid(streamBuf) {
			streamBuf = streamBuf[:0]
		}
		return true
	}
	generated := buf.GeneratedTokens[:0]
	defer func() {
		buf.GeneratedTokens = generated[:0]
		buf.RecentTokens = recent[:0]
		buf.StreamBytes = streamBuf[:0]
	}()
	pos := len(tokens)
	finishReason := "length"
	haveNextToken := haveInitialNextToken
	nextToken := initialNextToken
	mtpWindow := newSpeculativeWindow(min(mtpDraftTokens, speculativeMaxPositions-1))
	qwen4Window := newSpeculativeWindow(qwen4DraftTokens)
	lookupWindow := newSpeculativeWindow(options.PromptLookupTokens)
	var serialPerToken time.Duration
	var speculation *SpeculationStats
	if mtpDraftTokens > 0 || qwen4DraftTokens > 0 || options.PromptLookupTokens > 0 {
		speculation = new(SpeculationStats)
	}
	// This runs before the resident-prefix defer: an interrupted speculative
	// block must not leave future recurrent state attached to older metadata.
	defer func() { r.abortSpeculativeBlock(cache, buf) }()
	if qwen4Draft != nil {
		defer func() {
			if qwen4Draft != nil {
				qwen4Draft.abortBlock(cache, buf)
			}
		}()
	}
	buildResult := func() GenerationResult {
		stats := GenerationStats{QueueTime: queueTime, PromptTokens: len(tokens), GeneratedTokens: len(generated), TTFT: ttft, PrefillTime: prefillTime, DecodeTime: time.Since(decodeStart), TotalTime: time.Since(totalStart), Speculation: speculation}
		var content, reasoning string
		var calls []ToolCall
		switch {
		case options.completion || options.fimSuffix() != nil:
			// Preserve literal markers and whitespace in text continuations.
			content = strings.ToValidUTF8(output.String(), "")
		case options.JSONObject || choices != nil:
			content = output.String()
		default:
			content, reasoning, calls = r.classifyOutput(output.String(), options.ActiveTools(), rng)
		}
		if len(calls) > 0 {
			used := map[string]bool{}
			for _, message := range messages {
				for _, call := range message.ToolCalls {
					used[call.ID] = true
				}
			}
			for i := range calls {
				for index := 0; used[calls[i].ID]; index++ {
					if r.chatTemplateKind() == "kimi-chat" {
						calls[i].ID = kimiToolCallID(calls[i].Function.Name, index)
					} else {
						calls[i].ID = newToolCallID(rng)
					}
				}
				used[calls[i].ID] = true
			}
		}
		reason := finishReason
		if len(calls) > 0 && finishReason != "length" {
			reason = "tool_calls"
		}
		return GenerationResult{Text: content, ReasoningText: reasoning, ToolCalls: calls, FinishReason: reason, Stats: stats, ContextWindow: contextWindow, PromptCache: &cacheInfo}
	}
	// emitToken owns every user-visible side effect of accepting a token. MTP
	// verification can accept several candidates in one outer decode pass, so
	// keeping this logic in one closure preserves stop-string, UTF-8 streaming,
	// cancellation, repetition-window, and accounting semantics exactly.
	emitToken := func(token uint32) (keepDecoding, canceled bool) {
		if stopToken(token) {
			finishReason = "stop"
			return false, false
		}
		if ttft == 0 {
			ttft = time.Since(totalStart)
		}
		text := r.tok.DecodeToken(token)
		output.WriteString(text)
		if maxStopLen > 0 {
			current := output.String()
			windowStart := max(0, len(current)-maxStopLen-len(text))
			window := current[windowStart:]
			for _, stop := range options.StopSequences {
				if idx := strings.Index(window, stop); idx >= 0 {
					end := windowStart + idx
					if onToken != nil {
						// Flush the part before the stop, including any held
						// bytes and any visible prefix of the current token.
						sent := len(current) - len(text) - len(streamBuf)
						streamBuf = append(streamBuf[:0], current[min(sent, end):end]...)
					}
					output.Reset()
					output.WriteString(current[:end])
					finishReason = "stop"
					return false, false
				}
			}
		}
		generated = append(generated, token)
		if onToken != nil && choices == nil && text != "" {
			// Most tokens are complete UTF-8. Only buffer split runes or
			// text that might be part of a multi-byte stop sequence.
			if maxStopLen <= 1 && len(streamBuf) == 0 && utf8.ValidString(text) {
				if !onToken(text) {
					return false, true
				}
			} else {
				streamBuf = append(streamBuf, text...)
				if !flushStream(false) {
					return false, true
				}
			}
		}
		recent = append(recent, token)
		if len(recent) > repeatPenaltyWindow {
			copy(recent, recent[len(recent)-repeatPenaltyWindow:])
			recent = recent[:repeatPenaltyWindow]
		}
		return true, false
	}
	// verifyToken advances the target by an already-emitted token and returns
	// its deterministic next choice. Its MTP catch-up happens only after the
	// target body has produced the real hidden state, which overwrites any
	// speculative MTP row at this position with the authoritative pair.
	verifyToken := func(token uint32, mtpPrepared bool) uint32 {
		began := time.Now()
		defer func() {
			elapsed := time.Since(began)
			if serialPerToken == 0 {
				serialPerToken = elapsed
			} else {
				serialPerToken = (3*serialPerToken + elapsed) / 4
			}
		}()
		var targetNext uint32
		if greedyFastPath {
			var ok bool
			targetNext, ok = r.forwardGreedyToken(cache, buf, token, pos, recent, options.Sampler.RepeatPenalty, &logits)
			if !ok {
				targetNext = SampleWithScratch(logits, options.Sampler, rng, recent, &buf.SamplerCandidates)
			}
		} else {
			r.forwardTokenInto(cache, buf, token, pos, &logits)
			targetNext = SampleWithScratch(logits, options.Sampler, rng, recent, &buf.SamplerCandidates)
		}
		if mtpDraftTokens > 0 {
			if mtpPrepared {
				// The seed MTP row was just computed from this exact token and
				// the same pending target hidden state. Reuse its KV rather than
				// evaluating the full draft block a second time; only the real
				// target boundary needs updating after verification.
				copy(cache.Qwen35MTP.PendingHidden, buf.XN[:r.config.Dim])
			} else {
				qwen35MTPProcess(r.config, r.qwen35.MTP, cache.Qwen35MTP, token, buf.XN, pos)
			}
		}
		if cacheEligible {
			residentTokens = append(residentTokens, token)
		}
		pos++
		return targetNext
	}
decode:
	for range options.MaxTokens {
		if err := ctx.Err(); err != nil {
			return buildResult(), err
		}
		if constraint != nil {
			if err := constraint.mask(ctx, logits, stopToken); err != nil {
				return buildResult(), err
			}
		}
		if choices != nil {
			if err := choices.mask(logits); err != nil {
				return buildResult(), err
			}
		}
		token := nextToken
		if haveNextToken {
			haveNextToken = false
		} else {
			token = SampleWithScratch(logits, options.Sampler, rng, recent, &buf.SamplerCandidates)
		}
		if constraint != nil {
			if err := constraint.accept(token); err != nil {
				return buildResult(), err
			}
		}
		if choices != nil && (int(token) >= len(choices.allowed) || !choices.allowed[token]) {
			return buildResult(), ErrNoValidChoiceToken
		}
		keepDecoding, canceled := emitToken(token)
		if canceled {
			return buildResult(), ErrGenerationCanceled
		}
		if !keepDecoding {
			break
		}
		if constraint != nil && constraint.state.Complete() {
			finishReason = "stop"
			break
		}
		if choices != nil && choices.prepare(output.String(), choiceBudget-len(generated)) {
			finishReason = "stop"
			break
		}
		if len(generated) >= options.MaxTokens || pos >= cacheLen {
			break
		}
		if qwen4Draft != nil {
			if qwen4DraftTokens > 1 {
				if !r.canVerifyQwen4Block(cache, buf, qwen4Draft) {
					// An experimental block must not replace a rejected memory
					// admission with a full serial draft pass at every position.
					// This request stays target-only; explicit NextN1 is unchanged.
					qwen4Draft.block = qwen4DraftBlock{}
					qwen4Draft = nil
					nextToken, haveNextToken = verifyToken(token, false), true
					continue
				}
				if serialPerToken == 0 {
					// Calibrate target-only decode once before comparing block
					// costs. Draft catch-up remains outside this serial timing.
					began := time.Now()
					qwen4Draft.step(r, token, pos)
					speculation.ReconcileTime += time.Since(began)
					nextToken, haveNextToken = verifyToken(token, false), true
					copy(qwen4Draft.pending, buf.qwen4.residual)
					continue
				}
				requested := qwen4Window.limit(cacheLen-pos-1, options.MaxTokens-len(generated)-1)
				if requested > 0 {
					draftBegan := time.Now()
					drafts, draftErr := qwen4Draft.propose(ctx, r, token, pos, requested, recent, options.Sampler.RepeatPenalty)
					if draftErr != nil {
						return buildResult(), draftErr
					}
					draftTime := time.Since(draftBegan)
					verifyBegan := time.Now()
					if err := qwen4Draft.prepareBlock(ctx, r, cache, buf, token, pos, drafts, recent, options.Sampler.RepeatPenalty); err != nil {
						return buildResult(), err
					}
					verifyTime := time.Since(verifyBegan)
					block := &qwen4Draft.block
					speculation.Blocks++
					speculation.DraftedTokens += len(drafts)
					speculation.DraftTime += draftTime
					speculation.VerificationTime += verifyTime
					keep, accepted, stop := block.count, 0, false
					next := block.predictions[len(drafts)]
					for i, candidate := range drafts {
						if err := ctx.Err(); err != nil {
							began := time.Now()
							qwen4Draft.abortBlock(cache, buf)
							speculation.DiscardedInputs += block.count
							speculation.ReconcileTime += time.Since(began)
							return buildResult(), err
						}
						if block.predictions[i] != candidate {
							keep, next = i+1, block.predictions[i]
							break
						}
						before := len(generated)
						keepDecoding, canceled = emitToken(candidate)
						accepted += len(generated) - before
						speculation.AcceptedTokens += len(generated) - before
						if canceled {
							began := time.Now()
							qwen4Draft.abortBlock(cache, buf)
							speculation.DiscardedInputs += block.count
							speculation.ReconcileTime += time.Since(began)
							return buildResult(), ErrGenerationCanceled
						}
						if !keepDecoding || len(generated) >= options.MaxTokens || pos+i+1 >= cacheLen {
							keep, stop = i+1, true
							break
						}
					}
					began := time.Now()
					if err := qwen4Draft.finishBlock(ctx, r, cache, buf, keep); err != nil {
						speculation.DiscardedInputs += block.count
						speculation.ReconcileTime += time.Since(began)
						return buildResult(), err
					}
					reconcileTime := time.Since(began)
					speculation.DiscardedInputs += block.count - keep
					speculation.ReconcileTime += reconcileTime
					if cacheEligible {
						residentTokens = append(residentTokens, block.inputs[:keep]...)
					}
					pos += keep
					nextToken, haveNextToken = next, true
					qwen4Window.observe(speculativeWindowSample{Requested: requested, Drafted: len(drafts), Accepted: accepted, Emitted: 1 + accepted,
						Draft: draftTime, Verify: verifyTime, Rollback: reconcileTime, SerialPerToken: serialPerToken})
					if stop {
						break decode
					}
					continue
				}
				// Target-only steps still keep the independent NextN cache at the
				// authoritative boundary, ready for the next bounded probe.
				began := time.Now()
				qwen4Draft.step(r, token, pos)
				speculation.ReconcileTime += time.Since(began)
				nextToken = verifyToken(token, false)
				copy(qwen4Draft.pending, buf.qwen4.residual)
				haveNextToken = true
				continue
			}
			began := time.Now()
			qwen4Draft.step(r, token, pos)
			candidate := qwen4Draft.predict(r, recent, options.Sampler.RepeatPenalty)
			speculation.DraftTime += time.Since(began)
			speculation.Blocks++
			speculation.DraftedTokens++
			began = time.Now()
			nextToken = verifyToken(token, false)
			speculation.VerificationTime += time.Since(began)
			copy(qwen4Draft.pending, buf.qwen4.residual)
			if candidate == nextToken {
				speculation.AcceptedTokens++
			}
			haveNextToken = true
			continue
		}
		serialMTPDraftLimit := mtpDraftTokens
		if (mtpDraftTokens > 0 || options.PromptLookupTokens > 0) && r.canVerifyBlock(cache) {
			// Inputs include the seed and every proposed token, so the last
			// row supplies a bonus prediction after an entirely accepted draft.
			// Eight target rows therefore leave room for at most seven drafts.
			available := cacheLen - pos - 1
			// Leave one output slot for the bonus prediction. Otherwise the
			// final input row would be computed and immediately discarded at
			// max_tokens (including an unnecessary Qwen restore/replay).
			remaining := options.MaxTokens - len(generated) - 1
			var drafts []uint32
			requested := 0
			window := &lookupWindow
			seedPrepared := false
			draftBegan := time.Now()
			if options.PromptLookupTokens > 0 {
				limit := lookupWindow.limit(available, remaining)
				requested = limit
				drafts = promptLookupDraft(tokens, generated, limit, buf.speculative.lookup[:0])
				buf.speculative.lookup = drafts
			}
			if len(drafts) == 0 && mtpDraftTokens > 0 {
				window = &mtpWindow
				limit := mtpWindow.limit(available, remaining)
				requested = limit
				// A suspended adaptive window must not re-enter the legacy
				// drafter below. Serial target work still catches up the MTP
				// cache so the next probe starts at an authoritative boundary.
				serialMTPDraftLimit = limit
				drafts = qwen35MTPDraftGreedy(r.config, r.qwen35.MTP, cache.Qwen35MTP, token, pos, limit, recent, options.Sampler.RepeatPenalty)
				seedPrepared = len(drafts) > 0
			}
			draftDuration := time.Since(draftBegan)
			if len(drafts) > 0 {
				inputs := buf.speculative.inputs[:len(drafts)+1]
				inputs[0] = token
				copy(inputs[1:], drafts)
				verifyBegan := time.Now()
				handled, verifyErr := r.prepareSpeculativeBlock(ctx, cache, buf, inputs, pos, recent, options.Sampler.RepeatPenalty)
				if verifyErr != nil {
					return buildResult(), verifyErr
				}
				if handled {
					verifyDuration := time.Since(verifyBegan)
					s := &buf.speculative
					speculation.Blocks++
					speculation.DraftedTokens += len(drafts)
					speculation.DraftTime += draftDuration
					speculation.VerificationTime += verifyDuration
					keep, accepted := s.count, 0
					stop := false
					next := s.predictions[len(drafts)]
					for i, candidate := range drafts {
						if err := ctx.Err(); err != nil {
							abortBegan := time.Now()
							r.abortSpeculativeBlock(cache, buf)
							speculation.DiscardedInputs += s.count
							speculation.ReconcileTime += time.Since(abortBegan)
							return buildResult(), err
						}
						if s.predictions[i] != candidate {
							keep, next = i+1, s.predictions[i]
							break
						}
						before := len(generated)
						keepDecoding, canceled = emitToken(candidate)
						accepted += len(generated) - before
						speculation.AcceptedTokens += len(generated) - before
						if canceled {
							abortBegan := time.Now()
							r.abortSpeculativeBlock(cache, buf)
							speculation.DiscardedInputs += s.count
							speculation.ReconcileTime += time.Since(abortBegan)
							return buildResult(), ErrGenerationCanceled
						}
						if !keepDecoding || len(generated) >= options.MaxTokens || pos+i+1 >= cacheLen {
							keep, stop = i+1, true
							break
						}
					}
					commitBegan := time.Now()
					if err := r.finishSpeculativeBlock(ctx, cache, buf, keep, mtpDraftTokens > 0, seedPrepared); err != nil {
						speculation.DiscardedInputs += s.count
						speculation.ReconcileTime += time.Since(commitBegan)
						return buildResult(), err
					}
					commitDuration := time.Since(commitBegan)
					speculation.DiscardedInputs += s.count - keep
					speculation.ReconcileTime += commitDuration
					if cacheEligible {
						residentTokens = append(residentTokens, s.inputs[:keep]...)
					}
					pos += keep
					nextToken, haveNextToken = next, true
					window.observe(speculativeWindowSample{Requested: requested, Drafted: len(drafts), Accepted: accepted, Emitted: 1 + accepted, Draft: draftDuration, Verify: verifyDuration, Rollback: commitDuration, SerialPerToken: serialPerToken})
					if stop {
						break decode
					}
					continue
				}
			}
		}
		if mtpDraftTokens == 0 {
			if r.kind == loadedInkling {
				var err error
				if greedyFastPath {
					nextToken, haveNextToken, _, err = r.forwardInklingGreedyContext(ctx, cache, buf, token, pos, recent, options.Sampler.RepeatPenalty, &logits)
				} else {
					_, err = r.forwardInklingTokenContext(ctx, cache, buf, token, pos, &logits)
				}
				if err != nil {
					return buildResult(), err
				}
				pos++
				continue
			}
			var serialBegan time.Time
			if options.PromptLookupTokens > 0 {
				serialBegan = time.Now()
			}
			if greedyFastPath {
				var ok bool
				nextToken, ok = r.forwardGreedyToken(cache, buf, token, pos, recent, options.Sampler.RepeatPenalty, &logits)
				haveNextToken = ok
				if cacheEligible {
					residentTokens = append(residentTokens, token)
				}
			} else {
				r.forwardTokenInto(cache, buf, token, pos, &logits)
				if cacheEligible {
					residentTokens = append(residentTokens, token)
				}
			}
			pos++
			if !serialBegan.IsZero() {
				elapsed := time.Since(serialBegan)
				if serialPerToken == 0 {
					serialPerToken = elapsed
				} else {
					serialPerToken = (3*serialPerToken + elapsed) / 4
				}
			}
			continue
		}

		// Unsupported block backends retain serial MTP verification. Each
		// accepted target hidden state synchronizes the draft cache before
		// its prediction can become visible to the caller.
		// Never score draft positions that cannot be emitted in this request.
		// Besides avoiding wasted MTP work near max_tokens, this keeps a
		// one-token completion to exactly one draft-head evaluation.
		draftLimit := min(serialMTPDraftLimit, min(cacheLen-pos, options.MaxTokens-len(generated)))
		drafts := qwen35MTPDraftGreedy(r.config, r.qwen35.MTP, cache.Qwen35MTP, token, pos,
			draftLimit, recent, options.Sampler.RepeatPenalty)
		currentToken := token
		seedPrepared := len(drafts) > 0
		for {
			if err := ctx.Err(); err != nil {
				return buildResult(), err
			}
			targetNext := verifyToken(currentToken, seedPrepared)
			seedPrepared = false
			if len(drafts) == 0 {
				nextToken, haveNextToken = targetNext, true
				break
			}
			candidate := drafts[0]
			drafts = drafts[1:]
			if targetNext != candidate {
				nextToken, haveNextToken = targetNext, true
				break
			}
			keepDecoding, canceled = emitToken(candidate)
			if canceled {
				return buildResult(), ErrGenerationCanceled
			}
			if !keepDecoding || len(generated) >= options.MaxTokens || pos >= cacheLen {
				break decode
			}
			currentToken = candidate
		}
	}
	if choices != nil {
		// A partial label can itself be another valid answer. Publish only
		// the selected label, once the model has committed to it.
		if !choices.complete {
			return buildResult(), ErrStructuredOutputIncomplete
		}
		if onToken != nil && !onToken(output.String()) {
			return buildResult(), ErrGenerationCanceled
		}
	}
	if onToken != nil && !flushStream(true) {
		return buildResult(), ErrGenerationCanceled
	}
	if constraint != nil && (!constraint.state.Complete() || !json.Valid([]byte(output.String())) || !utf8.ValidString(output.String())) {
		return buildResult(), ErrStructuredOutputIncomplete
	}
	return buildResult(), nil
}

// generationCacheLen returns the cache length for a prompt with a positive
// model context. It performs the context cap before adding MaxTokens so an
// untrusted large max_tokens value cannot overflow an int and turn into a
// negative cache allocation.
func generationCacheLen(maxSeqLen, promptTokens, maxTokens int) int {
	remaining := maxSeqLen - promptTokens
	if maxTokens >= remaining-1 {
		return maxSeqLen
	}
	return promptTokens + maxTokens + 1
}

func recentTokenWindowInto(dst, tokens []uint32) []uint32 {
	start := max(0, len(tokens)-repeatPenaltyWindow)
	return append(dst[:0], tokens[start:]...)
}

func validUTF8PrefixLen(b []byte) int {
	if utf8.Valid(b) {
		return len(b)
	}
	for n := len(b) - 1; n >= 0 && len(b)-n <= utf8.UTFMax; n-- {
		if utf8.Valid(b[:n]) {
			return n
		}
	}
	return 0
}
