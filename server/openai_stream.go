package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
)

type reasoningStreamSplitter interface {
	Push(string, func(reasoning bool, text string) bool) bool
	Flush(func(reasoning bool, text string) bool) bool
}

// streamOpenAIChat streams a chat completion via SSE. Content deltas flow
// incrementally exactly as before whenever no tool call could possibly be in
// play; once skills or caller tools are active, gopherllm.RunAgenticChat buffers the
// winning turn and calls onToken once with the final, already-classified
// content, so raw tool-call syntax never leaks into a content delta (see
// gopherllm.RunAgenticChat's doc comment). Either way, the connection ends with one
// terminal chunk carrying finish_reason, usage, and tool_calls. <think>
// reasoning is separated into reasoning_content deltas as soon as its tokens
// arrive; the final gopherllm.GenerationResult remains authoritative for tool calls and
// for the buffered agentic path.
func streamOpenAIChat(w http.ResponseWriter, req *http.Request, logw io.Writer, requestID string, r *gopherllm.Runner, model string, messages []gopherllm.ChatMessage, options gopherllm.GenerationOptions, skills []gopherllm.Skill, tools []gopherllm.AgenticTool, includeUsage bool, generate gopherllm.ChatGenerator) {
	arch := r.Architecture()
	var bufferedNative bool
	if arch == "inkling2_loop" || arch == "ergo" || arch == "qwen4exp" {
		_, bufferedNative = gopherllm.AgenticOptionsForTools(options, skills, tools)
	}
	streamChatWithGenerator(w, req, logw, requestID, arch, model, r.UsesMistralThinkProtocol(), bufferedNative, options, includeUsage, func(onToken func(string) bool, observe func(gopherllm.AgentEvent)) (gopherllm.GenerationResult, error) {
		return gopherllm.RunAgenticChatWithGenerator(generate, messages, options, skills, tools, onToken, observe)
	})
}

type chatGenerator func(func(string) bool, func(gopherllm.AgentEvent)) (gopherllm.GenerationResult, error)

func streamChatWithGenerator(w http.ResponseWriter, req *http.Request, logw io.Writer, requestID, arch, model string, mistralThink, bufferedNative bool, options gopherllm.GenerationOptions, includeUsage bool, generate chatGenerator) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming unsupported", http.StatusInternalServerError)
		return
	}
	w.Header().Set("content-type", "text/event-stream; charset=utf-8")
	w.Header().Set("cache-control", "no-cache")
	w.Header().Set("connection", "keep-alive")
	w.Header().Set("x-accel-buffering", "no")

	id := newCompletionID("chatcmpl")
	created := time.Now().Unix()
	if err := writeOpenAIStreamChunk(w, flusher, id, model, created, map[string]any{"role": "assistant"}, nil); err != nil {
		return
	}

	var streamErr error
	// Soofi Isar and the hybrid Qwen chat templates open <think> in the
	// prompt, so their first generated characters are reasoning and the first
	// marker received is the closing tag. Other models emit the opening marker
	// themselves.
	var thinkSplitter reasoningStreamSplitter
	switch {
	case bufferedNative:
		// The agent loop hands off the already-classified answer text.
	case arch == "inkling2_loop":
		thinkSplitter = &gopherllm.InklingStreamSplitter{}
	case arch == "ergo":
		if !options.JSONObject {
			thinkSplitter = &gopherllm.ErgoStreamSplitter{}
		}
	case mistralThink:
		// Magistral/Ministral-Reasoning use the native [THINK] protocol
		// recorded in their GGUF chat template, rather than the <think>
		// protocol below. Keyed on the resolved template kind, not the raw
		// architecture string, since a GGUF may declare "mistral", "mixtral",
		// or "ministral" just as validly as "mistral3" for a model that still
		// emits this native protocol.
		splitter := gopherllm.NewMistralThinkStreamSplitter()
		thinkSplitter = &splitter
	default:
		startsInReasoning := arch == "nemotron_h_moe" || arch == "qwen35" || arch == "qwen35moe" ||
			arch == "qwen4exp" && !options.JSONObject
		splitter := gopherllm.NewThinkStreamSplitter(startsInReasoning)
		thinkSplitter = &splitter
	}
	streamedReasoning := false
	emit := func(reasoning bool, text string) bool {
		if text == "" {
			return true
		}
		field := "content"
		if reasoning {
			field = "reasoning_content"
			streamedReasoning = true
		}
		if err := writeOpenAIStreamChunk(w, flusher, id, model, created, map[string]any{field: text}, nil); err != nil {
			streamErr = err
			return false
		}
		return true
	}
	// Tool activity is streamed as it happens, in its own chunk field, so the
	// browser can show a live timeline instead of an unexplained pause. It
	// rides alongside the content deltas rather than replacing them.
	observe := func(event gopherllm.AgentEvent) {
		if streamErr != nil || req.Context().Err() != nil {
			return
		}
		if err := writeOpenAIStreamChunk(w, flusher, id, model, created,
			map[string]any{}, map[string]any{"gopherllm_agent": event}); err != nil {
			streamErr = err
		}
	}
	result, err := generate(func(text string) bool {
		if ctxErr := req.Context().Err(); ctxErr != nil {
			streamErr = ctxErr
			return false
		}
		if thinkSplitter == nil {
			return emit(false, text)
		}
		return thinkSplitter.Push(text, emit)
	}, observe)
	if err == nil {
		err = validateChatResult(result, options)
	}
	if streamErr != nil {
		logInferenceResult(logw, requestID, "/v1/chat/completions", model, true, result, streamErr)
		return
	}
	if err != nil {
		logInferenceResult(logw, requestID, "/v1/chat/completions", model, true, result, err)
		if errors.Is(err, gopherllm.ErrGenerationCanceled) {
			return
		}
		_ = writeSSE(w, flusher, "", map[string]any{"error": apiError{err.Error(), "server_error", nil, "generation_failed"}})
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
		flusher.Flush()
		return
	}
	if thinkSplitter != nil && !thinkSplitter.Flush(emit) {
		logInferenceResult(logw, requestID, "/v1/chat/completions", model, true, result, streamErr)
		return
	}
	logInferenceResult(logw, requestID, "/v1/chat/completions", model, true, result, nil)
	finalDelta := map[string]any{}
	if result.ReasoningText != "" && !streamedReasoning {
		finalDelta["reasoning_content"] = result.ReasoningText
	}
	if len(result.ToolCalls) > 0 {
		calls := make([]any, len(result.ToolCalls))
		for i, c := range result.ToolCalls {
			calls[i] = map[string]any{"index": i, "id": c.ID, "type": c.Type, "function": c.Function}
		}
		finalDelta["tool_calls"] = calls
	}
	// Headers are already committed once an SSE stream begins. Put the final
	// loop iteration's context accounting in the terminal choice instead, so a
	// skill/tool loop cannot leave the UI reporting the initial prompt as if it
	// were the final one.
	if writeOpenAIStreamChunk(w, flusher, id, model, created, finalDelta, chatStreamFinalExtra(result)) != nil {
		return
	}
	if includeUsage {
		if writeOpenAIUsageChunk(w, flusher, id, model, created, usage(result)) != nil {
			return
		}
	}
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	flusher.Flush()
}

func chatStreamFinalExtra(result gopherllm.GenerationResult) map[string]any {
	extra := map[string]any{"finish_reason": finishReasonOrDefault(result.FinishReason)}
	if result.ContextWindow != nil {
		extra["gopherllm_context"] = result.ContextWindow
	}
	if result.PromptCache != nil {
		extra["gopherllm_cache"] = result.PromptCache
	}
	return extra
}

// systemFingerprint is a static stand-in for OpenAI's build-identifying
// system_fingerprint field: GopherLLM has no server-side config permutations
// that would make it vary per request, but clients (agent frameworks,
// caching layers) expect the field to be present.
const systemFingerprint = "fp_gopherllm"

func writeOpenAIStreamChunk(w http.ResponseWriter, flusher http.Flusher, id, model string, created int64, delta map[string]any, extra map[string]any) error {
	choice := map[string]any{"index": 0, "delta": delta, "finish_reason": nil}
	for k, v := range extra {
		choice[k] = v
	}
	return writeSSE(w, flusher, "", map[string]any{
		"id":                 id,
		"object":             "chat.completion.chunk",
		"created":            created,
		"model":              model,
		"system_fingerprint": systemFingerprint,
		"choices":            []any{choice},
	})
}

// OpenAI emits requested streaming usage as a final, top-level usage object
// with no choices. Keeping it separate from the terminal finish-reason chunk
// lets compatible SDKs account for cached input tokens without understanding
// GopherLLM's choice-level extensions.
func writeOpenAIUsageChunk(w http.ResponseWriter, flusher http.Flusher, id, model string, created int64, usage map[string]any) error {
	return writeSSE(w, flusher, "", map[string]any{
		"id":                 id,
		"object":             "chat.completion.chunk",
		"created":            created,
		"model":              model,
		"system_fingerprint": systemFingerprint,
		"choices":            []any{},
		"usage":              usage,
	})
}

func writeSSE(w http.ResponseWriter, flusher http.Flusher, event string, v any) error {
	_ = http.NewResponseController(w).SetWriteDeadline(time.Now().Add(30 * time.Second))
	if event != "" {
		if _, err := fmt.Fprintf(w, "event: %s\n", event); err != nil {
			return err
		}
	}
	data, err := json.Marshal(v)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "data: %s\n\n", data); err != nil {
		return err
	}
	flusher.Flush()
	return nil
}

// Structured streams are buffered until syntax/schema validation succeeds.
// This intentionally trades TTFT for never publishing an invalid JSON success.
func streamValidatedChat(w http.ResponseWriter, req *http.Request, model string, result gopherllm.GenerationResult, includeUsage bool) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeAPIError(w, 500, "stream_unavailable", "", "streaming unsupported")
		return
	}
	if req.Context().Err() != nil {
		return
	}
	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache")
	id := newCompletionID("chatcmpl")
	created := time.Now().Unix()
	if writeOpenAIStreamChunk(w, flusher, id, model, created, map[string]any{"role": "assistant", "content": result.Text}, nil) != nil {
		return
	}
	if writeOpenAIStreamChunk(w, flusher, id, model, created, map[string]any{}, chatStreamFinalExtra(result)) != nil {
		return
	}
	if includeUsage && writeOpenAIUsageChunk(w, flusher, id, model, created, usage(result)) != nil {
		return
	}
	_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	flusher.Flush()
}
