package engine

import (
	"encoding/json"
	"fmt"
	"strings"
)

const (
	ergoTurnStart = "<ctrl0>"
	ergoThinkOpen = "<ctrl1>"
	ergoThinkEnd  = "<ctrl2>"
	ergoCallStart = "<ctrl3>"
	ergoCallEnd   = "<ctrl4>"
	ergoTurnEnd   = "<ctrl100>"

	ergoSystemPrompt = "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present yourself as a real human being; act as a helpful assistant."
)

func validateErgoTokenizer(tok *Tokenizer) error {
	for _, marker := range [...]string{ergoTurnStart, ergoThinkOpen, ergoThinkEnd, ergoCallStart, ergoCallEnd, ergoTurnEnd} {
		if _, ok := tok.SpecialID(marker); !ok {
			return fmt.Errorf("ergo tokenizer: missing %s", marker)
		}
	}
	return nil
}

type ergoFunctionCall struct {
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
}

func (r *Runner) renderErgoMessages(messages []ChatMessage, systemPrompt string, tools []ToolDefinition) []uint32 {
	var tokens []uint32
	if r.tok.AddBOS {
		tokens = append(tokens, r.tok.BOSID)
	}
	writeText := func(text string) {
		// Encode literal text and frame it with explicit control-token IDs.
		// Splitting at '<' prevents the SentencePiece merge loop from
		// turning a control string in user content into a protocol token.
		for {
			i := strings.Index(text, "<ctrl")
			if i < 0 {
				tokens = append(tokens, r.tok.EncodeContinuation(text)...)
				return
			}
			tokens = append(tokens, r.tok.EncodeContinuation(text[:i+1])...)
			text = text[i+1:]
		}
	}
	writeMarker := func(marker string) {
		id, _ := r.tok.SpecialID(marker)
		tokens = append(tokens, id)
	}
	var toolsText string
	if len(tools) > 0 {
		normalized := append([]ToolDefinition(nil), tools...)
		for i := range normalized {
			if len(normalized[i].Function.Parameters) == 0 {
				normalized[i].Function.Parameters = json.RawMessage(`{"type":"object","properties":{}}`)
			}
		}
		if data, err := json.Marshal(normalized); err == nil {
			toolsText = "\nThe tool definition is:\n\n```json\n" + string(data) + "\n```"
		}
	}
	started := false
	startTurn := func(label string) {
		if started {
			label = "\n" + label
		}
		writeText(label)
		writeMarker(ergoTurnStart)
		started = true
	}
	writeTurn := func(message ChatMessage) {
		switch message.Role {
		case ChatRoleSystem:
			startTurn("System")
			writeText(message.Content + toolsText)
			toolsText = ""
		case ChatRoleAssistant:
			startTurn("Assistant")
			writeMarker(ergoThinkOpen)
			writeMarker(ergoThinkEnd)
			writeText(message.Content)
			for _, call := range message.ToolCalls {
				args := normalizeToolArguments(json.RawMessage(call.Function.Arguments))
				payload, err := json.Marshal(ergoFunctionCall{call.Function.Name, json.RawMessage(args)})
				if err == nil {
					writeMarker(ergoCallStart)
					writeText(string(payload))
					writeMarker(ergoCallEnd)
				}
			}
		case ChatRoleTool:
			startTurn("CodeExecutor")
			writeText(message.Content)
		default:
			startTurn("User")
			writeText(message.Content)
		}
		writeMarker(ergoTurnEnd)
	}

	hasSystem := false
	for _, message := range messages {
		hasSystem = hasSystem || message.Role == ChatRoleSystem
	}
	if !hasSystem {
		if systemPrompt == "" {
			systemPrompt = ergoSystemPrompt
		}
		writeTurn(ChatMessage{Role: ChatRoleSystem, Content: systemPrompt})
	}
	for i := 0; i < len(messages); i++ {
		message := messages[i]
		writeTurn(message)
		if message.Role != ChatRoleAssistant || len(message.ToolCalls) == 0 {
			continue
		}
		// Ergo identifies tool results by their order within the turn.
		start := i + 1
		for i+1 < len(messages) && messages[i+1].Role == ChatRoleTool {
			i++
		}
		results := messages[start : i+1]
		written := make([]bool, len(results))
		for _, call := range message.ToolCalls {
			for j, result := range results {
				if !written[j] && result.ToolCallID == call.ID {
					writeTurn(result)
					written[j] = true
				}
			}
		}
		for j, result := range results {
			if !written[j] {
				writeTurn(result)
			}
		}
	}
	startTurn("Assistant")
	writeMarker(ergoThinkOpen)
	return tokens
}

func extractErgoOutput(raw string) (content, reasoning string, calls []ToolCall) {
	raw = strings.TrimPrefix(raw, ergoThinkOpen)
	reasoning, answer, ok := strings.Cut(raw, ergoThinkEnd)
	if !ok {
		return "", strings.TrimSpace(reasoning), nil
	}
	answer, _, _ = strings.Cut(answer, ergoTurnEnd)
	var visible strings.Builder
	for {
		text, block, found := strings.Cut(answer, ergoCallStart)
		visible.WriteString(text)
		if !found {
			break
		}
		payload, rest, complete := strings.Cut(block, ergoCallEnd)
		var call ergoFunctionCall
		if complete && json.Unmarshal([]byte(payload), &call) == nil && call.Name != "" {
			calls = append(calls, ToolCall{Function: ToolCallFunction{Name: call.Name, Arguments: normalizeToolArguments(call.Arguments)}})
		}
		if !complete {
			break
		}
		answer = rest
	}
	return strings.TrimSpace(visible.String()), strings.TrimSpace(reasoning), calls
}

// ErgoStreamSplitter separates reasoning from answer text in streamed Ergo
// output. Tool calls are decoded separately from the completed response.
type ErgoStreamSplitter struct {
	pending string
	answer  bool
	inTool  bool
}

func (s *ErgoStreamSplitter) Push(text string, emit func(reasoning bool, text string) bool) bool {
	s.pending += text
	for s.pending != "" {
		marker := ergoThinkEnd
		if s.inTool {
			marker = ergoCallEnd
		} else if s.answer {
			marker = ergoCallStart
		}
		before, after, found := strings.Cut(s.pending, marker)
		if !found {
			n := len(s.pending) - markerPrefixSuffixLen(s.pending, marker)
			if n > 0 && !s.inTool && !emit(!s.answer, s.pending[:n]) {
				return false
			}
			s.pending = s.pending[n:]
			return true
		}
		if before != "" && !s.inTool && !emit(!s.answer, before) {
			return false
		}
		s.pending = after
		if s.answer {
			s.inTool = !s.inTool
		} else {
			s.answer = true
		}
	}
	return true
}

func (s *ErgoStreamSplitter) Flush(_ func(reasoning bool, text string) bool) bool {
	s.pending = ""
	return true
}
