package engine

import (
	"encoding/json"
	"fmt"
	"slices"
	"sort"
	"strings"
)

const qwen4ToolsIntro = "# Tools\n\n" +
	"You may call one or more functions to assist with the user query.\n\n" +
	"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"

const qwen4ToolExample = "<function={function-name}>\n" +
	"<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"

// Render the Qwen4 encoder's text segments separately. Control tokens are
// inserted by ID so an identical spelling in user or tool data stays text.
func (r *Runner) renderQwen4Messages(messages []ChatMessage, systemPrompt string, tools []ToolDefinition) ([]uint32, error) {
	var id [6]uint32
	for i, token := range [...]string{"<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"} {
		var ok bool
		id[i], ok = r.tok.SpecialID(token)
		if !ok {
			return nil, fmt.Errorf("Qwen4 vocabulary is missing %q", token)
		}
	}
	startID, endID, thinkID, endThinkID, callID, endCallID := id[0], id[1], id[2], id[3], id[4], id[5]

	tokens := make([]uint32, 0, 64+len(messages)*32)
	appendText := func(text string) {
		tokens = append(tokens, r.tok.EncodeWithoutBOS(text)...)
	}
	startTurn := func(role string) {
		tokens = append(tokens, startID)
		appendText(role + "\n")
	}
	endTurn := func() {
		tokens = append(tokens, endID)
		appendText("\n")
	}
	appendCall := func(body string) {
		tokens = append(tokens, callID)
		appendText("\n")
		appendText(body)
		tokens = append(tokens, endCallID)
	}
	startTurn("system")
	appendText("Reasoning effort is set to high.")
	if len(tools) > 0 {
		appendText("\n\n")
		appendText(qwen4ToolsIntro)
		for _, tool := range tools {
			tool.Type = "function"
			var schema strings.Builder
			encoder := json.NewEncoder(&schema)
			encoder.SetEscapeHTML(false)
			if err := encoder.Encode(tool); err != nil {
				return nil, fmt.Errorf("invalid Qwen4 tool schema for %q: %w", tool.Function.Name, err)
			}
			appendText(qwen4FormatJSON(strings.TrimSuffix(schema.String(), "\n")))
			appendText("\n")
		}
		appendText("</tools>\n\nIf you choose to call a function, use exactly this format:\n")
		appendCall(qwen4ToolExample)
	}
	endTurn()
	hasSystem := slices.ContainsFunc(messages, func(m ChatMessage) bool { return m.Role == ChatRoleSystem })
	if systemPrompt != "" && !hasSystem {
		startTurn("system")
		appendText(systemPrompt)
		endTurn()
	}
	appendToolResult := func(message ChatMessage) {
		startTurn("tool")
		appendText(message.Content)
		appendText("\n")
		endTurn()
	}
	var lastCalls []ToolCall
	for i := 0; i < len(messages); i++ {
		message := messages[i]
		switch message.Role {
		case ChatRoleSystem:
			startTurn("system")
			appendText(message.Content)
		case ChatRoleUser:
			startTurn("user")
			appendText(message.Content)
		case ChatRoleAssistant:
			lastCalls = message.ToolCalls
			startTurn("assistant")
			tokens = append(tokens, thinkID, endThinkID)
			appendText(strings.TrimSpace(message.Content))
			for _, call := range message.ToolCalls {
				body, ok := qwen4CallBody(call.Function)
				if !ok {
					return nil, fmt.Errorf("invalid Qwen4 tool arguments for %q", call.Function.Name)
				}
				appendCall(body)
			}
		case ChatRoleTool:
			end := i + 1
			for end < len(messages) && messages[end].Role == ChatRoleTool {
				end++
			}
			for _, result := range qwen4OrderedResults(lastCalls, messages[i:end]) {
				appendToolResult(result)
			}
			i = end - 1
			continue
		default:
			return nil, fmt.Errorf("unsupported Qwen4 chat role %d", message.Role)
		}
		endTurn()
	}
	startTurn("assistant")
	return append(tokens, thinkID), nil
}

func qwen4OrderedResults(calls []ToolCall, results []ChatMessage) []ChatMessage {
	if len(calls) == 0 || len(results) < 2 {
		return results
	}
	positions := make(map[string]int, len(calls))
	for i, call := range calls {
		if _, ok := positions[call.ID]; !ok && call.ID != "" {
			positions[call.ID] = i
		}
	}
	for _, result := range results {
		if _, ok := positions[result.ToolCallID]; !ok {
			return results
		}
	}
	ordered := append([]ChatMessage(nil), results...)
	sort.SliceStable(ordered, func(i, j int) bool {
		return positions[ordered[i].ToolCallID] < positions[ordered[j].ToolCallID]
	})
	return ordered
}

func qwen4CallBody(call ToolCallFunction) (string, bool) {
	var body strings.Builder
	body.WriteString("<function=" + call.Name + ">\n")
	arguments := strings.TrimSpace(call.Arguments)
	if arguments != "" && arguments != "null" {
		if !json.Valid([]byte(arguments)) {
			return "", false
		}
		decoder := json.NewDecoder(strings.NewReader(arguments))
		if arguments[0] == '[' {
			decoder.Token() // Validated opening array delimiter.
			for decoder.More() {
				if !qwen4WriteCallParameters(&body, decoder) {
					return "", false
				}
			}
		} else if !qwen4WriteCallParameters(&body, decoder) {
			return "", false
		}
	}
	body.WriteString("</function>\n")
	return body.String(), true
}

func qwen4WriteCallParameters(body *strings.Builder, decoder *json.Decoder) bool {
	if delimiter, err := decoder.Token(); err != nil || delimiter != json.Delim('{') {
		return false
	}
	for decoder.More() {
		key, err := decoder.Token()
		if err != nil {
			return false
		}
		var value json.RawMessage
		if decoder.Decode(&value) != nil {
			return false
		}
		var valueText string
		if value[0] != '"' {
			valueText = qwen4FormatJSON(string(value))
		} else if json.Unmarshal(value, &valueText) != nil {
			return false
		}
		body.WriteString("<parameter=" + key.(string) + ">\n" + valueText + "\n</parameter>\n")
	}
	_, err := decoder.Token()
	return err == nil
}

// The reference encoder adds one space after JSON separators while preserving
// the insertion order of nested schema properties and history arguments.
func qwen4FormatJSON(text string) string {
	var out strings.Builder
	out.Grow(len(text))
	quoted, escaped := false, false
	for i := range len(text) {
		c := text[i]
		if quoted {
			out.WriteByte(c)
			if escaped {
				escaped = false
			} else if c == '\\' {
				escaped = true
			} else if c == '"' {
				quoted = false
			}
			continue
		}
		switch c {
		case ' ', '\t', '\r', '\n':
			continue
		case ':', ',':
			out.WriteByte(c)
			out.WriteByte(' ')
		case '"':
			quoted = true
			out.WriteByte(c)
		default:
			out.WriteByte(c)
		}
	}
	return out.String()
}
