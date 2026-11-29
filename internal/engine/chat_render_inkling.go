package engine

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

const (
	inklingSystem      = "<|message_system|>"
	inklingUser        = "<|message_user|>"
	inklingModel       = "<|message_model|>"
	inklingTool        = "<|message_tool|>"
	inklingText        = "<|content_text|>"
	inklingThinking    = "<|content_thinking|>"
	inklingInvoke      = "<|content_invoke_tool_json|>"
	inklingXML         = "<|content_xml|>"
	inklingEndMessage  = "<|end_message|>"
	inklingEndSampling = "<|content_model_end_sampling|>"
)

func validateInklingChatTokenizer(tok *Tokenizer) error {
	if tok.Mode != TokenizerGPT2BPE || tok.Pre != "inkling2" {
		return fmt.Errorf("inkling2_loop requires the inkling2 BPE tokenizer")
	}
	for _, marker := range []string{
		inklingSystem, inklingUser, inklingModel, inklingTool, inklingText,
		inklingThinking, inklingInvoke, inklingXML, inklingEndMessage, inklingEndSampling,
	} {
		if id, ok := tok.SpecialID(marker); !ok || uint64(id) >= uint64(tok.VocabSize()) || tok.Vocab[id] != marker {
			return fmt.Errorf("inkling2_loop tokenizer is missing control token %q", marker)
		}
	}
	return nil
}

func (r *Runner) renderInklingMessages(messages []ChatMessage, systemPrompt string, tools []ToolDefinition) []uint32 {
	var tokens []uint32
	addControl := func(marker string) {
		// The loader requires all of these control tokens.
		id, _ := r.tok.SpecialID(marker)
		tokens = append(tokens, id)
	}
	// Encode payloads as ordinary BPE pieces. A marker spelling in user text,
	// a tool result, or an author name then remains literal at the token level.
	addText := func(text string) { tokens = append(tokens, r.tok.EncodeWithoutBOS(text)...) }
	addBlock := func(role, author, kind, body string) {
		addControl(role)
		addText(author)
		addControl(kind)
		addText(body)
		addControl(inklingEndMessage)
	}
	if len(tools) > 0 {
		type spec struct {
			Description string         `json:"description"`
			Name        string         `json:"name"`
			Parameters  map[string]any `json:"parameters"`
			Type        string         `json:"type"`
		}
		specs := make([]spec, 0, len(tools))
		for _, tool := range tools {
			kind := tool.Type
			if kind == "" {
				kind = "function"
			}
			specs = append(specs, spec{
				Description: tool.Function.Description,
				Name:        tool.Function.Name,
				Parameters:  inklingJSONObject(string(tool.Function.Parameters)),
				Type:        kind,
			})
		}
		addBlock(inklingSystem, "tool_declare", inklingXML, inklingJSON(specs))
	}
	if systemPrompt != "" && (len(messages) == 0 || messages[0].Role != ChatRoleSystem) {
		addBlock(inklingSystem, "", inklingText, systemPrompt)
	}
	emitEffort := func() { addBlock(inklingSystem, "", inklingText, "Thinking effort level: 0.9") }
	effortSent := false
	var callNames map[string]string
	for _, message := range messages {
		if !effortSent && message.Role != ChatRoleSystem {
			emitEffort()
			effortSent = true
		}
		switch message.Role {
		case ChatRoleSystem:
			addBlock(inklingSystem, "", inklingText, message.Content)
		case ChatRoleAssistant:
			if message.Content != "" || len(message.ToolCalls) == 0 {
				addBlock(inklingModel, message.Name, inklingText, message.Content)
			}
			for _, call := range message.ToolCalls {
				name := call.Function.Name
				invocation := struct {
					Name string         `json:"name"`
					Args map[string]any `json:"args"`
				}{Name: name, Args: inklingJSONObject(call.Function.Arguments)}
				addBlock(inklingModel, name, inklingInvoke, inklingJSON(invocation))
				if call.ID != "" {
					if callNames == nil {
						callNames = make(map[string]string)
					}
					callNames[call.ID] = name
				}
			}
			addControl(inklingEndSampling)
		case ChatRoleTool:
			name := message.Name
			if name == "" {
				name = callNames[message.ToolCallID]
			}
			addBlock(inklingTool, name, inklingText, message.Content)
		default:
			addBlock(inklingUser, "", inklingText, message.Content)
		}
	}
	if !effortSent {
		emitEffort()
	}
	// TML starts with a role control token and leaves the next model block
	// entirely to generation.
	return tokens
}

func inklingJSONObject(raw string) map[string]any {
	if json.Valid([]byte(raw)) {
		decoder := json.NewDecoder(strings.NewReader(raw))
		decoder.UseNumber()
		var value map[string]any
		if decoder.Decode(&value) == nil && value != nil {
			return value
		}
	}
	return map[string]any{}
}

func inklingJSON(value any) string {
	var buffer bytes.Buffer
	encoder := json.NewEncoder(&buffer)
	encoder.SetEscapeHTML(false)
	_ = encoder.Encode(value) // Values here contain strings and validated JSON.
	return strings.TrimSuffix(buffer.String(), "\n")
}
