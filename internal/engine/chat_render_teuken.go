package engine

import "strings"

// Published default system message from OpenGPT-X's Teuken tokenizer.
const teukenDefaultSystemPrompt = "A chat between a human and an artificial intelligence assistant.The assistant gives helpful and polite answers to the human's questions."

func (r *Runner) renderTeukenMessages(messages []ChatMessage, systemPrompt string) []uint32 {
	if systemPrompt == "" || systemPrompt == DefaultGenerationOptions().SystemPrompt {
		systemPrompt = teukenDefaultSystemPrompt
	}
	if len(messages) > 0 && messages[0].Role == ChatRoleSystem {
		systemPrompt = messages[0].Content
		messages = messages[1:]
	}
	var text strings.Builder
	text.WriteString("System: ")
	text.WriteString(systemPrompt)
	text.WriteByte('\n')
	var tokens []uint32
	flush := func() {
		if len(tokens) == 0 {
			tokens = r.tok.EncodeWithoutBOS(text.String())
		} else {
			tokens = append(tokens, r.tok.EncodeContinuation(text.String())...)
		}
		text.Reset()
	}
	for _, m := range messages {
		switch m.Role {
		case ChatRoleAssistant:
			text.WriteString("Assistant: ")
			text.WriteString(m.Content)
			flush()
			tokens = append(tokens, r.tok.EOSID)
		case ChatRoleSystem:
			text.WriteString("System: ")
			text.WriteString(m.Content)
		default:
			text.WriteString("User: ")
			text.WriteString(m.Content)
		}
		text.WriteByte('\n')
	}
	text.WriteString("Assistant: ")
	flush()
	return tokens
}
