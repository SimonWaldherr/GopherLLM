package engine

import (
	"slices"
	"strings"
	"time"
)

type apertusChatMarkers struct {
	system, developer, user, assistant [2]uint32
	named                              bool
}

func (r *Runner) apertusChatProtocol() (apertusChatMarkers, bool) {
	var template string
	if r.gguf != nil {
		template, _ = r.gguf.GetString("tokenizer.chat_template")
	}
	// Apertus 2509 uses named controls. Smaller v1.1 checkpoints retain
	// their numbered spellings, and some GGUFs omit the Jinja template.
	sets := [...][8]string{
		{"<|system_start|>", "<|system_end|>", "<|developer_start|>", "<|developer_end|>",
			"<|user_start|>", "<|user_end|>", "<|assistant_start|>", "<|assistant_end|>"},
		{"<SPECIAL_61>", "<SPECIAL_62>", "<SPECIAL_63>", "<SPECIAL_64>",
			"<SPECIAL_65>", "<SPECIAL_66>", "<SPECIAL_67>", "<SPECIAL_68>"},
	}
	for i, names := range sets {
		end, ok := r.tok.SpecialID(names[7])
		if !ok || (end != r.tok.EOSID && !slices.Contains(r.tok.EOGIDs, end) && !strings.Contains(template, names[6])) {
			continue
		}
		var ids [8]uint32
		for j, name := range names {
			ids[j], ok = r.tok.SpecialID(name)
			if !ok {
				break
			}
		}
		if ok {
			return apertusChatMarkers{[2]uint32(ids[0:2]), [2]uint32(ids[2:4]), [2]uint32(ids[4:6]), [2]uint32(ids[6:]), i == 0}, true
		}
	}
	return apertusChatMarkers{}, false
}

// renderApertusMessages implements the text-only, no-native-tools forms of
// Swiss AI's Apertus chat template. The caller flattens generic tool history.
func (r *Runner) renderApertusMessages(messages []ChatMessage, systemPrompt string) ([]uint32, bool) {
	markers, ok := r.apertusChatProtocol()
	if !ok {
		return nil, false
	}
	if len(messages) > 0 && messages[0].Role == ChatRoleSystem {
		systemPrompt = messages[0].Content
		messages = messages[1:]
	} else if markers.named && systemPrompt == "" {
		systemPrompt = "You are Apertus, a helpful assistant created by the SwissAI initiative.\nKnowledge cutoff: 2024-04\nCurrent date: " + time.Now().Format(time.DateOnly)
	}
	tokens := []uint32{r.tok.BOSID}
	appendTurn := func(markers [2]uint32, text string) {
		tokens = append(tokens, markers[0])
		tokens = append(tokens, r.tok.EncodeContinuation(text)...)
		tokens = append(tokens, markers[1])
	}
	appendTurn(markers.system, systemPrompt)
	appendTurn(markers.developer, "Deliberation: disabled\nTool Capabilities: disabled")
	for i := 0; i < len(messages); i++ {
		m := messages[i]
		switch m.Role {
		case ChatRoleUser:
			appendTurn(markers.user, m.Content)
		case ChatRoleAssistant:
			if markers.named && i+1 < len(messages) && messages[i+1].Role == ChatRoleAssistant {
				var content strings.Builder
				content.WriteString(m.Content)
				for i+1 < len(messages) && messages[i+1].Role == ChatRoleAssistant {
					i++
					content.WriteString(messages[i].Content)
				}
				m.Content = content.String()
			}
			appendTurn(markers.assistant, m.Content)
		default:
			return nil, false
		}
	}
	return append(tokens, markers.assistant[0]), true
}
