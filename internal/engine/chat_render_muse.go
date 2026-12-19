package engine

import "strings"

const (
	museBOS     = "<|begin_of_text|>"
	museStart   = "<|start|>"
	museMessage = "<|message|>"
	museEOM     = "<|eom|>"
	museEOT     = "<|eot|>"
)

var museEscape = strings.NewReplacer("<|", "< |", "<image>", "< image>", "<video>", "< video>")

var museReasoningStrength = strings.NewReplacer(
	"Reasoning effort", "Reasoning strength",
	"Reasoning Effort", "Reasoning Strength",
	"reasoning effort", "reasoning strength",
	"REASONING EFFORT", "REASONING STRENGTH",
)

// renderMuseMessages follows the Glimmer 1.5 text template. The generation
// prefix ends before the recipient, which the model chooses itself.
func (r *Runner) renderMuseMessages(messages []ChatMessage, system string) []uint32 {
	var ids []uint32
	control := func(s string) { id, _ := r.tok.SpecialID(s); ids = append(ids, id) }
	text := func(s string) { ids = append(ids, r.tok.EncodeWithoutBOS(s)...) }
	turn := func(role, body, end string) {
		control(museStart)
		text(role)
		control(museMessage)
		text(museEscape.Replace(body))
		control(end)
	}
	if len(messages) > 0 && messages[0].Role == ChatRoleSystem {
		system = messages[0].Content
		messages = messages[1:]
	}
	system = museReasoningStrength.Replace(system)
	header := appendSection("You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.", system)
	if !strings.Contains(strings.ToLower(system), "reasoning strength:") {
		header = appendSection(header, "Reasoning strength: 512.")
	}
	header = appendSection(header, "Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".")
	control(museBOS)
	turn("system", header, museEOT)
	for i, m := range messages {
		switch m.Role {
		case ChatRoleSystem:
			turn("system", m.Content, museEOT)
		case ChatRoleAssistant:
			turn("assistant to=user", m.Content, museEOT)
		default:
			end := museEOT
			if i+1 < len(messages) && messages[i+1].Role == m.Role {
				end = museEOM
			}
			turn("user", m.Content, end)
		}
	}
	control(museStart)
	text("assistant")
	return ids
}

// MuseStreamSplitter separates Glimmer's recipient headers from message
// bodies. A self message ends at EOM, while EOT ends the entire turn.
type MuseStreamSplitter struct {
	pending   string
	recipient string
	done      bool
}

func (s *MuseStreamSplitter) Push(text string, emit func(bool, string) bool) bool {
	if s.done {
		return true
	}
	s.pending += text
	for s.pending != "" {
		if s.recipient == "" {
			header, rest, ok := strings.Cut(s.pending, museMessage)
			if !ok {
				return true
			}
			header = strings.TrimSpace(strings.TrimPrefix(header, museStart+"assistant"))
			switch header {
			case "to=self", "to=commentary", "to=user":
				s.recipient = header
			default:
				s.recipient = "discard"
			}
			s.pending = rest
		}
		i := strings.Index(s.pending, "<|")
		if i < 0 {
			n := len(s.pending) - markerPrefixSuffixLen(s.pending, "<|")
			if n > 0 && s.recipient != "discard" && !emit(s.recipient == "to=self", s.pending[:n]) {
				return false
			}
			s.pending = s.pending[n:]
			return true
		}
		if i > 0 && s.recipient != "discard" && !emit(s.recipient == "to=self", s.pending[:i]) {
			return false
		}
		s.pending = s.pending[i:]
		_, rest, ok := strings.Cut(s.pending, "|>")
		if !ok {
			return true
		}
		if strings.HasPrefix(s.pending, museEOT) {
			s.done = true
			s.pending = ""
			return true
		}
		if strings.HasPrefix(s.pending, museEOM) {
			s.recipient = ""
		}
		s.pending = rest
	}
	return true
}

func (s *MuseStreamSplitter) Flush(emit func(bool, string) bool) bool {
	if s.pending == "<" && s.recipient != "" && s.recipient != "discard" {
		s.pending = ""
		return emit(s.recipient == "to=self", "<")
	}
	s.pending = ""
	return true
}

func extractMuseOutput(raw string) (string, string) {
	var content, reasoning strings.Builder
	var s MuseStreamSplitter
	emit := func(thinking bool, text string) bool {
		if thinking {
			reasoning.WriteString(text)
		} else {
			content.WriteString(text)
		}
		return true
	}
	s.Push(raw, emit)
	s.Flush(emit)
	return strings.TrimSpace(content.String()), strings.TrimSpace(reasoning.String())
}
