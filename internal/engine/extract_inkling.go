package engine

import (
	"encoding/json"
	"strings"
)

type inklingStreamPhase uint8

const (
	inklingStart inklingStreamPhase = iota
	inklingHeader
	inklingAnswer
	inklingReasoning
	inklingCall
	inklingDiscard
	inklingPlain
	inklingDone
)

// InklingStreamSplitter consumes TMLv0 model blocks and streams their text
// and reasoning separately. Tool calls are collected by the final classifier.
// Plain text is also accepted for grammar-constrained or agentic generation.
type InklingStreamSplitter struct {
	pending string
	phase   inklingStreamPhase
}

func (s *InklingStreamSplitter) Push(text string, emit func(reasoning bool, text string) bool) bool {
	return s.push(text, func(phase inklingStreamPhase, text string, _ bool) bool {
		return phase == inklingCall || emit(phase == inklingReasoning, text)
	})
}

func (s *InklingStreamSplitter) Flush(_ func(reasoning bool, text string) bool) bool {
	// Drop any unfinished header, tool call, or delimiter.
	s.pending = ""
	return true
}

func (s *InklingStreamSplitter) push(text string, emit func(phase inklingStreamPhase, text string, complete bool) bool) bool {
	s.pending += text
	for s.pending != "" {
		switch s.phase {
		case inklingStart:
			switch {
			case strings.HasPrefix(s.pending, inklingModel):
				s.pending = s.pending[len(inklingModel):]
				s.phase = inklingHeader
			case strings.HasPrefix(s.pending, inklingEndSampling):
				s.pending = ""
				s.phase = inklingDone
			case strings.HasPrefix(inklingModel, s.pending), strings.HasPrefix(inklingEndSampling, s.pending):
				return true
			default:
				s.phase = inklingPlain
			}
		case inklingHeader:
			pos := strings.Index(s.pending, "<|")
			if pos < 0 {
				return true
			}
			tail := s.pending[pos:]
			switch {
			case strings.HasPrefix(tail, inklingText):
				s.phase, s.pending = inklingAnswer, tail[len(inklingText):]
			case strings.HasPrefix(tail, inklingThinking):
				s.phase, s.pending = inklingReasoning, tail[len(inklingThinking):]
			case strings.HasPrefix(tail, inklingInvoke):
				s.phase, s.pending = inklingCall, tail[len(inklingInvoke):]
			case strings.HasPrefix(inklingText, tail), strings.HasPrefix(inklingThinking, tail), strings.HasPrefix(inklingInvoke, tail):
				return true
			default:
				s.phase, s.pending = inklingDiscard, tail
			}
		case inklingAnswer, inklingReasoning, inklingCall, inklingDiscard:
			if end := strings.Index(s.pending, inklingEndMessage); end >= 0 {
				if s.phase != inklingDiscard && !emit(s.phase, s.pending[:end], true) {
					return false
				}
				s.pending = s.pending[end+len(inklingEndMessage):]
				s.phase = inklingStart
				continue
			}
			if s.phase != inklingCall {
				end := len(s.pending) - markerPrefixSuffixLen(s.pending, inklingEndMessage)
				if s.phase != inklingDiscard && end > 0 && !emit(s.phase, s.pending[:end], false) {
					return false
				}
				s.pending = s.pending[end:]
			}
			return true
		case inklingPlain:
			text := s.pending
			s.pending = ""
			return emit(s.phase, text, false)
		case inklingDone:
			s.pending = ""
		}
	}
	return true
}

func extractInklingOutput(raw string) (content, reasoning string, calls []ToolCall) {
	var text, thought strings.Builder
	var splitter InklingStreamSplitter
	splitter.push(raw, func(phase inklingStreamPhase, value string, complete bool) bool {
		switch phase {
		case inklingReasoning:
			if thought.Len() != 0 {
				thought.WriteString("\n\n")
			}
			thought.WriteString(value)
		case inklingCall:
			var call struct {
				Name string          `json:"name"`
				Args json.RawMessage `json:"args"`
			}
			if complete && json.Unmarshal([]byte(value), &call) == nil && call.Name != "" {
				args := strings.TrimSpace(string(call.Args))
				if strings.HasPrefix(args, "{") {
					calls = append(calls, ToolCall{Function: ToolCallFunction{Name: call.Name, Arguments: args}})
				}
			}
		default:
			text.WriteString(value)
		}
		return true
	})
	return strings.TrimSpace(text.String()), strings.TrimSpace(thought.String()), calls
}
