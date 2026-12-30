// Package chatstream shares model-specific reasoning protocols between the
// command line and HTTP frontends.
package chatstream

import gopherllm "github.com/SimonWaldherr/GopherLLM"

type Splitter interface {
	Push(string, func(reasoning bool, text string) bool) bool
	Flush(func(reasoning bool, text string) bool) bool
}

// Native returns a fresh splitter for models with a known chat protocol.
func Native(arch string) Splitter {
	switch arch {
	case "inkling2_loop":
		return &gopherllm.InklingStreamSplitter{}
	case "ergo":
		return &gopherllm.ErgoStreamSplitter{}
	case "nemochonk":
		think := gopherllm.NewMistralThinkStreamSplitter()
		return &think
	case "muse-glimmer":
		return &gopherllm.MuseStreamSplitter{}
	case "quokka", "qwen4exp", "aion", "relic", "minicpm5_moe":
		// Quokka and Qwen4 open the reasoning block in the prompt.
		think := gopherllm.NewThinkStreamSplitter(arch == "quokka" || arch == "qwen4exp")
		return &think
	}
	return nil
}

type Stream struct {
	splitter Splitter
	emit     func(bool, string) bool
	Buffered bool
}

func New(arch string, options gopherllm.GenerationOptions, skills []gopherllm.Skill, tools []gopherllm.AgenticTool, emit func(bool, string) bool) Stream {
	s := Stream{emit: emit}
	// A completed literal choice can itself contain a reasoning marker.
	if options.OutputChoices != nil || options.JSONObject && arch != "inkling2_loop" {
		return s
	}
	if splitter := Native(arch); splitter != nil {
		// The agent loop delivers the already classified answer when tools are active.
		_, s.Buffered = gopherllm.AgenticOptionsForTools(options, skills, tools)
		if !s.Buffered {
			s.splitter = splitter
		}
	}
	return s
}

func (s Stream) Push(text string) bool {
	if s.splitter == nil {
		return s.emit(false, text)
	}
	return s.splitter.Push(text, s.emit)
}

// Flush delivers a trailing partial marker after successful generation.
func (s Stream) Flush() bool {
	return s.splitter == nil || s.splitter.Flush(s.emit)
}
