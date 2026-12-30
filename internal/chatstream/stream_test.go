package chatstream

import (
	"testing"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
)

func TestPreformattedContentPassesThrough(t *testing.T) {
	const body = `{"example":"<think>literal</think>"}`
	lookup := gopherllm.ToolDefinition{Type: "function", Function: gopherllm.ToolFunctionDef{Name: "lookup"}}
	for _, tc := range []struct {
		name     string
		options  gopherllm.GenerationOptions
		buffered bool
	}{
		{"JSON", gopherllm.GenerationOptions{JSONObject: true}, false},
		{"literal choice", gopherllm.GenerationOptions{OutputChoices: []string{body}}, false},
		{"tool answer", gopherllm.GenerationOptions{Tools: []gopherllm.ToolDefinition{lookup}}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got string
			s := New("minicpm5_moe", tc.options, nil, nil, func(reasoning bool, text string) bool {
				if reasoning {
					t.Fatal("classified literal text as reasoning")
				}
				got += text
				return true
			})
			if s.Buffered != tc.buffered || !s.Push(body) || !s.Flush() || got != body {
				t.Fatalf("buffered=%v, got %q", s.Buffered, got)
			}
		})
	}
}

func TestNemoChonkSeparatesNativeThinking(t *testing.T) {
	var visible, reasoning string
	s := New("nemochonk", gopherllm.GenerationOptions{}, nil, nil, func(thinking bool, text string) bool {
		if thinking {
			reasoning += text
		} else {
			visible += text
		}
		return true
	})
	for _, fragment := range []string{"[TH", "INK]work[/THI", "NK]Berlin"} {
		s.Push(fragment)
	}
	s.Flush()
	if visible != "Berlin" || reasoning != "work" {
		t.Fatalf("answer=%q reasoning=%q", visible, reasoning)
	}
}
