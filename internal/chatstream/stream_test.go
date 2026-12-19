package chatstream

import (
	"testing"

	gopherllm "github.com/SimonWaldherr/GopherLLM"
)

func TestPreformattedContentPassesThrough(t *testing.T) {
	lookup := gopherllm.ToolDefinition{Type: "function", Function: gopherllm.ToolFunctionDef{Name: "lookup"}}
	for _, tc := range []struct {
		name     string
		options  gopherllm.GenerationOptions
		buffered bool
	}{
		{"JSON", gopherllm.GenerationOptions{JSONObject: true}, false},
		{"tool answer", gopherllm.GenerationOptions{Tools: []gopherllm.ToolDefinition{lookup}}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const body = `{"example":"<think>literal</think>"}`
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
