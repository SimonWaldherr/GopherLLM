package engine

import (
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/SimonWaldherr/GopherLLM/internal/mmapfile"
)

func TestQwen4ChatControlAndToolHistory(t *testing.T) {
	tok := newChatTokenizer("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>")
	runner := &Runner{tok: tok, arch: qwen4Arch, config: Config{MaxSeqLen: 4096}}
	messages := []ChatMessage{
		UserMessage("question"),
		{Role: ChatRoleAssistant, Content: "  result  ", ToolCalls: []ToolCall{
			{ID: "a", Function: ToolCallFunction{Name: "test", Arguments: `{"z":"one","a":[1,2]}`}},
			{ID: "b", Function: ToolCallFunction{Name: "test", Arguments: `{}`}},
		}},
		ToolResultMessage("b", "test", "second"),
		ToolResultMessage("a", "test", "first"),
	}
	tokens, err := runner.renderQwen4Messages(messages, "", nil)
	if err != nil || len(tokens) == 0 || tokens[len(tokens)-1] != tok.TokenToID["<think>"] {
		t.Fatalf("expected generation to start in the think block: %v, %v", tokens, err)
	}
	for _, stop := range []string{"<|im_end|>", "<|endoftext|>"} {
		if !runner.isStopToken(tok.TokenToID[stop]) {
			t.Errorf("missing stop token %s", stop)
		}
	}
	text := decodeAll(tok, tokens)
	if first, second := strings.Index(text, "first"), strings.Index(text, "second"); first < 0 || second < 0 || first >= second {
		t.Errorf("tool results did not follow their associated calls: %q", text)
	}
	body, ok := qwen4CallBody(messages[1].ToolCalls[0].Function)
	want := "<function=test>\n<parameter=z>\none\n</parameter>\n<parameter=a>\n[1, 2]\n</parameter>\n</function>\n"
	if !ok || body != want {
		t.Errorf("tool XML = %q, want %q", body, want)
	}
	messages[1].ToolCalls[0].Function.Arguments = `[{"z":"one"},{"a":[1,2]}]`
	if body, ok = qwen4CallBody(messages[1].ToolCalls[0].Function); !ok || body != want {
		t.Errorf("tool XML for ordered arguments = %q, want %q", body, want)
	}
	messages[1].ToolCalls[0].Function.Arguments = `["bad"]`
	if _, _, err := runner.renderMessagesForGeneration(messages, "", nil, nil); err == nil {
		t.Error("generation accepted malformed tool arguments")
	}
	if _, _, err := runner.PrepareChatContext(messages, DefaultGenerationOptions()); err == nil || !strings.Contains(err.Error(), "invalid Qwen4 tool arguments") {
		t.Errorf("chat context accepted malformed tool arguments: %v", err)
	}
}

func TestQwen4CompletionStartsInReasoning(t *testing.T) {
	r := &Runner{arch: qwen4Arch}
	content, reasoning, _ := r.classifyOutput("still thinking", nil, nil)
	if content != "" || reasoning != "still thinking" {
		t.Fatalf("unfinished reasoning = %q, answer = %q", reasoning, content)
	}
	content, reasoning, _ = r.classifyOutput("thought</think>answer", nil, nil)
	if content != "answer" || reasoning != "thought" {
		t.Fatalf("reasoning = %q, answer = %q", reasoning, content)
	}
}

// Published in Qwen/Qwen4-35B-A3B's tokenizer example. The local input can be
// either the complete first GGUF shard or its header with actual vocabulary.
func TestQwen4OfficialTokenizerGolden(t *testing.T) {
	path := os.Getenv("GOPHERLLM_QWEN4_TEST_GGUF")
	if path == "" {
		t.Skip("set GOPHERLLM_QWEN4_TEST_GGUF to the official GGUF or its header")
	}
	file, err := mmapfile.OpenMapped(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	gguf, err := ParseGGUF(file.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	tok, err := TokenizerFromMetadata(gguf.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	runner := &Runner{arch: qwen4Arch, tok: tok}
	got, err := runner.renderChatText([]ChatMessage{UserMessage("Write a Python function to merge two sorted linked lists. <think>")}, "", nil)
	if err != nil {
		t.Fatal(err)
	}
	want := []uint32{248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
		248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29,
		248046, 198, 248045, 74455, 198, 248068}
	if !slices.Equal(got, want) {
		t.Fatalf("Qwen4 token IDs\n got %v\nwant %v", got, want)
	}
}
