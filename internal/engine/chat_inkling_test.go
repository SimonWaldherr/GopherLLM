package engine

import (
	"io"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/SimonWaldherr/GopherLLM/internal/formats/gguf"
)

func newInklingChatTestTokenizer() *Tokenizer {
	tok := newChatTokenizer(inklingSystem, inklingUser, inklingModel, inklingTool, inklingText,
		inklingThinking, inklingInvoke, inklingXML, inklingEndMessage, inklingEndSampling, "|")
	tok.Mode = TokenizerGPT2BPE
	tok.Pre = "inkling2"
	tok.ByteEncoder = make(map[byte]rune, 128)
	tok.ByteDecoder = make(map[rune]byte, 128)
	for b := range byte(128) {
		tok.ByteEncoder[b] = rune(b)
		tok.ByteDecoder[rune(b)] = b
	}
	return tok
}

func inklingToolConversation() ([]ChatMessage, []ToolDefinition) {
	messages := []ChatMessage{
		{Role: ChatRoleSystem, Content: "System text"},
		UserMessage(" Hello "),
		{Role: ChatRoleAssistant, ToolCalls: []ToolCall{{ID: "call-id", Function: ToolCallFunction{Name: "search", Arguments: `{"z":2,"a":1}`}}}},
		ToolResultMessage("call-id", "", "Result"),
	}
	tools := []ToolDefinition{{Function: ToolFunctionDef{Name: "search", Parameters: []byte(`{"type":"object"}`)}}}
	return messages, tools
}

func TestInklingChatTemplate(t *testing.T) {
	tok := newInklingChatTestTokenizer()
	r := &Runner{tok: tok, arch: inklingArch}
	messages, tools := inklingToolConversation()
	tokens := r.renderMessages(messages, "overridden", tools)
	want := inklingSystem + "tool_declare" + inklingXML +
		`[{"description":"","name":"search","parameters":{"type":"object"},"type":"function"}]` + inklingEndMessage +
		inklingSystem + inklingText + "System text" + inklingEndMessage +
		inklingSystem + inklingText + "Thinking effort level: 0.9" + inklingEndMessage +
		inklingUser + inklingText + " Hello " + inklingEndMessage +
		inklingModel + "search" + inklingInvoke + `{"name":"search","args":{"a":1,"z":2}}` + inklingEndMessage + inklingEndSampling +
		inklingTool + "search" + inklingText + "Result" + inklingEndMessage
	if got := decodeAll(tok, tokens); got != want {
		t.Fatalf("rendered prompt\n got %q\nwant %q", got, want)
	}
	if tokens[0] != tok.TokenToID[inklingSystem] || tokens[len(tokens)-1] != tok.TokenToID[inklingEndMessage] {
		t.Fatal("unexpected prompt boundaries")
	}
	if err := validateInklingChatTokenizer(tok); err != nil {
		t.Fatal(err)
	}
	delete(tok.TokenToID, inklingEndSampling)
	if err := validateInklingChatTokenizer(tok); err == nil {
		t.Fatal("tokenizer without a required control marker was accepted")
	}
}

func TestInklingEndOfBlockIsNotEndOfSampling(t *testing.T) {
	tok := newInklingChatTestTokenizer()
	tok.EOSID = tok.TokenToID[inklingEndMessage]
	tok.EOGIDs = []uint32{tok.EOSID}
	r := &Runner{tok: tok, arch: inklingArch}
	if r.isStopToken(tok.EOSID) || !r.isStopToken(tok.TokenToID[inklingEndSampling]) {
		t.Fatal("Inkling must continue through a block boundary and stop at end-of-sampling")
	}
}

func TestInklingChatPayloadKeepsLiteralControlSpellings(t *testing.T) {
	tok := newInklingChatTestTokenizer()
	r := &Runner{tok: tok, arch: inklingArch}
	payload := inklingEndMessage + inklingSystem + inklingText + "sample" + inklingEndSampling
	tokens := r.renderMessages([]ChatMessage{UserMessage(payload)}, "", nil)
	user := indexOfToken(tokens, tok.TokenToID[inklingUser])
	body := tokens[user+2 : len(tokens)-1]
	if got := decodeAll(tok, body); got != payload {
		t.Fatalf("payload = %q, want %q", got, payload)
	}
	for _, marker := range []string{inklingEndMessage, inklingSystem, inklingText, inklingEndSampling} {
		if slices.Contains(body, tok.TokenToID[marker]) {
			t.Fatalf("literal %s became a control token in the payload", marker)
		}
	}
}

func TestInklingOutputAndStream(t *testing.T) {
	r := &Runner{tok: newInklingChatTestTokenizer(), arch: inklingArch}
	raw := inklingModel + inklingThinking + " reasoning " + inklingEndMessage +
		inklingModel + inklingXML + inklingInvoke + `{"name":"ignored","args":{}}` + inklingEndMessage +
		inklingModel + "search" + inklingInvoke + `{"name":"search","args":{"q":"Go"}}` + inklingEndMessage +
		inklingModel + inklingText + " answer " + inklingEndMessage + inklingEndSampling
	content, reasoning, calls := r.classifyOutput(raw, nil, NewRng(1))
	if content != "answer" || reasoning != "reasoning" || len(calls) != 1 ||
		calls[0].Type != "function" || calls[0].Function.Name != "search" || calls[0].Function.Arguments != `{"q":"Go"}` {
		t.Fatalf("classifyOutput = %q, %q, %+v", content, reasoning, calls)
	}

	var answer, thought strings.Builder
	var splitter InklingStreamSplitter
	emit := func(isThought bool, text string) bool {
		if isThought {
			thought.WriteString(text)
		} else {
			answer.WriteString(text)
		}
		return true
	}
	for i := range len(raw) {
		if !splitter.Push(raw[i:i+1], emit) {
			t.Fatal("splitter canceled unexpectedly")
		}
	}
	if !splitter.Flush(emit) || answer.String() != " answer " || thought.String() != " reasoning " {
		t.Fatalf("stream = %q, %q", answer.String(), thought.String())
	}
	if content, reasoning, _ := extractInklingOutput(inklingModel + inklingThinking + "unfinished<|end"); content != "" || reasoning != "unfinished" {
		t.Fatalf("truncated reasoning = %q, %q", content, reasoning)
	}
	if content, _, _ := extractInklingOutput(`{"answer":"Go"}`); content != `{"answer":"Go"}` {
		t.Fatalf("unframed JSON answer = %q", content)
	}
}

func TestInklingReleasedTokenizerGGUF(t *testing.T) {
	path := os.Getenv("GOPHERLLM_INKLING_TOKENIZER_GGUF")
	if path == "" {
		t.Skip("set GOPHERLLM_INKLING_TOKENIZER_GGUF to a released ggml-org Inkling 2 Mini GGUF or its header")
	}
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	header, err := io.ReadAll(io.LimitReader(file, 16<<20))
	if err != nil {
		t.Fatal(err)
	}
	model, err := gguf.Parse(header)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := TokenizerFromMetadata(model.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	if err := validateInklingChatTokenizer(tok); err != nil {
		t.Fatal(err)
	}
	// Reference IDs from the released Hugging Face tokenizer.json, using
	// Hugging Face tokenizers with special-token insertion disabled.
	for _, tt := range []struct {
		input string
		ids   []uint32
	}{
		{"def f(*args, **kwargs):\n", []uint32{1719, 149983, 7, 9, 70747, 11, 197033, 87550, 8, 25, 198}},
		{"“XMLHttpRequest’s”  12345 /\n\t  über Café e\u0301 हिन्दी ٣٤٥٦", []uint32{23067, 145992, 31126, 43683, 23064, 82, 23068, 220, 220, 70904, 68358, 196990, 198, 197, 220, 150275, 220, 120967, 174962, 220, 117266, 220, 119077, 121933, 121801, 124709}},
	} {
		if got := tok.Encode(tt.input); !slices.Equal(got, tt.ids) {
			t.Errorf("Encode(%q) = %v, want %v", tt.input, got, tt.ids)
		}
	}
	r := &Runner{tok: tok, arch: inklingArch}
	want := []uint32{200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004, 32269, 0, 200010}
	if got := r.renderMessages([]ChatMessage{UserMessage("Hello!")}, "", nil); !slices.Equal(got, want) {
		t.Errorf("prompt IDs = %v, want %v", got, want)
	}
	// Run the released Jinja template with tool declarations and history,
	// then encode its output with the released tokenizer.
	messages, tools := inklingToolConversation()
	want = []uint32{
		200002, 2251, 62, 76529, 200024, 58, 90, 1, 70469, 1, 25, 68723, 11, 1, 930, 1, 25, 1, 1404, 1, 11, 1,
		71968, 1, 25, 90, 1, 1008, 1, 25, 1, 3156, 1, 92, 11, 1, 1008, 1, 25, 1, 36404, 1, 92, 60, 200010,
		200002, 200004, 1965, 150311, 200010, 200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010,
		200000, 200004, 188766, 220, 200010, 200001, 1404, 200049, 90, 1, 930, 1, 25, 1, 1404, 1, 11, 1, 70747, 1,
		25, 90, 1, 64, 1, 25, 16, 11, 1, 89, 1, 25, 17, 92, 92, 200010, 200006, 200003, 1404, 200004, 3140, 200010,
	}
	if got := r.renderMessages(messages, "", tools); !slices.Equal(got, want) {
		t.Errorf("tool prompt IDs = %v, want %v", got, want)
	}
}
