package engine

import (
	"io"
	"os"
	"slices"
	"testing"
)

func TestRenderEuroLLMChatMLMessages(t *testing.T) {
	const template17 = `<|im_start|>system
{% if messages[0]['role'] == 'system' %}{{ messages[0]['content'] }}{% endif %}<|im_end|>
{% for message in messages %}{% if message['role'] != 'system' %}<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endif %}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}`

	const templateGGUF = `{%- set system_message = namespace(content='') -%}
{%- if messages[0]['role'] == 'system' -%}{%- set system_message.content = messages[0]['content'] -%}{%- endif -%}<|im_start|>system
{{ system_message.content }}<|im_end|>
{% for message in messages -%}{%- if message['role'] != 'system' %}<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{%- endif -%}{%- endfor -%}`
	const template2512 = `{% for message in messages %}<|im_start|>{{ message['role'] }}
{{ message['content'] | trim }}<|im_end|>
{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}`
	tok := newChatTokenizer("<|im_start|>", "<|im_end|>")
	start := tok.TokenToID["<|im_start|>"]
	end := tok.TokenToID["<|im_end|>"]
	tok.EOSID = end
	tests := []struct {
		name         string
		template     string
		messages     []ChatMessage
		systemPrompt string
		turns        []string
	}{
		{
			name: "1.7B empty system", template: template17,
			messages: []ChatMessage{UserMessage("  hello \n")},
			turns:    []string{"system\n", "user\n  hello \n"},
		},
		{
			name: "1.7B GGUF empty system", template: templateGGUF,
			messages: []ChatMessage{UserMessage("  hello \n")},
			turns:    []string{"system\n", "user\n  hello \n"},
		},
		{
			name: "1.7B leading system", template: template17,
			messages: []ChatMessage{
				{Role: ChatRoleSystem, Content: "  write well "}, UserMessage("hello"),
				{Role: ChatRoleSystem, Content: "ignored"}, AssistantMessage(" hi "), UserMessage(" again "),
			},
			systemPrompt: "unused default",
			turns:        []string{"system\n  write well ", "user\nhello", "assistant\n hi ", "user\n again "},
		},
		{
			name: "1.7B configured system", template: template17,
			messages:     []ChatMessage{UserMessage("hello")},
			systemPrompt: " write well ",
			turns:        []string{"system\n write well ", "user\nhello"},
		},
		{
			name: "2512 trims content without adding a system", template: template2512,
			messages: []ChatMessage{UserMessage("  hello \n")},
			turns:    []string{"user\nhello"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := &Runner{tok: tok, arch: "llama", gguf: &GGUFFile{Metadata: map[string]MetaValue{
				"tokenizer.chat_template": {Kind: "str", Value: tt.template},
			}}}
			var want []uint32
			for _, turn := range tt.turns {
				want = append(want, start)
				want = append(want, tok.EncodeWithoutBOS(turn)...)
				want = append(want, end)
				want = append(want, tok.EncodeWithoutBOS("\n")...)
			}
			want = append(want, start)
			want = append(want, tok.EncodeWithoutBOS("assistant\n")...)
			got := r.renderMessages(tt.messages, tt.systemPrompt, nil)
			if !slices.Equal(got, want) {
				t.Fatalf("prompt tokens = %v, want %v", got, want)
			}
			if !r.isStopToken(end) || r.isStopToken(start) {
				t.Fatal("only the end-of-turn control token should stop decoding")
			}
		})
	}
}

func TestEuroLLMReleasedTokenizerGGUF(t *testing.T) {
	path := os.Getenv("GOPHERLLM_EUROLLM_TOKENIZER_GGUF")
	if path == "" {
		t.Skip("set GOPHERLLM_EUROLLM_TOKENIZER_GGUF to a EuroLLM-1.7B-Instruct GGUF or its header")
	}
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	header, err := io.ReadAll(io.LimitReader(file, 8<<20))
	if err != nil {
		t.Fatal(err)
	}
	model, err := ParseGGUFQuiet(header)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := TokenizerFromMetadata(model.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	r := &Runner{tok: tok, arch: "llama", gguf: model}
	// IDs from llama-tokenize --no-bos --ids using the rendered HF template
	// and QuantFactory/EuroLLM-1.7B-Instruct-GGUF (Q4_K_M).
	tests := []struct {
		systemPrompt string
		question     string
		want         []uint32
	}{
		{"", "Was ist die Hauptstadt von Portugal?", []uint32{3, 2205, 271, 4, 119715, 271, 3, 15236, 271, 61980, 1285, 811, 48940, 1152, 9158, 119882, 4, 119715, 271, 3, 58406, 271}},
		{"  Antworte knapp. ", "  Где находится Лиссабон?  ", []uint32{3, 2205, 271, 534, 3397, 17483, 2802, 42091, 119735, 119715, 4, 119715, 271, 3, 15236, 271, 534, 120020, 984, 24424, 8426, 8733, 1126, 119746, 119882, 534, 4, 119715, 271, 3, 58406, 271}},
	}
	for _, tt := range tests {
		got := r.renderMessages([]ChatMessage{UserMessage(tt.question)}, tt.systemPrompt, nil)
		if !slices.Equal(got, tt.want) {
			t.Errorf("prompt IDs for %q = %v, want %v", tt.question, got, tt.want)
		}
	}
}
