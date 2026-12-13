package mlximport

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/SimonWaldherr/GopherLLM/internal/formats/gguf"
	"github.com/SimonWaldherr/GopherLLM/internal/tokenizer"
)

func TestWriteQwen3Tokenizer(t *testing.T) {
	dir := t.TempDir()
	const template = `<|im_start|>{{ message.content }}<|im_end|>`
	const tokJSON = `{
	  "model":{"type":"BPE","vocab":{"a":0,"1":1,"2":2,"12":3},"merges":["1 2"]},
	  "decoder":{"type":"ByteLevel"},"normalizer":{"type":"NFC"},
	  "pre_tokenizer":{"type":"Sequence","pretokenizers":[
	    {"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated"},
	    {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}
	  ]},
	  "added_tokens":[
	    {"id":4,"content":"<|endoftext|>","special":true},
	    {"id":5,"content":"<|im_start|>","special":true},
	    {"id":6,"content":"<|im_end|>","special":true},
	    {"id":7,"content":"<think>","special":false}
	  ]
	}`
	for name, data := range map[string]string{
		"tokenizer.json":        tokJSON,
		"tokenizer_config.json": `{"bos_token":null,"eos_token":"<|im_end|>","pad_token":"<|endoftext|>","add_bos_token":false,"chat_template":"` + template + `"}`,
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
	}
	meta := map[string]gguf.MetaValue{"general.architecture": {Kind: "str", Value: "qwen3"}}
	bos := uint32(4)
	if err := writeTokenizer(dir, 9, &bos, []uint32{6}, nil, meta); err != nil {
		t.Fatal(err)
	}
	if pre, _ := meta["tokenizer.ggml.pre"].AsString(); pre != "qwen2" {
		t.Fatalf("GGUF pretokenizer = %q, want qwen2", pre)
	}
	if chat, _ := meta["tokenizer.chat_template"].AsString(); chat != template {
		t.Fatalf("chat template = %q, want %q", chat, template)
	}
	if pad, _ := meta["tokenizer.ggml.padding_token_id"].AsU32(); pad != 4 {
		t.Fatalf("padding token ID = %d, want 4", pad)
	}
	types := meta["tokenizer.ggml.token_type"].Value.([]gguf.MetaValue)
	for i, want := range []int32{1, 1, 1, 1, 3, 3, 3, 4, 5} {
		if got := types[i]; got.Kind != "i32" || got.Value != want {
			t.Fatalf("token type at %d = %+v, want i32 %d", i, got, want)
		}
	}
	tok, err := tokenizer.TokenizerFromMetadata(meta)
	if err != nil {
		t.Fatal(err)
	}
	if tok.AddBOS || tok.BOSID != 4 || tok.EOSID != 6 || !tok.NormalizeNFC || tok.Vocab[8] != "[PAD8]" {
		t.Fatalf("incorrect Qwen3 special token metadata")
	}
	if got := tok.Encode("a12"); !slices.Equal(got, []uint32{0, 1, 2}) {
		t.Fatalf("Qwen3 split and BPE output = %v, want [0 1 2]", got)
	}
}
