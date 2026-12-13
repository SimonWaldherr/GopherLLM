package mlximport

import (
	"github.com/SimonWaldherr/GopherLLM/internal/formats/gguf"
	"github.com/SimonWaldherr/GopherLLM/internal/formats/hftokenizer"
)

func writeTokenizer(dir string, vocabSize int, bos *uint32, eos []uint32, pad *uint32, meta map[string]gguf.MetaValue) error {
	arch, _ := meta["general.architecture"].AsString()
	if err := hftokenizer.AddMetadata(dir, hftokenizer.Config{
		ModelType: arch, Vocab: vocabSize, BOS: bos, EOS: eos, Pad: pad,
	}, meta); err != nil {
		return err
	}
	// Ordinary Qwen3 GGUFs use the qwen2 label for this byte-level grammar.
	if arch == "qwen3" || arch == "qwen2" {
		meta["tokenizer.ggml.pre"] = gguf.MetaValue{Kind: "str", Value: "qwen2"}
	}
	return nil
}
