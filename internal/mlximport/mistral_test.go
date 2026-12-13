package mlximport_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/SimonWaldherr/GopherLLM/internal/formats/gguf"
	"github.com/SimonWaldherr/GopherLLM/internal/formats/safetensors"
	"github.com/SimonWaldherr/GopherLLM/internal/mlximport"
)

func TestConvertMLXMistral(t *testing.T) {
	const dims = `"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,
		"num_key_value_heads":1,"head_dim":32,"vocab_size":4,"max_position_embeddings":32,"rms_norm_eps":0.00001`
	const quant = `"quantization":{"bits":4,"group_size":32},"bos_token_id":2,"eos_token_id":3`
	const yarn = `"rope_parameters":{"rope_type":"yarn","rope_theta":100000000,"factor":4,
		"original_max_position_embeddings":8,"beta_fast":32,"beta_slow":1,
		"llama_4_scaling_beta":0.1,"mscale":1,"mscale_all_dim":1}`
	for arch, config := range map[string]string{
		"mistral":  `{"model_type":"mistral","rope_theta":1000000,` + dims + "," + quant + "}",
		"mistral3": `{"model_type":"mistral3",` + quant + `,"text_config":{"model_type":"ministral3",` + dims + "," + yarn + "}}",
	} {
		t.Run(arch, func(t *testing.T) {
			packed, _ := qwenFixture()
			delete(packed, "model.layers.0.self_attn.q_norm.weight")
			delete(packed, "model.layers.0.self_attn.k_norm.weight")
			for _, suffix := range []string{".weight", ".scales", ".biases"} {
				packed["lm_head"+suffix] = packed["model.embed_tokens"+suffix]
			}
			tokenizer := `{"model":{"type":"BPE","byte_fallback":true,"vocab":{"a":0,"b":1,"<s>":2,"</s>":3},"merges":[]}}`
			if arch == "mistral3" {
				tokenizer = `{"model":{"type":"BPE","vocab":{"a":0,"b":1,"<s>":2,"</s>":3},"merges":[]},
					"decoder":{"type":"ByteLevel"},"pre_tokenizer":{"type":"Sequence","pretokenizers":[
					{"type":"Split","behavior":"Isolated","pattern":{"Regex":"[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}},
					{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]}}`
				shards := map[string]safetensors.Tensor{"vision_tower.norm.weight": packed["model.norm.weight"]}
				for name, tensor := range packed {
					shards["language_model."+name] = tensor
				}
				packed = shards
			}
			dir := t.TempDir()
			writeShardedFixture(t, dir, packed)
			for name, data := range map[string]string{
				"config.json":           config,
				"tokenizer_config.json": `{"bos_token":"<s>","eos_token":"</s>"}`,
				"tokenizer.json":        tokenizer,
			} {
				if err := os.WriteFile(filepath.Join(dir, name), []byte(data), 0600); err != nil {
					t.Fatal(err)
				}
			}
			path := filepath.Join(dir, "text.gguf")
			if err := mlximport.Convert(dir, path); err != nil {
				t.Fatal(err)
			}
			raw, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			file, err := gguf.ParseQuiet(raw)
			if err != nil {
				t.Fatal(err)
			}
			if file.Metadata["general.architecture"].Value != arch || len(file.Tensors) != 12 {
				t.Fatalf("unexpected decoder layout: %v, %d tensors", file.Metadata["general.architecture"], len(file.Tensors))
			}
			if arch == "mistral3" && (file.Metadata["tokenizer.ggml.pre"].Value != "tekken" ||
				file.GetU32("mistral3.rope.scaling.original_context_length", 0) != 8 ||
				file.GetF32("mistral3.rope.scaling.factor", 0) != 4 || file.GetF32("mistral3.attention.temperature_scale", 0) != .1) {
				t.Fatal("lost Tekken or YaRN settings")
			}
			fixtureLogits(t, path)
			windowed := strings.Replace(config, `"hidden_size"`, `"sliding_window":8,"hidden_size"`, 1)
			if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(windowed), 0600); err != nil {
				t.Fatal(err)
			}
			if err := mlximport.Convert(dir, filepath.Join(dir, "bad.gguf")); err == nil {
				t.Fatal("accepted sliding attention")
			}
		})
	}
}
