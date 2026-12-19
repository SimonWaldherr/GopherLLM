package mlximport_test

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/SimonWaldherr/GopherLLM/internal/engine"
	"github.com/SimonWaldherr/GopherLLM/internal/formats/gguf"
	"github.com/SimonWaldherr/GopherLLM/internal/formats/safetensors"
	"github.com/SimonWaldherr/GopherLLM/internal/mlximport"
)

func TestRelicMLXDirectAndExport(t *testing.T) {
	dir := t.TempDir()
	packed, _ := qwenFixture()
	for name, tensor := range packed {
		if strings.HasPrefix(name, "model.layers.0.") {
			packed[strings.Replace(name, "layers.0.", "layers.1.", 1)] = tensor
		}
	}
	for _, suffix := range []string{"weight", "scales", "biases"} {
		packed["lm_head."+suffix] = packed["model.embed_tokens."+suffix]
	}
	writeShardedFixture(t, dir, packed)
	const config = `{"architectures":["Y2kSwaForCausalLM"],"model_type":"qwen3","hidden_size":32,"intermediate_size":64,
 "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"vocab_size":4,
 "max_position_embeddings":32,"rms_norm_eps":0.000001,"rope_theta":1000000,"rope_local_base_freq":10000,
 "layer_types":["sliding_attention","full_attention"],"use_sliding_window":true,"sliding_window":2,
 "quantization":{"bits":4,"group_size":32},"bos_token_id":2,"eos_token_id":[3,2]}`
	const tokenizer = `{"model":{"type":"BPE","vocab":{"a":0,"b":1,"</s>":2,"<|im_end|>":3},"merges":[]},
 "decoder":{"type":"ByteLevel"},"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true}}`
	write := func(name, content string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0600); err != nil {
			t.Fatal(err)
		}
	}
	write("config.json", config)
	write("tokenizer.json", tokenizer)
	storage, g, err := mlximport.Load(dir, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer storage.Close()
	c := engine.ConfigFromGGUF(g)
	if c.Arch != "aion" || !slices.Equal(c.SWAPattern, []bool{true, false}) || c.RopeThetaSWA != 10000 || c.RopeTheta != 1000000 || c.SlidingWindow != 2 {
		t.Fatalf("bad Relic metadata %+v", c)
	}
	tok, err := engine.TokenizerFromMetadata(g.Metadata)
	if err != nil || tok.AddBOS || tok.Pre != "gpt-2" || !slices.Equal(tok.EOGIDs, []uint32{3, 2}) {
		t.Fatalf("incorrect byte-level tokenizer or stop ids: %v", err)
	}
	path := filepath.Join(dir, "relic.gguf")
	if err := mlximport.Convert(dir, path); err != nil {
		t.Fatal(err)
	}
	direct, exported := tensorLogits(t, storage.Bytes(), g), fixtureLogits(t, path)
	for i := range direct {
		if !slices.Equal(direct[i], exported[i]) {
			t.Fatalf("direct and exported logits differ at %d", i)
		}
	}
	for _, key := range []string{"Y2kSwaForCausalLM", "rope_local_base_freq", "full_attention", "layer_types"} {
		write("config.json", strings.Replace(config, key, "invalid", 1))
		if _, _, err := mlximport.Load(dir, nil); err == nil {
			t.Fatalf("accepted invalid %s", key)
		}
	}
}

func TestConvertMLXQwen3(t *testing.T) {
	dir := t.TempDir()
	packed, float := qwenFixture()
	writeQwenConfig(t, dir)
	writeShardedFixture(t, dir, packed)
	quantized := filepath.Join(dir, "quantized.gguf")
	if err := mlximport.Convert(dir, quantized); err != nil {
		t.Fatal(err)
	}
	dir = t.TempDir()
	writeQwenConfig(t, dir)
	writeSafetensorsFixture(t, dir, "model.safetensors", float)
	reference := filepath.Join(dir, "reference.gguf")
	if err := mlximport.Convert(dir, reference); err != nil {
		t.Fatal(err)
	}

	got, want := fixtureLogits(t, quantized), fixtureLogits(t, reference)
	for step := range want {
		for token, expected := range want[step] {
			actual := got[step][token]
			if math.IsNaN(float64(actual)) || math.Abs(float64(actual-expected)) > 2e-5 {
				t.Fatalf("step %d, token %d: quantized logits %g, dense logits %g", step, token, actual, expected)
			}
		}
	}

	r, _, err := engine.RunnerFromPath(quantized)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if !r.IsMapped() || r.Architecture() != "qwen3" || !slices.Equal(r.Tokenizer().Encode("ab"), []uint32{0, 1}) {
		t.Fatal("expected a mapped Qwen3 model with BPE tokenizer")
	}
	for _, tensor := range r.GGUF().Tensors {
		switch tensor.Name {
		case "output.weight":
			t.Fatal("tied model must reuse token embeddings")
		case "token_embd.weight":
			if tensor.DType != gguf.GGMLTypeQ4_1 {
				t.Fatalf("token embedding type = %s", tensor.DType)
			}
		}
	}
	opts := engine.DefaultGenerationOptions()
	opts.MaxTokens = 2
	opts.Sampler.Temperature = 0
	out, err := r.Generate("ab", opts)
	if err != nil || out.Stats.GeneratedTokens == 0 {
		t.Fatalf("generation = %+v, %v", out, err)
	}
}

func TestConvertRejectsInvalidMLX(t *testing.T) {
	const module = "model.layers.0.self_attn.q_proj"
	for _, test := range []struct {
		name, diagnostic string
		change           func(map[string]safetensors.Tensor)
	}{
		{"missing biases", "missing checkpoint tensor", func(m map[string]safetensors.Tensor) {
			delete(m, module+".biases")
		}},
		{"nonfinite scale", "finite F16", func(m map[string]safetensors.Tensor) {
			binary.LittleEndian.PutUint16(m[module+".scales"].Raw, 0x7c00)
		}},
		{"unsupported tensor", "unused checkpoint tensor", func(m map[string]safetensors.Tensor) {
			m[module+".signs"] = m[module+".scales"]
		}},
	} {
		t.Run(test.name, func(t *testing.T) {
			dir := t.TempDir()
			writeQwenConfig(t, dir)
			weights, _ := qwenFixture()
			test.change(weights)
			writeSafetensorsFixture(t, dir, "model.safetensors", weights)
			output := filepath.Join(dir, "model.gguf")
			if err := mlximport.Convert(dir, output); err == nil || !strings.Contains(err.Error(), test.diagnostic) {
				t.Fatalf("convert = %v, want diagnostic %q", err, test.diagnostic)
			}
			if _, err := os.Stat(output); !os.IsNotExist(err) {
				t.Fatalf("failed conversion left output: %v", err)
			}
		})
	}
}

func fixtureLogits(t *testing.T, path string) [][]float32 {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	file, err := gguf.ParseQuiet(raw)
	if err != nil {
		t.Fatal(err)
	}
	return tensorLogits(t, raw, file)
}

func tensorLogits(t *testing.T, raw []byte, file *gguf.GGUFFile) [][]float32 {
	t.Helper()
	cfg, weights, err := engine.LoadModel(raw, file, true, false, false, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	buf := engine.NewDecodeBuffer(cfg, cfg.HeadDim, cfg.NKVHeads, cfg.ValueDim)
	k := engine.NewKVCache(cfg.NLayers, cfg.KVDim, cfg.ValueDim*cfg.NKVHeads, 4)
	logits := make([][]float32, 3)
	for pos, token := range []uint32{0, 1, 0} {
		engine.ForwardInto(cfg, weights, k, buf, token, pos, &logits[pos])
	}
	return logits
}

func qwenFixture() (map[string]safetensors.Tensor, map[string]safetensors.Tensor) {
	packed := make(map[string]safetensors.Tensor)
	dense := make(map[string]safetensors.Tensor)
	addMatrix := func(name string, rows, cols, salt int) {
		n := rows * cols
		weights, scale, bias, floats := make([]byte, n/2), make([]byte, n/16), make([]byte, n/16), make([]byte, 4*n)
		for i := range n / 32 {
			binary.LittleEndian.PutUint16(scale[i*2:], 0x2400) // 1/64
			binary.LittleEndian.PutUint16(bias[i*2:], 0xb000)  // -1/8
		}
		for i := range n {
			row, col := i/cols, i%cols
			q := byte(((row+salt)*(col+3) + row + col/7) & 15)
			weights[i/2] |= q << (4 * (i % 2))
			binary.LittleEndian.PutUint32(floats[4*i:], math.Float32bits(float32(q)/64-0.125))
		}
		packed[name+".weight"] = safetensors.Tensor{DType: safetensors.U32, Shape: []int{rows, cols / 8}, Raw: weights}
		packed[name+".scales"] = safetensors.Tensor{DType: safetensors.F16, Shape: []int{rows, cols / 32}, Raw: scale}
		packed[name+".biases"] = safetensors.Tensor{DType: safetensors.F16, Shape: []int{rows, cols / 32}, Raw: bias}
		dense[name+".weight"] = safetensors.Tensor{DType: safetensors.F32, Shape: []int{rows, cols}, Raw: floats}
	}
	const prefix = "model.layers.0."
	for _, name := range []string{"model.norm", prefix + "input_layernorm", prefix + "post_attention_layernorm", prefix + "self_attn.q_norm", prefix + "self_attn.k_norm"} {
		raw := make([]byte, 32*4)
		narrow := make([]byte, 32*2)
		dtype, one := safetensors.BF16, uint16(0x3f80)
		if name == "model.norm" {
			dtype, one = safetensors.F16, 0x3c00
		}
		for i := range 32 {
			binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(1))
			binary.LittleEndian.PutUint16(narrow[i*2:], one)
		}
		packed[name+".weight"] = safetensors.Tensor{DType: dtype, Shape: []int{32}, Raw: narrow}
		dense[name+".weight"] = safetensors.Tensor{DType: safetensors.F32, Shape: []int{32}, Raw: raw}
	}
	addMatrix("model.embed_tokens", 4, 32, 1)
	addMatrix(prefix+"self_attn.q_proj", 64, 32, 2)
	addMatrix(prefix+"self_attn.k_proj", 32, 32, 3)
	addMatrix(prefix+"self_attn.v_proj", 32, 32, 4)
	addMatrix(prefix+"self_attn.o_proj", 32, 64, 5)
	addMatrix(prefix+"mlp.gate_proj", 64, 32, 6)
	addMatrix(prefix+"mlp.up_proj", 64, 32, 7)
	addMatrix(prefix+"mlp.down_proj", 32, 64, 8)
	return packed, dense
}

func writeQwenConfig(t *testing.T, dir string) {
	t.Helper()
	for name, data := range map[string]string{
		"config.json": `{"model_type":"qwen3","hidden_size":32,"intermediate_size":64,
			"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,
			"head_dim":32,"vocab_size":4,"max_position_embeddings":32,"rms_norm_eps":0.000001,
			"rope_theta":1000000,"tie_word_embeddings":true,"quantization":{"bits":4,"group_size":32},
			"bos_token_id":2,"eos_token_id":3}`,
		"tokenizer_config.json": `{"add_bos_token":false,"eos_token":"<|im_end|>"}`,
		"tokenizer.json": `{"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},"decoder":{"type":"ByteLevel"},
			"pre_tokenizer":{"type":"Sequence","pretokenizers":[
			{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated"},
			{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},
			"added_tokens":[{"id":2,"content":"<|endoftext|>","special":true},{"id":3,"content":"<|im_end|>","special":true}]}`,
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
	}
}

func writeShardedFixture(t *testing.T, dir string, tensors map[string]safetensors.Tensor) {
	t.Helper()
	const weightFile, coefficientFile = "model-00001.safetensors", "model-00002.safetensors"
	weights, coeffs := make(map[string]safetensors.Tensor), make(map[string]safetensors.Tensor)
	index := make(map[string]string)
	for name, tensor := range tensors {
		if strings.HasSuffix(name, ".weight") {
			weights[name], index[name] = tensor, weightFile
		} else {
			coeffs[name], index[name] = tensor, coefficientFile
		}
	}
	writeSafetensorsFixture(t, dir, weightFile, weights)
	writeSafetensorsFixture(t, dir, coefficientFile, coeffs)
	data, err := json.Marshal(map[string]any{"weight_map": index})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), data, 0600); err != nil {
		t.Fatal(err)
	}
}

func writeSafetensorsFixture(t *testing.T, dir, file string, tensors map[string]safetensors.Tensor) {
	t.Helper()
	var raw []byte
	header := make(map[string]any)
	for name, tensor := range tensors {
		header[name] = map[string]any{"dtype": tensor.DType, "shape": tensor.Shape,
			"data_offsets": []int{len(raw), len(raw) + len(tensor.Raw)}}
		raw = append(raw, tensor.Raw...)
	}
	meta, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	data := binary.LittleEndian.AppendUint64(nil, uint64(len(meta)))
	data = append(data, meta...)
	if err := os.WriteFile(filepath.Join(dir, file), append(data, raw...), 0600); err != nil {
		t.Fatal(err)
	}
}

func TestDirectAffine(t *testing.T) {
	for _, tc := range []struct {
		arch string
		bits int
		typ  gguf.GGMLType
	}{
		{"qwen3", 4, gguf.GGMLTypeQ4_1}, {"qwen2", 8, gguf.MLXAffine8},
	} {
		t.Run(tc.arch, func(t *testing.T) {
			dir := t.TempDir()
			writeQwenConfig(t, dir)
			path := filepath.Join(dir, "config.json")
			raw, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			cfg := strings.Replace(string(raw), "qwen3", tc.arch, 1)
			packed, dense := qwenFixture()
			if tc.arch == "qwen2" {
				const prefix = "model.layers.0.self_attn."
				for _, m := range []map[string]safetensors.Tensor{packed, dense} {
					delete(m, prefix+"q_norm.weight")
					delete(m, prefix+"k_norm.weight")
					for proj, width := range map[string]int{"q": 64, "k": 32, "v": 32} {
						raw := make([]byte, 2*width)
						for i := range width {
							binary.LittleEndian.PutUint16(raw[2*i:], uint16(0x3900+i))
						}
						m[prefix+proj+"_proj.bias"] = safetensors.Tensor{DType: safetensors.BF16, Shape: []int{width}, Raw: raw}
					}
				}
			}
			if tc.bits == 8 {
				cfg = strings.Replace(cfg, `"bits":4`, `"bits":8`, 1)
				// q8=16*q4, scale8=scale4/16. Exercise unsigned codes above 127.
				for key, v := range packed {
					if v.DType == safetensors.U32 {
						codes := make([]byte, 2*len(v.Raw))
						for i, x := range v.Raw {
							codes[2*i], codes[2*i+1] = x<<4, x&0xf0
						}
						v.Raw = codes
						v.Shape[1] *= 2
						packed[key] = v
					} else if strings.HasSuffix(key, ".scales") {
						for i := 0; i < len(v.Raw); i += 2 {
							binary.LittleEndian.PutUint16(v.Raw[i:], 0x1400)
						}
					}
				}
			}
			if err := os.WriteFile(path, []byte(cfg), 0600); err != nil {
				t.Fatal(err)
			}
			writeShardedFixture(t, dir, packed)
			storage, header, err := mlximport.Load(dir, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer storage.Close()
			if header.Tensors[0].DType != tc.typ {
				t.Fatalf("embedding type %v", header.Tensors[0].DType)
			}
			got := tensorLogits(t, storage.Bytes(), header)
			model, _, err := engine.RunnerFromPath(dir)
			if err != nil {
				t.Fatal(err)
			}
			if model.Architecture() != tc.arch {
				t.Fatal(model.Architecture())
			}
			model.Close()
			if files, err := filepath.Glob(filepath.Join(dir, "*.gguf")); err != nil || len(files) != 0 {
				t.Fatalf("unexpected GGUF after load: %v, %v", files, err)
			}
			ref := t.TempDir()
			writeQwenConfig(t, ref)
			if err := os.WriteFile(filepath.Join(ref, "config.json"), []byte(cfg), 0600); err != nil {
				t.Fatal(err)
			}
			writeSafetensorsFixture(t, ref, "model.safetensors", dense)
			for _, src := range []string{ref, dir} {
				out := filepath.Join(src, "export.gguf")
				if err := mlximport.Convert(src, out); err != nil {
					t.Fatal(err)
				}
				want := fixtureLogits(t, out)
				for i := range want {
					for j, val := range want[i] {
						if !(math.Abs(float64(val-got[i][j])) < 2e-5) {
							t.Fatalf("logit[%d,%d]=%g want %g", i, j, got[i][j], val)
						}
					}
				}
			}
		})
	}
}

func TestDirectDistillLlama(t *testing.T) {
	dir := t.TempDir()
	writeQwenConfig(t, dir)
	weights, _ := qwenFixture()
	delete(weights, "model.layers.0.self_attn.q_norm.weight")
	delete(weights, "model.layers.0.self_attn.k_norm.weight")
	for _, suffix := range []string{".weight", ".scales", ".biases"} {
		weights["lm_head"+suffix] = weights["model.embed_tokens"+suffix]
	}
	writeShardedFixture(t, dir, weights)
	path := filepath.Join(dir, "tokenizer.json")
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	tok := strings.Replace(string(b), `\\p{N}| ?`, `\\p{N}{1,3}| ?`, 1)
	if err := os.WriteFile(path, []byte(tok), 0600); err != nil {
		t.Fatal(err)
	}
	const config = `{"model_type":"llama","hidden_size":32,"intermediate_size":64,
 "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,
 "head_dim":32,"vocab_size":4,"max_position_embeddings":32,"rms_norm_eps":0.00001,
 "rope_theta":500000,"quantization":{"bits":4,"group_size":32},
 "rope_scaling":{"factor":8,"low_freq_factor":1,"high_freq_factor":4,
 "original_max_position_embeddings":8,"rope_type":"llama3"},
 "bos_token_id":2,"eos_token_id":3}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(config), 0600); err != nil {
		t.Fatal(err)
	}
	path, err = engine.ResolveModelPath(&dir, "")
	if err != nil || path != dir {
		t.Fatalf("resolve checkpoint: %q, %v", path, err)
	}
	if _, err := engine.Open(context.Background(), path, engine.WithOutOfCore(true)); err == nil {
		t.Fatal("accepted out-of-core MLX")
	}
	model, err := engine.Open(context.Background(), path)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	if model.GGUF().Metadata["tokenizer.ggml.pre"].Value != "llama-bpe" {
		t.Fatal("missing Llama 3 tokenizer")
	}
	for _, tensor := range model.GGUF().Tensors {
		if tensor.Name == "rope_freqs.weight" {
			return
		}
	}
	t.Fatal("missing Llama 3 frequency factors")
}
