package main

import (
	"bytes"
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
)

func TestConvertMLXQwen3(t *testing.T) {
	dir := t.TempDir()
	packed, float := qwenFixture()
	writeQwenConfig(t, dir)
	writeShardedFixture(t, dir, packed)
	quantized := filepath.Join(dir, "quantized.gguf")
	if err := convert(dir, quantized); err != nil {
		t.Fatal(err)
	}
	dir = t.TempDir()
	writeQwenConfig(t, dir)
	writeSafetensorsFixture(t, dir, "model.safetensors", float)
	reference := filepath.Join(dir, "reference.gguf")
	if err := convert(dir, reference); err != nil {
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
			if err := convert(dir, output); err == nil || !strings.Contains(err.Error(), test.diagnostic) {
				t.Fatalf("convert = %v, want diagnostic %q", err, test.diagnostic)
			}
			if _, err := os.Stat(output); !os.IsNotExist(err) {
				t.Fatalf("failed conversion left output: %v", err)
			}
		})
	}
}

func TestInterleaveLlamaPackedRows(t *testing.T) {
	tensor := exportTensor{
		PlannedTensor:  gguf.PlannedTensor{Dims: []uint64{32, 4}, DType: gguf.GGMLTypeQ4_1},
		weights:        make([]byte, 4*16),
		scales:         make([]byte, 4*2),
		biases:         make([]byte, 4*2),
		sourceType:     safetensors.F16,
		group:          32,
		interleaveHead: 4,
	}
	for row := range 4 {
		for i := range 16 {
			tensor.weights[row*16+i] = byte(row) * 0x11
		}
		binary.LittleEndian.PutUint16(tensor.scales[row*2:], 0x3c00+uint16(row))
		binary.LittleEndian.PutUint16(tensor.biases[row*2:], 0xbc00+uint16(row))
	}
	var dst bytes.Buffer
	if err := tensor.write(&dst); err != nil {
		t.Fatal(err)
	}
	for output, source := range []uint16{0, 2, 1, 3} {
		block := dst.Bytes()[output*20 : (output+1)*20]
		if binary.LittleEndian.Uint16(block) != 0x3c00+source ||
			binary.LittleEndian.Uint16(block[2:]) != 0xbc00+source ||
			!bytes.Equal(block[4:], bytes.Repeat([]byte{byte(source) * 0x11}, 16)) {
			t.Fatalf("row %d does not contain source row %d: %x", output, source, block)
		}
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
