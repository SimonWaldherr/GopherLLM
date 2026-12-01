package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/bits"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/SimonWaldherr/GopherLLM/internal/engine"
	"github.com/SimonWaldherr/GopherLLM/internal/formats/gguf"
	"github.com/SimonWaldherr/GopherLLM/internal/formats/safetensors"
)

func TestPackBonsaiRow(t *testing.T) {
	packed := make([]byte, 64)
	for i := range packed {
		packed[i] = byte(i * 7)
	}
	scales := []byte{0, 0x38, 0, 0x3c} // 0.5, 1.0
	biases := []byte{0, 0xb8, 0, 0xbc}
	dst := make([]byte, 72)
	if err := packBonsaiRow(dst, packed, scales, biases); err != nil {
		t.Fatal(err)
	}
	for i := range 4 {
		if !bytes.Equal(dst[18*i:18*i+2], scales[2*(i/2):2*(i/2)+2]) ||
			!bytes.Equal(dst[18*i+2:18*i+18], packed[16*i:16*i+16]) {
			t.Fatalf("Q2_0 block %d did not preserve the scale and packed codes", i)
		}
	}
	biases[1] = 0x38
	if err := packBonsaiRow(dst, packed, scales, biases); err == nil {
		t.Fatal("accepted an asymmetric affine group")
	}
	scales[1], biases[1] = 0x7c, 0xfc
	if err := packBonsaiRow(dst, packed, scales, biases); err == nil {
		t.Fatal("accepted a nonfinite scale")
	}
}

func TestConvertBonsaiText(t *testing.T) {
	const width, head, conv, vocab, column = 512, 128, 4, 5, 7
	const epsilon = 1e-6
	dir := t.TempDir()
	var cfg bonsaiConfig
	cfg.Version, cfg.Base, cfg.Namespace, cfg.Layout, cfg.Hadamard = 2, "qwen3_5", "mlx-vlm-qwen3_5", "grouped", "hadamard.json"
	cfg.Components.Text, cfg.Components.Vision = true, true
	cfg.Quant.Bits, cfg.Quant.Group, cfg.Quant.Mode = 2, 128, "affine"
	cfg.Text = bonsaiTextConfig{
		modelConfig: modelConfig{ModelType: "qwen3_5_text", Hidden: width, Intermediate: width, Layers: 2,
			Heads: 4, KVHeads: 2, HeadDim: head, Vocab: vocab, Context: 32, Epsilon: epsilon,
			PartialRoPE: 0.25, HiddenAct: "silu", EOS: []uint32{4}},
		AttentionGate: true, Interval: 2, LayerTypes: []string{"linear_attention", "full_attention"},
		Conv: conv, KeyWidth: head, KeyHeads: 2, ValueWidth: head, ValueHeads: 4,
	}
	cfg.Text.Rope.Type, cfg.Text.Rope.Theta, cfg.Text.Rope.Fraction = "default", 1e4, 0.25
	cfg.Text.Rope.Sections = []int32{5, 5, 6}
	manifest := bonsaiManifest{Version: 1, Block: width, Transform: "normalized-sylvester-walsh-hadamard",
		Axis: "input-last-dimension", SignMode: "explicit", Widths: []uint32{width}, Grouped: true}
	var signBytes []byte
	for i := range width {
		sign := float32(1)
		if i%3 == 0 {
			sign = -1
		}
		manifest.Values = append(manifest.Values, sign)
		signBytes = binary.LittleEndian.AppendUint32(signBytes, math.Float32bits(sign))
	}
	tensors := make(map[string]safetensors.Tensor)
	packed := func(name string, rows, nonzeroRows int) {
		cfg.Modules = append(cfg.Modules, bonsaiModule{Path: name, Block: width, Embedding: name == "model.embed_tokens", DType: "float16"})
		name = "language_model." + name
		if name == "language_model.model.embed_tokens" {
			manifest.Inverse = append(manifest.Inverse, name+".weight")
		} else {
			manifest.Forward = append(manifest.Forward, name+".weight")
		}
		data := bytes.Repeat([]byte{0x55}, rows*width/4) // all codes are 1 (zero weight)
		for i := range nonzeroRows {
			data[i*width/4+column/4] ^= 3 << (2 * (column % 4)) // set this code to 2
		}
		tensors[name+".weight"] = safetensors.Tensor{DType: safetensors.U32, Shape: []int{rows, width / 16}, Raw: data}
		tensors[name+".scales"] = safetensors.Tensor{DType: safetensors.F16, Shape: []int{rows, width / 128}, Raw: bytes.Repeat([]byte{0, 0x3c}, rows*width/128)}
		tensors[name+".biases"] = safetensors.Tensor{DType: safetensors.F16, Shape: []int{rows, width / 128}, Raw: bytes.Repeat([]byte{0, 0xbc}, rows*width/128)}
		tensors[name+".signs"] = safetensors.Tensor{DType: safetensors.F32, Shape: []int{width}, Raw: signBytes}
	}
	floats := func(name string, value float32, shape ...int) []byte {
		n := 1
		for _, d := range shape {
			n *= d
		}
		data := bytes.Repeat(binary.LittleEndian.AppendUint32(nil, math.Float32bits(value)), n)
		tensors["language_model."+name] = safetensors.Tensor{DType: safetensors.F32, Shape: shape, Raw: data}
		return data
	}
	packed("model.embed_tokens", vocab, vocab)
	packed("lm_head", vocab, 1)
	floats("model.norm.weight", 1, width)
	for i := range 2 {
		prefix := fmt.Sprintf("model.layers.%d.", i)
		floats(prefix+"input_layernorm.weight", 1, width)
		floats(prefix+"post_attention_layernorm.weight", 1, width)
		for _, stem := range []string{"gate_proj", "up_proj", "down_proj"} {
			packed(prefix+"mlp."+stem, width, 0)
		}
	}
	const recurrent = "model.layers.0.linear_attn."
	packed(recurrent+"in_proj_qkv", 2*width, 2*width)
	packed(recurrent+"in_proj_z", width, width)
	packed(recurrent+"out_proj", width, 0)
	floats(recurrent+"conv1d.weight", 1, 2*width, conv, 1)
	floats(recurrent+"in_proj_a.weight", 0, 4, width)
	floats(recurrent+"in_proj_b.weight", 0, 4, width)
	floats(recurrent+"dt_bias", 0, 4)
	floats(recurrent+"norm.weight", 1, head)
	aLog := floats(recurrent+"A_log", 0, 4)
	for i := range 4 {
		binary.LittleEndian.PutUint32(aLog[i*4:], math.Float32bits(float32(math.Log(float64(i+1)))))
	}
	const attention = "model.layers.1.self_attn."
	packed(attention+"q_proj", 2*width, 2*width)
	packed(attention+"k_proj", width/2, width/2)
	packed(attention+"v_proj", width/2, width/2)
	packed(attention+"o_proj", width, 0)
	floats(attention+"q_norm.weight", 1, head)
	floats(attention+"k_norm.weight", 1, head)
	tensors["vision_tower.fixture.weight"] = safetensors.Tensor{DType: safetensors.F16, Shape: []int{1}, Raw: []byte{0, 0x3c}}
	writeSafetensorsFixture(t, dir, "model.safetensors", tensors)
	writeBonsaiFixtureJSON(t, dir, "config.json", struct {
		ModelType string `json:"model_type"`
		bonsaiConfig
	}{"prism_hadamard_qwen35", cfg})
	writeBonsaiFixtureJSON(t, dir, "hadamard.json", manifest)
	writeBonsaiFixtureTokenizer(t, dir)
	path := filepath.Join(dir, "bonsai.gguf")
	if err := convert(dir, path); err != nil {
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
	loaded, weights, err := engine.LoadQwen35Model(raw, file, true, false, false, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	if len(weights.Layers) != 2 || weights.Layers[0].RecurrentCacheSlot != 0 || weights.Layers[1].KVCacheSlot != 0 {
		t.Fatal("converted model did not load both hybrid layer types")
	}
	for i, want := range []float32{-1, -3, -2, -4} {
		if got := weights.Layers[0].DeltaNet.A[i]; !(math.Abs(float64(got-want)) <= 1e-6) {
			t.Fatalf("tiled recurrent decay %d = %g, want %g", i, got, want)
		}
	}
	var embedding []float32
	weights.TokenEmbd.RowInto(0, width, &embedding)
	for i, sign := range manifest.Values {
		if bits.OnesCount(uint(i&column))%2 != 0 {
			sign = -sign
		}
		want := sign / float32(math.Sqrt(width))
		if got := embedding[i]; !(math.Abs(float64(got-want)) <= 1e-7) {
			t.Fatalf("inverse Hadamard embedding %d = %g, want %g", i, got, want)
		}
	}
	cache := engine.NewKVCache(1, loaded.KVDim, loaded.KVDim, 2)
	cache.Qwen35 = &engine.Qwen35Cache{Layers: 1, Channels: 2 * width, ConvLen: conv - 1, Heads: 4, HeadDim: head,
		Conv: make([]float32, 2*width*(conv-1)), State: make([]float32, 4*head*head)}
	buf := engine.NewDecodeBuffer(loaded, loaded.HeadDim, loaded.NKVHeads, loaded.ValueDim)
	var logits []float32
	for pos := range 2 {
		engine.ForwardQwen35Into(loaded, weights, cache, buf, 0, pos, &logits)
		// Both layers write state but have zero output projections. The residual
		// is the inverse-rotated basis vector followed by the final RMSNorm.
		want := 1 / math.Sqrt(1./width+epsilon)
		if len(logits) != vocab || !(math.Abs(float64(logits[0])-want) <= 2e-4) {
			t.Fatalf("logits at %d = %v, want first logit %g", pos, logits, want)
		}
		for _, value := range logits[1:] {
			if value != 0 {
				t.Fatalf("unexpected nonzero logit at %d: %v", pos, logits)
			}
		}
	}
	if !(cache.Qwen35.State[0] > 0) || !(cache.V[0][0] > 0) {
		t.Fatal("forward did not write the recurrent state and attention cache")
	}
	runner, _, err := engine.RunnerFromPath(path)
	if err != nil {
		t.Fatal(err)
	}
	defer runner.Close()
	opts := engine.DefaultGenerationOptions()
	opts.MaxTokens, opts.Sampler.Temperature, opts.Sampler.RepeatPenalty = 2, 0, 1
	result, err := runner.Generate("a", opts)
	if err != nil || result.Text != "aa" || result.Stats.GeneratedTokens != 2 {
		t.Fatalf("generation = %+v, %v, want two a tokens", result, err)
	}
}

func writeBonsaiFixtureJSON(t *testing.T, dir, name string, value any) {
	t.Helper()
	raw, err := json.Marshal(value)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, name), raw, 0600); err != nil {
		t.Fatal(err)
	}
}

func writeBonsaiFixtureTokenizer(t *testing.T, dir string) {
	t.Helper()
	for name, data := range map[string]string{
		"tokenizer_config.json": `{"add_bos_token":false,"eos_token":"<|im_end|>"}`,
		"tokenizer.json": `{"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},"decoder":{"type":"ByteLevel"},
			"pre_tokenizer":{"type":"Sequence","pretokenizers":[
			{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated"},
			{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},
			"added_tokens":[{"id":2,"content":"<|endoftext|>","special":true},{"id":3,"content":"<|im_start|>","special":true},
			{"id":4,"content":"<|im_end|>","special":true}]}`,
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
	}
}

func TestBonsaiGroupedGDNRoundTrip(t *testing.T) {
	const rows, columns = 14, 128
	tensor := exportTensor{
		PlannedTensor: gguf.PlannedTensor{Dims: []uint64{columns, rows}, DType: gguf.GGMLTypeQ2_0},
		weights:       make([]byte, rows*32), scales: make([]byte, rows*2), biases: make([]byte, rows*2), group: 128,
		gdnOrder: bonsaiRowOrder{start: 2, groups: 2, repetitions: 3, unit: 2},
	}
	for row := range rows {
		binary.LittleEndian.PutUint16(tensor.scales[2*row:], uint16(row)+0x3800)
		binary.LittleEndian.PutUint16(tensor.biases[2*row:], uint16(row)+0xb800)
		tensor.weights[32*row] = byte(row)
	}
	var out bytes.Buffer
	if err := tensor.write(&out); err != nil {
		t.Fatal(err)
	}
	var got []byte
	for row := range rows {
		block := out.Bytes()[36*row:]
		source := block[2]
		got = append(got, source)
		if binary.LittleEndian.Uint16(block[:2]) != uint16(source)+0x3800 || !bytes.Equal(block[:2], block[18:20]) {
			t.Fatalf("row %d does not carry its source group's scale", row)
		}
	}
	want := []byte{0, 1, 2, 3, 8, 9, 4, 5, 10, 11, 6, 7, 12, 13}
	if !slices.Equal(got, want) {
		t.Fatalf("tiled rows %v, want %v", got, want)
	}
}
