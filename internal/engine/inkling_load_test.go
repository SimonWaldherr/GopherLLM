package engine

import (
	"bytes"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

type inklingFixtureLoop struct {
	start, end, blockSize uint32
}

func inklingGGUFFixture(t testing.TB, extras ...ggufTensor) ([]byte, *GGUFFile) {
	t.Helper()
	return inklingGGUFFixtureWithLoop(t, inklingFixtureLoop{}, extras...)
}

func inklingGGUFFixtureWithLoop(t testing.TB, loop inklingFixtureLoop, extras ...ggufTensor) ([]byte, *GGUFFile) {
	t.Helper()
	if loop.blockSize == 0 {
		loop = inklingFixtureLoop{start: 1, end: 3, blockSize: 1}
	}
	const (
		dim       = 4
		layers    = 4
		heads     = 2
		kvHeads   = 1
		headDim   = 2
		conv      = 3
		relative  = 3
		window    = 3
		relExtent = 2
		inner     = 3
		experts   = 3
		rank      = 2
		vocab     = 16
		padded    = 20
	)
	swa := []any{true, false, true, false}
	metadata := []ggufKV{
		{"general.architecture", ggufStr, "inkling2_loop"},
		{"inkling2_loop.attention.head_count", ggufArr, ggufArray{ggufU32, []any{uint32(heads), uint32(heads), uint32(heads), uint32(heads)}}},
		{"inkling2_loop.attention.sliding_window_pattern", ggufArr, ggufArray{ggufBool, swa}},
		{"inkling2_loop.loop.varying", ggufBool, false},
		{"tokenizer.ggml.model", ggufStr, "gpt2"},
		{"tokenizer.ggml.pre", ggufStr, "inkling2"},
		{"tokenizer.ggml.tokens", ggufArr, ggufArray{ggufStr, []any{
			"a", "b", "c", "d", "e", "f", inklingSystem, inklingUser, inklingModel, inklingTool,
			inklingText, inklingThinking, inklingInvoke, inklingXML, inklingEndMessage, inklingEndSampling,
		}}},
		{"tokenizer.ggml.token_type", ggufArr, ggufArray{ggufI32, []any{
			int32(1), int32(1), int32(1), int32(1), int32(1), int32(1),
			int32(3), int32(3), int32(3), int32(3), int32(3), int32(3), int32(3), int32(3), int32(3), int32(3),
		}}},
		{"tokenizer.ggml.merges", ggufArr, ggufArray{elem: ggufStr}},
		{"tokenizer.ggml.eos_token_id", ggufU32, uint32(14)},
		{"tokenizer.ggml.eot_token_id", ggufU32, uint32(14)},
		{"tokenizer.ggml.add_bos_token", ggufBool, false},
	}
	for _, kv := range []struct {
		key string
		val uint32
	}{
		{"embedding_length", dim}, {"block_count", layers}, {"context_length", 32},
		{"vocab_size", padded}, {"vocab_size_unpadded", vocab}, {"attention.head_count_kv", kvHeads},
		{"attention.key_length", headDim}, {"attention.value_length", headDim},
		{"attn_res.block_size", loop.blockSize}, {"shortconv.l_cache", conv}, {"attention.sliding_window", window},
		{"attention.relative_length", relative}, {"attention.relative_extent", relExtent}, {"attention.log_scale_floor", 2},
		{"expert_count", experts}, {"expert_used_count", 2}, {"expert_feed_forward_length", inner},
		{"loop.start", loop.start}, {"loop.end", loop.end}, {"loop.count", 2}, {"loop.gate_rank", rank},
	} {
		metadata = append(metadata, ggufKV{"inkling2_loop." + kv.key, ggufU32, kv.val})
	}
	for _, kv := range []struct {
		key string
		val float32
	}{
		{"attention.layer_norm_rms_epsilon", 1e-6}, {"attention.qk_clip", 0.8}, {"attention.relative_clip", 0.3},
		{"activation.situ_beta", 0.7}, {"activation.situ_linear_beta", 1.1}, {"expert_weights_scale", 2},
		{"attention.log_scale_alpha", 0.1}, {"final_logit_softcapping", 2},
	} {
		metadata = append(metadata, ggufKV{"inkling2_loop." + kv.key, ggufF32, kv.val})
	}
	var tensors []ggufTensor
	rng := rand.New(rand.NewSource(818))
	add := func(name string, shape ...uint64) {
		size := 1
		for _, d := range shape {
			size *= int(d)
		}
		values := make([]float32, size)
		for i := range values {
			values[i] = (rng.Float32() - 0.5) * 0.9
			if strings.HasSuffix(name, "norm.weight") || strings.HasSuffix(name, "clip.weight") {
				values[i] = 1 + values[i]*0.5
			}
		}
		tensors = append(tensors, ggufTensor{name, shape, GGMLTypeF32, f32Bytes(values)})
	}
	add("token_embd.weight", dim, padded)
	add("token_embd_norm.weight", dim)
	add("output.weight", dim, padded)
	add("output_norm.weight", dim)
	add("output_res_query.weight", dim)
	for i := range layers {
		p := fmt.Sprintf("blk.%d.", i)
		add(p+"attn_q.weight", dim, heads*headDim)
		add(p+"attn_k.weight", dim, kvHeads*headDim)
		add(p+"attn_v.weight", dim, kvHeads*headDim)
		add(p+"attn_output.weight", heads*headDim, dim)
		add(p+"attn_gate.weight", dim, heads*headDim)
		add(p+"attn_q_clip.weight", headDim, heads)
		add(p+"attn_sink_proj.weight", dim, heads)
		add(p+"attn_rel.weight", dim, relative*heads)
		add(p+"attn_rel_clip.weight", relative, heads)
		add(p+"attn_k_conv.weight", conv, kvHeads*headDim)
		add(p+"attn_v_conv.weight", conv, kvHeads*headDim)
		add(p+"attn_post_conv.weight", conv, dim)
		add(p+"ffn_post_conv.weight", conv, dim)
		if swa[i].(bool) {
			add(p+"attn_norm.weight", dim)
			add(p+"attn_rel_bias.weight", relative, window)
			if i > 0 {
				add(p+"attn_res_query.weight", dim)
			}
		} else {
			add(p+"attn_rel_bias.weight", relative, relExtent)
			add(p+"attn_res_query.weight", dim, 3)
			add(p+"attn_q_inp_norm.weight", dim)
			add(p+"attn_k_inp_norm.weight", dim)
			add(p+"attn_v_inp_norm.weight", dim)
			add(p+"attn_k_conv_proj.weight", dim, conv*kvHeads)
			add(p+"attn_v_conv_proj.weight", dim, conv*kvHeads)
		}
		add(p+"ffn_res_query.weight", dim)
		add(p+"ffn_norm.weight", dim)
		add(p+"ffn_gate_inp.weight", dim, experts)
		add(p+"exp_probs_b.bias", experts)
		add(p+"ffn_gate_up_exps.weight", dim, 2*inner, experts)
		add(p+"ffn_down_exps.weight", inner, dim, experts)
		if uint32(i) >= loop.start && uint32(i) < loop.end {
			add(p+"loop_msg_query.weight", dim, 4)
			for _, control := range []string{"q", "k", "v", "ffn"} {
				name := p + "loop_" + control + "_ctrl_"
				add(name+"down.weight", 2*dim, rank)
				add(name+"gain.weight", rank, dim)
				add(name+"forget.weight", rank, dim)
			}
		}
	}
	data := buildGGUF(3, metadata, append(tensors, extras...))
	gguf, err := ParseGGUFQuiet(data)
	if err != nil {
		t.Fatal(err)
	}
	return data, gguf
}

func TestLoadInklingExpertScales(t *testing.T) {
	gate := []float32{0.125, 0.25, 0.5}
	down := []float32{4, 8, 2}
	spec := []ggufTensor{
		{"blk.2.ffn_gate_up_exps.scale", []uint64{3}, GGMLTypeF32, f32Bytes(gate)},
		{"blk.2.ffn_down_exps.scale", []uint64{3}, GGMLTypeF32, f32Bytes(down)},
	}
	data, gguf := inklingGGUFFixture(t, spec...)
	_, w, err := loadInklingModel(data, gguf, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if m := w.Layers[2].MoE; !slices.Equal(m.GateUpScale, gate) || !slices.Equal(m.DownScale, down) {
		t.Fatalf("expert scales = %v and %v", m.GateUpScale, m.DownScale)
	}
	spec[0].data = f32Bytes([]float32{1, float32(math.NaN()), 1})
	data, gguf = inklingGGUFFixture(t, spec...)
	_, _, err = loadInklingModel(data, gguf, true, false, nil)
	if err == nil || !strings.Contains(err.Error(), "non-finite or negative expert scale") {
		t.Fatalf("non-finite expert scale: %v", err)
	}
}

func TestLoadInklingGGUF(t *testing.T) {
	data, gguf := inklingGGUFFixture(t)
	cfg, w, err := loadInklingModel(data, gguf, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.NLayers != 4 || cfg.NHeads != 2 || cfg.NKVHeads != 1 || cfg.VocabSize != 16 || w.VocabPadded != 20 || w.LoopCount != 2 {
		t.Fatalf("unexpected Inkling geometry: %+v, vocab %d, passes %d", cfg, w.VocabPadded, w.LoopCount)
	}
	info := indexTensors(gguf)["token_embd.weight"]
	if len(w.TokenEmbd.Raw) == 0 || &w.TokenEmbd.Raw[0] != &data[gguf.DataOffset+int(info.Offset)] {
		t.Fatal("token embeddings did not borrow GGUF data")
	}
	local, global := w.Layers[0], w.Layers[1]
	if !local.SWA || global.SWA || len(local.RelBias) != 9 || len(global.RelBias) != 6 ||
		len(local.AttnNorm) != 4 || len(global.QNorm) != 4 || len(global.LoopQueries) != 16 {
		t.Fatal("incorrect per-layer attention or loop tensors")
	}
	m := global.MoE
	if !m.RoutingSigmoid || !m.NormalizeTopK || m.Scale != 2 || m.ExpertUsed != 2 ||
		len(m.RouterCorrectionBias) != 3 || m.SituGateCap != 0.7 || m.SituUpCap != 1.1 ||
		m.Gate.StorageOutput != 6 || m.Gate.RowOffset != 0 || m.Up.RowOffset != 3 ||
		len(m.Gate.Weight.Raw) == 0 || &m.Gate.Weight.Raw[0] != &m.Up.Weight.Raw[0] {
		t.Fatal("incorrect router metadata or fused expert views")
	}
}

func TestLoadInklingSplitShardViews(t *testing.T) {
	data, gguf := inklingGGUFFixture(t)
	region := data[gguf.DataOffset:]
	boundary := findInklingFixtureTensor(gguf, "blk.1.attn_q.weight").Offset
	first, second := region[:boundary], region[boundary:]
	for i := range gguf.Tensors {
		tensor := &gguf.Tensors[i]
		if tensor.Offset < boundary {
			tensor.Shard = first
		} else {
			tensor.Shard = second
			tensor.Offset -= boundary
		}
	}
	gguf.DataOffset = 0
	_, w, err := loadInklingModel(nil, gguf, true, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(w.Layers[1].WQ.Raw) == 0 || &w.Layers[1].WQ.Raw[0] != &second[0] {
		t.Fatal("expected borrowed projection data from the second shard")
	}
}

func TestInklingSplitCatalogAndRunner(t *testing.T) {
	for _, test := range []struct {
		name       string
		change     func(int, map[string]MetaValue, []PlannedTensor)
		omitSecond bool
		supported  bool
	}{
		{name: "valid", supported: true},
		{name: "unsupported second shard", change: func(shard int, _ map[string]MetaValue, tensors []PlannedTensor) {
			if shard == 1 {
				tensors[0].DType = GGMLTypeI32
			}
		}},
		{name: "malformed first shard", change: func(shard int, meta map[string]MetaValue, _ []PlannedTensor) {
			if shard == 0 {
				meta["inkling2_loop.loop.count"] = MetaValue{Kind: "u32", Value: uint32(1)}
			}
		}},
		{name: "incomplete", omitSecond: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			data, gguf := inklingGGUFFixture(t)
			dir := t.TempDir()
			prefix := filepath.Join(dir, "inkling")
			half := len(gguf.Tensors) / 2
			for i, part := range [][]TensorInfo{gguf.Tensors[:half], gguf.Tensors[half:]} {
				if i == 1 && test.omitSecond {
					break
				}
				metadata := map[string]MetaValue{
					"split.no":            {Kind: "u16", Value: uint16(i)},
					"split.count":         {Kind: "u16", Value: uint16(2)},
					"split.tensors.count": {Kind: "u32", Value: uint32(len(gguf.Tensors))},
				}
				if i == 0 {
					for k, v := range gguf.Metadata {
						metadata[k] = v
					}
				}
				plan := make([]PlannedTensor, len(part))
				for j, tensor := range part {
					plan[j] = PlannedTensor{Name: tensor.Name, Dims: tensor.Dims, DType: tensor.DType}
				}
				if test.change != nil {
					test.change(i, metadata, plan)
				}
				var out bytes.Buffer
				writer, err := NewGGUFWriter(&out, metadata, plan, 32)
				if err != nil {
					t.Fatal(err)
				}
				for _, tensor := range part {
					start := gguf.DataOffset + int(tensor.Offset)
					size, _ := tensor.DType.DataSize(tensor.Numel())
					if err := writer.WriteTensor(data[start : start+size]); err != nil {
						t.Fatal(err)
					}
				}
				if err := writer.Close(); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(splitShardPath(prefix, i+1, 2), out.Bytes(), 0600); err != nil {
					t.Fatal(err)
				}
			}
			first := splitShardPath(prefix, 1, 2)
			entries, err := DiscoverModels(dir, nil)
			if err != nil {
				t.Fatal(err)
			}
			found := false
			for _, entry := range entries {
				if entry.Path == first {
					found = true
				}
				want := test.supported && entry.Path == first
				if entry.IsSupported != want || entry.Architecture != inklingArch {
					t.Fatalf("unexpected shard discovery: %+v, supported should be %t", entry, want)
				}
			}
			if !found {
				t.Fatal("first shard missing from catalog")
			}
			if test.supported {
				r, _, err := RunnerFromPathWithOptions(first, LoadOptions{UseMetal: true})
				if err != nil {
					t.Fatal(err)
				}
				defer r.Close()
				if len(r.extraMappedFiles) != 2 || r.kind != loadedInkling {
					t.Fatal("expected Inkling shards to stay mapped with Metal requested")
				}
			}
		})
	}
}

func TestLoadInklingRejectsInvalidGGUF(t *testing.T) {
	for _, tc := range []struct {
		name, want string
		mutate     func(*GGUFFile)
	}{
		{"variable passes", "fixed loop passes", func(g *GGUFFile) {
			g.Metadata["inkling2_loop.loop.varying"] = MetaValue{Kind: "bool", Value: true}
		}},
		{"invalid loop start", "invalid loop core", func(g *GGUFFile) {
			g.Metadata["inkling2_loop.loop.start"] = MetaValue{Kind: "u32", Value: uint32(0)}
		}},
		{"too many passes", "more than 512 cache slots", func(g *GGUFFile) {
			g.Metadata["inkling2_loop.loop.count"] = MetaValue{Kind: "u32", Value: uint32(1000)}
		}},
		{"nonuniform heads", "uniform across all layers", func(g *GGUFFile) {
			g.Metadata["inkling2_loop.attention.head_count"] = MetaValue{Kind: "array", Value: []uint32{2, 2, 1, 2}}
		}},
		{"wrong vocabulary", "tokenizer size", func(g *GGUFFile) {
			g.Metadata["inkling2_loop.vocab_size_unpadded"] = MetaValue{Kind: "u32", Value: uint32(17)}
		}},
		{"missing tensor", "missing tensor blk.1.attn_k_conv_proj.weight", func(g *GGUFFile) {
			findInklingFixtureTensor(g, "blk.1.attn_k_conv_proj.weight").Name = "missing"
		}},
		{"wrong relative shape", "blk.0.attn_rel_bias.weight has invalid shape", func(g *GGUFFile) {
			findInklingFixtureTensor(g, "blk.0.attn_rel_bias.weight").Dims[1] = 2
		}},
		{"wrong quantized width", "unsupported row width", func(g *GGUFFile) {
			findInklingFixtureTensor(g, "blk.2.ffn_gate_up_exps.weight").DType = GGMLTypeQ8_0
		}},
		{"unsupported quantization", "uses unsupported GGML type", func(g *GGUFFile) {
			findInklingFixtureTensor(g, "blk.2.ffn_down_exps.weight").DType = GGMLTypeIQ2_XXS
		}},
		{"external scale", "external quantization scale", func(g *GGUFFile) {
			findInklingFixtureTensor(g, "blk.2.exp_probs_b.bias").Name = "blk.2.ffn_down_exps.input_scale"
		}},
		{"tensor overlap", "is truncated or overlaps", func(g *GGUFFile) {
			findInklingFixtureTensor(g, "output_norm.weight").Offset = findInklingFixtureTensor(g, "output.weight").Offset + 1
		}},
		{"invalid offset", "offset exceeds", func(g *GGUFFile) {
			findInklingFixtureTensor(g, "blk.0.attn_q.weight").Offset = ^uint64(0)
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			data, gguf := inklingGGUFFixture(t)
			tc.mutate(gguf)
			_, _, err := loadInklingModel(data, gguf, true, false, nil)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("expected %q error, got %v", tc.want, err)
			}
		})
	}
}

func findInklingFixtureTensor(g *GGUFFile, name string) *TensorInfo {
	for i := range g.Tensors {
		if g.Tensors[i].Name == name {
			return &g.Tensors[i]
		}
	}
	panic("missing test tensor " + name)
}
