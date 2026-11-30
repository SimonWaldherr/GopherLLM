package engine

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestMistral4GGUFUsesMLAWithFusedExperts(t *testing.T) {
	data := buildTinyMLAGGUF("mistral4", 1)
	r, err := RunnerFromGGUFBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if r.config.Arch != "mistral4" || !r.config.UsesMLA || r.config.AttentionTemperatureFloor != 2 || r.canBatchPrefill() {
		t.Fatalf("unexpected Mistral 4 configuration: %+v", r.config)
	}
	kDim, vDim, head, kv, val := r.cacheDims()
	if kDim != 7 || vDim != 3 {
		t.Fatalf("cache dimensions %d/%d, want compact 7/3", kDim, vDim)
	}
	for i, layer := range r.standard.Layers {
		if layer.MLA == nil || layer.MoE == nil || !layer.MoE.SharedAlways || layer.MoE.RoutingSigmoid ||
			layer.MoE.Gate.Output != 4 || layer.MoE.Up.Output != 4 {
			t.Fatalf("layer %d did not load Small 4 MLA and softmax experts", i)
		}
	}
	tokens := []uint32{1, 3, 5, 6, 8, 11, 12, 4}
	// llama.cpp 171527522 CPU, using an aligned F32 export of this fixture.
	want := []struct {
		id    uint32
		logit float32
	}{
		{9, 1.073817490}, {6, 1.281208990}, {3, 0.623734355}, {1, 0.957162142},
		{3, 0.839337826}, {6, 1.459384800}, {7, 1.207682370}, {4, 1.230510830},
	}
	cache := NewKVCache(r.config.NLayers, kDim, vDim, len(tokens))
	buf := NewDecodeBuffer(r.config, head, kv, val)
	for pos, token := range tokens {
		logits := Forward(r.config, r.standard, cache, buf, token, pos)
		if len(logits) != r.config.VocabSize {
			t.Fatalf("position %d has %d logits, want %d", pos, len(logits), r.config.VocabSize)
		}
		for i, value := range logits {
			if !finite32(value) {
				t.Fatalf("position %d logit for %d = %g", pos, i, value)
			}
		}
		id := argmaxFiniteToken(logits)
		if id != want[pos].id || math.Abs(float64(logits[id]-want[pos].logit)) > 2e-4 {
			t.Fatalf("position %d winner = %d (%g), want %d (%g)", pos, id, logits[id], want[pos].id, want[pos].logit)
		}
	}
	if _, err := RunnerFromGGUFBytesWithOptions(data, LoadOptions{VisionProjectorBytes: []byte{1}}); err == nil || !strings.Contains(err.Error(), "text inference only") {
		t.Fatalf("mistral4 with projector: got %v", err)
	}
	if _, err := RunnerFromGGUFBytesWithOptions(data, LoadOptions{UseMetal: true}); err == nil || !strings.Contains(err.Error(), "Metal") {
		t.Fatalf("mistral4 with Metal: got %v", err)
	}
}

func TestMistral4AttentionRotatesAdjacentPairsAndScalesScores(t *testing.T) {
	cfg := Config{
		Arch: "mistral4", Dim: 2, NHeads: 1, NKVHeads: 1,
		HeadDim: 6, ValueDim: 2, KVDim: 2, RopeDimensionCount: 4,
		UsesMLA: true, MLAKVLoRARank: 2, MLAKeyDim: 5, MLAValueDim: 1,
		RopeTheta: 10000, RMSNormEps: 1e-6,
		AttentionTemperatureScale: 0.3, AttentionTemperatureFloor: 1,
	}
	q := []float32{1, 0, 0, 1, 1, 0, 1, 1, 1, -1}
	kv := []float32{1, 0, 0, 1, 1, 0, 0, -1, 1, 1, 1, -1}
	layer := LayerWeights{
		MLA: &MLAAttentionWeights{
			Q:       Weight{F32: q},
			KVA:     Weight{F32: kv},
			KVANorm: []float32{1, 1},
			KB:      ExpertWeight{Weight: Weight{F32: []float32{1, 0}}, Input: 1, Output: 2, Experts: 1},
			VB:      ExpertWeight{Weight: Weight{F32: []float32{0, 1}}, Input: 2, Output: 1, Experts: 1},
		},
		WO: Weight{F32: []float32{1, 2}},
	}
	inputs := [][2]float64{{0.25, 1}, {2, -1}, {-1.5, 2}}
	cache := NewKVCache(1, cfg.HeadDim, cfg.ValueDim, len(inputs))
	buf := NewDecodeBuffer(cfg, cfg.HeadDim, 1, cfg.ValueDim)
	pair := func(x, y, angle float64) [2]float64 {
		return [2]float64{x*math.Cos(angle) - y*math.Sin(angle), x*math.Sin(angle) + y*math.Cos(angle)}
	}
	type key struct {
		latent [2]float64
		a, b   [2]float64
	}
	var keys []key
	for pos, x := range inputs {
		buf.XN[0], buf.XN[1] = float32(x[0]), float32(x[1])
		h, n := prepareRopeScratch(pos, 4, 4, buf.RopeInvFreq, 1, &buf.RopeSin, &buf.RopeCos)
		forwardMLAAttentionInto(cfg, layer, 0, cache, buf, pos, h, n)
		p := float64(pos)
		inv := 1 / math.Sqrt((x[0]*x[0]+x[1]*x[1])/2+float64(cfg.RMSNormEps))
		keys = append(keys, key{
			latent: [2]float64{x[0] * inv, x[1] * inv},
			a:      pair(x[0], -x[1], p),
			b:      pair(x[0]+x[1], x[0]-x[1], p/100),
		})
		qa, qb := pair(x[1], x[0], p), pair(x[0]+x[1], x[0]-x[1], p/100)
		scale := (1 + float64(cfg.AttentionTemperatureScale)*math.Log(p+1)) / math.Sqrt(5)
		var numerator, denominator float64
		for _, k := range keys {
			dot := x[0]*k.latent[0] + qa[0]*k.a[0] + qa[1]*k.a[1] + qb[0]*k.b[0] + qb[1]*k.b[1]
			weight := math.Exp(dot * scale)
			denominator += weight
			numerator += weight * k.latent[1]
		}
		want := float32(numerator / denominator)
		closeMoEFloat(t, "Mistral 4 MLA output[0]", buf.Proj[0], want)
		closeMoEFloat(t, "Mistral 4 MLA output[1]", buf.Proj[1], 2*want)
	}
}

func TestMistral4ModelSettingsFollowSystemAndTools(t *testing.T) {
	tok := newChatTokenizer("[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]",
		"[/AVAILABLE_TOOLS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]")
	r := &Runner{tok: tok, arch: "mistral4", gguf: &GGUFFile{Metadata: map[string]MetaValue{
		"tokenizer.chat_template": {Kind: "str", Value: "[MODEL_SETTINGS]...[/MODEL_SETTINGS][INST]...[/INST]"},
	}}}
	got, _, _, err := r.renderMistralInstMessages([]ChatMessage{UserMessage("hi")}, "system", []ToolDefinition{sampleTool()})
	if err != nil {
		t.Fatal(err)
	}
	id := func(s string) uint32 {
		token, ok := tok.SpecialID(s)
		if !ok {
			t.Fatalf("missing fixture token %s", s)
		}
		return token
	}
	start := slices.Index(got, id("[MODEL_SETTINGS]"))
	end := slices.Index(got, id("[/MODEL_SETTINGS]"))
	if start < 1 || end <= start || end+1 >= len(got) || got[start-1] != id("[/AVAILABLE_TOOLS]") ||
		got[end+1] != id("[INST]") || !slices.Equal(got[start+1:end], tok.EncodeWithoutBOS(`{"reasoning_effort": "none"}`)) {
		t.Fatalf("bad Mistral 4 model settings prefix: %v", got)
	}
}

func TestMistral4SplitWithMetadataOnlyFirstShard(t *testing.T) {
	data := buildTinyMLAGGUF("mistral4", 1)
	header, err := ParseGGUFQuiet(data)
	if err != nil {
		t.Fatal(err)
	}
	prefix := filepath.Join(t.TempDir(), "mistral4")
	for i, tensors := range [][]TensorInfo{nil, header.Tensors} {
		meta := map[string]MetaValue{
			"split.no":            {Kind: "u16", Value: uint16(i)},
			"split.count":         {Kind: "u16", Value: uint16(2)},
			"split.tensors.count": {Kind: "i32", Value: int32(len(header.Tensors))},
		}
		if i == 0 {
			for key, value := range header.Metadata {
				meta[key] = value
			}
		}
		plan := make([]PlannedTensor, len(tensors))
		for j, tensor := range tensors {
			plan[j] = PlannedTensor{Name: tensor.Name, Dims: tensor.Dims, DType: tensor.DType}
		}
		var out bytes.Buffer
		writer, err := NewGGUFWriter(&out, meta, plan, 32)
		if err != nil {
			t.Fatal(err)
		}
		for _, tensor := range tensors {
			start := header.DataOffset + int(tensor.Offset)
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
	mmap, err := OpenMmap(first)
	if err != nil {
		t.Fatal(err)
	}
	canMap := mmap.IsMapped()
	mmap.Close()
	r, _, err := RunnerFromPath(first)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	if r.Architecture() != "mistral4" || !r.config.UsesMLA {
		t.Fatalf("unexpected sharded runner configuration: %+v", r.config)
	}
	if canMap && len(r.extraMappedFiles) != 2 {
		t.Fatalf("mmap runner kept %d shards, expected two", len(r.extraMappedFiles))
	}
	logits := func(r *Runner) []float32 {
		k, v, head, kv, val := r.cacheDims()
		return Forward(r.config, r.standard, NewKVCache(r.config.NLayers, k, v, 1),
			NewDecodeBuffer(r.config, head, kv, val), 3, 0)
	}
	single, err := RunnerFromGGUFBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	defer single.Close()
	if got, want := logits(r), logits(single); !slices.Equal(got, want) {
		t.Fatalf("sharded logits %v differ from single-file %v", got, want)
	}
}
