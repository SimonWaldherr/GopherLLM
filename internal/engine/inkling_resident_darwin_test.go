//go:build darwin && cgo && metal

package engine

import (
	"bytes"
	"maps"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// Reuse the small fixed-loop fixture's metadata and attention geometry, but
// enlarge model and expert inputs to one complete Q8_0 block. The attention
// heads intentionally stay narrow to exercise tails within a SIMD group.
func inklingResidentFixture(t *testing.T, packedProjections bool, loop inklingFixtureLoop) string {
	t.Helper()
	const dim, hidden = 32, 32
	data, gguf := inklingGGUFFixtureWithLoop(t, loop,
		ggufTensor{"blk.1.ffn_gate_up_exps.scale", []uint64{3}, GGMLTypeF32, f32Bytes([]float32{0.5, 0.75, 1.25})},
		ggufTensor{"blk.1.ffn_down_exps.scale", []uint64{3}, GGMLTypeF32, f32Bytes([]float32{1.5, 1.1, 0.8})},
	)
	meta := maps.Clone(gguf.Metadata)
	meta[inklingArch+".embedding_length"] = MetaValue{Kind: "u32", Value: uint32(dim)}
	meta[inklingArch+".expert_feed_forward_length"] = MetaValue{Kind: "u32", Value: uint32(hidden)}
	plan := make([]PlannedTensor, len(gguf.Tensors))
	for i, tensor := range gguf.Tensors {
		name := tensor.Name
		shape, typ := slices.Clone(tensor.Dims), tensor.DType
		if shape[0] == 4 && !strings.HasSuffix(name, ".attn_output.weight") {
			shape[0] = dim
		}
		if strings.Contains(name, "_ctrl_") {
			if strings.HasSuffix(name, "_down.weight") {
				shape[0] = 2 * dim
			} else {
				shape[1] = dim
			}
		}
		switch {
		case strings.HasSuffix(name, ".attn_output.weight"), strings.HasSuffix(name, ".attn_post_conv.weight"), strings.HasSuffix(name, ".ffn_post_conv.weight"):
			shape[1] = dim
		case strings.HasSuffix(name, ".ffn_gate_up_exps.weight"):
			shape[1], typ = 2*hidden, GGMLTypeQ8_0
		case strings.HasSuffix(name, ".ffn_down_exps.weight"):
			shape[0], shape[1], typ = hidden, dim, GGMLTypeQ8_0
		}
		if packedProjections && typ == GGMLTypeQ8_0 {
			typ = GGMLTypeIQ4_NL
		}
		if packedProjections && shape[0]%32 == 0 {
			if start := strings.Index(name, ".attn_"); start >= 0 {
				switch name[start+1:] {
				case "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_rel.weight", "attn_sink_proj.weight",
					"attn_gate.weight", "attn_output.weight", "attn_k_conv_proj.weight", "attn_v_conv_proj.weight":
					typ = GGMLTypeQ8_0
				}
			}
		}
		plan[i] = PlannedTensor{Name: name, Dims: shape, DType: typ}
	}
	var output bytes.Buffer
	writer, err := NewGGUFWriter(&output, meta, plan, 32)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(5820))
	for i, tensor := range gguf.Tensors {
		p := plan[i]
		var raw []byte
		if p.DType == tensor.DType && slices.Equal(p.Dims, tensor.Dims) {
			start := gguf.DataOffset + int(tensor.Offset)
			size, _ := tensor.DType.DataSize(tensor.Numel())
			raw = data[start : start+size]
		} else {
			size := 1
			for _, n := range p.Dims {
				size *= int(n)
			}
			values := make([]float32, size)
			for j := range values {
				values[j] = (rng.Float32() - 0.5) * 0.4
				if strings.HasSuffix(p.Name, "norm.weight") {
					values[j] += 1
				}
			}
			switch p.DType {
			case GGMLTypeQ8_0:
				cols := int(p.Dims[0])
				for row := range size / cols {
					raw = append(raw, QuantizeRowQ8_0(values[row*cols:(row+1)*cols], cols)...)
				}
			case GGMLTypeIQ4_NL:
				raw = make([]byte, size/iq4NLBlockSize*iq4NLBlockBytes)
				rng.Read(raw)
				for j := 0; j < len(raw); j += iq4NLBlockBytes {
					raw[j], raw[j+1] = 0, 0x15
				}
			default:
				raw = f32Bytes(values)
			}
		}
		if err := writer.WriteTensor(raw); err != nil {
			t.Fatalf("write %s: %v", p.Name, err)
		}
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "inkling-resident.gguf")
	if err := os.WriteFile(path, output.Bytes(), 0600); err != nil {
		t.Fatal(err)
	}
	return path
}

func openInklingResidentFixture(t *testing.T) (cpu, device *Runner) {
	t.Helper()
	return openInklingResidentFixtureWithPackedProjections(t, false)
}

func openInklingResidentFixtureWithPackedProjections(t *testing.T, packedProjections bool) (cpu, device *Runner) {
	t.Helper()
	return openInklingResidentFixtureWithLoop(t, packedProjections, inklingFixtureLoop{})
}

func openInklingResidentFixtureWithLoop(t *testing.T, packedProjections bool, loop inklingFixtureLoop) (cpu, device *Runner) {
	t.Helper()
	if !MetalAvailable() {
		t.Skipf("Metal unavailable: %s", MetalError())
	}
	t.Setenv("GOPHERLLM_NO_METAL_WARMUP", "1")
	t.Setenv("GOPHERLLM_INKLING_METAL_DECODE_EXPERTS", "0")
	t.Setenv("GOPHERLLM_NO_INKLING_RESIDENT", "")
	path := inklingResidentFixture(t, packedProjections, loop)
	open := func(metal bool) *Runner {
		t.Helper()
		r, _, err := RunnerFromPathWithOptions(path, LoadOptions{UseMetal: metal})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = r.Close() })
		return r
	}
	cpu, device = open(false), open(true)
	if !device.IsMapped() {
		t.Fatal("resident fixture is not OS-mapped")
	}
	return cpu, device
}

func TestInklingResidentResidualSchedules(t *testing.T) {
	t.Setenv("GOPHERLLM_NO_INKLING_LAYER_BATCH", "")
	t.Setenv("GOPHERLLM_NO_INKLING_MOE_BATCH", "")
	// With two layers per block, attention's post-convolution both starts
	// new residual blocks and adds to the current block within each pass.
	_, device := openInklingResidentFixtureWithLoop(t, true, inklingFixtureLoop{start: 2, end: 4, blockSize: 2})
	if device.inkling.resident == nil {
		t.Fatalf("prepare resident graph: %s", MetalError())
	}
	graph := device.inkling.resident.graph
	const positions, chunkStart, chunkEnd = 12, 4, 8
	t.Setenv("GOPHERLLM_NO_INKLING_RESIDUAL_CONV", "1")
	t.Setenv("GOPHERLLM_NO_INKLING_BATCH_FFN_CONTROL", "1")
	t.Setenv("GOPHERLLM_NO_INKLING_SHARED_GROUP_GATE", "1")
	t.Setenv("GOPHERLLM_NO_INKLING_PAIRED_DOWN", "1")
	t.Setenv("GOPHERLLM_NO_INKLING_BATCH_RESIDUAL_CONV", "1")
	staged := graph.NewState(positions, 0)
	t.Setenv("GOPHERLLM_NO_INKLING_RESIDUAL_CONV", "")
	t.Setenv("GOPHERLLM_NO_INKLING_BATCH_FFN_CONTROL", "")
	t.Setenv("GOPHERLLM_NO_INKLING_SHARED_GROUP_GATE", "")
	t.Setenv("GOPHERLLM_NO_INKLING_PAIRED_DOWN", "")
	t.Setenv("GOPHERLLM_NO_INKLING_BATCH_RESIDUAL_CONV", "")
	fused := graph.NewState(positions, 0)
	if staged == nil || fused == nil {
		t.Fatal("allocate staged and fused graph states")
	}
	t.Cleanup(staged.Close)
	t.Cleanup(fused.Close)

	dim, vocab := device.config.Dim, device.config.VocabSize
	input, taus := make([]float32, positions*dim), make([]float32, positions)
	tokens := [...]uint32{2, 4, 0, 5, 1, 3, 4, 0, 1, 5, 2, 3}
	for pos, token := range tokens {
		row := input[pos*dim : (pos+1)*dim : (pos+1)*dim]
		device.inklingEmbedding(token, &row)
		taus[pos] = device.inkling.positionScale(pos)
	}
	wantLogits, gotLogits := make([]float32, vocab), make([]float32, vocab)
	wantHidden, gotHidden := make([]float32, dim), make([]float32, dim)
	checkBits := func(pos int, label string, got, want []float32) {
		t.Helper()
		for i, w := range want {
			if !finite32(got[i]) || math.Float32bits(got[i]) != math.Float32bits(w) {
				t.Fatalf("position %d %s %d: fused %g, staged %g", pos, label, i, got[i], w)
			}
		}
	}
	step := func(pos int) {
		t.Helper()
		row := input[pos*dim : (pos+1)*dim]
		if !staged.Step(pos, taus[pos], row, wantLogits) || !fused.Step(pos, taus[pos], row, gotLogits) {
			t.Fatalf("decode at position %d: %s", pos, MetalError())
		}
		checkBits(pos, "logit", gotLogits, wantLogits)
	}
	for pos := range chunkStart {
		step(pos)
	}
	part, chunkTaus := input[chunkStart*dim:chunkEnd*dim], taus[chunkStart:chunkEnd]
	if !staged.Prefill(chunkStart, chunkTaus, part, wantLogits, wantHidden) ||
		!fused.Prefill(chunkStart, chunkTaus, part, gotLogits, gotHidden) {
		t.Fatalf("prefill across the convolution ring: %s", MetalError())
	}
	if staged.MoEBatchedTokens() != chunkEnd-chunkStart || fused.MoEBatchedTokens() != chunkEnd-chunkStart {
		t.Fatal("both schedules must exercise grouped prefill")
	}
	checkBits(chunkEnd-1, "hidden", gotHidden, wantHidden)
	checkBits(chunkEnd-1, "logit", gotLogits, wantLogits)
	for pos := chunkEnd; pos < positions; pos++ {
		step(pos)
	}
}

func TestInklingResidentDecode(t *testing.T) {
	cpu, device := openInklingResidentFixture(t)
	t.Run("ParallelControl", func(t *testing.T) {
		t.Setenv("GOPHERLLM_NO_INKLING_PARALLEL_CONTROL", "")
		testInklingResidentDecode(t, cpu, device)
	})
	t.Run("SerialControl", func(t *testing.T) {
		t.Setenv("GOPHERLLM_NO_INKLING_PARALLEL_CONTROL", "1")
		testInklingResidentDecode(t, cpu, device)
	})
}

func testInklingResidentDecode(t *testing.T, cpu, device *Runner) {
	t.Helper()
	const rows = 16
	// Starting with a CPU prefix beyond the local window exercises upload
	// from an already wrapped ring. New requests reuse the same workspace
	// after GPU decode, once with no prefix and once with a shorter prefix.
	var reusedCache *KVCache
	for request, prefix := range []int{5, 0, 2} {
		wantCache, wantBuf := cpu.generationWorkspace(rows)
		gotCache, gotBuf := device.generationWorkspace(rows)
		if request == 0 {
			reusedCache = gotCache
			t.Cleanup(func() { releaseInklingDecode(gotCache) })
		} else if gotCache != reusedCache {
			t.Fatal("resident test did not reuse its decode workspace")
		}
		for pos := range 10 {
			token := uint32((pos*3 + request*5 + 1) % 6)
			cpu.forwardInklingBody(wantCache, wantBuf, token, pos)
			if pos < prefix {
				device.forwardInklingBody(gotCache, gotBuf, token, pos)
				continue
			}
			cpu.projectInklingLogits(wantBuf, &wantBuf.Logits)
			if !device.forwardInklingToken(gotCache, gotBuf, token, pos, &gotBuf.Logits) {
				t.Fatalf("request %d position %d did not execute on Metal: %s", request, pos, MetalError())
			}
			if len(gotBuf.Logits) != len(wantBuf.Logits) {
				t.Fatalf("request %d position %d logits size %d, want %d", request, pos, len(gotBuf.Logits), len(wantBuf.Logits))
			}
			for i, want := range wantBuf.Logits {
				got := gotBuf.Logits[i]
				if !finite32(got) || math.Abs(float64(got-want)) > 2e-4*(1+math.Abs(float64(want))) {
					t.Fatalf("request %d position %d logit %d: GPU %.8g, CPU %.8g", request, pos, i, got, want)
				}
			}
			if got, want := argmaxFiniteToken(gotBuf.Logits), argmaxFiniteToken(wantBuf.Logits); got != want {
				t.Fatalf("request %d position %d greedy token %d, want %d", request, pos, got, want)
			}
		}
	}
}

func TestInklingResidentFailureReplaysAcceptedTokens(t *testing.T) {
	cpu, device := openInklingResidentFixture(t)
	tokens := []uint32{2, 4, 1, 0, 5, 3, 1, 5, 2, 4, 3}
	const prefix, failAt = 5, 8
	wantCache, wantBuf := cpu.generationWorkspace(len(tokens))
	gotCache, gotBuf := device.generationWorkspace(len(tokens))
	t.Cleanup(func() { releaseInklingDecode(gotCache) })
	decode := &gotCache.inkling.decode
	if prefix <= device.inkling.SlidingWindow {
		t.Fatal("test prefix must wrap the local KV ring")
	}
	for pos, token := range tokens {
		cpu.forwardInklingBody(wantCache, wantBuf, token, pos)
		if pos < prefix {
			device.forwardInklingBody(gotCache, gotBuf, token, pos)
			continue
		}
		if pos == failAt {
			if decode.state == nil || decode.start != prefix || !slices.Equal(decode.tokens, tokens[prefix:failAt]) {
				t.Fatal("test did not reach a live Metal state with accepted tokens to replay")
			}
			// Keep the non-nil Go handle attached to the request, exactly as
			// when a backend step fails after previous steps were accepted.
			decode.state.Close()
		}
		resident := device.forwardInklingToken(gotCache, gotBuf, token, pos, &gotBuf.Logits)
		if resident != (pos < failAt) {
			t.Fatalf("position %d used resident Metal %t, want %t", pos, resident, pos < failAt)
		}
		if resident {
			continue
		}
		if decode.state != nil || len(decode.tokens) != 0 || !decode.failed {
			t.Fatalf("position %d: fallback retained GPU state or queued tokens", pos)
		}
		cpu.projectInklingLogits(wantBuf, &wantBuf.Logits)
		if !slices.Equal(gotBuf.XN, wantBuf.XN) || !slices.Equal(gotBuf.Logits, wantBuf.Logits) {
			t.Fatalf("position %d: fallback hidden state or logits differ from serial CPU", pos)
		}
		for i, want := range wantCache.inkling.visits {
			got := gotCache.inkling.visits[i]
			if !slices.Equal(got.key, want.key) || !slices.Equal(got.value, want.value) || !slices.Equal(got.conv, want.conv) {
				t.Fatalf("position %d, logical visit %d: restored KV or convolution differs from serial CPU", pos, i)
			}
		}
	}
	releaseInklingDecode(gotCache)
	if decode.state != nil || decode.tokens != nil || decode.failed || decode.start != 0 {
		t.Fatal("request cleanup left resident failure state behind")
	}
}

func TestInklingResidentContextCapFallsBackToDemandGrownCPU(t *testing.T) {
	cpu, device := openInklingResidentFixture(t)
	if device.inkling.resident == nil {
		t.Fatalf("fixture did not prepare a resident graph: %s", MetalError())
	}
	// The graph's projected KV exceeds its budget at this internal request
	// length, even for the small fixture. CPU fallback still touches only
	// the rows needed for this token, so the test allocates no large slabs.
	gotCache, gotBuf := device.generationWorkspace(math.MaxInt32)
	t.Cleanup(func() { releaseInklingDecode(gotCache) })
	const token = 2
	if device.forwardInklingToken(gotCache, gotBuf, token, 0, &gotBuf.Logits) {
		t.Fatal("resident graph used a request above the GPU cache budget")
	}
	if decode := &gotCache.inkling.decode; decode.state != nil || !decode.failed {
		t.Fatal("context cap rejection did not retire the GPU path for the request")
	}
	if device.workspaceCache == gotCache || kvCacheStorageBytes(gotCache) >= 1<<20 {
		t.Fatal("oversize CPU fallback retained its workspace or allocated ahead of demand")
	}
	wantCache, wantBuf := cpu.generationWorkspace(16)
	cpu.forwardInklingBody(wantCache, wantBuf, token, 0)
	cpu.projectInklingLogits(wantBuf, &wantBuf.Logits)
	if !slices.Equal(gotBuf.Logits, wantBuf.Logits) {
		t.Fatal("capped request did not produce CPU logits")
	}
}
