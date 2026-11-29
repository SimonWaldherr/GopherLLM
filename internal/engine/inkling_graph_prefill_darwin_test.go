//go:build darwin && cgo && metal

package engine

import (
	"math"
	"slices"
	"testing"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

func TestInklingGraphPrefillChunk(t *testing.T) {
	t.Setenv("GOPHERLLM_NO_INKLING_RESIDENT_PREFILL", "")
	t.Setenv("GOPHERLLM_NO_INKLING_LAYER_BATCH", "")
	t.Setenv("GOPHERLLM_NO_INKLING_MOE_BATCH", "")
	t.Setenv("GOPHERLLM_NO_BATCH_PREFILL", "")
	t.Setenv("GOPHERLLM_NO_INKLING_BATCH_CONTROL", "")
	t.Setenv("GOPHERLLM_PREFILL_CHUNK", "32")
	withQ8Activations(false, func() {
		t.Run("F32", func(t *testing.T) { testInklingGraphPrefillChunk(t, false) })
		t.Run("Q8_0-IQ4_NL", func(t *testing.T) { testInklingGraphPrefillChunk(t, true) })
	})
}

func testInklingGraphPrefillChunk(t *testing.T, packedProjections bool) {
	t.Helper()
	cpu, device := openInklingResidentFixtureWithPackedProjections(t, packedProjections)
	if device.inkling.resident == nil {
		t.Fatalf("prepare resident graph: %s", MetalError())
	}
	if layer := &device.inkling.Layers[0]; packedProjections &&
		(layer.WQ.Type != GGMLTypeQ8_0 || layer.MoE.Gate.Weight.Type != GGMLTypeIQ4_NL) {
		t.Fatal("fixture did not exercise packed Q8_0 attention and IQ4_NL experts")
	}
	logitsEqual := func(got, want []float32) bool {
		return argmaxFiniteToken(got) == argmaxFiniteToken(want) && slices.EqualFunc(got, want, func(got, want float32) bool {
			return finite32(got) && math.Abs(float64(got-want)) <= 1e-5*(1+math.Abs(float64(want)))
		})
	}

	const positions = 133
	graph := device.inkling.resident.graph
	t.Setenv("GOPHERLLM_NO_INKLING_SPLIT_ATTENTION", "1")
	want := graph.NewState(positions, 0)
	t.Setenv("GOPHERLLM_NO_INKLING_SPLIT_ATTENTION", "")
	got := graph.NewState(positions, 0)
	if want == nil || got == nil {
		t.Fatal("allocate graph states")
	}
	t.Cleanup(want.Close)
	t.Cleanup(got.Close)
	cache, buf := cpu.generationWorkspace(positions)
	dim, vocab := device.config.Dim, device.config.VocabSize
	var tokens [positions]uint32
	input := make([]float32, positions*dim)
	taus := make([]float32, positions)
	logits := make([][]float32, positions)
	hidden := make([][]float32, positions)
	for pos := range positions {
		tok := uint32((pos*7 + 2) % 6)
		tokens[pos] = tok
		row := input[pos*dim : (pos+1)*dim]
		device.inklingEmbedding(tok, &row)
		taus[pos] = device.inkling.positionScale(pos)
		logits[pos] = make([]float32, vocab)
		if !want.Step(pos, taus[pos], row, logits[pos]) {
			t.Fatalf("baseline step %d: %s", pos, MetalError())
		}
		cpu.forwardInklingBody(cache, buf, tok, pos)
		hidden[pos] = slices.Clone(buf.XN)
	}
	if got.Prefill(1, taus[:1], input[:dim], nil, nil) {
		t.Fatal("prefill must reject a gap before the next position")
	}
	if got.Prefill(0, taus[:1], input[:dim], nil, make([]float32, dim-1)) {
		t.Fatal("prefill must reject a short hidden buffer")
	}
	if got.Prefill(0, taus[:metalbackend.InklingGraphPrefillChunk+1], input[:dim*(metalbackend.InklingGraphPrefillChunk+1)], nil, nil) {
		t.Fatal("prefill must reject a chunk above its maximum")
	}
	var gotHidden []float32
	for _, c := range []struct {
		start, end     int
		hidden, logits bool
	}{
		{0, 32, true, false},
		{32, 37, true, true},
	} {
		gotHidden = nil
		var gotLogits []float32
		if c.hidden {
			gotHidden = make([]float32, dim)
		}
		if c.logits {
			gotLogits = make([]float32, vocab)
		}
		if !got.Prefill(c.start, taus[c.start:c.end], input[c.start*dim:c.end*dim], gotLogits, gotHidden) {
			t.Fatalf("prefill %d..%d: %s", c.start, c.end, MetalError())
		}
		if c.logits && !logitsEqual(gotLogits, logits[c.end-1]) {
			t.Fatalf("prefill %d..%d read different logits", c.start, c.end)
		}
		for i, v := range gotHidden {
			want := hidden[c.end-1][i]
			if !finite32(v) || math.Abs(float64(v-want)) > 2e-4*(1+math.Abs(float64(want))) {
				t.Fatalf("prefill %d..%d hidden %d: got %g, CPU %g", c.start, c.end, i, v, want)
			}
		}
	}
	if n := got.LayerBatchedTokens(); n != 37 {
		t.Fatalf("layer batches processed %d of 37 positions", n)
	}
	if n := got.MoEBatchedTokens(); n != 37 {
		t.Fatalf("resident MoE batches processed %d of 37 positions", n)
	}
	if got.Prefill(37, taus[37:], input[37*dim:], make([]float32, vocab-1), nil) {
		t.Fatal("prefill must reject a short logit buffer")
	}
	for pos := 37; pos < 127; pos++ {
		gotLogits := make([]float32, vocab)
		if !got.Step(pos, taus[pos], input[pos*dim:(pos+1)*dim], gotLogits) || !logitsEqual(gotLogits, logits[pos]) {
			t.Fatalf("step after prefill at %d diverged", pos)
		}
	}
	lateLogits := make([]float32, vocab)
	if !got.Prefill(127, taus[127:132], input[127*dim:132*dim], lateLogits, nil) ||
		!logitsEqual(lateLogits, logits[131]) ||
		!got.Step(132, taus[132], input[132*dim:], lateLogits) || !logitsEqual(lateLogits, logits[132]) {
		t.Fatal("long-context prefill or following decode diverged")
	}
	if got.Prefill(positions, taus[:1], input[:dim], nil, nil) {
		t.Fatal("prefill must reject decode beyond capacity")
	}

	// The local cache holds three rows. The second two-token append crosses
	// its physical boundary and still needs a row the append will overwrite.
	crossing := graph.NewState(positions, 0)
	if crossing == nil {
		t.Fatal("allocate graph state for a wrapping append")
	}
	t.Cleanup(crossing.Close)
	crossingLogits := make([]float32, vocab)
	for start := 0; start < 4; start += 2 {
		end := start + 2
		if !crossing.Prefill(start, taus[start:end], input[start*dim:end*dim], crossingLogits, nil) ||
			!logitsEqual(crossingLogits, logits[end-1]) {
			t.Fatalf("two-position prefill at %d diverged", start)
		}
	}
	if !crossing.Step(4, taus[4], input[4*dim:5*dim], crossingLogits) || !logitsEqual(crossingLogits, logits[4]) {
		t.Fatal("decode after wrapping append diverged")
	}

	deviceCache, deviceBuf := device.generationWorkspace(positions)
	t.Cleanup(func() { releaseInklingDecode(deviceCache) })
	const promptLength = 37
	if err := device.prefillInklingAt(t.Context(), deviceCache, deviceBuf, tokens[:promptLength], 0, nil); err != nil {
		t.Fatal(err)
	}
	state := &deviceCache.inkling.decode
	if state.state == nil || state.prefill != promptLength || !slices.Equal(state.tokens, tokens[:promptLength]) {
		t.Fatalf("resident prefill recorded %d of %d prompt positions", state.prefill, promptLength)
	}
	if n := state.state.LayerBatchedTokens(); n != promptLength {
		t.Fatalf("resident layer batches processed %d of %d prompt positions", n, promptLength)
	}
	if n := state.state.MoEBatchedTokens(); n != promptLength {
		t.Fatalf("resident MoE batches processed %d of %d prompt positions", n, promptLength)
	}
	wantLogits := logits[promptLength]
	if device.inkling.LogitSoftcap > 0 {
		softcapF32(wantLogits, device.inkling.LogitSoftcap)
	}
	if !device.forwardInklingToken(deviceCache, deviceBuf, tokens[promptLength], promptLength, &deviceBuf.Logits) ||
		!logitsEqual(deviceBuf.Logits, wantLogits) {
		t.Fatal("generation decode diverged after resident prompt prefill")
	}

	t.Setenv("GOPHERLLM_NO_INKLING_BATCH_CONTROL", "1")
	serialControl := graph.NewState(positions, 0)
	if serialControl == nil {
		t.Fatal("allocate graph state with serial control")
	}
	t.Cleanup(serialControl.Close)
	serialLogits := make([]float32, vocab)
	if !serialControl.Prefill(0, taus[:32], input[:32*dim], serialLogits, nil) ||
		serialControl.MoEBatchedTokens() != 32 || !logitsEqual(serialLogits, logits[31]) {
		t.Fatal("serial control did not preserve grouped prefill results")
	}
	t.Setenv("GOPHERLLM_NO_INKLING_BATCH_CONTROL", "")

	t.Setenv("GOPHERLLM_NO_INKLING_MOE_BATCH", "1")
	serialMoE := graph.NewState(positions, 0)
	if serialMoE == nil {
		t.Fatal("allocate ungrouped MoE graph state")
	}
	t.Cleanup(serialMoE.Close)
	const firstChunk = 4
	fallbackLogits := make([]float32, vocab)
	if !serialMoE.Prefill(0, taus[:firstChunk], input[:firstChunk*dim], fallbackLogits, nil) ||
		serialMoE.LayerBatchedTokens() != firstChunk || serialMoE.MoEBatchedTokens() != 0 ||
		!logitsEqual(fallbackLogits, logits[firstChunk-1]) {
		t.Fatal("disabling MoE grouping did not preserve layer-wise prefill results")
	}

	t.Setenv("GOPHERLLM_NO_INKLING_LAYER_BATCH", "1")
	fallback := graph.NewState(positions, 0)
	if fallback == nil {
		t.Fatal("allocate fallback graph state")
	}
	t.Cleanup(fallback.Close)
	if !fallback.Prefill(0, taus[:firstChunk], input[:firstChunk*dim], fallbackLogits, nil) ||
		fallback.LayerBatchedTokens() != 0 || !logitsEqual(fallbackLogits, logits[firstChunk-1]) {
		t.Fatal("token-major fallback did not preserve resident prefill results")
	}
}
