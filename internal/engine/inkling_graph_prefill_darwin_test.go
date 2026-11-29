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
	cpu, device := openInklingResidentFixture(t)
	if device.inkling.resident == nil {
		t.Fatalf("prepare resident graph: %s", MetalError())
	}

	const positions = 13
	graph := device.inkling.resident.graph
	want, got := graph.NewState(positions, 0), graph.NewState(positions, 0)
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
		{0, 4, false, false},
		{4, 7, true, false},
		{7, 11, true, true},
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
		if c.logits && !slices.Equal(gotLogits, logits[c.end-1]) {
			t.Fatalf("prefill %d..%d read different logits", c.start, c.end)
		}
		for i, v := range gotHidden {
			want := hidden[c.end-1][i]
			if !finite32(v) || math.Abs(float64(v-want)) > 2e-4*(1+math.Abs(float64(want))) {
				t.Fatalf("prefill %d..%d hidden %d: got %g, CPU %g", c.start, c.end, i, v, want)
			}
		}
	}
	if got.Prefill(11, taus[11:], input[11*dim:], make([]float32, vocab-1), nil) {
		t.Fatal("prefill must reject a short logit buffer")
	}
	for pos := 11; pos < positions; pos++ {
		gotLogits := make([]float32, vocab)
		if !got.Step(pos, taus[pos], input[pos*dim:(pos+1)*dim], gotLogits) || !slices.Equal(gotLogits, logits[pos]) {
			t.Fatalf("step after prefill at %d diverged", pos)
		}
	}
	if got.Prefill(positions, taus[:1], input[:dim], nil, nil) {
		t.Fatal("prefill must reject decode beyond capacity")
	}

	deviceCache, deviceBuf := device.generationWorkspace(positions)
	t.Cleanup(func() { releaseInklingDecode(deviceCache) })
	const promptLength = 11
	if err := device.prefillInklingAt(t.Context(), deviceCache, deviceBuf, tokens[:promptLength], 0, nil); err != nil {
		t.Fatal(err)
	}
	state := &deviceCache.inkling.decode
	if state.state == nil || state.prefill != promptLength || !slices.Equal(state.tokens, tokens[:promptLength]) {
		t.Fatalf("resident prefill recorded %d of %d prompt positions", state.prefill, promptLength)
	}
	wantLogits := logits[promptLength]
	if device.inkling.LogitSoftcap > 0 {
		softcapF32(wantLogits, device.inkling.LogitSoftcap)
	}
	if !device.forwardInklingToken(deviceCache, deviceBuf, tokens[promptLength], promptLength, &deviceBuf.Logits) ||
		!slices.Equal(deviceBuf.Logits, wantLogits) {
		t.Fatal("generation decode diverged after resident prompt prefill")
	}
}
