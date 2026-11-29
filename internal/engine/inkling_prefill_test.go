package engine

import (
	"math/rand"
	"slices"
	"testing"
)

func TestInklingPromptChunksMatchSequential(t *testing.T) {
	t.Setenv("GOPHERLLM_NO_BATCH_PREFILL", "")
	t.Setenv("GOPHERLLM_PREFILL_CHUNK", "3")
	oldChunk := prefillChunkOverrideValue()
	SetPrefillChunk(0)
	t.Cleanup(func() { SetPrefillChunk(oldChunk) })

	data, _ := inklingGGUFFixture(t)
	open := func() *Runner {
		t.Helper()
		r, err := RunnerFromGGUFBytes(data)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = r.Close() })
		return r
	}
	serial, batched := open(), open()
	prompt := []uint32{0, 1, 2, 3, 4, 5, 2, 0}
	cacheLen := len(prompt) + 2
	wantCache, wantBuf := serial.generationWorkspace(cacheLen)
	for pos, tok := range prompt {
		serial.forwardPrefillToken(wantCache, wantBuf, tok, pos)
	}
	serial.projectInklingLogits(wantBuf, &wantBuf.Logits)

	gotCache, gotBuf := batched.generationWorkspace(cacheLen)
	// A four-token prefix exercises both a full chunk and the one-token
	// fallback, and the next call crosses the local KV ring at nonzero offset.
	if err := batched.prefillInklingAt(t.Context(), gotCache, gotBuf, prompt[:4], 0, nil); err != nil {
		t.Fatal(err)
	}
	if err := batched.prefillInklingAt(t.Context(), gotCache, gotBuf, prompt[4:], 4, &gotBuf.Logits); err != nil {
		t.Fatal(err)
	}
	if len(gotBuf.inkling.prompt) != 3 {
		t.Fatal("three-position prompt workspace was not used")
	}
	if !slices.Equal(gotBuf.Logits, wantBuf.Logits) {
		t.Fatalf("last prompt logits differ: got %v, want %v", gotBuf.Logits, wantBuf.Logits)
	}
	for visit, got := range gotCache.inkling.visits {
		want := wantCache.inkling.visits[visit]
		if !slices.Equal(got.key, want.key) || !slices.Equal(got.value, want.value) || !slices.Equal(got.conv, want.conv) {
			t.Errorf("logical visit %d has different attention or convolution history", visit)
		}
	}
	for i, tok := range []uint32{2, 1} {
		pos := len(prompt) + i
		batched.forwardTokenInto(gotCache, gotBuf, tok, pos, &gotBuf.Logits)
		serial.forwardTokenInto(wantCache, wantBuf, tok, pos, &wantBuf.Logits)
		if !slices.Equal(gotBuf.Logits, wantBuf.Logits) {
			t.Fatalf("decode logits differ after prompt chunking at position %d", pos)
		}
	}
}

func TestInklingAttentionProjectionGroups(t *testing.T) {
	withQ8Activations(true, func() {
		if !useQ8Activations.Load() {
			t.Skip("Q8 activation backend unavailable")
		}
		const cols = 256
		rng := rand.New(rand.NewSource(9437))
		weight := func(rows int) Weight {
			w := Weight{Type: GGMLTypeQ8_0, Rows: rows, Cols: cols}
			for range rows {
				w.Raw = append(w.Raw, randomQ8_0Row(rng, cols)...)
			}
			return w
		}
		layer := inklingLayer{WQ: weight(67), WK: weight(16), WV: weight(16), Rel: weight(5), SinkProj: weight(3), Gate: weight(67)}
		var buf DecodeBuffer
		for i := range buf.inkling.inputs {
			buf.inkling.inputs[i] = randomVec(rng, cols)
		}
		for _, shared := range []bool{true, false} {
			projectInklingAttention(&layer, shared, &buf)
			query, key, value := buf.inkling.inputs[0], buf.inkling.inputs[1], buf.inkling.inputs[2]
			if shared {
				key, value = query, query
			}
			want := [][]float32{layer.WQ.Matvec(query), layer.WK.Matvec(key), layer.WV.Matvec(value),
				layer.Rel.Matvec(query), layer.SinkProj.Matvec(query), layer.Gate.Matvec(query)}
			got := [][]float32{buf.Q, buf.K, buf.V, buf.inkling.rel, buf.inkling.sinks, buf.AttnGate}
			for i := range want {
				if !slices.Equal(got[i], want[i]) {
					t.Fatalf("projection %d differs with shared input %t", i, shared)
				}
			}
		}
	})
}
