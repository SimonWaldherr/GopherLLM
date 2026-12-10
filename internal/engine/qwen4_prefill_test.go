package engine

import (
	"math"
	"slices"
	"testing"
)

func TestQwen4PrefillBatchesFusedGDN(t *testing.T) {
	tests := []struct {
		name           string
		length         int
		split          bool
		splitBetaAlpha bool
		wantBatch      bool
		lastRecurrent  bool
		cacheF16       bool
	}{
		{name: "multi-chunk with short tail", length: 33, wantBatch: true},
		{name: "final layer is recurrent", length: 32, wantBatch: true, lastRecurrent: true},
		{name: "final attention layer with FP16 KV", length: 32, wantBatch: true, cacheF16: true},
		{name: "short prompt", length: 3},
		{name: "split projection in chunked prefill", length: 20, split: true},
		{name: "split beta and alpha with batched QKV", length: 20, splitBetaAlpha: true, wantBatch: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			r, err := RunnerFromGGUFBytes(tinyQwen4GGUF(t, 6))
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = r.Close() })
			r.qwen4.qsa.CacheF16 = tc.cacheF16
			recurrentLayer := 0
			if tc.lastRecurrent {
				r.qwen4.layers[0], r.qwen4.layers[1] = r.qwen4.layers[1], r.qwen4.layers[0]
				recurrentLayer = 1
			}
			l := &r.qwen4.layers[recurrentLayer]
			fused := l.qkvGate
			if tc.split {
				cut := fused.Rows - r.config.SSMInner
				l.delta.QKVConv = Weight{F32: fused.F32[:cut*fused.Cols], Rows: cut, Cols: fused.Cols}
				l.delta.Gate = Weight{F32: fused.F32[cut*fused.Cols:], Rows: r.config.SSMInner, Cols: fused.Cols}
				l.qkvGate = Weight{}
				r.qwen4.batchedExperts = true
			}
			c := r.config
			if tc.splitBetaAlpha {
				w := l.betaAlpha
				cut := c.SSMHeads * w.Cols
				l.delta.BetaProj = Weight{F32: w.F32[:cut], Rows: c.SSMHeads, Cols: w.Cols}
				l.delta.AlphaProj = Weight{F32: w.F32[cut:], Rows: c.SSMHeads, Cols: w.Cols}
				l.betaAlpha = Weight{}
			}
			// A byte-backed tiny Engram shares the recurrent layer. Its hash
			// state and dilated convolution must span the same prompt chunks.
			p := &r.qwen4.ple
			*p = qwen4PLEWeights{
				layer: recurrentLayer, modelDim: c.Dim, streams: r.qwen4.streams,
				headsPerNGram: 2, rowDim: 2, rowBytes: 2, kernel: 2,
				eos: 6, multipliers: []uint64{3, 5},
				heads: []qwen4PLEHead{{size: 3}, {offset: 3, size: 5}},
				table: []byte{1, 2, 3, 4, 5, 6, 8, 7, 6, 5, 4, 3, 2, 1, 5, 3},
				scale: 1,
				decodeRow: func(raw []byte, out []float32) {
					out[0], out[1] = float32(raw[0])/64, float32(raw[1])/128
				},
			}
			const wide = 8
			p.key = Weight{F32: slices.Repeat([]float32{.5, -.25, .75, .125}, wide)}
			p.value = Weight{F32: slices.Repeat([]float32{.75, .125, -.5, .25}, c.Dim)}
			p.normKey = slices.Repeat([]float32{1}, wide)
			p.normQuery = slices.Repeat([]float32{1}, wide)
			p.normConv = slices.Repeat([]float32{1}, wide)
			p.conv = slices.Repeat([]float32{.125, .25}, wide)

			prompt := slices.Repeat([]uint32{3, 5, 6, 3, 8, 7}, (tc.length+5)/6)[:tc.length]
			wantCache, wantBuf := new(KVCache), new(DecodeBuffer)
			gotCache, gotBuf := new(KVCache), new(DecodeBuffer)
			var want, got []float32
			for i, token := range prompt {
				r.forwardTokenInto(wantCache, wantBuf, token, i, &want)
			}
			if err := r.prefillQwen4(t.Context(), gotCache, gotBuf, prompt, &got); err != nil {
				t.Fatal(err)
			}
			compare := func(stage string) {
				t.Helper()
				if len(got) != len(want) {
					t.Fatalf("%s logits: got %d floats, want %d", stage, len(got), len(want))
				}
				for i, logit := range got {
					if !finite32(logit) || math.Abs(float64(logit-want[i])) > 1e-5 {
						t.Fatalf("%s logit %d: got %.9f, want %.9f", stage, i, logit, want[i])
					}
				}
			}
			compare("prefill")
			var wantFloats int
			if tc.length >= qwen4PrefillMinBatch {
				qsa := &r.qwen4.layers[1-recurrentLayer].qsa
				wantRows := qsa.Q.Rows + qsa.K.Rows + qsa.V.Rows
				if tc.wantBatch {
					wantRows = max(wantRows, fused.Rows)
				}
				wantFloats = min(tc.length, qwen4PLEPrefetchSpan) * wantRows
			}
			if batchFloats := cap(gotBuf.qwen4.prefill.qkvGate); batchFloats != wantFloats {
				t.Fatalf("batch scratch holds %d floats, want the bounded %d", batchFloats, wantFloats)
			}
			mixer := &gotBuf.qwen4.prefill.mixer
			mixerFloats := cap(mixer.normed) + cap(mixer.low) + cap(mixer.gate)
			wantMixer := hasFastDotF32x4 && tc.length >= qwen4PrefillMinBatch
			if (mixerFloats > 0) != wantMixer {
				t.Fatalf("allocated a batched mixer=%t, want %t", mixerFloats > 0, wantMixer)
			}
			mixerBound := min(tc.length, qwen4PLEPrefetchSpan) * (2*c.Dim*r.qwen4.streams + r.qwen4.lowRank + r.qwen4.streams)
			if mixerFloats > mixerBound {
				t.Fatalf("mixer holds %d floats, exceeds its %d-float bound", mixerFloats, mixerBound)
			}
			r.forwardTokenInto(wantCache, wantBuf, 5, len(prompt), &want)
			r.forwardTokenInto(gotCache, gotBuf, 5, len(prompt), &got)
			compare("first decode")
		})
	}
}
