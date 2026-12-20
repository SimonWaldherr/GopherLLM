package engine

import (
	"slices"
	"testing"
)

func TestNemoChonkDeltaConvolution(t *testing.T) {
	const queries = nemoHeads * nemoKey
	const keys = nemoSteps * nemoHeads * nemoKey
	w := nemoWeights{layers: make([]nemoLayer, 2)}
	s := w.newState()
	s.alpha = make([]float32, nemoHeads)
	s.beta = make([]float32, nemoSteps*nemoHeads)
	s.gate = randomExpertInput(nemoHeads*nemoValue, 1)
	d := &nemoGDP{
		conv: randomExpertInput(4*nemoChannels, 2),
		a:    make([]float32, nemoHeads),
		dt:   make([]float32, nemoHeads),
		norm: randomExpertInput(nemoHeads*nemoValue, 3),
	}
	l := &nemoLayer{slot: 1, gdp: d}
	// Compute the flat convolution from the four most recent raw tokens.
	// A fifth token exercises eviction of the oldest nonzero input.
	var inputs [4][]float32
	for i := range inputs {
		inputs[i] = make([]float32, nemoChannels)
	}
	for token := range 5 {
		copy(inputs[:], inputs[1:])
		inputs[3] = randomExpertInput(nemoChannels, int64(token+4))
		x := slices.Clone(inputs[3])
		b := DecodeBuffer{Q: x[:queries], K: x[queries : queries+keys], V: x[queries+keys:]}
		s.delta(l, &b, 1e-5, 0)

		want := make([]float32, nemoChannels)
		for i := range want {
			k := d.conv[4*i : 4*i+4]
			want[i] = siluExact(inputs[0][i]*k[0] + inputs[1][i]*k[1] + inputs[2][i]*k[2] + inputs[3][i]*k[3])
		}
		for i := 0; i < queries+keys; i += nemoKey {
			qwen35L2NormalizeInPlace(want[i:i+nemoKey], 1e-6, 1)
		}
		for i := range want {
			if x[i] != want[i] {
				t.Fatalf("token %d channel %d: got %g, want %g", token, i, x[i], want[i])
			}
			if s.history[3*i+2] != 0 {
				t.Fatalf("token %d channel %d: modified another layer's history", token, i)
			}
		}
	}
}
