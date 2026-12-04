//go:build darwin && cgo && metal

package engine

import (
	"math"
	"strconv"
	"testing"

	metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"
)

func TestQwen4MetalAttentionMatchesCPU(t *testing.T) {
	if !MetalAvailable() {
		t.Skip("Metal unavailable")
	}
	const heads, kvHeads, width, ropeDim = 16, 2, 256, 64
	const epsilon, scale = 1e-6, 1.0 / 16
	for _, positions := range []int{1, 17, 256} {
		t.Run(strconv.Itoa(positions), func(t *testing.T) {
			const kvWidth = kvHeads * width
			wave := func(n int, scale, phase float64) []float32 {
				x := make([]float32, n)
				for i := range x {
					x[i] = float32(scale * math.Sin(phase+0.013*float64(i)))
				}
				return x
			}
			q := wave(2*heads*width, 1, 0.1)
			k := wave(kvWidth, 0.8, 0.4)
			v := wave(kvWidth, 0.3, 0.8)
			cache := wave(2*kvWidth*positions, 0.6, 1.1)
			norm := wave(2*width, 0.2, 0)
			for i := range norm {
				norm[i] += 1
			}
			c := qwen4QSAConfig{Heads: heads, KVHeads: kvHeads, HeadDim: width, RopeDim: ropeDim, RopeTheta: 10000, RMSEps: epsilon}
			var scratch qwen4QSAScratch
			rope := scratch.prepareRope(c, positions-1, false)
			angles := make([]float32, ropeDim)
			for i := range rope.sin {
				angles[2*i], angles[2*i+1] = rope.cos[i], rope.sin[i]
			}
			got := make([]float32, heads*width)
			if !metalbackend.Qwen4Attention(heads, kvHeads, width, epsilon, scale, q, k, v, cache, norm, angles, got) {
				t.Fatal(metalbackend.LastError())
			}
			perHeadRMSNormInPlace(k, width, kvHeads, norm[width:], epsilon)
			rope.apply(k, width, kvHeads)
			last := cache[(positions-1)*2*kvWidth:]
			for i := range k {
				if math.Abs(float64(k[i]-last[i])) > 2e-6 || v[i] != last[kvWidth+i] {
					t.Fatalf("cache lane %d: k=%g, v=%g, want %g and %g", i, last[i], last[kvWidth+i], k[i], v[i])
				}
			}
			copy(last[:kvWidth], k)
			var pages [][]float32
			for i := 0; i < positions; i += qwen4QSAPage {
				pages = append(pages, cache[i*2*kvWidth:min(i+qwen4QSAPage, positions)*2*kvWidth])
			}
			scores := make([]float32, positions)
			var want [width]float32
			for head := range heads {
				query := q[2*head*width:][:width]
				gate := q[(2*head+1)*width:][:width]
				perHeadRMSNormInPlace(query, width, 1, norm[:width], epsilon)
				rope.apply(query, width, 1)
				kv := head / (heads / kvHeads) * width
				qwen4QSAHead(want[:], query, pages, scores, nil, kvWidth, kv, scale, DotF32, AxpyF32)
				for i, item := range want {
					expected := item * sigmoid(gate[i])
					actual := got[head*width+i]
					if !finite32(actual) || math.Abs(float64(actual-expected)) > 2e-5 {
						t.Fatalf("head %d lane %d: Metal %g, CPU %g", head, i, actual, expected)
					}
				}
			}
		})
	}
}
