package engine

import (
	"image"
	"math"
	"strings"
	"testing"

	"github.com/SimonWaldherr/GopherLLM/internal/mmapfile"
)

func TestClipstralLongVideoGrid(t *testing.T) {
	v := clipstralVision{patch: 14, merge: 2}
	maxAligned := int(^uint(0)>>1) / 28 * 28
	for _, tt := range []struct {
		name          string
		width, height int
		frames, limit int
		want          int
	}{
		{"square 1036", 1036, 1036, 16, clipstralMaxVideoTokens, 21904},
		{"landscape", 1036, 756, 16, clipstralMaxVideoTokens, 15984},
		{"portrait", 756, 1036, 16, clipstralMaxVideoTokens, 15984},
		{"at temporal limit", 896, 896, 24, clipstralMaxVideoTokens, 24576},
		{"too many temporal rows", 1120, 1120, 16, clipstralMaxVideoTokens, 0},
		{"too many patches in a frame", 1288, 1288, 1, clipstralMaxVideoTokens, 0},
		{"unchanged nonvideo bound", 1036, 1036, 16, clipstralMaxTokens, 0},
		{"zero frames", 28, 28, 0, clipstralMaxVideoTokens, 0},
		{"unaligned pixels", 1036, 1024, 16, clipstralMaxVideoTokens, 0},
		{"oversized dimensions", maxAligned, maxAligned, 1, clipstralMaxVideoTokens, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			w, h, err := v.visualGrid(tt.width, tt.height, tt.frames, tt.limit)
			if tt.want == 0 {
				if err == nil {
					t.Fatalf("accepted invalid %dx%d×%d grid", w, h, tt.frames)
				}
				return
			}
			if err != nil || w*h*tt.frames != tt.want {
				t.Fatalf("grid %dx%d×%d, want %d merged positions; err %v", w, h, tt.frames, tt.want, err)
			}
		})
	}
}

// Test admissions without allocating or reading a high-resolution frame.
type clipstralBoundsOnlyImage struct {
	image.Image
	bounds image.Rectangle
}

func (i clipstralBoundsOnlyImage) Bounds() image.Rectangle { return i.bounds }

func TestClipstralVideoPreflight(t *testing.T) {
	m := &ClipstralModel{mapped: &mmapfile.File{}, vision: clipstralVision{patch: 14, merge: 2}}
	defer m.Close()
	frames := make([]image.Image, 16)
	for i := range frames {
		frames[i] = clipstralBoundsOnlyImage{bounds: image.Rect(0, 0, 1036, 1036)}
	}
	if _, err := m.EmbedVideoFrames(t.Context(), frames, 1036); err == nil || !strings.Contains(err.Error(), "no temporal encoder") {
		t.Fatalf("long frame geometry did not reach encoder preflight: %v", err)
	}
	if _, err := m.EmbedVideoFrames(t.Context(), frames, 1200); err == nil || !strings.Contains(err.Error(), "merged-token budget") {
		t.Fatalf("over-budget video: %v", err)
	}
	frames[len(frames)-1] = clipstralBoundsOnlyImage{bounds: image.Rect(0, 0, 1036, 730)}
	if _, err := m.EmbedVideoFrames(t.Context(), frames, 1036); err == nil || !strings.Contains(err.Error(), "resizes to") {
		t.Fatalf("mixed video grids: %v", err)
	}
	m.temporal.blocks = []clipstralTemporalBlock{{}}
	if _, err := m.EmbedVideoPixels(t.Context(), make([][]float32, 16), 1036, 1036); err == nil || !strings.Contains(err.Error(), "frame 0 has 0 values") {
		t.Fatalf("long pixel geometry did not reach payload validation: %v", err)
	}
	pixels := make([]float32, 3*28*28)
	pixels[len(pixels)-1] = float32(math.NaN())
	if _, err := m.EmbedVideoPixels(t.Context(), [][]float32{pixels}, 28, 28); err == nil || !strings.Contains(err.Error(), "nonfinite") {
		t.Fatalf("nonfinite video pixel: %v", err)
	}
}

func TestClipstralTemporalQueryBlocking(t *testing.T) {
	const dim, hidden = 8, 16
	c := clipstralTowerConfig{dim: dim, heads: 1, headDim: dim, hidden: hidden, eps: 1e-5, theta: 10000}
	affine := func(rows, cols, phase int) clipstralAffine {
		w := Weight{Rows: rows, Cols: cols, F32: make([]float32, rows*cols)}
		for i := range w.F32 {
			w.F32[i] = float32((i*phase+i/cols)%23-11) * 0.02
		}
		return clipstralAffine{w: w, bias: make([]float32, rows)}
	}
	norm := []float32{1, 0.8, 0.6, 0.8, 1, 1.2, 1.4, 1.2}
	bias := make([]float32, dim)
	b := clipstralTemporalBlock{
		norm1: norm, norm2: norm, bias1: bias, bias2: bias,
		q: affine(dim, dim, 2), k: affine(dim, dim, 3), v: affine(dim, dim, 5), o: affine(dim, dim, 7),
		up: affine(hidden, dim, 11), down: affine(dim, hidden, 13),
	}
	temporal := clipstralTemporal{config: c, blocks: []clipstralTemporalBlock{b}, norm: norm, bias: bias}
	const rows = clipstralTemporalBlockRows + 8
	var got, want clipstralBatch
	got.resize(rows, dim)
	want.resize(rows, dim)
	for i := range got.flat {
		got.flat[i] = float32(math.Sin(float64(i)*0.43) + math.Cos(float64(i)*0.033))
	}
	copy(want.flat, got.flat)
	if err := temporal.forward(t.Context(), new(clipstralScratch), &want, 2, 2); err != nil {
		t.Fatal(err)
	}
	s := new(clipstralScratch)
	rope := s.temporalRoPE(rows, 2, 2, c)
	if err := temporal.forwardLongBlock(t.Context(), s, &got, rope, &b); err != nil {
		t.Fatal(err)
	}
	temporal.normalize(&got)
	for i, v := range got.flat {
		if !finite32(v) || abs32(v-want.flat[i]) > 1e-5 {
			t.Fatalf("row %d channel %d: blocked %g, full %g", i/dim, i%dim, v, want.flat[i])
		}
	}
	for _, scratch := range []*clipstralBatch{&s.norm, &s.q, &s.attn, &s.output, &s.ffInput} {
		if cap(scratch.flat) > clipstralTemporalBlockRows*dim {
			t.Fatalf("query scratch grew to %d elements", cap(scratch.flat))
		}
	}
	if len(s.k.rows) != rows || len(s.v.rows) != rows {
		t.Fatal("blocked queries did not retain the full temporal keys and values")
	}
}
