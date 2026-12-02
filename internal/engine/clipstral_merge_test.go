package engine

import "testing"

func TestClipstralMergePatchesAcrossFrames(t *testing.T) {
	const dim, merge, w, h, frames = 4, 2, 6, 4, 22
	const cols = dim * merge * merge
	const mergedW, perFrame = w / merge, (w / merge) * (h / merge)
	const eps = 1e-5
	weights := make([]float32, dim*cols)
	// Each output selects a different channel and pixel in the merged patch.
	for ch := range dim {
		weights[ch*cols+ch*merge*merge+ch] = 1
	}
	v := clipstralVision{
		tower:     clipstralTower{config: clipstralTowerConfig{dim: dim, eps: eps}},
		merge:     merge,
		mergeNorm: []float32{0.75, 1, 1.25, 1.5},
		merger:    Weight{Rows: dim, Cols: cols, F32: weights},
	}
	var input, output clipstralBatch
	input.resize(frames*w*h, dim)
	output.resize(frames*perFrame, dim)
	for i := range input.flat {
		input.flat[i] = float32((i*31+i/7)%101+1) / 50
	}
	want := make([]float32, len(output.flat))
	var normed []float32
	for frame := range frames {
		for tile := range perFrame {
			for ch := range dim {
				y := (tile/mergedW)*merge + ch/merge
				x := (tile%mergedW)*merge + ch%merge
				rmsNormInto(input.rows[(frame*h+y)*w+x], v.mergeNorm, eps, &normed)
				want[(frame*perFrame+tile)*dim+ch] = normed[ch]
			}
		}
	}
	var scratch clipstralScratch
	if err := v.mergePatches(t.Context(), &scratch, &input, w, h, &output); err != nil {
		t.Fatal(err)
	}
	for i, got := range output.flat {
		if got != want[i] {
			t.Fatalf("output %d: got %g, want %g", i, got, want[i])
		}
	}
}
