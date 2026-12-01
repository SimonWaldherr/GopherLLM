//go:build darwin && cgo && metal

package engine

import metalbackend "github.com/SimonWaldherr/GopherLLM/internal/metal"

type metalHadamardSigns = metalbackend.HadamardSigns

func releaseMetalHadamardSigns(signs *metalHadamardSigns) {
	metalbackend.ReleaseHadamardSigns(signs)
}

func metalQwen35HadamardFFNCompatible(w Qwen35FFNWeights) bool {
	if !metalFusedFFNEnabled || w.Gate.hadamard == nil || w.Gate.hadamard != w.Up.hadamard || w.Down.hadamard == nil {
		return false
	}
	for _, weight := range [...]Weight{w.Gate, w.Up, w.Down} {
		if weight.Type != GGMLTypeQ2_0 || weight.F32 != nil || weight.Metal == nil || weight.Metal.packed == nil ||
			weight.Rows <= 0 || weight.Cols <= 0 || len(weight.hadamard.signs) != weight.Cols {
			return false
		}
	}
	return w.Gate.Cols == w.Up.Cols && w.Gate.Rows == w.Up.Rows && w.Gate.Rows == w.Down.Cols
}

// Transforms are shared by all weights of the same input width. Upload the
// two sign vectors once at load time and keep them with the mapped weights.
func prepareMetalQwen35HadamardFFN(w Qwen35FFNWeights) {
	if !metalQwen35HadamardFFNCompatible(w) {
		return
	}
	for _, h := range [...]*weightHadamard{w.Gate.hadamard, w.Down.hadamard} {
		if h.metal == nil {
			h.metal = metalbackend.PrepareHadamardSigns(h.signs, h.block)
		}
	}
}

func matvecMetalQwen35HadamardFFN(w Qwen35FFNWeights, x []float32, batch int, out *[]float32) bool {
	if !metalQwen35HadamardFFNCompatible(w) || w.Gate.hadamard.metal == nil || w.Down.hadamard.metal == nil ||
		batch <= 0 || batch > metalBatchFFNMaxTokens || batch > len(x)/w.Gate.Cols || batch > int(^uint(0)>>1)/w.Down.Rows {
		return false
	}
	ensureLenNoClear(out, batch*w.Down.Rows)
	return metalbackend.MatvecQ2_0SwiGLU(w.Gate.Metal.packed, w.Up.Metal.packed, w.Down.Metal.packed,
		w.Gate.hadamard.metal, w.Down.hadamard.metal, x, *out, batch)
}
