//go:build darwin && cgo

package yolo

import (
	"sync"

	"github.com/SimonWaldherr/GopherLLM/internal/voxtralblas"
)

// yoloGEMM computes c[m×n] = a[m×k] · b[k×n] (row-major) through
// Accelerate's multithreaded sgemm, which is several times faster than the
// portable tiled kernel for the large, dense products a YOLO forward pass is
// made of.
func yoloGEMM(m, n, k int, a, b, c []float32) {
	if m == 0 || n == 0 {
		return
	}
	if k == 0 {
		clear(c[:m*n])
		return
	}
	voxtralblas.GemmNN(m, n, k, a, b, c)
}

func yoloBiasSiLUAccelerate(n int, bias, out []float32) bool {
	voxtralblas.BiasSiLUCHW(n, bias, out)
	return true
}

var yoloAttentionScratch = sync.Pool{New: func() any { return new([]float32) }}

func (a *yoloAttention) attendAccelerate(qkv, values, out []float32, n int, scale float32) bool {
	const maxScores = 128 << 10 // At most 512 KiB per call, reused across heads.
	if n < 64 || n > maxScores/8 || a.keyDim <= 0 || a.headDim <= 0 {
		return false
	}
	tile := min(128, n, maxScores/n)
	scratch := yoloAttentionScratch.Get().(*[]float32)
	defer yoloAttentionScratch.Put(scratch)
	if cap(*scratch) < tile*n {
		*scratch = make([]float32, tile*n)
	}
	qk := a.keyDim * n
	v := a.headDim * n
	per := 2*qk + v
	for h := range a.heads {
		first := h * per
		voxtralblas.SpatialAttentionCHW(n, a.keyDim, a.headDim, tile, scale,
			qkv[first:first+qk], qkv[first+qk:first+2*qk], values[h*v:(h+1)*v],
			(*scratch)[:tile*n], out[h*v:(h+1)*v])
	}
	return true
}
