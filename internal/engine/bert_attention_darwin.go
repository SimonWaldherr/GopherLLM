//go:build darwin && cgo

package engine

import (
	"context"
	"math"

	"github.com/SimonWaldherr/GopherLLM/internal/layablas"
	"github.com/SimonWaldherr/GopherLLM/internal/numeric"
)

const hasBERTAttentionBLAS = true

func attendBERTBLAS(n, heads, dim int, q, k, v, qkv, out []float32, scores *[]float32) bool {
	if !bertCanAccelerateAttention(n) || heads < 1 || dim < 1 || len(out)%n != 0 ||
		(len(out)/n)%heads != 0 || len(out)/n/heads != dim {
		return false
	}
	ctx := context.Background()
	if qkv != nil {
		if batchSlicesOverlap(qkv, out) {
			return false
		}
		// The fused QKV projection has Laya's interleaved layout. Keep
		// the sum of all workers' 128-query score tiles within 4 MiB.
		threads := min(numThreads(), bertAttentionBLASScoreFloats/min(n, 128)/n)
		scale := float32(1 / math.Sqrt(float64(dim)))
		return layablas.AttentionWithThreads(ctx, n, heads, dim, -1, scale, qkv, out, scores, threads) == nil &&
			numeric.AllFiniteF32(out)
	}
	if len(q) != len(out) || len(k) != len(out) || len(v) != len(out) ||
		batchSlicesOverlap(q, out) || batchSlicesOverlap(k, out) || batchSlicesOverlap(v, out) {
		return false
	}
	// If score arithmetic overflows, the Go path can still recover a zero
	// row. These inputs remain intact because Accelerate writes separately.
	return imageAttentionBLAS(ctx, q, k, v, out, n, n, heads, dim, 0, 0, scores) &&
		numeric.AllFiniteF32(out)
}
