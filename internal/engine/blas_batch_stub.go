//go:build !darwin || !cgo

package engine

import "context"

func blasGemmNN(m, n, k int, a, b, out []float32) bool { return false }

func prepareVoxtralStreamWeights(ctx context.Context, w *VoxtralRealtimeWeights) error {
	return ctx.Err()
}
func blasMatvecBatch(w Weight, xs, outs [][]float32) { matvecBatch(w, xs, outs) }

func blasMatvecBatchWorkers(w Weight, xs, outs [][]float32, workers int) { matvecBatch(w, xs, outs) }

func blasAttentionBatch(q [][]float32, k, v []float32, out [][]float32, heads, dim, past, window, stride int, scale float32) bool {
	return false
}
