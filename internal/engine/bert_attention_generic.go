//go:build !darwin || !cgo

package engine

const hasBERTAttentionBLAS = false

func attendBERTBLAS(_, _, _ int, _, _, _, _, _ []float32, _ *[]float32) bool {
	return false
}
