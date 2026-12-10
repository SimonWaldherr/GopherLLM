//go:build !darwin || !arm64 || !cgo

package engine

const hasApplePrefillBLAS = false

func matvecBatchBLAS(_ Weight, _, _ [][]float32, _ bool) bool { return false }

func matvecBatchBLASMinPacked(_ Weight, _, _ [][]float32, _ bool, _, _ []float32, _ int) bool {
	return false
}

func matvecBatchPixtralF16(_ Weight, _, _ [][]float32, _, _ []float32) bool { return false }
