//go:build !arm64

package engine

func tryDequantIQ1SRow(row []byte, out []float32, blocks int) bool {
	return false
}

func tryDotIQ1SRows(raw []byte, x []float32, blocks, lo, hi int, out []float32) bool {
	return false
}
