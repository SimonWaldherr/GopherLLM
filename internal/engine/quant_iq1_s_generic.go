//go:build !arm64

package engine

func tryDotIQ1SRows(raw []byte, x []float32, blocks, lo, hi int, out []float32) bool {
	return false
}
