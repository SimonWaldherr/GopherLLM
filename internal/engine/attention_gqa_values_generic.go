//go:build !arm64

package engine

func gqa4WeightedValuesF32(out, values, scores []float32, dim, stride, span, startT, rows int) bool {
	return false
}

func gqa4WeightedValuesF16(out []float32, values []uint16, scores []float32, dim, stride, span, startT, rows int) bool {
	return false
}
