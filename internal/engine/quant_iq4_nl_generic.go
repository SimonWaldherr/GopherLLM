//go:build !arm64

package engine

func dotIQ4NLRow(row []byte, x []float32, cols int) float32 {
	return dotIQ4NLScalar(row, x, cols)
}

func useIQ4NLQ8(int) bool { return false }

func dotIQ4NLQ8Row(row []byte, q8 []int8, scales []float32) float32 {
	return dotIQ4NLQ8Scalar(row, q8, scales)
}
