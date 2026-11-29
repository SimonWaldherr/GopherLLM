//go:build !arm64

package engine

func dotIQ4NLRow(row []byte, x []float32, cols int) float32 {
	return dotIQ4NLScalar(row, x, cols)
}
